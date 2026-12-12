#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Colab & Web Interactive Diagnostic Dashboard for ReelsDiagnosticTransformer
---------------------------------------------------------------------------
Provides a zero-CDN, self-contained HTML5 + Canvas interactive GUI that
replaces the desktop Tkinter viewer (`ReelsDiagnosticViewer`) for Google Colab
and browser-based inspection, with live per-second feature value readouts,
hover crosshair tooltips, click-and-drag timeline scrubbing, and a full
33-feature timeline value inspector.
"""

import base64
import html
import json
import os
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

import numpy as np

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from crossModalTransformer.diagnose_reel_video import (
        FEATURE_POLARITY,
        FEATURE_SPECS,
        get_feature_spec,
    )
except ImportError:
    from diagnose_reel_video import (
        FEATURE_POLARITY,
        FEATURE_SPECS,
        get_feature_spec,
    )


def prepare_web_preview_mp4(
    video_path: Path,
    max_height: int = 480,
    crf: int = 28,
) -> bytes | None:
    """
    Transcode input video into a compact H.264/AAC MP4 with `+faststart` for reliable
    HTML5 `<video>` playback in Google Colab, falling back to raw bytes if small MP4.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        return None

    tmp_fd, tmp_name = tempfile.mkstemp(suffix=".mp4")
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)

    try:
        even_h = max(2, (int(max_height) // 2) * 2)
        vf_expr = f"scale=-2:'min({even_h},trunc(ih/2)*2)'"
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-vf",
            vf_expr,
            "-crf",
            str(int(crf)),
            "-preset",
            "veryfast",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            "-movflags",
            "+faststart",
            str(tmp_path),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if proc.returncode == 0 and tmp_path.exists() and tmp_path.stat().st_size > 0:
            return tmp_path.read_bytes()
    except Exception:
        pass
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    # Fallback: read raw MP4 bytes directly if <= 20 MB
    if video_path.suffix.lower() == ".mp4":
        try:
            if video_path.stat().st_size <= 20 * 1024 * 1024:
                return video_path.read_bytes()
        except OSError:
            pass
    return None


def _safe_json_for_script(payload: Any) -> str:
    """Serialize payload as JSON safe to embed inside an HTML `<script>` tag."""
    return json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")


def _build_payload(result: dict) -> dict:
    video_path = Path(result["video_path"])
    raw_series = np.asarray(result["raw_series"], dtype=np.float32)
    z_mat = np.asarray(result["z_mat"], dtype=np.float32)
    good_mean = np.asarray(result["good_mean"], dtype=np.float32)
    good_std_raw = result.get("good_std")
    if good_std_raw is not None:
        good_std = np.asarray(good_std_raw, dtype=np.float32)
    else:
        good_std = np.ones(raw_series.shape[1], dtype=np.float32)
    sec_scores = np.asarray(result["sec_scores"], dtype=np.float32)
    frame_risks = np.asarray(result["frame_risks"], dtype=np.float32)
    face_valid_mask = np.asarray(result["face_valid_mask"], dtype=bool)
    probs = np.asarray(result["probs"], dtype=np.float32)
    schedule = result.get("schedule", [])
    diag_result = result.get("diag_result", {})

    T, D = int(raw_series.shape[0]), int(raw_series.shape[1])
    feature_specs = [get_feature_spec(i) for i in range(max(len(FEATURE_SPECS), D))]
    polarity = [int(FEATURE_POLARITY[i]) if i < len(FEATURE_POLARITY) else 1 for i in range(D)]

    return {
        "video_name": video_path.name,
        "duration_sec": T,
        "num_features": D,
        "pred_label": str(result["pred_label"]),
        "pred_idx": int(result.get("pred_idx", int(np.argmax(probs)))),
        "probs": [round(float(p), 4) for p in probs],
        "rho_a": float(result["rho_a"]),
        "threshold": float(result["threshold"]),
        "feat_threshold": float(result.get("feat_threshold", -1.0)),
        "face_valid_pct": round(float(face_valid_mask.mean() * 100.0) if T > 0 else 0.0, 1),
        "face_valid_secs": int(face_valid_mask.sum()) if T > 0 else 0,
        "sec_scores": [round(float(x), 4) for x in sec_scores],
        "frame_risks": [round(float(x), 4) for x in frame_risks],
        "raw_series": [[round(float(v), 5) for v in row] for row in raw_series],
        "z_mat": [[round(float(v), 4) for v in row] for row in z_mat],
        "good_mean": [round(float(v), 5) for v in good_mean],
        "good_std": [round(float(v), 5) for v in good_std],
        "feature_polarity": polarity,
        "schedule": [[int(s), int(e), round(float(g), 4)] for s, e, g in schedule],
        "global_issues": diag_result.get("global_issues", []),
        "segments": diag_result.get("segments", []),
        "per_second_issues": diag_result.get("per_second_issues", []),
        "feature_specs": feature_specs,
    }


def build_interactive_html(
    result: dict,
    embed_video: bool = True,
    max_preview_height: int = 480,
) -> str:
    """
    Build a self-contained HTML + CSS + Vanilla JS interactive diagnostic GUI
    with synchronized video playback, hover crosshair value tooltips,
    click-and-drag timeline scrubbing, and a 6-tab inspector including a full
    33-feature timeline & per-second value table.
    """
    payload = _build_payload(result)
    video_path = Path(result["video_path"])
    root_id = f"reels-dash-{uuid.uuid4().hex[:10]}"

    video_data_uri = ""
    if embed_video:
        mp4_bytes = prepare_web_preview_mp4(video_path, max_height=max_preview_height)
        if mp4_bytes:
            b64_str = base64.b64encode(mp4_bytes).decode("ascii")
            video_data_uri = f"data:video/mp4;base64,{b64_str}"

    T = payload["duration_sec"]
    probs = payload["probs"]
    schedule = payload["schedule"]
    total_broll = sum(e - s for s, e, _ in schedule)
    broll_badge = (
        f"建議切入 {len(schedule)} 段 B-Roll (共 {total_broll}s)"
        if schedule
        else "無須強制切 B-Roll"
    )

    escaped_video_name = html.escape(payload["video_name"])
    escaped_pred_label = html.escape(payload["pred_label"])
    tier_colors = {0: "#ef4444", 1: "#f59e0b", 2: "#10b981"}
    tier_bg = tier_colors.get(payload["pred_idx"], "#0284c7")

    if video_data_uri:
        video_block_html = (
            f'<video id="{root_id}-video" controls playsinline preload="metadata" '
            f'src="{video_data_uri}"></video>'
        )
    else:
        note_text = (
            "未嵌入影片預覽（可使用下方時間拉桿或點擊圖表檢視逐秒特徵數值與診斷）"
            if not embed_video
            else "無法產生內嵌影片預覽（可使用時間拉桿與圖表點擊跳轉）"
        )
        video_block_html = (
            f'<div class="video-placeholder">'
            f'<div class="vp-title">🎬 {escaped_video_name}</div>'
            f'<div class="vp-sub">{html.escape(note_text)}</div>'
            f"</div>"
        )

    payload_json = _safe_json_for_script(payload)

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Reels 多模態診斷與特徵時間軸檢視器 — {escaped_video_name}</title>
<style>
#{root_id} {{
  font-family: "Noto Sans TC", "Microsoft JhengHei", "PingFang TC", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  background: #0f172a;
  color: #e2e8f0;
  border-radius: 12px;
  border: 1px solid #334155;
  overflow: hidden;
  box-sizing: border-box;
  margin: 8px 0;
  position: relative;
  outline: none;
}}
#{root_id} *, #{root_id} *::before, #{root_id} *::after {{
  box-sizing: border-box;
}}
#{root_id} .rd-header {{
  background: #1e293b;
  padding: 12px 16px;
  border-bottom: 1px solid #334155;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}}
#{root_id} .rd-title-group {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
}}
#{root_id} .rd-video-title {{
  font-size: 15px;
  font-weight: 700;
  color: #f8fafc;
}}
#{root_id} .rd-tier-pill {{
  background: {tier_bg};
  color: #ffffff;
  font-size: 12px;
  font-weight: 700;
  padding: 3px 10px;
  border-radius: 999px;
}}
#{root_id} .rd-meta-strip {{
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  font-size: 12.5px;
  color: #cbd5e1;
}}
#{root_id} .rd-meta-item strong {{
  color: #38bdf8;
}}
#{root_id} .rd-body {{
  display: grid;
  grid-template-columns: 360px minmax(0, 1fr);
  gap: 12px;
  padding: 12px;
  align-items: start;
}}
@media (max-width: 960px) {{
  #{root_id} .rd-body {{
    grid-template-columns: 1fr;
  }}
}}
#{root_id} .rd-left {{
  background: #1e293b;
  border: 1px solid #334155;
  border-radius: 10px;
  padding: 10px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}}
#{root_id} .rd-video-wrap {{
  background: #020617;
  border-radius: 8px;
  overflow: hidden;
  display: flex;
  align-items: center;
  justify-content: center;
  min-height: 210px;
}}
#{root_id} video {{
  width: 100%;
  max-height: 400px;
  display: block;
  background: #020617;
}}
#{root_id} .video-placeholder {{
  padding: 20px 14px;
  text-align: center;
  width: 100%;
}}
#{root_id} .video-placeholder .vp-title {{
  font-weight: 700;
  font-size: 14px;
  color: #f8fafc;
  margin-bottom: 6px;
}}
#{root_id} .video-placeholder .vp-sub {{
  font-size: 12px;
  color: #94a3b8;
}}
#{root_id} .rd-status-badge {{
  padding: 7px 10px;
  border-radius: 6px;
  font-size: 12.5px;
  font-weight: 700;
  background: #0f172a;
  color: #38bdf8;
  border: 1px solid #334155;
}}
#{root_id} .rd-controls {{
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}}
#{root_id} .rd-btn {{
  background: #334155;
  color: #f8fafc;
  border: none;
  border-radius: 6px;
  padding: 6px 10px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  transition: background 0.15s ease;
}}
#{root_id} .rd-btn:hover {{
  background: #475569;
}}
#{root_id} .rd-btn-primary {{
  background: #0284c7;
}}
#{root_id} .rd-btn-primary:hover {{
  background: #0369a1;
}}
#{root_id} .rd-time-readout {{
  margin-left: auto;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 12px;
  font-weight: 700;
  color: #cbd5e1;
}}
#{root_id} .rd-scrubber {{
  width: 100%;
  accent-color: #38bdf8;
  cursor: pointer;
  margin: 2px 0;
}}
#{root_id} .rd-advice-title {{
  font-size: 12px;
  font-weight: 700;
  color: #94a3b8;
}}
#{root_id} .rd-advice-box {{
  background: #0f172a;
  border: 1px solid #334155;
  border-radius: 8px;
  padding: 10px;
  min-height: 210px;
  max-height: 290px;
  overflow-y: auto;
  font-size: 12.5px;
  line-height: 1.55;
  white-space: pre-wrap;
}}
#{root_id} .rd-right {{
  background: #1e293b;
  border: 1px solid #334155;
  border-radius: 10px;
  padding: 10px;
  min-width: 0;
}}
#{root_id} .rd-tabs {{
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 10px;
  border-bottom: 1px solid #334155;
  padding-bottom: 8px;
}}
#{root_id} .rd-tab-btn {{
  background: #0f172a;
  color: #cbd5e1;
  border: 1px solid #334155;
  border-radius: 7px;
  padding: 6px 12px;
  font-size: 12.5px;
  font-weight: 700;
  cursor: pointer;
}}
#{root_id} .rd-tab-btn.active {{
  background: #0284c7;
  color: #ffffff;
  border-color: #38bdf8;
}}
#{root_id} .rd-tab-pane {{
  display: none;
}}
#{root_id} .rd-tab-pane.active {{
  display: block;
}}
#{root_id} .rd-chart-stack {{
  display: flex;
  flex-direction: column;
  gap: 10px;
}}
#{root_id} .rd-chart-grid-2 {{
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
}}
@media (max-width: 720px) {{
  #{root_id} .rd-chart-grid-2 {{
    grid-template-columns: 1fr;
  }}
}}
#{root_id} .rd-chart-card {{
  background: #0f172a;
  border: 1px solid #334155;
  border-radius: 8px;
  padding: 8px;
}}
#{root_id} .rd-chart-head {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 4px;
}}
#{root_id} .rd-chart-title {{
  font-size: 12.5px;
  font-weight: 700;
  color: #f8fafc;
}}
#{root_id} .rd-chart-live {{
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 11px;
  color: #fde68a;
  background: #1e293b;
  border: 1px solid #334155;
  border-radius: 5px;
  padding: 2px 7px;
}}
#{root_id} .rd-chart-legend {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  font-size: 11px;
  color: #cbd5e1;
  margin-bottom: 4px;
}}
#{root_id} .rd-legend-item {{
  display: inline-flex;
  align-items: center;
  gap: 4px;
}}
#{root_id} .rd-swatch {{
  width: 10px;
  height: 3px;
  border-radius: 2px;
  display: inline-block;
}}
#{root_id} canvas.rd-canvas {{
  width: 100%;
  display: block;
  cursor: crosshair;
}}
#{root_id} .rd-tooltip {{
  position: fixed;
  z-index: 99999;
  pointer-events: none;
  display: none;
  background: rgba(2, 6, 23, 0.96);
  border: 1px solid #38bdf8;
  border-radius: 8px;
  padding: 8px 10px;
  font-size: 11.5px;
  line-height: 1.45;
  color: #f8fafc;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.55);
  max-width: 320px;
}}
#{root_id} .rd-tooltip-head {{
  font-weight: 700;
  color: #facc15;
  border-bottom: 1px solid #334155;
  padding-bottom: 3px;
  margin-bottom: 4px;
}}
#{root_id} .rd-tooltip-row {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}}
#{root_id} .rd-tooltip-lbl {{
  display: inline-flex;
  align-items: center;
  gap: 5px;
  color: #cbd5e1;
}}
#{root_id} .rd-tooltip-val {{
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-weight: 700;
  color: #f8fafc;
}}
#{root_id} .rd-inspector-bar {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
  background: #0f172a;
  border: 1px solid #334155;
  border-radius: 8px;
  padding: 8px 10px;
}}
#{root_id} .rd-select {{
  background: #1e293b;
  color: #f8fafc;
  border: 1px solid #475569;
  border-radius: 6px;
  padding: 6px 10px;
  font-size: 12.5px;
  font-weight: 600;
  min-width: 260px;
}}
#{root_id} .rd-stat-pills {{
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  font-size: 11.5px;
}}
#{root_id} .rd-stat-pill {{
  background: #1e293b;
  border: 1px solid #334155;
  border-radius: 6px;
  padding: 4px 8px;
  color: #cbd5e1;
}}
#{root_id} .rd-stat-pill strong {{
  color: #38bdf8;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}}
#{root_id} .rd-filter-row {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}}
#{root_id} .rd-filter-btns {{
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}}
#{root_id} .rd-filter-btn {{
  background: #0f172a;
  color: #cbd5e1;
  border: 1px solid #334155;
  border-radius: 6px;
  padding: 4px 10px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}}
#{root_id} .rd-filter-btn.active {{
  background: #0284c7;
  color: #ffffff;
  border-color: #38bdf8;
}}
#{root_id} .rd-table-wrap {{
  max-height: 330px;
  overflow-y: auto;
  border: 1px solid #334155;
  border-radius: 8px;
  background: #0f172a;
}}
#{root_id} table.rd-table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 12px;
}}
#{root_id} table.rd-table th {{
  position: sticky;
  top: 0;
  background: #1e293b;
  color: #94a3b8;
  text-align: left;
  padding: 7px 8px;
  border-bottom: 1px solid #334155;
  font-weight: 700;
  z-index: 1;
}}
#{root_id} table.rd-table td {{
  padding: 6px 8px;
  border-bottom: 1px solid #1e293b;
  color: #e2e8f0;
}}
#{root_id} table.rd-table tbody tr {{
  cursor: pointer;
  transition: background 0.12s ease;
}}
#{root_id} table.rd-table tbody tr:hover {{
  background: #1e293b;
}}
#{root_id} table.rd-table tbody tr.selected-row {{
  background: rgba(2, 132, 199, 0.25);
}}
#{root_id} .rd-mono {{
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}}
#{root_id} .rd-z-ok {{
  color: #34d399;
  font-weight: 700;
}}
#{root_id} .rd-z-warn {{
  color: #fbbf24;
  font-weight: 700;
}}
#{root_id} .rd-z-bad {{
  color: #f87171;
  font-weight: 700;
}}
#{root_id} .rd-report-scroll {{
  max-height: 670px;
  overflow-y: auto;
  padding-right: 4px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}}
#{root_id} .rd-sec-heading {{
  font-size: 14px;
  font-weight: 700;
  color: #38bdf8;
  margin: 4px 0;
}}
#{root_id} .rd-card {{
  background: #0f172a;
  border: 1px solid #334155;
  border-radius: 8px;
  padding: 10px 12px;
}}
#{root_id} .rd-card.broll {{
  border-color: #f59e0b;
}}
#{root_id} .rd-card.low {{
  border-color: #f43f5e;
}}
#{root_id} .rd-card-top {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}}
#{root_id} .rd-card-title {{
  font-size: 13px;
  font-weight: 700;
  color: #f8fafc;
}}
#{root_id} .rd-issue-line {{
  font-size: 12.5px;
  color: #cbd5e1;
  margin-top: 4px;
  line-height: 1.5;
}}
#{root_id} .rd-guide-line {{
  font-size: 12.5px;
  font-weight: 700;
  margin-top: 6px;
}}
#{root_id} .rd-muted {{
  color: #94a3b8;
  font-size: 12.5px;
}}
</style>
</head>
<body>
<div id="{root_id}" tabindex="0">
  <div class="rd-header">
    <div class="rd-title-group">
      <span class="rd-video-title">🎬 {escaped_video_name}</span>
      <span class="rd-tier-pill">{escaped_pred_label}</span>
    </div>
    <div class="rd-meta-strip">
      <span class="rd-meta-item">Good <strong>{probs[2] * 100:.1f}%</strong> / Neutral <strong>{probs[1] * 100:.1f}%</strong> / Bad <strong>{probs[0] * 100:.1f}%</strong></span>
      <span class="rd-meta-item">人臉覆蓋 <strong>{payload['face_valid_pct']:.1f}%</strong> ({payload['face_valid_secs']}/{T}s)</span>
      <span class="rd-meta-item">最低 A-Roll <strong>{payload['rho_a'] * 100:.0f}%</strong></span>
      <span class="rd-meta-item"><strong>{html.escape(broll_badge)}</strong></span>
    </div>
  </div>

  <div class="rd-body">
    <div class="rd-left">
      <div class="rd-video-wrap">{video_block_html}</div>
      <div id="{root_id}-badge" class="rd-status-badge">第 0 秒 | 綜合評分 --</div>
      <div class="rd-controls">
        <button type="button" class="rd-btn" data-step="-1">-1s</button>
        <button type="button" class="rd-btn rd-btn-primary" id="{root_id}-play-btn">▶ 播放 / 暫停</button>
        <button type="button" class="rd-btn" data-step="1">+1s</button>
        <button type="button" class="rd-btn" id="{root_id}-restart-btn">⏮ 重播</button>
        <span class="rd-time-readout" id="{root_id}-time">00.0s / {float(T):04.1f}s</span>
      </div>
      <input id="{root_id}-scrubber" class="rd-scrubber" type="range" min="0" max="{max(1, T)}" step="0.05" value="0" />
      <div class="rd-advice-title">當前秒數多維度修改提示（空白鍵播放/暫停、方向鍵微調、圖表可點擊拖曳或懸停查看數值）</div>
      <div id="{root_id}-advice" class="rd-advice-box"></div>
    </div>

    <div class="rd-right">
      <div class="rd-tabs">
        <button type="button" class="rd-tab-btn active" data-tab="overview">總覽圖表</button>
        <button type="button" class="rd-tab-btn" data-tab="visual">視覺光影 (8 項)</button>
        <button type="button" class="rd-tab-btn" data-tab="qc">臉部微表情 (5 區)</button>
        <button type="button" class="rd-tab-btn" data-tab="audio">聲學與語意 (5 項)</button>
        <button type="button" class="rd-tab-btn" data-tab="features">全 33 項特徵數值</button>
        <button type="button" class="rd-tab-btn" data-tab="report">診斷處方清單</button>
      </div>
      <div class="rd-tab-pane active" data-pane="overview" id="{root_id}-pane-overview"></div>
      <div class="rd-tab-pane" data-pane="visual" id="{root_id}-pane-visual"></div>
      <div class="rd-tab-pane" data-pane="qc" id="{root_id}-pane-qc"></div>
      <div class="rd-tab-pane" data-pane="audio" id="{root_id}-pane-audio"></div>
      <div class="rd-tab-pane" data-pane="features" id="{root_id}-pane-features"></div>
      <div class="rd-tab-pane" data-pane="report" id="{root_id}-pane-report"></div>
    </div>
  </div>
  <div id="{root_id}-tooltip" class="rd-tooltip"></div>
</div>

<script>
(function(rootId, DATA) {{
  const root = document.getElementById(rootId);
  if (!root) return;

  const T = Math.max(1, DATA.duration_sec || DATA.sec_scores.length || 1);
  const D = DATA.num_features || (DATA.raw_series[0] ? DATA.raw_series[0].length : 33);
  const video = document.getElementById(rootId + "-video");
  const scrubber = document.getElementById(rootId + "-scrubber");
  const playBtn = document.getElementById(rootId + "-play-btn");
  const restartBtn = document.getElementById(rootId + "-restart-btn");
  const timeEl = document.getElementById(rootId + "-time");
  const badgeEl = document.getElementById(rootId + "-badge");
  const adviceEl = document.getElementById(rootId + "-advice");
  const tooltipEl = document.getElementById(rootId + "-tooltip");

  let currentTime = 0;
  let lastAdviceSec = -1;
  let lastTableSec = -1;
  let rafId = null;
  let selectedFeatureIdx = 0;
  let tableModalityFilter = "all";
  let inspectorChartEntry = null;
  let inspectorStatsEl = null;
  let inspectorSelectEl = null;
  let tableHeaderSecEl = null;
  let tableBodyEl = null;
  const chartRegistry = [];

  function escapeHtml(str) {{
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }}

  function fmtVal(v) {{
    const num = Number(v);
    if (!isFinite(num)) return "--";
    const av = Math.abs(num);
    if (av >= 100) return num.toFixed(1);
    if (av >= 10) return num.toFixed(2);
    if (av >= 1) return num.toFixed(3);
    return num.toFixed(4);
  }}

  function fmtSigned(v, digits) {{
    const num = Number(v);
    if (!isFinite(num)) return "--";
    return (num >= 0 ? "+" : "") + num.toFixed(digits !== undefined ? digits : 2);
  }}

  function getColumn(idx) {{
    return DATA.raw_series.map(row => (row && row[idx] !== undefined ? row[idx] : 0));
  }}

  function getZColumn(idx) {{
    return DATA.z_mat.map(row => (row && row[idx] !== undefined ? row[idx] : 0));
  }}

  function clampSecIdx(tFloat) {{
    return Math.min(T - 1, Math.max(0, Math.floor(tFloat)));
  }}

  function seekTo(sec, shouldPlay) {{
    const clamped = Math.max(0, Math.min(T, Number(sec) || 0));
    currentTime = clamped;
    if (video) {{
      try {{
        const maxVid = isFinite(video.duration) && video.duration > 0 ? video.duration : T;
        video.currentTime = Math.min(clamped, maxVid);
      }} catch (_e) {{}}
      if (shouldPlay) {{
        video.play().catch(() => {{}});
      }}
    }}
    updateUI(clamped);
  }}

  function buildSingleFeatureSeriesCfg(idx, height) {{
    const spec = DATA.feature_specs[idx] || {{ label: "特徵 #" + idx, modality: "", unit: "" }};
    const vals = getColumn(idx);
    const gMean = DATA.good_mean[idx] !== undefined ? DATA.good_mean[idx] : 0;
    const gStd = DATA.good_std && DATA.good_std[idx] !== undefined ? DATA.good_std[idx] : 0;
    return {{
      title: spec.label + (spec.unit ? " (" + spec.unit + ")" : ""),
      height: height || 135,
      showPoints: true,
      featureIndex: idx,
      band: gStd > 0 ? {{ low: gMean - gStd, high: gMean + gStd, color: "rgba(16, 185, 129, 0.14)" }} : null,
      series: [{{
        data: vals,
        zData: getZColumn(idx),
        label: spec.label,
        unit: spec.unit,
        color: idx >= 28 ? "#22d3ee" : "#38bdf8",
        width: 2.0,
      }}],
      hlines: [{{ y: gMean, label: "優質基準均值", color: "#10b981", dash: [4, 4] }}],
      legends: [
        {{ label: "本片數值", color: idx >= 28 ? "#22d3ee" : "#38bdf8" }},
        {{ label: "優質基準均值", color: "#10b981" }},
        {{ label: "GOOD ±1 SD", color: "rgba(16, 185, 129, 0.5)" }},
      ],
      liveFormatter: (secIdx) => {{
        const rawV = vals[secIdx] !== undefined ? vals[secIdx] : 0;
        const zV = DATA.z_mat[secIdx] && DATA.z_mat[secIdx][idx] !== undefined ? DATA.z_mat[secIdx][idx] : 0;
        return `t=${{secIdx}}s: ${{fmtVal(rawV)}} (基準 ${{fmtVal(gMean)}}, Z=${{fmtSigned(zV, 2)}})`;
      }},
    }};
  }}

  function createChartCard(parent, cfg) {{
    const card = document.createElement("div");
    card.className = "rd-chart-card";

    const head = document.createElement("div");
    head.className = "rd-chart-head";

    const title = document.createElement("div");
    title.className = "rd-chart-title";
    title.textContent = cfg.title;
    head.appendChild(title);

    const liveEl = document.createElement("div");
    liveEl.className = "rd-chart-live";
    liveEl.textContent = "t=0s";
    head.appendChild(liveEl);
    card.appendChild(head);

    if (cfg.legends && cfg.legends.length) {{
      const legend = document.createElement("div");
      legend.className = "rd-chart-legend";
      cfg.legends.forEach(leg => {{
        const item = document.createElement("span");
        item.className = "rd-legend-item";
        const sw = document.createElement("span");
        sw.className = "rd-swatch";
        sw.style.background = leg.color;
        item.appendChild(sw);
        const txt = document.createElement("span");
        txt.textContent = leg.label;
        item.appendChild(txt);
        legend.appendChild(item);
      }});
      card.appendChild(legend);
    }}

    const canvas = document.createElement("canvas");
    canvas.className = "rd-canvas";
    canvas.style.height = (cfg.height || 145) + "px";
    card.appendChild(canvas);
    parent.appendChild(card);

    const entry = {{ canvas, cfg, liveEl, titleEl: title, hoverSec: null }};
    chartRegistry.push(entry);

    function clientXToSec(clientX) {{
      const rect = canvas.getBoundingClientRect();
      const padL = 50;
      const padR = 12;
      const plotW = Math.max(10, rect.width - padL - padR);
      const x = clientX - rect.left;
      const ratio = Math.max(0, Math.min(1, (x - padL) / plotW));
      return ratio * T;
    }}

    let dragging = false;

    canvas.addEventListener("mousedown", (ev) => {{
      dragging = true;
      if (video && !video.paused) video.pause();
      seekTo(clientXToSec(ev.clientX), false);
    }});

    window.addEventListener("mousemove", (ev) => {{
      if (!dragging) return;
      seekTo(clientXToSec(ev.clientX), false);
    }});

    window.addEventListener("mouseup", () => {{
      dragging = false;
    }});

    canvas.addEventListener("mousemove", (ev) => {{
      const rect = canvas.getBoundingClientRect();
      const padL = 50;
      const padR = 12;
      const x = ev.clientX - rect.left;
      if (x < padL || x > rect.width - padR) {{
        entry.hoverSec = null;
        hideTooltip();
        drawChart(entry);
        return;
      }}
      const hoverT = clientXToSec(ev.clientX);
      entry.hoverSec = hoverT;
      drawChart(entry);
      showTooltip(entry, ev.clientX, ev.clientY, hoverT);
    }});

    canvas.addEventListener("mouseleave", () => {{
      entry.hoverSec = null;
      hideTooltip();
      drawChart(entry);
    }});

    return entry;
  }}

  function showTooltip(entry, clientX, clientY, hoverT) {{
    const secIdx = clampSecIdx(hoverT);
    const cfg = entry.cfg;
    const rows = [];

    if (cfg.bars && cfg.bars.data) {{
      const bVal = cfg.bars.data[secIdx] !== undefined ? cfg.bars.data[secIdx] : 0;
      rows.push({{
        color: "#10b981",
        label: cfg.bars.label || "風險分數",
        val: fmtVal(bVal),
      }});
    }}

    (cfg.series || []).forEach(s => {{
      const v = s.data && s.data[secIdx] !== undefined ? s.data[secIdx] : 0;
      let valStr = fmtVal(v) + (s.unit ? " " + s.unit : "");
      if (s.zData && s.zData[secIdx] !== undefined) {{
        valStr += ` (Z=${{fmtSigned(s.zData[secIdx], 2)}})`;
      }}
      rows.push({{
        color: s.color || "#38bdf8",
        label: s.label || "數值",
        val: valStr,
      }});
    }});

    (cfg.hlines || []).forEach(h => {{
      if (h.label) {{
        rows.push({{
          color: h.color || "#10b981",
          label: h.label,
          val: fmtVal(h.y),
        }});
      }}
    }});

    const inBroll = DATA.schedule.some(([s, e]) => secIdx >= s && secIdx < e);
    const brollNote = inBroll ? ' <span style="color:#f59e0b">[B-Roll 建議]</span>' : "";

    tooltipEl.innerHTML =
      `<div class="rd-tooltip-head">第 ${{secIdx}} 秒 (${{hoverT.toFixed(1)}}s)${{brollNote}}</div>` +
      rows.map(r => (
        `<div class="rd-tooltip-row">` +
        `<span class="rd-tooltip-lbl"><span class="rd-swatch" style="background:${{r.color}}"></span>${{escapeHtml(r.label)}}</span>` +
        `<span class="rd-tooltip-val">${{escapeHtml(r.val)}}</span>` +
        `</div>`
      )).join("");

    tooltipEl.style.display = "block";
    const tipW = tooltipEl.offsetWidth || 220;
    const tipH = tooltipEl.offsetHeight || 90;
    const left = Math.min(window.innerWidth - tipW - 12, clientX + 14);
    const top = Math.max(8, clientY - tipH - 10);
    tooltipEl.style.left = Math.max(8, left) + "px";
    tooltipEl.style.top = top + "px";
  }}

  function hideTooltip() {{
    tooltipEl.style.display = "none";
  }}

  function drawChart(entry) {{
    const {{ canvas, cfg }} = entry;
    const rect = canvas.getBoundingClientRect();
    const cssW = rect.width;
    const cssH = parseInt(canvas.style.height, 10) || 145;
    if (cssW <= 0) return;

    const dpr = window.devicePixelRatio || 1;
    const targetW = Math.round(cssW * dpr);
    const targetH = Math.round(cssH * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {{
      canvas.width = targetW;
      canvas.height = targetH;
    }}

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const padL = 50, padR = 12, padT = 10, padB = 22;
    const plotW = Math.max(20, cssW - padL - padR);
    const plotH = Math.max(20, cssH - padT - padB);

    let allVals = [];
    (cfg.series || []).forEach(s => {{
      if (s.data && s.data.length) allVals.push(...s.data);
    }});
    if (cfg.bars && cfg.bars.data && cfg.bars.data.length) allVals.push(...cfg.bars.data);
    if (cfg.hlines) cfg.hlines.forEach(h => allVals.push(h.y));
    if (cfg.band) {{
      allVals.push(cfg.band.low, cfg.band.high);
    }}

    let yMin = cfg.yMin !== undefined ? cfg.yMin : Math.min(...allVals);
    let yMax = cfg.yMax !== undefined ? cfg.yMax : Math.max(...allVals);
    if (!isFinite(yMin) || !isFinite(yMax)) {{
      yMin = 0; yMax = 1;
    }}
    if (Math.abs(yMax - yMin) < 1e-6) {{
      yMin -= 0.5;
      yMax += 0.5;
    }} else {{
      const span = yMax - yMin;
      if (cfg.yMin === undefined) yMin -= span * 0.08;
      if (cfg.yMax === undefined) yMax += span * 0.08;
    }}

    const xToPx = (tVal) => padL + (Math.max(0, Math.min(T, tVal)) / T) * plotW;
    const yToPx = (yVal) => padT + (1 - (yVal - yMin) / (yMax - yMin)) * plotH;

    // Plot background
    ctx.fillStyle = "#1e293b";
    ctx.fillRect(padL, padT, plotW, plotH);

    // Optional GOOD-tier ±1 SD reference band
    if (cfg.band) {{
      const yTopBand = yToPx(cfg.band.high);
      const yBotBand = yToPx(cfg.band.low);
      ctx.fillStyle = cfg.band.color || "rgba(16, 185, 129, 0.14)";
      ctx.fillRect(padL, Math.min(yTopBand, yBotBand), plotW, Math.abs(yBotBand - yTopBand));
    }}

    // B-Roll spans
    DATA.schedule.forEach(([s, e]) => {{
      const x1 = xToPx(s);
      const x2 = xToPx(e);
      ctx.fillStyle = "rgba(245, 158, 11, 0.24)";
      ctx.fillRect(x1, padT, Math.max(2, x2 - x1), plotH);
    }});

    // Horizontal grid & Y axis ticks
    ctx.strokeStyle = "rgba(148, 163, 184, 0.2)";
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    for (let g = 0; g <= 3; g++) {{
      const yVal = yMin + (g / 3) * (yMax - yMin);
      const py = yToPx(yVal);
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(padL + plotW, py);
      ctx.stroke();

      ctx.fillStyle = "#94a3b8";
      ctx.font = "10px monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const labelNum = Math.abs(yVal) >= 100 ? yVal.toFixed(0) : (Math.abs(yVal) >= 10 ? yVal.toFixed(1) : yVal.toFixed(2));
      ctx.fillText(labelNum, padL - 5, py);
    }}
    ctx.setLineDash([]);

    // X ticks
    const tickCount = Math.min(8, Math.max(2, Math.floor(plotW / 70)));
    ctx.fillStyle = "#94a3b8";
    ctx.font = "10px monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = 0; i <= tickCount; i++) {{
      const tTick = Math.round((i / tickCount) * T);
      const px = xToPx(tTick);
      ctx.fillText(tTick + "s", px, padT + plotH + 4);
    }}

    // Bars (if configured)
    if (cfg.bars && cfg.bars.data) {{
      const barData = cfg.bars.data;
      const bw = Math.max(2, (plotW / T) * 0.72);
      const basePy = yToPx(Math.max(yMin, 0));
      ctx.fillStyle = cfg.bars.color || "rgba(16, 185, 129, 0.85)";
      for (let i = 0; i < barData.length; i++) {{
        const px = xToPx(i + 0.5) - bw / 2;
        const py = yToPx(barData[i]);
        ctx.fillRect(px, Math.min(py, basePy), bw, Math.abs(basePy - py));
      }}
    }}

    // Fill under threshold if requested
    if (cfg.belowThreshold !== undefined && cfg.series && cfg.series.length > 0) {{
      const vals = cfg.series[0].data;
      const threshPy = yToPx(cfg.belowThreshold);
      ctx.fillStyle = "rgba(244, 63, 94, 0.25)";
      for (let i = 0; i < vals.length; i++) {{
        if (vals[i] < cfg.belowThreshold) {{
          const px = xToPx(i);
          const nextPx = xToPx(i + 1);
          const py = yToPx(vals[i]);
          ctx.fillRect(px, threshPy, Math.max(1, nextPx - px), Math.max(0, py - threshPy));
        }}
      }}
    }}

    // Horizontal reference lines
    (cfg.hlines || []).forEach(h => {{
      const py = yToPx(h.y);
      ctx.save();
      ctx.strokeStyle = h.color || "#f43f5e";
      ctx.lineWidth = 1.4;
      if (h.dash) ctx.setLineDash(h.dash);
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(padL + plotW, py);
      ctx.stroke();
      ctx.restore();
    }});

    // Line series
    (cfg.series || []).forEach(s => {{
      const vals = s.data || [];
      if (!vals.length) return;
      ctx.save();
      ctx.strokeStyle = s.color || "#38bdf8";
      ctx.lineWidth = s.width || 1.8;
      if (s.dash) ctx.setLineDash(s.dash);
      ctx.beginPath();
      vals.forEach((v, i) => {{
        const px = xToPx(i + 0.5);
        const py = yToPx(v);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }});
      ctx.stroke();

      if (cfg.showPoints && T <= 120) {{
        ctx.fillStyle = s.color || "#38bdf8";
        vals.forEach((v, i) => {{
          const px = xToPx(i + 0.5);
          const py = yToPx(v);
          ctx.beginPath();
          ctx.arc(px, py, 2.2, 0, Math.PI * 2);
          ctx.fill();
        }});
      }}
      ctx.restore();
    }});

    // Border
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, padT, plotW, plotH);

    // Hover crosshair
    if (entry.hoverSec !== null) {{
      const hoverPx = xToPx(entry.hoverSec);
      ctx.save();
      ctx.strokeStyle = "rgba(226, 232, 240, 0.7)";
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(hoverPx, padT);
      ctx.lineTo(hoverPx, padT + plotH);
      ctx.stroke();
      ctx.restore();
    }}

    // Yellow synchronized playhead + highlighted point marker
    const cursorPx = xToPx(currentTime);
    ctx.save();
    ctx.strokeStyle = "#facc15";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cursorPx, padT);
    ctx.lineTo(cursorPx, padT + plotH);
    ctx.stroke();

    const curSecIdx = clampSecIdx(currentTime);
    (cfg.series || []).forEach(s => {{
      if (s.data && s.data[curSecIdx] !== undefined) {{
        const dotX = xToPx(curSecIdx + 0.5);
        const dotY = yToPx(s.data[curSecIdx]);
        ctx.fillStyle = "#facc15";
        ctx.beginPath();
        ctx.arc(dotX, dotY, 3.6, 0, Math.PI * 2);
        ctx.fill();
      }}
    }});
    ctx.restore();
  }}

  function updateVisibleChartLiveHeaders(secIdx) {{
    chartRegistry.forEach(entry => {{
      const pane = entry.canvas.closest(".rd-tab-pane");
      if (!pane || !pane.classList.contains("active")) return;
      if (entry.cfg.liveFormatter) {{
        entry.liveEl.textContent = entry.cfg.liveFormatter(secIdx);
      }} else {{
        entry.liveEl.textContent = `t=${{secIdx}}s`;
      }}
    }});
  }}

  function redrawVisibleCharts() {{
    const secIdx = clampSecIdx(currentTime);
    updateVisibleChartLiveHeaders(secIdx);
    chartRegistry.forEach(entry => {{
      const pane = entry.canvas.closest(".rd-tab-pane");
      if (pane && pane.classList.contains("active")) {{
        drawChart(entry);
      }}
    }});
  }}

  function buildOverviewTab() {{
    const pane = document.getElementById(rootId + "-pane-overview");
    const stack = document.createElement("div");
    stack.className = "rd-chart-stack";
    pane.appendChild(stack);

    createChartCard(stack, {{
      title: "1. 綜合表現評分 S(t) 與 B-Roll 切鏡建議區間",
      height: 150,
      belowThreshold: DATA.threshold,
      series: [{{ data: DATA.sec_scores, label: "綜合評分 S(t)", unit: "", color: "#38bdf8", width: 2.2 }}],
      hlines: [{{ y: DATA.threshold, label: "切鏡門檻", color: "#f43f5e", dash: [5, 4] }}],
      legends: [
        {{ label: "綜合評分 S(t)", color: "#38bdf8" }},
        {{ label: "切鏡門檻 (" + DATA.threshold.toFixed(2) + ")", color: "#f43f5e" }},
        {{ label: "B-Roll 建議區間", color: "#f59e0b" }},
      ],
      liveFormatter: (secIdx) => {{
        const sVal = DATA.sec_scores[secIdx] !== undefined ? DATA.sec_scores[secIdx] : 0;
        return `t=${{secIdx}}s: S(t)=${{fmtSigned(sVal, 3)}} (門檻 ${{DATA.threshold.toFixed(2)}})`;
      }},
    }});

    createChartCard(stack, {{
      title: "2. 多模態 Transformer 逐秒風險分數",
      height: 125,
      yMin: 0,
      yMax: 1,
      bars: {{ data: DATA.frame_risks, label: "Transformer 風險", color: "rgba(16, 185, 129, 0.88)" }},
      legends: [{{ label: "逐秒風險分數", color: "#10b981" }}],
      liveFormatter: (secIdx) => {{
        const rVal = DATA.frame_risks[secIdx] !== undefined ? DATA.frame_risks[secIdx] : 0;
        return `t=${{secIdx}}s: 風險=${{rVal.toFixed(3)}}`;
      }},
    }});

    createChartCard(stack, {{
      title: "3. 視覺光影核心指標（相對於優質基準 Z-score）",
      height: 140,
      series: [
        {{ data: getZColumn(1), label: DATA.feature_specs[1].label, unit: "Z", color: "#fbbf24" }},
        {{ data: getZColumn(0), label: DATA.feature_specs[0].label, unit: "Z", color: "#f472b6" }},
        {{ data: getZColumn(5), label: DATA.feature_specs[5].label, unit: "Z", color: "#fb923c" }},
        {{ data: getZColumn(6), label: DATA.feature_specs[6].label, unit: "Z", color: "#34d399" }},
      ],
      hlines: [{{ y: -1.0, label: "待加強門檻 (-1.0)", color: "#64748b", dash: [3, 3] }}],
      legends: [
        {{ label: DATA.feature_specs[1].label, color: "#fbbf24" }},
        {{ label: DATA.feature_specs[0].label, color: "#f472b6" }},
        {{ label: DATA.feature_specs[5].label, color: "#fb923c" }},
        {{ label: DATA.feature_specs[6].label, color: "#34d399" }},
      ],
      liveFormatter: (secIdx) => {{
        const z = DATA.z_mat[secIdx] || [];
        return `t=${{secIdx}}s: 亮度Z=${{fmtSigned(z[1], 2)}} | 色彩Z=${{fmtSigned(z[0], 2)}} | 氣色Z=${{fmtSigned(z[5], 2)}}`;
      }},
    }});

    createChartCard(stack, {{
      title: "4. 臉部 5 大解剖區域微表情動態強度（平均 dT）",
      height: 140,
      series: [
        {{ data: getColumn(10), zData: getZColumn(10), label: "眉額區平均 dT", unit: "", color: "#60a5fa" }},
        {{ data: getColumn(14), zData: getZColumn(14), label: "眼周區平均 dT", unit: "", color: "#34d399" }},
        {{ data: getColumn(18), zData: getZColumn(18), label: "鼻唇溝平均 dT", unit: "", color: "#f472b6" }},
        {{ data: getColumn(22), zData: getZColumn(22), label: "口周區平均 dT", unit: "", color: "#fbbf24" }},
        {{ data: getColumn(26), zData: getZColumn(26), label: "全臉整體 dT", unit: "", color: "#f87171" }},
      ],
      legends: [
        {{ label: "眉額區", color: "#60a5fa" }},
        {{ label: "眼周區", color: "#34d399" }},
        {{ label: "鼻唇溝區", color: "#f472b6" }},
        {{ label: "口周區", color: "#fbbf24" }},
        {{ label: "全臉整體", color: "#f87171" }},
      ],
      liveFormatter: (secIdx) => {{
        const row = DATA.raw_series[secIdx] || [];
        return `t=${{secIdx}}s: 眉=${{fmtVal(row[10])}} | 眼=${{fmtVal(row[14])}} | 口=${{fmtVal(row[22])}} | 全臉=${{fmtVal(row[26])}}`;
      }},
    }});
  }}

  function buildVisualTab() {{
    const pane = document.getElementById(rootId + "-pane-visual");
    const grid = document.createElement("div");
    grid.className = "rd-chart-grid-2";
    pane.appendChild(grid);

    for (let j = 0; j < 8; j++) {{
      createChartCard(grid, buildSingleFeatureSeriesCfg(j, 130));
    }}
  }}

  function buildQcTab() {{
    const pane = document.getElementById(rootId + "-pane-qc");
    const stack = document.createElement("div");
    stack.className = "rd-chart-stack";
    pane.appendChild(stack);

    const groups = [
      ["眉額區微表情", 8],
      ["眼周微笑區微表情", 12],
      ["面中與鼻唇溝微表情", 16],
      ["口周與嘴角微表情", 20],
      ["全臉整體微表情", 24],
    ];
    groups.forEach(([title, base]) => {{
      createChartCard(stack, {{
        title,
        height: 122,
        series: [
          {{ data: getColumn(base + 0), zData: getZColumn(base + 0), label: "平均 |μ|", unit: "", color: "#38bdf8", width: 1.7 }},
          {{ data: getColumn(base + 1), zData: getZColumn(base + 1), label: "峰值 P90 |μ|", unit: "", color: "#818cf8", width: 1.3, dash: [4, 3] }},
          {{ data: getColumn(base + 2), zData: getZColumn(base + 2), label: "平均動態 dT", unit: "", color: "#34d399", width: 1.7 }},
          {{ data: getColumn(base + 3), zData: getZColumn(base + 3), label: "峰值動態 P90", unit: "", color: "#fbbf24", width: 1.3, dash: [4, 3] }},
        ],
        legends: [
          {{ label: "平均 |μ|", color: "#38bdf8" }},
          {{ label: "峰值 P90 |μ|", color: "#818cf8" }},
          {{ label: "平均動態 dT", color: "#34d399" }},
          {{ label: "峰值動態 P90", color: "#fbbf24" }},
        ],
        liveFormatter: (secIdx) => {{
          const r = DATA.raw_series[secIdx] || [];
          return `t=${{secIdx}}s: |μ|=${{fmtVal(r[base])}} (P90 ${{fmtVal(r[base + 1])}}) | dT=${{fmtVal(r[base + 2])}}`;
        }},
      }});
    }});
  }}

  function buildAudioTab() {{
    const pane = document.getElementById(rootId + "-pane-audio");
    const stack = document.createElement("div");
    stack.className = "rd-chart-stack";
    pane.appendChild(stack);

    for (let offset = 0; offset < 5; offset++) {{
      createChartCard(stack, buildSingleFeatureSeriesCfg(28 + offset, 122));
    }}
  }}

  function refreshInspectorSelection(idx) {{
    selectedFeatureIdx = Math.max(0, Math.min(D - 1, Number(idx) || 0));
    if (inspectorSelectEl) inspectorSelectEl.value = String(selectedFeatureIdx);

    if (inspectorChartEntry) {{
      const newCfg = buildSingleFeatureSeriesCfg(selectedFeatureIdx, 205);
      inspectorChartEntry.cfg = newCfg;
      inspectorChartEntry.titleEl.textContent = `時間線放大檢視：${{newCfg.title}}`;
      const secIdx = clampSecIdx(currentTime);
      inspectorChartEntry.liveEl.textContent = newCfg.liveFormatter(secIdx);
      drawChart(inspectorChartEntry);
    }}

    if (inspectorStatsEl) {{
      const vals = getColumn(selectedFeatureIdx);
      const minV = Math.min(...vals);
      const maxV = Math.max(...vals);
      const avgV = vals.reduce((a, b) => a + b, 0) / Math.max(1, vals.length);
      const gMean = DATA.good_mean[selectedFeatureIdx] || 0;
      const gStd = DATA.good_std ? (DATA.good_std[selectedFeatureIdx] || 0) : 0;
      const spec = DATA.feature_specs[selectedFeatureIdx] || {{ modality: "", unit: "" }};
      inspectorStatsEl.innerHTML =
        `<span class="rd-stat-pill">模態: <strong>${{escapeHtml(spec.modality)}}</strong></span>` +
        `<span class="rd-stat-pill">本片最小: <strong>${{fmtVal(minV)}}</strong></span>` +
        `<span class="rd-stat-pill">本片平均: <strong>${{fmtVal(avgV)}}</strong></span>` +
        `<span class="rd-stat-pill">本片最大: <strong>${{fmtVal(maxV)}}</strong></span>` +
        `<span class="rd-stat-pill">GOOD 基準: <strong>${{fmtVal(gMean)}} ± ${{fmtVal(gStd)}}</strong></span>`;
    }}

    if (tableBodyEl) {{
      tableBodyEl.querySelectorAll("tr").forEach(tr => {{
        tr.classList.toggle("selected-row", Number(tr.getAttribute("data-feat-idx")) === selectedFeatureIdx);
      }});
    }}
  }}

  function renderFeatureTable(secIdx) {{
    if (!tableBodyEl) return;
    if (tableHeaderSecEl) {{
      tableHeaderSecEl.textContent = `第 ${{secIdx}} 秒全特徵數值清單（點擊任一列可於上方放大檢視時間線）`;
    }}

    const rawRow = DATA.raw_series[secIdx] || [];
    const zRow = DATA.z_mat[secIdx] || [];
    const rowsHtml = [];

    for (let j = 0; j < D; j++) {{
      const spec = DATA.feature_specs[j] || {{ label: "特徵 " + j, modality: "", unit: "" }};
      if (tableModalityFilter !== "all" && spec.modality !== tableModalityFilter) {{
        continue;
      }}
      const val = rawRow[j] !== undefined ? rawRow[j] : 0;
      const zVal = zRow[j] !== undefined ? zRow[j] : 0;
      const gMean = DATA.good_mean[j] !== undefined ? DATA.good_mean[j] : 0;
      const gStd = DATA.good_std && DATA.good_std[j] !== undefined ? DATA.good_std[j] : 0;
      const isLow = zVal < DATA.feat_threshold;
      const zCls = isLow ? "rd-z-bad" : (zVal < 0 ? "rd-z-warn" : "rd-z-ok");
      const statusTxt = isLow ? "待加強" : "達標";
      const selCls = j === selectedFeatureIdx ? "selected-row" : "";

      rowsHtml.push(
        `<tr data-feat-idx="${{j}}" class="${{selCls}}">` +
        `<td class="rd-mono">${{j + 1}}</td>` +
        `<td><strong>${{escapeHtml(spec.label)}}</strong></td>` +
        `<td>${{escapeHtml(spec.modality)}}</td>` +
        `<td class="rd-mono"><strong>${{fmtVal(val)}}</strong></td>` +
        `<td>${{escapeHtml(spec.unit)}}</td>` +
        `<td class="rd-mono">${{fmtVal(gMean)}} ± ${{fmtVal(gStd)}}</td>` +
        `<td class="rd-mono ${{zCls}}">${{fmtSigned(zVal, 2)}}</td>` +
        `<td class="${{isLow ? "rd-z-bad" : "rd-z-ok"}}">${{statusTxt}}</td>` +
        `</tr>`
      );
    }}

    tableBodyEl.innerHTML = rowsHtml.join("");
    tableBodyEl.querySelectorAll("tr").forEach(tr => {{
      tr.addEventListener("click", () => {{
        const idx = Number(tr.getAttribute("data-feat-idx"));
        refreshInspectorSelection(idx);
      }});
    }});
  }}

  function buildFeaturesTab() {{
    const pane = document.getElementById(rootId + "-pane-features");
    const stack = document.createElement("div");
    stack.className = "rd-chart-stack";
    pane.appendChild(stack);

    // 1. Selector & summary bar
    const bar = document.createElement("div");
    bar.className = "rd-inspector-bar";

    const selLabel = document.createElement("span");
    selLabel.style.fontSize = "12.5px";
    selLabel.style.fontWeight = "700";
    selLabel.textContent = "選擇要放大檢視的特徵：";
    bar.appendChild(selLabel);

    const selectEl = document.createElement("select");
    selectEl.className = "rd-select";
    const modGroups = [
      ["視覺光影 (8 項)", 0, 8],
      ["臉部微表情 (20 項)", 8, 28],
      ["聲學與語意 (5 項)", 28, D],
    ];
    modGroups.forEach(([gLabel, start, end]) => {{
      const og = document.createElement("optgroup");
      og.label = gLabel;
      for (let j = start; j < Math.min(end, D); j++) {{
        const spec = DATA.feature_specs[j] || {{ label: "特徵 " + j }};
        const opt = document.createElement("option");
        opt.value = String(j);
        opt.textContent = `${{j + 1}}. ${{spec.label}}`;
        og.appendChild(opt);
      }}
      selectEl.appendChild(og);
    }});
    selectEl.addEventListener("change", () => refreshInspectorSelection(Number(selectEl.value)));
    bar.appendChild(selectEl);
    inspectorSelectEl = selectEl;

    const statsEl = document.createElement("div");
    statsEl.className = "rd-stat-pills";
    bar.appendChild(statsEl);
    inspectorStatsEl = statsEl;
    stack.appendChild(bar);

    // 2. Single-feature zoomed timeline chart
    inspectorChartEntry = createChartCard(stack, buildSingleFeatureSeriesCfg(0, 205));

    // 3. Modality filter row & live 33-feature table
    const filterRow = document.createElement("div");
    filterRow.className = "rd-filter-row";

    const hdrEl = document.createElement("div");
    hdrEl.className = "rd-sec-heading";
    hdrEl.style.margin = "0";
    hdrEl.textContent = "第 0 秒全特徵數值清單（點擊任一列可於上方放大檢視時間線）";
    filterRow.appendChild(hdrEl);
    tableHeaderSecEl = hdrEl;

    const btnGroup = document.createElement("div");
    btnGroup.className = "rd-filter-btns";
    [
      ["all", "全部 33 項"],
      ["視覺光影", "視覺光影"],
      ["臉部微表情", "臉部微表情"],
      ["聲學與語意", "聲學與語意"],
    ].forEach(([key, label]) => {{
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "rd-filter-btn" + (key === "all" ? " active" : "");
      btn.textContent = label;
      btn.addEventListener("click", () => {{
        tableModalityFilter = key;
        btnGroup.querySelectorAll(".rd-filter-btn").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        renderFeatureTable(clampSecIdx(currentTime));
      }});
      btnGroup.appendChild(btn);
    }});
    filterRow.appendChild(btnGroup);
    stack.appendChild(filterRow);

    const tableWrap = document.createElement("div");
    tableWrap.className = "rd-table-wrap";
    const table = document.createElement("table");
    table.className = "rd-table";
    table.innerHTML =
      "<thead><tr>" +
      "<th>#</th><th>特徵名稱</th><th>模態</th><th>當前數值</th><th>單位</th><th>優質基準 (mean ± SD)</th><th>Z-score</th><th>狀態</th>" +
      "</tr></thead><tbody></tbody>";
    tableWrap.appendChild(table);
    stack.appendChild(tableWrap);
    tableBodyEl = table.querySelector("tbody");

    refreshInspectorSelection(0);
    renderFeatureTable(0);
  }}

  function buildReportTab() {{
    const pane = document.getElementById(rootId + "-pane-report");
    const wrap = document.createElement("div");
    wrap.className = "rd-report-scroll";

    // 1. Global issues
    const h1 = document.createElement("div");
    h1.className = "rd-sec-heading";
    h1.textContent = "一、全片通用需改進項目";
    wrap.appendChild(h1);

    if (DATA.global_issues.length) {{
      const card = document.createElement("div");
      card.className = "rd-card";
      card.innerHTML = DATA.global_issues.map((g, idx) => (
        `<div class="rd-issue-line"><strong>${{idx + 1}}. [${{escapeHtml(g.modality)}}] ${{escapeHtml(g.feature_label)}}</strong> (平均 Z=${{fmtSigned(g.z_score, 2)}}，影響 ${{(g.affected_ratio * 100).toFixed(0)}}% 時長)<br/>` +
        `• 問題：${{escapeHtml(g.issue)}}<br/>• 建議：${{escapeHtml(g.suggestion)}}</div>`
      )).join("");
      wrap.appendChild(card);
    }} else {{
      const p = document.createElement("div");
      p.className = "rd-muted";
      p.textContent = "無全片普遍偏低的項目。";
      wrap.appendChild(p);
    }}

    // 2. Segment diagnostics
    const h2 = document.createElement("div");
    h2.className = "rd-sec-heading";
    h2.textContent = "二、分段多維度診斷與 B-Roll 切鏡指引（點擊跳轉可即時預覽）";
    wrap.appendChild(h2);

    if (!DATA.segments.length) {{
      const okDiv = document.createElement("div");
      okDiv.className = "rd-card";
      okDiv.style.color = "#10b981";
      okDiv.style.fontWeight = "700";
      okDiv.textContent = "全片各秒段皆達到優質基準！";
      wrap.appendChild(okDiv);
    }} else {{
      DATA.segments.forEach((seg, idx) => {{
        const card = document.createElement("div");
        card.className = "rd-card " + (seg.in_broll_schedule ? "broll" : (seg.composite_below_threshold ? "low" : ""));

        const top = document.createElement("div");
        top.className = "rd-card-top";

        const title = document.createElement("div");
        title.className = "rd-card-title";
        title.textContent = `區段 #${{idx + 1}} [${{String(seg.start_sec).padStart(2, "0")}}s - ${{String(seg.end_sec).padStart(2, "0")}}s] (綜合評分 平均 ${{seg.avg_composite_score.toFixed(3)}} / 最低 ${{seg.min_composite_score.toFixed(3)}})`;
        top.appendChild(title);

        const jumpBtn = document.createElement("button");
        jumpBtn.type = "button";
        jumpBtn.className = "rd-btn rd-btn-primary";
        jumpBtn.textContent = `跳轉 ${{seg.start_sec}}s`;
        jumpBtn.addEventListener("click", () => seekTo(seg.start_sec, false));
        top.appendChild(jumpBtn);
        card.appendChild(top);

        const guide = document.createElement("div");
        guide.className = "rd-guide-line";
        guide.style.color = seg.recommend_broll ? "#fbbf24" : "#cbd5e1";
        guide.textContent = "▸ " + seg.broll_guidance;
        card.appendChild(guide);

        (seg.issues || []).forEach((it, iIdx) => {{
          const line = document.createElement("div");
          line.className = "rd-issue-line";
          line.textContent = `(${{iIdx + 1}}) [${{it.modality}}] ${{it.feature_label}} (Z=${{fmtSigned(it.z_score, 2)}})：${{it.issue}} → ${{it.suggestion}}`;
          card.appendChild(line);
        }});

        wrap.appendChild(card);
      }});
    }}

    pane.appendChild(wrap);
  }}

  function updateAdvice(secIdx) {{
    if (secIdx === lastAdviceSec) return;
    lastAdviceSec = secIdx;

    const sVal = DATA.sec_scores[secIdx] !== undefined ? DATA.sec_scores[secIdx] : 0;
    const inBroll = DATA.schedule.some(([s, e]) => secIdx >= s && secIdx < e);
    const lowComp = sVal < DATA.threshold;

    if (inBroll) {{
      badgeEl.textContent = `第 ${{secIdx}} 秒 | 綜合評分 ${{fmtSigned(sVal, 3)}} | ★ 建議切入 B-Roll`;
      badgeEl.style.background = "#78350f";
      badgeEl.style.color = "#fde68a";
    }} else if (lowComp) {{
      badgeEl.textContent = `第 ${{secIdx}} 秒 | 綜合評分 ${{fmtSigned(sVal, 3)}} (< ${{DATA.threshold.toFixed(2)}}) | ▲ 綜合評分過低`;
      badgeEl.style.background = "#7f1d1d";
      badgeEl.style.color = "#fecaca";
    }} else {{
      badgeEl.textContent = `第 ${{secIdx}} 秒 | 綜合評分 ${{fmtSigned(sVal, 3)}} | 表現正常`;
      badgeEl.style.background = "#0f172a";
      badgeEl.style.color = "#38bdf8";
    }}

    const secIssues = DATA.per_second_issues[secIdx] || [];
    const localIssues = secIssues.filter(it => !it.is_global);
    const globalIssues = secIssues.filter(it => it.is_global);

    const lines = [];
    if (inBroll) {{
      lines.push("【切鏡指引】此秒綜合評分過低，已排入建議 B-Roll 切鏡覆蓋區間。");
    }} else if (lowComp) {{
      lines.push("【切鏡指引】此秒綜合評分過低，建議穿插 B-Roll 或針對下方項目優先調整。");
    }}

    if (localIssues.length) {{
      lines.push(`【此秒需調整項目（共 ${{localIssues.length}} 項）】`);
      localIssues.forEach((it, idx) => {{
        lines.push(
          ` ${{idx + 1}}. [${{it.modality}}] ${{it.feature_label}} (Z=${{fmtSigned(it.z_score, 2)}})\n` +
          `    問題：${{it.issue}}\n    建議：${{it.suggestion}}`
        );
      }});
    }} else if (!inBroll && !lowComp) {{
      lines.push("【此秒表現】局部畫面與表情指標皆高於門檻。");
    }}

    if (globalIssues.length) {{
      lines.push("\\n【全片通用提醒】");
      globalIssues.forEach(it => {{
        lines.push(` • ${{it.feature_label}} (Z=${{fmtSigned(it.z_score, 2)}})：${{it.suggestion}}`);
      }});
    }}

    adviceEl.textContent = lines.join("\\n");
  }}

  function updateUI(secFloat) {{
    currentTime = Math.max(0, Math.min(T, secFloat));
    if (scrubber) {{
      scrubber.value = String(currentTime);
    }}
    timeEl.textContent = currentTime.toFixed(1).padStart(4, "0") + "s / " + T.toFixed(1).padStart(4, "0") + "s";
    const secIdx = clampSecIdx(currentTime);
    updateAdvice(secIdx);
    if (secIdx !== lastTableSec) {{
      lastTableSec = secIdx;
      renderFeatureTable(secIdx);
    }}
    redrawVisibleCharts();
  }}

  function syncLoop() {{
    if (video && !video.paused && !video.ended) {{
      updateUI(video.currentTime);
      rafId = window.requestAnimationFrame(syncLoop);
    }} else {{
      rafId = null;
    }}
  }}

  // Tab switching
  root.querySelectorAll(".rd-tab-btn").forEach(btn => {{
    btn.addEventListener("click", () => {{
      const targetTab = btn.getAttribute("data-tab");
      root.querySelectorAll(".rd-tab-btn").forEach(b => b.classList.remove("active"));
      root.querySelectorAll(".rd-tab-pane").forEach(p => p.classList.remove("active"));
      btn.classList.add("active");
      const pane = root.querySelector(`.rd-tab-pane[data-pane="${{targetTab}}"]`);
      if (pane) pane.classList.add("active");
      window.requestAnimationFrame(redrawVisibleCharts);
    }});
  }});

  // Playback controls
  root.querySelectorAll("[data-step]").forEach(btn => {{
    btn.addEventListener("click", () => {{
      const delta = Number(btn.getAttribute("data-step")) || 0;
      if (video) video.pause();
      seekTo(currentTime + delta, false);
    }});
  }});

  if (playBtn) {{
    playBtn.addEventListener("click", () => {{
      if (!video) return;
      if (video.paused || video.ended) {{
        video.play().catch(() => {{}});
      }} else {{
        video.pause();
      }}
    }});
  }}

  if (restartBtn) {{
    restartBtn.addEventListener("click", () => {{
      seekTo(0, Boolean(video));
    }});
  }}

  if (scrubber) {{
    scrubber.addEventListener("input", () => {{
      if (video && !video.paused) video.pause();
      seekTo(Number(scrubber.value) || 0, false);
    }});
  }}

  // Keyboard shortcuts when dashboard container has focus
  root.addEventListener("keydown", (ev) => {{
    const tag = ev.target && ev.target.tagName ? ev.target.tagName.toLowerCase() : "";
    if (tag === "select" || tag === "input" || tag === "textarea") return;
    if (ev.key === "ArrowLeft") {{
      ev.preventDefault();
      if (video) video.pause();
      seekTo(currentTime - 1, false);
    }} else if (ev.key === "ArrowRight") {{
      ev.preventDefault();
      if (video) video.pause();
      seekTo(currentTime + 1, false);
    }} else if (ev.key === " " && video) {{
      ev.preventDefault();
      if (video.paused || video.ended) video.play().catch(() => {{}});
      else video.pause();
    }}
  }});

  if (video) {{
    video.addEventListener("play", () => {{
      if (rafId === null) rafId = window.requestAnimationFrame(syncLoop);
    }});
    video.addEventListener("pause", () => {{
      if (rafId !== null) {{
        window.cancelAnimationFrame(rafId);
        rafId = null;
      }}
      updateUI(video.currentTime);
    }});
    video.addEventListener("timeupdate", () => updateUI(video.currentTime));
    video.addEventListener("seeked", () => updateUI(video.currentTime));
  }}

  window.addEventListener("resize", redrawVisibleCharts);

  // Initialize all 6 panes and initial state
  buildOverviewTab();
  buildVisualTab();
  buildQcTab();
  buildAudioTab();
  buildFeaturesTab();
  buildReportTab();
  updateUI(0);
}})({json.dumps(root_id)}, {payload_json});
</script>
</body>
</html>
"""
    return html_doc


def render_colab_dashboard(
    result: dict,
    save_html_path=None,
    embed_video: bool = True,
    max_preview_height: int = 480,
) -> str:
    """
    Generate the interactive HTML dashboard, optionally write it to disk, and
    render it inline inside IPython / Google Colab when available.
    """
    html_str = build_interactive_html(
        result=result,
        embed_video=embed_video,
        max_preview_height=max_preview_height,
    )
    if save_html_path is not None:
        out_path = Path(save_html_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(html_str, encoding="utf-8")

    try:
        from IPython.display import HTML, display  # type: ignore

        display(HTML(html_str))
    except Exception:
        pass

    return html_str
