#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Colab & Web Interactive Diagnostic Dashboard for ReelsDiagnosticTransformer
---------------------------------------------------------------------------
Provides a zero-CDN, self-contained HTML5 + Canvas interactive viewer that
replaces the desktop Tkinter GUI (`ReelsDiagnosticViewer`) for Google Colab
and browser-based inspection.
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
    from crossModalTransformer.diagnose_reel_video import FEATURE_SPECS, get_feature_spec
except ImportError:
    from diagnose_reel_video import FEATURE_SPECS, get_feature_spec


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
    sec_scores = np.asarray(result["sec_scores"], dtype=np.float32)
    frame_risks = np.asarray(result["frame_risks"], dtype=np.float32)
    face_valid_mask = np.asarray(result["face_valid_mask"], dtype=bool)
    probs = np.asarray(result["probs"], dtype=np.float32)
    schedule = result.get("schedule", [])
    diag_result = result.get("diag_result", {})
    concat_guide = result.get("concat_guide")

    T = int(raw_series.shape[0])
    feature_specs = [get_feature_spec(i) for i in range(max(len(FEATURE_SPECS), raw_series.shape[1]))]

    concat_summary = None
    if isinstance(concat_guide, dict):
        ga = concat_guide.get("global_adjustments", {})
        vg = ga.get("video_grade", {})
        am = ga.get("audio_mastering", {})
        concat_summary = {
            "schema_version": concat_guide.get("schema_version", ""),
            "video_grade_recommended": bool(vg.get("recommended", False)),
            "video_grade_effects": vg.get("effects", []),
            "audio_mastering_recommended": bool(am.get("recommended", False)),
            "audio_mastering_effects": am.get("effects", []),
            "timeline_action_count": len(concat_guide.get("timeline_actions", [])),
            "timeline_actions": concat_guide.get("timeline_actions", [])[:12],
            "keep_aroll_anchors": concat_guide.get("keep_aroll_anchors", []),
        }

    return {
        "video_name": video_path.name,
        "duration_sec": T,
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
        "schedule": [[int(s), int(e), round(float(g), 4)] for s, e, g in schedule],
        "global_issues": diag_result.get("global_issues", []),
        "segments": diag_result.get("segments", []),
        "per_second_issues": diag_result.get("per_second_issues", []),
        "feature_specs": feature_specs,
        "concat_summary": concat_summary,
    }


def build_interactive_html(
    result: dict,
    embed_video: bool = True,
    max_preview_height: int = 480,
) -> str:
    """
    Build a self-contained HTML + CSS + Vanilla JS interactive diagnostic dashboard
    with synchronized video playback, 5 chart/prescription tabs, and click-to-seek.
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
            "未嵌入影片預覽（仍可使用下方時間拉桿或點擊圖表檢視逐秒診斷）"
            if not embed_video
            else "無法產生內嵌影片預覽（仍可使用時間拉桿與圖表點擊跳轉）"
        )
        video_block_html = (
            f'<div class="video-placeholder">'
            f'<div class="vp-title">🎬 {escaped_video_name}</div>'
            f'<div class="vp-sub">{html.escape(note_text)}</div>'
            f'<input id="{root_id}-fallback-scrub" type="range" min="0" max="{max(1, T)}" step="0.1" value="0" />'
            f"</div>"
        )

    payload_json = _safe_json_for_script(payload)

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Reels 多模態診斷儀表板 — {escaped_video_name}</title>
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
  min-height: 220px;
}}
#{root_id} video {{
  width: 100%;
  max-height: 410px;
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
  margin-bottom: 12px;
}}
#{root_id} .video-placeholder input[type="range"] {{
  width: 100%;
  accent-color: #38bdf8;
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
  min-height: 220px;
  max-height: 300px;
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
#{root_id} .rd-chart-legend {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  font-size: 11px;
  color: #cbd5e1;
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
<div id="{root_id}">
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
      <div class="rd-advice-title">當前秒數多維度修改提示（點擊右側圖表或分段即可跳轉）</div>
      <div id="{root_id}-advice" class="rd-advice-box"></div>
    </div>

    <div class="rd-right">
      <div class="rd-tabs">
        <button type="button" class="rd-tab-btn active" data-tab="overview">總覽圖表</button>
        <button type="button" class="rd-tab-btn" data-tab="visual">視覺光影 (8 項)</button>
        <button type="button" class="rd-tab-btn" data-tab="qc">臉部微表情 (5 區)</button>
        <button type="button" class="rd-tab-btn" data-tab="audio">聲學與語意 (5 項)</button>
        <button type="button" class="rd-tab-btn" data-tab="report">診斷處方清單</button>
      </div>
      <div class="rd-tab-pane active" data-pane="overview" id="{root_id}-pane-overview"></div>
      <div class="rd-tab-pane" data-pane="visual" id="{root_id}-pane-visual"></div>
      <div class="rd-tab-pane" data-pane="qc" id="{root_id}-pane-qc"></div>
      <div class="rd-tab-pane" data-pane="audio" id="{root_id}-pane-audio"></div>
      <div class="rd-tab-pane" data-pane="report" id="{root_id}-pane-report"></div>
    </div>
  </div>
</div>

<script>
(function(rootId, DATA) {{
  const root = document.getElementById(rootId);
  if (!root) return;

  const T = Math.max(1, DATA.duration_sec || DATA.sec_scores.length || 1);
  const video = document.getElementById(rootId + "-video");
  const fallbackScrub = document.getElementById(rootId + "-fallback-scrub");
  const playBtn = document.getElementById(rootId + "-play-btn");
  const restartBtn = document.getElementById(rootId + "-restart-btn");
  const timeEl = document.getElementById(rootId + "-time");
  const badgeEl = document.getElementById(rootId + "-badge");
  const adviceEl = document.getElementById(rootId + "-advice");

  let currentTime = 0;
  let lastAdviceSec = -1;
  let rafId = null;
  const chartRegistry = [];

  function escapeHtml(str) {{
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }}

  function getColumn(idx) {{
    return DATA.raw_series.map(row => (row && row[idx] !== undefined ? row[idx] : 0));
  }}

  function getZColumn(idx) {{
    return DATA.z_mat.map(row => (row && row[idx] !== undefined ? row[idx] : 0));
  }}

  function seekTo(sec, shouldPlay) {{
    const clamped = Math.max(0, Math.min(T, Number(sec) || 0));
    currentTime = clamped;
    if (video) {{
      try {{
        video.currentTime = Math.min(clamped, isFinite(video.duration) && video.duration > 0 ? video.duration : clamped);
      }} catch (_e) {{}}
      if (shouldPlay) {{
        video.play().catch(() => {{}});
      }}
    }} else if (fallbackScrub) {{
      fallbackScrub.value = String(clamped);
    }}
    updateUI(clamped);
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

    const legend = document.createElement("div");
    legend.className = "rd-chart-legend";
    (cfg.legends || []).forEach(leg => {{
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
    head.appendChild(legend);
    card.appendChild(head);

    const canvas = document.createElement("canvas");
    canvas.className = "rd-canvas";
    canvas.style.height = (cfg.height || 145) + "px";
    card.appendChild(canvas);
    parent.appendChild(card);

    const entry = {{ canvas, cfg }};
    chartRegistry.push(entry);

    canvas.addEventListener("click", (ev) => {{
      const rect = canvas.getBoundingClientRect();
      const padL = 46;
      const padR = 12;
      const plotW = Math.max(10, rect.width - padL - padR);
      const x = ev.clientX - rect.left;
      const ratio = Math.max(0, Math.min(1, (x - padL) / plotW));
      seekTo(ratio * T, false);
    }});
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

    const padL = 46, padR = 12, padT = 10, padB = 22;
    const plotW = Math.max(20, cssW - padL - padR);
    const plotH = Math.max(20, cssH - padT - padB);

    // Gather all Y values for bounds
    let allVals = [];
    (cfg.series || []).forEach(s => {{
      allVals = allVals.concat(s.data || []);
    }});
    if (cfg.bars) allVals = allVals.concat(cfg.bars.data || []);
    if (cfg.hlines) cfg.hlines.forEach(h => allVals.push(h.y));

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

    // B-Roll spans
    DATA.schedule.forEach(([s, e]) => {{
      const x1 = xToPx(s);
      const x2 = xToPx(e);
      ctx.fillStyle = "rgba(245, 158, 11, 0.24)";
      ctx.fillRect(x1, padT, Math.max(2, x2 - x1), plotH);
    }});

    // Grid lines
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
      const labelNum = Math.abs(yVal) >= 10 ? yVal.toFixed(1) : yVal.toFixed(2);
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
      ctx.restore();
    }});

    // Border
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, padT, plotW, plotH);

    // Yellow synchronized playhead
    const cursorPx = xToPx(currentTime);
    ctx.save();
    ctx.strokeStyle = "#facc15";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cursorPx, padT);
    ctx.lineTo(cursorPx, padT + plotH);
    ctx.stroke();
    ctx.restore();
  }}

  function redrawVisibleCharts() {{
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
      height: 155,
      belowThreshold: DATA.threshold,
      series: [{{ data: DATA.sec_scores, color: "#38bdf8", width: 2.2 }}],
      hlines: [{{ y: DATA.threshold, color: "#f43f5e", dash: [5, 4] }}],
      legends: [
        {{ label: "綜合評分 S(t)", color: "#38bdf8" }},
        {{ label: "切鏡門檻 (" + DATA.threshold.toFixed(2) + ")", color: "#f43f5e" }},
        {{ label: "B-Roll 建議區間", color: "#f59e0b" }},
      ],
    }});

    createChartCard(stack, {{
      title: "2. 多模態 Transformer 逐秒風險分數",
      height: 130,
      yMin: 0,
      yMax: 1,
      bars: {{ data: DATA.frame_risks, color: "rgba(16, 185, 129, 0.88)" }},
      legends: [{{ label: "逐秒風險分數", color: "#10b981" }}],
    }});

    createChartCard(stack, {{
      title: "3. 視覺光影核心指標（相對於優質基準 Z-score）",
      height: 145,
      series: [
        {{ data: getZColumn(1), color: "#fbbf24" }},
        {{ data: getZColumn(0), color: "#f472b6" }},
        {{ data: getZColumn(5), color: "#fb923c" }},
        {{ data: getZColumn(6), color: "#34d399" }},
      ],
      hlines: [{{ y: -1.0, color: "#64748b", dash: [3, 3] }}],
      legends: [
        {{ label: DATA.feature_specs[1].label, color: "#fbbf24" }},
        {{ label: DATA.feature_specs[0].label, color: "#f472b6" }},
        {{ label: DATA.feature_specs[5].label, color: "#fb923c" }},
        {{ label: DATA.feature_specs[6].label, color: "#34d399" }},
      ],
    }});

    createChartCard(stack, {{
      title: "4. 臉部 5 大解剖區域微表情動態強度（平均 dT）",
      height: 145,
      series: [
        {{ data: getColumn(10), color: "#60a5fa" }},
        {{ data: getColumn(14), color: "#34d399" }},
        {{ data: getColumn(18), color: "#f472b6" }},
        {{ data: getColumn(22), color: "#fbbf24" }},
        {{ data: getColumn(26), color: "#f87171" }},
      ],
      legends: [
        {{ label: "眉額區", color: "#60a5fa" }},
        {{ label: "眼周區", color: "#34d399" }},
        {{ label: "鼻唇溝區", color: "#f472b6" }},
        {{ label: "口周區", color: "#fbbf24" }},
        {{ label: "全臉整體", color: "#f87171" }},
      ],
    }});
  }}

  function buildVisualTab() {{
    const pane = document.getElementById(rootId + "-pane-visual");
    const grid = document.createElement("div");
    grid.className = "rd-chart-grid-2";
    pane.appendChild(grid);

    for (let j = 0; j < 8; j++) {{
      const spec = DATA.feature_specs[j];
      createChartCard(grid, {{
        title: spec.label + " (" + spec.unit + ")",
        height: 135,
        series: [{{ data: getColumn(j), color: "#38bdf8", width: 1.8 }}],
        hlines: [{{ y: DATA.good_mean[j], color: "#10b981", dash: [4, 4] }}],
        legends: [
          {{ label: "本片數值", color: "#38bdf8" }},
          {{ label: "優質基準", color: "#10b981" }},
        ],
      }});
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
          {{ data: getColumn(base + 0), color: "#38bdf8", width: 1.7 }},
          {{ data: getColumn(base + 1), color: "#818cf8", width: 1.3, dash: [4, 3] }},
          {{ data: getColumn(base + 2), color: "#34d399", width: 1.7 }},
          {{ data: getColumn(base + 3), color: "#fbbf24", width: 1.3, dash: [4, 3] }},
        ],
        legends: [
          {{ label: "平均 |μ|", color: "#38bdf8" }},
          {{ label: "峰值 P90 |μ|", color: "#818cf8" }},
          {{ label: "平均動態 dT", color: "#34d399" }},
          {{ label: "峰值動態 P90", color: "#fbbf24" }},
        ],
      }});
    }});
  }}

  function buildAudioTab() {{
    const pane = document.getElementById(rootId + "-pane-audio");
    const stack = document.createElement("div");
    stack.className = "rd-chart-stack";
    pane.appendChild(stack);

    for (let offset = 0; offset < 5; offset++) {{
      const j = 28 + offset;
      const spec = DATA.feature_specs[j];
      createChartCard(stack, {{
        title: spec.label + " (" + spec.unit + ")",
        height: 122,
        series: [{{ data: getColumn(j), color: "#22d3ee", width: 1.8 }}],
        hlines: [{{ y: DATA.good_mean[j], color: "#10b981", dash: [4, 4] }}],
        legends: [
          {{ label: "本片數值", color: "#22d3ee" }},
          {{ label: "優質基準", color: "#10b981" }},
        ],
      }});
    }}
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
        `<div class="rd-issue-line"><strong>${{idx + 1}}. [${{escapeHtml(g.modality)}}] ${{escapeHtml(g.feature_label)}}</strong> (平均 Z=${{g.z_score >= 0 ? "+" : ""}}${{g.z_score.toFixed(2)}}，影響 ${{(g.affected_ratio * 100).toFixed(0)}}% 時長)<br/>` +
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
          line.textContent = `(${{iIdx + 1}}) [${{it.modality}}] ${{it.feature_label}} (Z=${{it.z_score >= 0 ? "+" : ""}}${{it.z_score.toFixed(2)}})：${{it.issue}} → ${{it.suggestion}}`;
          card.appendChild(line);
        }});

        wrap.appendChild(card);
      }});
    }}

    // 3. Concat AI Editing Guide Summary (if generated)
    if (DATA.concat_summary) {{
      const cs = DATA.concat_summary;
      const h3 = document.createElement("div");
      h3.className = "rd-sec-heading";
      h3.textContent = "三、Concat AI 後製剪輯指引摘要";
      wrap.appendChild(h3);

      const cCard = document.createElement("div");
      cCard.className = "rd-card";
      const anchorsTxt = (cs.keep_aroll_anchors || [])
        .map(a => `${{a.start_sec}}-${{a.end_sec}}s`)
        .join(", ") || "無";
      cCard.innerHTML =
        `<div class="rd-issue-line">• 全片調色建議：<strong>${{cs.video_grade_recommended ? "建議調整" : "維持原貌"}}</strong> ｜ 全片音訊增強：<strong>${{cs.audio_mastering_recommended ? "建議調整" : "維持原貌"}}</strong></div>` +
        `<div class="rd-issue-line">• 時間軸剪輯動作：<strong>${{cs.timeline_action_count}} 項</strong> ｜ 建議保留 A-Roll 亮點段：<strong>${{escapeHtml(anchorsTxt)}}</strong></div>`;
      wrap.appendChild(cCard);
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
      badgeEl.textContent = `第 ${{secIdx}} 秒 | 綜合評分 ${{sVal >= 0 ? "+" : ""}}${{sVal.toFixed(3)}} | ★ 建議切入 B-Roll`;
      badgeEl.style.background = "#78350f";
      badgeEl.style.color = "#fde68a";
    }} else if (lowComp) {{
      badgeEl.textContent = `第 ${{secIdx}} 秒 | 綜合評分 ${{sVal >= 0 ? "+" : ""}}${{sVal.toFixed(3)}} (< ${{DATA.threshold.toFixed(2)}}) | ▲ 綜合評分過低`;
      badgeEl.style.background = "#7f1d1d";
      badgeEl.style.color = "#fecaca";
    }} else {{
      badgeEl.textContent = `第 ${{secIdx}} 秒 | 綜合評分 ${{sVal >= 0 ? "+" : ""}}${{sVal.toFixed(3)}} | 表現正常`;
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
          ` ${{idx + 1}}. [${{it.modality}}] ${{it.feature_label}} (Z=${{it.z_score >= 0 ? "+" : ""}}${{it.z_score.toFixed(2)}})\n` +
          `    問題：${{it.issue}}\n    建議：${{it.suggestion}}`
        );
      }});
    }} else if (!inBroll && !lowComp) {{
      lines.push("【此秒表現】局部畫面與表情指標皆高於門檻。");
    }}

    if (globalIssues.length) {{
      lines.push("\\n【全片通用提醒】");
      globalIssues.forEach(it => {{
        lines.push(` • ${{it.feature_label}} (Z=${{it.z_score >= 0 ? "+" : ""}}${{it.z_score.toFixed(2)}})：${{it.suggestion}}`);
      }});
    }}

    adviceEl.textContent = lines.join("\\n");
  }}

  function updateUI(secFloat) {{
    currentTime = Math.max(0, Math.min(T, secFloat));
    timeEl.textContent = currentTime.toFixed(1).padStart(4, "0") + "s / " + T.toFixed(1).padStart(4, "0") + "s";
    const secIdx = Math.min(T - 1, Math.max(0, Math.floor(currentTime)));
    updateAdvice(secIdx);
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
  }} else if (fallbackScrub) {{
    fallbackScrub.addEventListener("input", () => updateUI(Number(fallbackScrub.value) || 0));
  }}

  window.addEventListener("resize", redrawVisibleCharts);

  // Initialize panes and initial state
  buildOverviewTab();
  buildVisualTab();
  buildQcTab();
  buildAudioTab();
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
