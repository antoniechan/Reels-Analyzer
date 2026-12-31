#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Concat AI Editing Guide Exporter
--------------------------------
Converts ReelsDiagnosticTransformer outputs (diagnostic report + optional Z-score
matrix / video metadata) into a structured, lean, AI-ready JSON guide tailored to
the local `concat` video editor's MCP tools, effect IDs, parameter ranges, and
timeline coordinate conventions.

Can be imported by `diagnose_reel_video.py` or run standalone on existing
`*_diagnostic.json` files.
"""

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ==============================================================================
# 1. Verified Concat MCP Effect Catalog & Feature Metadata
# ==============================================================================
CONCAT_EFFECT_CATALOG: dict[str, dict[str, Any]] = {
    "concat.adjust": {
        "kind": "filter",
        "params": {
            "temperature": {"min": 2000.0, "max": 11000.0, "default": 6500.0, "step": 50.0, "unit": "K"},
            "tint": {"min": -100.0, "max": 100.0, "default": 0.0, "step": 1.0, "unit": "%"},
            "saturation": {"min": -100.0, "max": 100.0, "default": 0.0, "step": 1.0, "unit": "%"},
            "exposure": {"min": -3.0, "max": 3.0, "default": 0.0, "step": 0.05, "unit": "EV"},
            "brightness": {"min": -100.0, "max": 100.0, "default": 0.0, "step": 1.0, "unit": "%"},
            "contrast": {"min": -100.0, "max": 100.0, "default": 0.0, "step": 1.0, "unit": "%"},
            "highlights": {"min": -100.0, "max": 100.0, "default": 0.0, "step": 1.0, "unit": "%"},
            "shadows": {"min": -100.0, "max": 100.0, "default": 0.0, "step": 1.0, "unit": "%"},
            "sharpen": {"min": 0.0, "max": 100.0, "default": 0.0, "step": 1.0, "unit": "%"},
            "vignette": {"min": 0.0, "max": 100.0, "default": 0.0, "step": 1.0, "unit": "%"},
        },
    },
    "concat.vibrance": {
        "kind": "filter",
        "params": {
            "amount": {"min": 0.1, "max": 2.0, "default": 0.7, "step": 0.05, "unit": ""},
        },
    },
    "concat.loudness": {
        "kind": "audio",
        "params": {
            "target": {"min": -30.0, "max": -12.0, "default": -23.0, "step": 1.0, "unit": "LUFS"},
        },
    },
    "concat.enhance-voice": {
        "kind": "audio",
        "params": {
            "amount": {"min": 0.0, "max": 100.0, "default": 60.0, "step": 1.0, "unit": "%"},
        },
    },
    "concat.dissolve": {"kind": "transition", "params": {}},
    "concat.zoom-transition": {
        "kind": "transition",
        "params": {
            "direction": {"min": 0.0, "max": 1.0, "default": 0.0, "enum": ["In (0.0)", "Out (1.0)"]},
        },
    },
}

VALID_PIP_MODES = ("auto", "overlay_front", "sandwich_behind_person", "corner_person_over_bg")

VISUAL_INDICES = set(range(0, 8))
FACIAL_QC_INDICES = set(range(8, 28))
AUDIO_GLOBAL_INDICES = {28, 31, 32}
GLOBAL_PROMOTABLE_INDICES = VISUAL_INDICES | {28, 32}

QC_REGION_GROUPS = [
    ("眉額區微表情", range(8, 12)),
    ("眼周微笑與眼神動態", range(12, 16)),
    ("面中與鼻唇溝微表情", range(16, 20)),
    ("口周與嘴角表達", range(20, 24)),
    ("全臉整體動態活力", range(24, 28)),
]

FALLBACK_FEATURE_LABELS = {
    0: ("畫面色彩豐富度", "視覺光影"),
    1: ("畫面整體亮度", "視覺光影"),
    2: ("臉部光影對比度", "視覺光影"),
    3: ("畫面清晰度與銳利度", "視覺光影"),
    4: ("整體色彩飽和度", "視覺光影"),
    5: ("膚色暖度與氣色", "視覺光影"),
    6: ("人物與背景亮度分離度", "視覺光影"),
    7: ("全畫面整體對比度", "視覺光影"),
    8: ("眉額區平均微表情強度", "臉部微表情"),
    9: ("眉額區峰值表情張力", "臉部微表情"),
    10: ("眉額區平均動態速度", "臉部微表情"),
    11: ("眉額區峰值動態活力", "臉部微表情"),
    12: ("眼周平均微笑形變", "臉部微表情"),
    13: ("眼周峰值微笑張力", "臉部微表情"),
    14: ("眼周平均眼神動態", "臉部微表情"),
    15: ("眼周峰值眼神活力", "臉部微表情"),
    16: ("面中與鼻唇溝平均形變", "臉部微表情"),
    17: ("面中與鼻唇溝峰值張力", "臉部微表情"),
    18: ("面中與鼻唇溝平均動態", "臉部微表情"),
    19: ("面中與鼻唇溝峰值動態", "臉部微表情"),
    20: ("口周與嘴角平均形變", "臉部微表情"),
    21: ("口周與嘴角峰值張力", "臉部微表情"),
    22: ("口周與嘴角平均動態", "臉部微表情"),
    23: ("口周與嘴角峰值動態", "臉部微表情"),
    24: ("全臉平均微表情強度", "臉部微表情"),
    25: ("全臉峰值微表情張力", "臉部微表情"),
    26: ("全臉平均動態幅度", "臉部微表情"),
    27: ("全臉峰值動態活力", "臉部微表情"),
    28: ("整體語音韻律能量", "聲學與語意"),
    29: ("語調重音與抑揚頓挫", "聲學與語意"),
    30: ("單位時間資訊密度（認知負荷）", "聲學與語意"),
    31: ("前5秒開場資訊鉤子", "聲學與語意"),
    32: ("語速與節奏穩定度", "聲學與語意"),
}


# ==============================================================================
# 2. Video Metadata Probe
# ==============================================================================
def probe_video_metadata(video_path: Path | str | None) -> dict[str, Any]:
    """Probe basic video metadata via OpenCV; returns None fields if unavailable."""
    empty_meta: dict[str, Any] = {
        "fps": None,
        "width": None,
        "height": None,
        "frame_count": None,
        "exact_duration_sec": None,
        "aspect_ratio": None,
    }
    if not video_path:
        return empty_meta

    p = Path(video_path)
    if not p.exists():
        return empty_meta

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return empty_meta

    try:
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        fps = round(raw_fps, 3) if raw_fps > 0 and not math.isnan(raw_fps) else None
        exact_dur = round(frame_count / raw_fps, 3) if (fps and frame_count > 0) else None
        aspect = None
        if width > 0 and height > 0:
            g = math.gcd(width, height)
            aspect = f"{width // g}:{height // g}"

        return {
            "fps": fps,
            "width": width if width > 0 else None,
            "height": height if height > 0 else None,
            "frame_count": frame_count if frame_count > 0 else None,
            "exact_duration_sec": exact_dur,
            "aspect_ratio": aspect,
        }
    finally:
        cap.release()


# ==============================================================================
# 3. Internal Helpers (Clamp, Synthesis, Global Promotion, Concat Parameter Maps)
# ==============================================================================
def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _get_qc_region_name(idx: int) -> str:
    for region_name, idx_range in QC_REGION_GROUPS:
        if idx in idx_range:
            return region_name
    return "臉部微表情"


def _post_fixability(idx: int) -> str:
    if idx in VISUAL_INDICES or idx in {28, 29, 31, 32}:
        return "direct"
    if idx == 30 or idx in FACIAL_QC_INDICES:
        return "compensate"
    return "filming_only"


def _label_and_modality(idx: int, item: dict[str, Any] | None = None) -> tuple[str, str]:
    if item:
        lbl = item.get("feature_label")
        mod = item.get("modality")
        if lbl and mod:
            return str(lbl), str(mod)
    return FALLBACK_FEATURE_LABELS.get(idx, (f"特徵 #{idx}", "綜合特徵"))


def _synthesize_legacy_segments(
    broll_schedule: list[dict[str, Any]],
    sec_scores: list[float],
    threshold: float,
) -> list[dict[str, Any]]:
    """Fallback segment builder for older *_diagnostic.json without `diagnostic_segments`."""
    segments: list[dict[str, Any]] = []
    for entry in broll_schedule:
        s_t = int(entry.get("start_sec", 0))
        e_t = int(entry.get("end_sec", s_t))
        if e_t <= s_t:
            continue
        seg_scores = sec_scores[s_t:e_t] if e_t <= len(sec_scores) else []
        avg_s = float(np.mean(seg_scores)) if len(seg_scores) else -float(entry.get("gain", 0.0))
        min_s = float(np.min(seg_scores)) if len(seg_scores) else avg_s
        segments.append({
            "start_sec": s_t,
            "end_sec": e_t,
            "duration_sec": e_t - s_t,
            "state": "scheduled_broll",
            "avg_composite_score": round(avg_s, 4),
            "min_composite_score": round(min_s, 4),
            "composite_below_threshold": bool(min_s < threshold),
            "recommend_broll": True,
            "in_broll_schedule": True,
            "broll_gain": round(float(entry.get("gain", 0.0)), 4),
            "broll_guidance": entry.get(
                "broll_guidance",
                "綜合評分過低 → 強烈建議插入 B-Roll 切鏡覆蓋（已納入最佳排程）",
            ),
            "issues": entry.get("issues", []),
        })
    return segments


def _collect_feature_coverage(
    diagnostic_report: dict[str, Any],
    segments: list[dict[str, Any]],
    z_mat: np.ndarray | None,
    feat_threshold: float,
    duration_sec: int,
) -> dict[int, dict[str, Any]]:
    """
    Estimate full-video coverage ratio & weighted z_score for each flagged feature.
    Uses exact `z_mat` when available; otherwise combines `global_issues` and segment durations.
    """
    coverage: dict[int, dict[str, Any]] = {}
    T = max(1, int(duration_sec))

    if z_mat is not None and z_mat.ndim == 2 and z_mat.shape[0] > 0:
        D = z_mat.shape[1]
        for j in range(D):
            fail_ratio = float((z_mat[:, j] < feat_threshold).mean())
            avg_z = float(z_mat[:, j].mean())
            if fail_ratio > 0.0 or avg_z < feat_threshold:
                lbl, mod = _label_and_modality(j)
                coverage[j] = {
                    "index": j,
                    "feature_label": lbl,
                    "modality": mod,
                    "affected_ratio": round(fail_ratio, 3),
                    "avg_z": round(avg_z, 3),
                    "in_original_global": False,
                    "issue": "",
                    "suggestion": "",
                }

    for g in diagnostic_report.get("global_issues", []):
        j = int(g.get("index", -1))
        if j < 0:
            continue
        lbl, mod = _label_and_modality(j, g)
        prev = coverage.get(j, {})
        ratio = max(float(prev.get("affected_ratio", 0.0)), float(g.get("affected_ratio", 1.0)))
        coverage[j] = {
            "index": j,
            "feature_label": lbl,
            "modality": mod,
            "affected_ratio": round(ratio, 3),
            "avg_z": float(prev["avg_z"]) if "avg_z" in prev else float(g.get("z_score", -1.0)),
            "in_original_global": True,
            "issue": str(g.get("issue", "")),
            "suggestion": str(g.get("suggestion", "")),
        }

    # Accumulate segment-level occurrences for JSON-only conversion mode
    seg_dur_acc: dict[int, float] = {}
    seg_z_weighted: dict[int, float] = {}
    seg_meta: dict[int, dict[str, str]] = {}
    for seg in segments:
        dur = max(1, int(seg.get("duration_sec", max(0, int(seg.get("end_sec", 0)) - int(seg.get("start_sec", 0))))))
        for it in seg.get("issues", []):
            j = int(it.get("index", -1))
            if j < 0:
                continue
            seg_dur_acc[j] = seg_dur_acc.get(j, 0.0) + dur
            seg_z_weighted[j] = seg_z_weighted.get(j, 0.0) + float(it.get("z_score", -1.0)) * dur
            if j not in seg_meta:
                lbl, mod = _label_and_modality(j, it)
                seg_meta[j] = {
                    "feature_label": lbl,
                    "modality": mod,
                    "issue": str(it.get("issue", "")),
                    "suggestion": str(it.get("suggestion", "")),
                }

    for j, tot_dur in seg_dur_acc.items():
        est_ratio = min(1.0, tot_dur / T)
        est_z = seg_z_weighted[j] / max(1.0, tot_dur)
        if j not in coverage:
            coverage[j] = {
                "index": j,
                "feature_label": seg_meta[j]["feature_label"],
                "modality": seg_meta[j]["modality"],
                "affected_ratio": round(est_ratio, 3),
                "avg_z": round(est_z, 3),
                "in_original_global": False,
                "issue": seg_meta[j]["issue"],
                "suggestion": seg_meta[j]["suggestion"],
            }
        else:
            coverage[j]["affected_ratio"] = round(max(coverage[j]["affected_ratio"], est_ratio), 3)
            if not coverage[j]["issue"]:
                coverage[j]["issue"] = seg_meta[j]["issue"]
            if not coverage[j]["suggestion"]:
                coverage[j]["suggestion"] = seg_meta[j]["suggestion"]

    return coverage


def _map_visual_deficits_to_concat_chain(visual_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Map visual deficits (indices 0..7) to verified `concat.adjust` + `concat.vibrance` parameters.
    Note: In `concat.adjust`, lower Kelvin (< 6500K) warms up cool skin tones.
    """
    if not visual_items:
        return []

    adjust_params: dict[str, float] = {}
    vibrance_amount: float | None = None

    for item in visual_items:
        j = int(item["index"])
        d = _clamp(-float(item["avg_z"]), 0.5, 3.0)
        if j == 0:  # 畫面色彩豐富度
            vibrance_amount = round(_clamp(0.85 + 0.14 * d, 0.85, 1.25), 2)
        elif j == 1:  # 畫面整體亮度
            exp = round(_clamp(0.12 * d, 0.10, 0.45) * 20.0) / 20.0
            shd = float(round(_clamp(8.0 * d, 6.0, 22.0)))
            adjust_params["exposure"] = round(max(adjust_params.get("exposure", 0.0), exp), 2)
            adjust_params["shadows"] = max(adjust_params.get("shadows", 0.0), shd)
        elif j == 2:  # 臉部光影對比度（陰影過硬）
            shd = float(round(_clamp(10.0 * d, 8.0, 25.0)))
            hl = -float(round(_clamp(8.0 * d, 6.0, 20.0)))
            adjust_params["shadows"] = max(adjust_params.get("shadows", 0.0), shd)
            adjust_params["highlights"] = min(adjust_params.get("highlights", 0.0), hl)
        elif j == 3:  # 畫面清晰度與銳利度
            adjust_params["sharpen"] = float(round(_clamp(12.0 * d, 10.0, 32.0)))
        elif j == 4:  # 整體色彩飽和度
            adjust_params["saturation"] = float(round(_clamp(9.0 * d, 8.0, 24.0)))
        elif j == 5:  # 膚色暖度與氣色（偏冷 → 降低 K 值增暖）
            delta_k = round(_clamp(280.0 * d, 250.0, 900.0) / 50.0) * 50.0
            adjust_params["temperature"] = float(6500.0 - delta_k)
        elif j == 6:  # 人物與背景亮度分離度
            adjust_params["vignette"] = float(round(_clamp(10.0 * d, 10.0, 28.0)))
            adjust_params["contrast"] = max(adjust_params.get("contrast", 0.0), float(round(_clamp(4.0 * d, 5.0, 10.0))))
        elif j == 7:  # 全畫面整體對比度
            adjust_params["contrast"] = max(adjust_params.get("contrast", 0.0), float(round(_clamp(8.0 * d, 6.0, 20.0))))

    chain: list[dict[str, Any]] = []
    if adjust_params:
        # Remove any param that ended up exactly at its default
        cleaned = {
            k: v
            for k, v in adjust_params.items()
            if abs(v - CONCAT_EFFECT_CATALOG["concat.adjust"]["params"][k]["default"]) > 1e-6
        }
        if cleaned:
            chain.append({"id": "concat.adjust", "params": cleaned})
    if vibrance_amount is not None:
        chain.append({"id": "concat.vibrance", "params": {"amount": vibrance_amount}})
    return chain


def _compact_root_issues(issues: list[dict[str, Any]], max_items: int = 5) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Keep non-QC issues plus one top representative per facial QC ROI so local segments
    remain concise while preserving every affected anatomical region.
    """
    non_qc: list[dict[str, Any]] = []
    qc_by_region: dict[str, list[dict[str, Any]]] = {}

    for it in issues:
        j = int(it.get("index", -1))
        lbl, mod = _label_and_modality(j, it)
        entry = {
            "index": j,
            "feature_label": lbl,
            "modality": mod,
            "z_score": round(float(it.get("z_score", 0.0)), 2),
            "priority": round(float(it.get("priority", 0.0)), 5),
            "post_fixability": _post_fixability(j),
            "issue": str(it.get("issue", "")),
            "suggestion": str(it.get("suggestion", "")),
        }
        if j in FACIAL_QC_INDICES:
            reg = _get_qc_region_name(j)
            qc_by_region.setdefault(reg, []).append(entry)
        else:
            non_qc.append(entry)

    qc_summary: list[dict[str, Any]] = []
    qc_reps: list[dict[str, Any]] = []
    for reg, items in qc_by_region.items():
        items.sort(key=lambda x: x["priority"], reverse=True)
        rep = items[0]
        qc_reps.append(rep)
        qc_summary.append({
            "region": reg,
            "affected_metrics_count": len(items),
            "worst_z_score": min(x["z_score"] for x in items),
            "primary_issue": rep["issue"],
        })

    combined = non_qc + qc_reps
    combined.sort(key=lambda x: x["priority"], reverse=True)
    return combined[:max_items], qc_summary


def _compute_aroll_anchors(
    sec_scores: list[float],
    threshold: float,
    broll_intervals: list[tuple[int, int]],
    min_anchor_len: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Identify contiguous above-threshold A-roll segments outside scheduled B-roll cuts."""
    T = len(sec_scores)
    if T == 0:
        return [], []

    broll_mask = np.zeros(T, dtype=bool)
    for s_t, e_t in broll_intervals:
        broll_mask[max(0, s_t):min(T, e_t)] = True

    anchors: list[dict[str, Any]] = []
    t = 0
    while t < T:
        if not broll_mask[t] and sec_scores[t] >= threshold:
            end_t = t + 1
            while end_t < T and not broll_mask[end_t] and sec_scores[end_t] >= threshold:
                end_t += 1
            dur = end_t - t
            if dur >= min_anchor_len:
                seg_vals = sec_scores[t:end_t]
                anchors.append({
                    "start_sec": int(t),
                    "end_sec": int(end_t),
                    "duration_sec": int(dur),
                    "avg_composite_score": round(float(np.mean(seg_vals)), 4),
                    "peak_composite_score": round(float(np.max(seg_vals)), 4),
                    "guidance": "講者表現高於優質門檻，建議保留完整 A-Roll 鏡頭與眼神交流（避免全畫面 B-Roll 覆蓋）。",
                })
            t = end_t
        else:
            t += 1

    # Top 3 individual peak seconds (outside B-Roll) for quick AI highlighting
    cand_secs = [
        (float(sec_scores[i]), int(i))
        for i in range(T)
        if not broll_mask[i]
    ]
    cand_secs.sort(reverse=True)
    top_peaks = [
        {
            "second": sec_idx,
            "composite_score": round(val, 4),
            "usage_hint": "可作為字幕強調或吸睛關鍵幀節點，避免被過場遮蔽。",
        }
        for val, sec_idx in cand_secs[:3]
    ]
    return anchors, top_peaks


# ==============================================================================
# 3.5 Verified Concat Portrait Cutout & 3-Mode PiP Layering Builders
# ==============================================================================
def _build_pip_overlay_front_edit(start_sec: float, end_sec: float, duration_sec: int | float) -> dict[str, Any]:
    """Place inserted image/B-Roll as a PiP card IN FRONT of the portrait layer."""
    dur = round(float(duration_sec), 3)
    return {
        "strategy": "pip_overlay_front",
        "layer_order_bottom_to_top": [
            "Track 1 (底層): 原始 A-Roll 講者（保留人聲）",
            "Track 2 (上層): 插入圖片／B-Roll 縮小為畫中畫卡片置於人像前方",
        ],
        "concat_steps": [
            {
                "tool": "track_add",
                "args_template": {},
                "note": "於主軌上方新增 PiP 視訊軌，取得回傳 createdId 作為 track_pip。",
            },
            {
                "tool": "clip_add",
                "args_template": {
                    "mediaId": "<選用圖片／B-Roll 素材 mediaId>",
                    "trackId": "<track_pip>",
                    "start": float(start_sec),
                },
            },
            {
                "tool": "clip_trim",
                "args_template": {
                    "clipId": "<pip_clip_id>",
                    "edge": "end",
                    "delta_rule": f"調整至目標長度 {dur}s（delta = {dur} - 素材原始長度）",
                },
            },
            {
                "tool": "clip_transform",
                "args_template": {
                    "clipId": "<pip_clip_id>",
                    "scale": 0.36,
                    "offsetX": 0.26,
                    "offsetY": -0.22,
                },
                "note": "將畫中畫縮放至 0.36 並置於右上角避開講者臉部；改放左上可設 offsetX: -0.26。",
            },
            {
                "tool": "clip_masks",
                "args_template": {
                    "clipId": "<pip_clip_id>",
                    "masks": [
                        {
                            "source": {
                                "kind": "shape",
                                "shape": "rectangle",
                                "width": 1.0,
                                "height": 1.0,
                                "roundness": 0.12,
                            },
                            "mode": "add",
                            "feather": 0.01,
                        }
                    ],
                },
                "note": "可選圓角矩形遮罩；注意 width/height 以圖片短邊為單位（16:9 橫圖建議 width: 1.77, height: 1.0；1:1 正方圖設 1.0 x 1.0）。",
            },
            {
                "tool": "clip_update",
                "args_template": {
                    "clipId": "<pip_clip_id>",
                    "patch": {
                        "muted": True,
                        "motion": {
                            "in": {"kind": "pop", "seconds": 0.3},
                            "out": {"kind": "fade", "seconds": 0.25},
                        },
                    },
                },
            },
        ],
    }


def _build_pip_sandwich_behind_person_edit(start_sec: float, end_sec: float, duration_sec: int | float) -> dict[str, Any]:
    """Separate portrait foreground and place inserted graphic BETWEEN portrait and original background."""
    dur = round(float(duration_sec), 3)
    return {
        "strategy": "pip_sandwich_behind_person",
        "layer_order_bottom_to_top": [
            "Track 1 (底層): 原始 A-Roll（保留原始背景與全程人聲）",
            "Track 2 (中層): 插入圖片／圖卡／B-Roll（夾在原背景與去背人像之間，muted: true）",
            "Track 3 (頂層): 同步 A-Roll 分身並啟用 AI 人像前後景分離（setClipCutout，muted: true）",
        ],
        "concat_steps": [
            {
                "tool": "track_add",
                "args_template": {},
                "note": "呼叫兩次 track_add（不傳 bottom）：先建中層圖卡軌 track_mid，再建頂層去背人像軌 track_fg。",
            },
            {
                "tool": "clip_add",
                "args_template": {
                    "mediaId": "<選用圖片／圖卡／B-Roll 素材 mediaId>",
                    "trackId": "<track_mid>",
                    "start": float(start_sec),
                },
                "note": "先加入中層素材，並依需要用 clip_trim 調整長度為 "
                f"{dur}s（end edge）、clip_transform(scale=0.65, offsetX=0.0, offsetY=-0.15) 定位於人像後方／上方。",
            },
            {
                "tool": "clip_update",
                "args_template": {
                    "clipId": "<mid_clip_id>",
                    "patch": {
                        "muted": True,
                        "motion": {"in": {"kind": "rise", "seconds": 0.3}},
                    },
                },
            },
            {
                "tool": "clip_add",
                "args_template": {
                    "mediaId": "<主軌相同之 A-Roll mediaId>",
                    "trackId": "<track_fg>",
                    "start": "<主軌 A-Roll clip.start（通常為 0.0）>",
                },
                "note": f"將同源 A-Roll 對齊時間軸後，用 clips_split 在 {float(start_sec)}s 與 {float(end_sec)}s 裁切，再用 clips_remove 刪除區間前後多餘段以維持精準對嘴；接著 clip_update 設 muted: true。",
            },
            {
                "tool": "edit_apply",
                "args_template": {
                    "command": {
                        "op": "setClipCutout",
                        "clipId": "<track_fg_clip_id>",
                        "cutout": {"mode": "auto", "subject": "person", "feather": 0.01},
                    }
                },
                "note": "呼叫 Concat 內建 rvm-mobilenetv3 人像前後景分離模型，只保留講者前景讓中層圖片露出於人像後方與原背景前方。",
            },
        ],
    }


def _build_pip_corner_person_over_bg_edit(start_sec: float, end_sec: float, duration_sec: int | float) -> dict[str, Any]:
    """Extract portrait foreground, shrink into a corner, and use inserted image/B-Roll as full-screen background."""
    dur = round(float(duration_sec), 3)
    return {
        "strategy": "pip_corner_person_over_bg",
        "layer_order_bottom_to_top": [
            "Track 1 (底層): 原始連續 A-Roll（保持講者人聲不斷流；畫面於此區間被 Track 2 覆蓋）",
            "Track 2 (中層): 新加入之圖片／B-Roll（clip_frame fill 鋪滿全畫面作為新背景，muted: true）",
            "Track 3 (頂層): 同步 A-Roll 分身啟用 AI 人像去背（setClipCutout）並縮小移至角落（muted: true）",
        ],
        "concat_steps": [
            {
                "tool": "track_add",
                "args_template": {},
                "note": "呼叫兩次 track_add（不傳 bottom）：先建新背景軌 track_new_bg，再建角落去背人像軌 track_fg_corner。",
            },
            {
                "tool": "clip_add",
                "args_template": {
                    "mediaId": "<作為新全畫面背景的圖片／B-Roll mediaId>",
                    "trackId": "<track_new_bg>",
                    "start": float(start_sec),
                },
            },
            {
                "tool": "clip_trim",
                "args_template": {
                    "clipId": "<new_bg_clip_id>",
                    "edge": "end",
                    "delta_rule": f"調整至目標長度 {dur}s（delta = {dur} - 素材原始長度）",
                },
            },
            {
                "tool": "clip_frame",
                "args_template": {
                    "clipId": "<new_bg_clip_id>",
                    "framing": "fill",
                },
                "note": "自動等比例鋪滿整個畫面作為背景。",
            },
            {
                "tool": "clip_update",
                "args_template": {
                    "clipId": "<new_bg_clip_id>",
                    "patch": {
                        "muted": True,
                        "transitionIn": {"id": "concat.dissolve", "duration": 0.25},
                    },
                },
            },
            {
                "tool": "clip_add",
                "args_template": {
                    "mediaId": "<主軌相同之 A-Roll mediaId>",
                    "trackId": "<track_fg_corner>",
                    "start": "<主軌 A-Roll clip.start（通常為 0.0）>",
                },
                "note": f"將同源 A-Roll 對齊時間軸後，用 clips_split 在 {float(start_sec)}s 與 {float(end_sec)}s 裁切，再用 clips_remove 保留區間段並以 clip_update 設 muted: true（可選 motion in/out: slide-up / slide-down 0.3s）。",
            },
            {
                "tool": "edit_apply",
                "args_template": {
                    "command": {
                        "op": "setClipCutout",
                        "clipId": "<track_fg_corner_clip_id>",
                        "cutout": {"mode": "auto", "subject": "person", "feather": 0.01},
                    }
                },
                "note": "以 Concat AI 人像去背模型提取講者前景。",
            },
            {
                "tool": "clip_transform",
                "args_template": {
                    "clipId": "<track_fg_corner_clip_id>",
                    "scale": 0.38,
                    "offsetX": 0.28,
                    "offsetY": 0.30,
                },
                "note": "將去背人像縮小為 0.38 倍並放置右下角（若改放左下角，將 offsetX 改為 -0.28）。",
            },
        ],
    }


def _build_pip_options_bundle(start_sec: float, end_sec: float, duration_sec: int | float) -> dict[str, Any]:
    """Return all 3 verified PiP + portrait matting options parameterized for a specific timeline span."""
    return {
        "corner_person_over_bg": _build_pip_corner_person_over_bg_edit(start_sec, end_sec, duration_sec),
        "sandwich_behind_person": _build_pip_sandwich_behind_person_edit(start_sec, end_sec, duration_sec),
        "overlay_front": _build_pip_overlay_front_edit(start_sec, end_sec, duration_sec),
    }


def _build_pip_layering_recipes() -> dict[str, Any]:
    """Top-level reference cookbook for Concat's 3 PiP + portrait foreground/background separation modes."""
    return {
        "cutout_engine": "Concat 內建 AI 人像去背引擎（rvm-mobilenetv3.onnx），透過 edit_apply 的 setClipCutout 執行",
        "modes": {
            "overlay_front": {
                "label": "插圖置於人像層前方（標準 PiP 畫中畫）",
                "layer_stack": ["Track 1: 原 A-Roll（保留人聲）", "Track 2: 插入圖片／B-Roll（縮小角落卡片＋可選圓角遮罩）"],
                "best_for": "局部補充產品圖、數據截圖或步驟對照，同時保留主講者大部分畫面。",
                "key_tools": ["track_add", "clip_add", "clip_trim", "clip_transform", "clip_masks", "clip_update"],
            },
            "sandwich_behind_person": {
                "label": "插圖夾於人像前景與原背景之間（前景／背景夾層合成）",
                "layer_stack": [
                    "Track 1: 原 A-Roll（保留原背景＋連續人聲）",
                    "Track 2: 插入圖片／標題圖卡（muted: true）",
                    "Track 3: 同步 A-Roll 分身 + setClipCutout(subject='person')（muted: true）",
                ],
                "best_for": "開場 0–5s 吸睛視覺圖卡或重點概念圖直接浮現在講者身後，講者前景遮擋不中斷。",
                "key_tools": ["track_add", "clip_add", "clips_split", "clips_remove", "edit_apply(setClipCutout)", "clip_transform"],
            },
            "corner_person_over_bg": {
                "label": "人像去背縮小置於角落 + 插圖鋪滿成為新背景",
                "layer_stack": [
                    "Track 1: 原 A-Roll（保持人聲不斷流，畫面被中層新背景覆蓋）",
                    "Track 2: 插入圖片／B-Roll + clip_frame(framing='fill')（全畫面新背景，muted: true）",
                    "Track 3: 同步 A-Roll 分身 + setClipCutout(subject='person') + clip_transform 縮小置角落（muted: true）",
                ],
                "best_for": "需要大面積展示圖表／實拍畫面／簡報背景，同時保留去背真人講師在角落講解互動。",
                "key_tools": ["track_add", "clip_add", "clip_trim", "clip_frame(fill)", "clips_split", "edit_apply(setClipCutout)", "clip_transform"],
            },
        },
    }


# ==============================================================================
# 4. Main Builder Function
# ==============================================================================
def build_concat_edit_guide(
    diagnostic_report: dict[str, Any],
    video_metadata: dict[str, Any] | None = None,
    face_valid_mask: np.ndarray | None = None,
    z_mat: np.ndarray | None = None,
    global_promote_ratio: float = 0.70,
    pip_mode: str = "auto",
) -> dict[str, Any]:
    """Build a tailored Concat AI editing guide dictionary from diagnostic results."""
    if pip_mode not in VALID_PIP_MODES:
        raise ValueError(f"無效的 pip_mode '{pip_mode}'，僅支援 {VALID_PIP_MODES}")

    video_path_str = str(diagnostic_report.get("video_path", ""))
    if video_metadata is None:
        video_metadata = probe_video_metadata(video_path_str)

    duration_sec = int(diagnostic_report.get("duration_sec", 0))
    sec_scores_raw = [float(x) for x in diagnostic_report.get("second_level_scores", [])]
    frame_risks_raw = [float(x) for x in diagnostic_report.get("frame_risk_scores", [])]
    if duration_sec <= 0 and sec_scores_raw:
        duration_sec = len(sec_scores_raw)

    predicted_tier = str(diagnostic_report.get("predicted_tier", "UNKNOWN"))
    tier_probs = diagnostic_report.get("tier_probabilities", {})
    rho_a = float(diagnostic_report.get("rho_a", 0.70))
    threshold = float(diagnostic_report.get("threshold", -0.35))
    feat_threshold = float(diagnostic_report.get("feat_threshold", -1.0))

    raw_segments = diagnostic_report.get("diagnostic_segments") or []
    broll_schedule = diagnostic_report.get("broll_schedule") or []
    if not raw_segments and broll_schedule:
        raw_segments = _synthesize_legacy_segments(broll_schedule, sec_scores_raw, threshold)

    face_cov_ratio: float | None = None
    if face_valid_mask is not None and len(face_valid_mask) > 0:
        face_cov_ratio = round(float(np.mean(face_valid_mask)), 3)

    # 1) Global promotion analysis
    coverage = _collect_feature_coverage(
        diagnostic_report=diagnostic_report,
        segments=raw_segments,
        z_mat=z_mat,
        feat_threshold=feat_threshold,
        duration_sec=duration_sec,
    )

    promoted_global_indices: set[int] = set()
    global_visual_items: list[dict[str, Any]] = []
    global_audio_28: dict[str, Any] | None = None
    global_hook_31: dict[str, Any] | None = None
    global_pacing_32: dict[str, Any] | None = None
    global_qc_items: list[dict[str, Any]] = []

    for j, info in coverage.items():
        is_promoted = info["in_original_global"] or (
            j in GLOBAL_PROMOTABLE_INDICES and info["affected_ratio"] >= global_promote_ratio
        )
        if not is_promoted:
            continue

        if j in VISUAL_INDICES:
            promoted_global_indices.add(j)
            global_visual_items.append(info)
        elif j == 28:
            promoted_global_indices.add(j)
            global_audio_28 = info
        elif j == 31:
            promoted_global_indices.add(j)
            global_hook_31 = info
        elif j == 32:
            promoted_global_indices.add(j)
            global_pacing_32 = info
        elif j in FACIAL_QC_INDICES and info["in_original_global"]:
            # Do not add QC indices to `promoted_global_indices` suppression list unless already in global_issues
            promoted_global_indices.add(j)
            global_qc_items.append(info)

    # Check if hook (idx 31) appeared in first 5s segments even if not flagged as global
    hook_in_early_segment = False
    for seg in raw_segments:
        if int(seg.get("start_sec", 999)) < 5:
            for it in seg.get("issues", []):
                if int(it.get("index", -1)) == 31:
                    hook_in_early_segment = True
                    if global_hook_31 is None:
                        lbl, mod = _label_and_modality(31, it)
                        global_hook_31 = {
                            "index": 31,
                            "feature_label": lbl,
                            "modality": mod,
                            "affected_ratio": 1.0,
                            "avg_z": float(it.get("z_score", -1.2)),
                            "issue": str(it.get("issue", "前 5 秒開場鉤子資訊強度不足")),
                            "suggestion": str(it.get("suggestion", "")),
                        }

    # 2) Build `global_adjustments`
    global_visual_items.sort(key=lambda x: x["avg_z"])
    video_effect_chain = _map_visual_deficits_to_concat_chain(global_visual_items)

    video_grade_block: dict[str, Any] = {
        "recommended": bool(video_effect_chain),
        "target_scope": "main_aroll_clips",
        "concat_tool": "clip_update",
        "alternative_tool": "effect_layer_add",
        "triggered_deficits": [
            {
                "index": it["index"],
                "feature_label": it["feature_label"],
                "affected_ratio": it["affected_ratio"],
                "avg_z_score": round(float(it["avg_z"]), 2),
                "issue": it["issue"],
            }
            for it in global_visual_items
        ],
        "effect_chain": video_effect_chain,
        "notes": (
            "以 `clip_update` 將 `videoEffects` 套用於主軌 A-Roll 片段（或用 `effect_layer_add` 建立全片調整圖層後再以 `clip_update` 寫入參數）。"
            "注意：`concat.adjust` 的 `temperature` 基準為 6500K，數值越低代表色溫越暖。"
            if video_effect_chain
            else "全片宏觀視覺光影指標整體符合優質基準，暫無須套用全片調色。"
        ),
    }

    if global_audio_28 is not None:
        d_aud = _clamp(-float(global_audio_28["avg_z"]), 0.5, 3.0)
        enh_amt = int(round(_clamp(45.0 + 12.0 * d_aud, 50.0, 80.0)))
        vol_gain = round(_clamp(1.0 + 0.12 * d_aud, 1.08, 1.35), 2)
        audio_mastering_block = {
            "recommended": True,
            "target_scope": "main_aroll_audio",
            "concat_tool": "clip_update",
            "triggered_deficits": [
                {
                    "index": 28,
                    "feature_label": global_audio_28["feature_label"],
                    "affected_ratio": global_audio_28["affected_ratio"],
                    "avg_z_score": round(float(global_audio_28["avg_z"]), 2),
                    "issue": global_audio_28["issue"],
                }
            ],
            "filter_chain": [
                {"id": "concat.loudness", "params": {"target": -15.0}},
                {"id": "concat.enhance-voice", "params": {"amount": enh_amt}},
            ],
            "suggested_volume_gain": vol_gain,
            "notes": "透過 `clip_update` 設定人聲軌 `filters` 與適度 `volume` 增益，確保 IG Reels 手機外放響度與人聲清晰度。",
        }
    else:
        audio_mastering_block = {
            "recommended": False,
            "target_scope": "main_aroll_audio",
            "concat_tool": "clip_update",
            "triggered_deficits": [],
            "filter_chain": [],
            "suggested_volume_gain": 1.0,
            "notes": "人聲整體韻律能量尚可；若需統一成片響度，可視情況選用 `concat.loudness`（target: -15.0）。",
        }

    if global_pacing_32 is not None:
        pacing_block = {
            "recommended": True,
            "concat_tools": ["clips_split", "clips_remove", "clip_speed"],
            "triggered_deficits": [
                {
                    "index": 32,
                    "feature_label": global_pacing_32["feature_label"],
                    "avg_z_score": round(float(global_pacing_32["avg_z"]), 2),
                    "issue": global_pacing_32["issue"],
                }
            ],
            "suggested_actions": [
                "檢查並以 `clips_split` + `clips_remove`（ripple 邏輯整理間隙）剪除超過 0.35 秒的無聲換氣空白（氣口剪輯）。",
                "若講話段落過於拖沓，可於 `clip_update` 確認 `preservePitch: true` 後，對特定過慢片段微調 `clip_speed` 至 1.05–1.10。",
            ],
        }
    else:
        pacing_block = {
            "recommended": False,
            "concat_tools": ["clips_split", "clips_remove"],
            "triggered_deficits": [],
            "suggested_actions": [],
        }

    # Consolidate global facial QC items into non-post-fixable notes with compensation advice
    non_post_notes: list[dict[str, Any]] = []
    if global_qc_items:
        by_reg: dict[str, list[dict[str, Any]]] = {}
        for it in global_qc_items:
            by_reg.setdefault(_get_qc_region_name(int(it["index"])), []).append(it)
        for reg_name, items in by_reg.items():
            worst = min(items, key=lambda x: x["avg_z"])
            non_post_notes.append({
                "region": reg_name,
                "post_fixability": "compensate",
                "affected_metrics_count": len(items),
                "worst_avg_z_score": round(float(worst["avg_z"]), 2),
                "summary": f"{reg_name} 全片表現偏弱（代表：{worst['feature_label']}）",
                "editing_compensation": "臉部微表情幅度無法靠調色直接改變；建議透過下方的「動態縮放（Punch-in）」、「B-Roll 切鏡」與「重點標題卡」提升畫面節奏感，並於下次拍攝加強互動。",
            })

    # 3) Build unified chronological `timeline_actions`
    raw_actions: list[dict[str, Any]] = []

    if global_hook_31 is not None or hook_in_early_segment:
        hook_end = min(5.0, float(duration_sec)) if duration_sec > 0 else 5.0
        title_dur = round(min(3.5, max(1.5, hook_end - 0.2)), 2)
        z_hook = round(float(global_hook_31["avg_z"]), 2) if global_hook_31 else -1.0
        raw_actions.append({
            "start_sec": 0.0,
            "end_sec": hook_end,
            "duration_sec": round(hook_end, 2),
            "priority": "high",
            "action_type": "hook_reinforcement",
            "source_state": "hook_5s_deficit",
            "composite_score_avg": round(float(np.mean(sec_scores_raw[:min(5, len(sec_scores_raw))])), 4)
            if sec_scores_raw
            else None,
            "composite_score_min": round(float(np.min(sec_scores_raw[:min(5, len(sec_scores_raw))])), 4)
            if sec_scores_raw
            else None,
            "broll_gain": 0.0,
            "root_issues": [
                {
                    "index": 31,
                    "feature_label": "前5秒開場資訊鉤子",
                    "modality": "聲學與語意",
                    "z_score": z_hook,
                    "post_fixability": "direct",
                    "issue": "前 5 秒開場鉤子資訊強度不足",
                    "suggestion": "於開場 0.2s–3.7s 加上高對比痛點／反直覺結論大字標題，並配合輕微推鏡建立視覺吸睛點；注意 0–2s 勿以全螢幕 B-Roll 遮蔽講者人臉。",
                }
            ],
            "facial_qc_summary": [],
            "primary_edit": {
                "strategy": "hook_title_plus_gentle_zoom",
                "aroll_face_protection": "0–2s 保持講者畫面可見，勿覆蓋全螢幕 B-Roll",
                "concat_steps": [
                    {
                        "tool": "title_add",
                        "args_template": {
                            "start": 0.2,
                            "duration": title_dur,
                            "above": True,
                            "offsetY": -0.25,
                            "style": {
                                "content": "<提煉前5秒痛點/結論短標題>",
                                "fontSize": 0.075,
                                "fontWeight": 800,
                                "color": "#FFFFFF",
                                "background": "#0F172ACC",
                                "strokeColor": "#000000",
                                "strokeWidth": 0.004,
                            },
                        },
                        "follow_up": "取得回傳 createdId 後，可用 clip_update 加上 motion: {'in': {'kind': 'pop', 'seconds': 0.35}}",
                    },
                    {
                        "tool": "keyframe_set",
                        "args_template": {
                            "property": "scale",
                            "keyframes": [
                                {"timeline_sec": 0.0, "approx_at_if_full_clip": 0.0, "value": 1.0},
                                {
                                    "timeline_sec": round(min(3.0, hook_end), 2),
                                    "approx_at_if_full_clip": round(min(3.0, hook_end) / max(1.0, float(duration_sec)), 4),
                                    "value": 1.06,
                                    "ease": [0.25, 0.1, 0.25, 1.0],
                                },
                            ],
                            "note": "at 須換算為目標片段內 0..1 比例: (timeline_sec - clip.start) / clip.duration",
                        },
                    },
                ],
            },
            "fallback_edit": {
                "strategy": "split_and_zoom_in",
                "note": "若不想用關鍵幀，可在 0s–3s 後對比切換輕微 scale=1.06 景別變化。",
            },
            "pip_options": {
                "recommended_for_hook": "sandwich_behind_person",
                "sandwich_behind_person": _build_pip_sandwich_behind_person_edit(0.0, hook_end, hook_end),
                "overlay_front": _build_pip_overlay_front_edit(0.2, min(hook_end, 3.7), min(hook_end - 0.2, 3.5)),
                "note": "若要在開場 0–5s 加入視覺圖卡且不遮蔽講者臉部，優先使用 sandwich_behind_person 將插圖夾在去背人像後方。",
            },
            "optional_enhancements": [
                "若講者語速開頭偏慢，可對前 2–3 秒加上輕量視覺提示字卡強化留存。"
            ],
        })

    broll_intervals: list[tuple[int, int]] = []
    for seg in raw_segments:
        s_t = int(seg.get("start_sec", 0))
        e_t = int(seg.get("end_sec", 0))
        dur = int(seg.get("duration_sec", max(0, e_t - s_t)))
        if dur <= 0:
            continue

        state = str(seg.get("state", "feature_issue"))
        in_sched = bool(seg.get("in_broll_schedule", state == "scheduled_broll"))
        if in_sched:
            broll_intervals.append((s_t, e_t))

        raw_issues = seg.get("issues", [])
        filtered_issues = [
            it
            for it in raw_issues
            if int(it.get("index", -1)) not in promoted_global_indices
            and int(it.get("index", -1)) not in {31, 32}
        ]

        # Key deduplication rule: skip `feature_issue` segments that only carried promoted global defects
        if state == "feature_issue" and not filtered_issues:
            continue

        root_issues, qc_summary = _compact_root_issues(filtered_issues, max_items=5)
        present_indices = {int(it.get("index", -1)) for it in filtered_issues}
        has_30 = 30 in present_indices
        has_29 = 29 in present_indices
        has_vis = any(idx in VISUAL_INDICES for idx in present_indices)
        has_qc = any(idx in FACIAL_QC_INDICES for idx in present_indices)

        T_ref = max(1.0, float(duration_sec))
        at_start = round(_clamp(s_t / T_ref, 0.0, 1.0), 4)
        at_in = round(_clamp((s_t + min(0.35, dur * 0.25)) / T_ref, 0.0, 1.0), 4)
        at_out = round(_clamp((e_t - min(0.35, dur * 0.25)) / T_ref, 0.0, 1.0), 4)
        at_end = round(_clamp(e_t / T_ref, 0.0, 1.0), 4)

        punch_keyframes = [
            {"timeline_sec": float(s_t), "approx_at_if_full_clip": at_start, "value": 1.0},
            {"timeline_sec": round(s_t + min(0.35, dur * 0.25), 2), "approx_at_if_full_clip": at_in, "value": 1.08, "ease": [0.25, 0.1, 0.25, 1.0]},
            {"timeline_sec": round(e_t - min(0.35, dur * 0.25), 2), "approx_at_if_full_clip": at_out, "value": 1.08},
            {"timeline_sec": float(e_t), "approx_at_if_full_clip": at_end, "value": 1.0},
        ]

        if in_sched:
            action_type = "broll_cutaway"
            priority = "high"
            pip_options = _build_pip_options_bundle(float(s_t), float(e_t), dur)
            fullscreen_broll_edit = {
                "strategy": "overlay_broll_cutaway",
                "concat_steps": [
                    {
                        "tool": "clip_add",
                        "args_template": {
                            "mediaId": "<選用符合此段口播內容的 B-Roll 素材 mediaId>",
                            "trackId": "<上方覆蓋視訊軌 trackId>",
                            "start": float(s_t),
                        },
                        "note": "請挑選視覺與口播語意相符的素材，並放在 A-Roll 上方軌道。",
                    },
                    {
                        "tool": "clip_trim",
                        "args_template": {
                            "clipId": "<剛建立的 B-Roll clipId>",
                            "edge": "end",
                            "delta_rule": f"調整至目標長度 {dur}s（delta = {dur} - 該素材原始時長）",
                        },
                    },
                    {
                        "tool": "clip_update",
                        "args_template": {
                            "clipId": "<剛建立的 B-Roll clipId>",
                            "patch": {
                                "muted": True,
                                "transitionIn": {"id": "concat.dissolve", "duration": 0.25},
                            },
                        },
                        "note": "B-Roll 應靜音保留講者人聲，並可用 concat.dissolve 或硬切過場。",
                    },
                ],
            }
            punch_in_fallback = {
                "strategy": "aroll_punch_in_zoom",
                "reason": "若無合適 B-Roll 素材，以推鏡放大打破畫面單調感。",
                "concat_steps": [
                    {
                        "tool": "keyframe_set",
                        "args_template": {
                            "property": "scale",
                            "keyframes": punch_keyframes,
                            "note": "at 須依目標片段起始時間與總長換算: (timeline_sec - clip.start) / clip.duration",
                        },
                    }
                ],
            }
            if pip_mode in pip_options:
                primary_edit = pip_options[pip_mode]
                fallback_edit = {
                    "strategy": "overlay_broll_cutaway_or_punch_in",
                    "fullscreen_broll": fullscreen_broll_edit,
                    "punch_in": punch_in_fallback,
                }
            else:
                primary_edit = fullscreen_broll_edit
                fallback_edit = punch_in_fallback
            enhancements = (
                ["本段語音資訊密度較高，建議搭配 1–3 字關鍵詞圖卡標題或使用 corner_person_over_bg / sandwich_behind_person 保留講者。"]
                if has_30
                else ["可依語氣重音搭配簡短重點字幕強化記憶點；若欲保留真人講者，可改採 pip_options 中任一畫中畫分層模式。"]
            )
        elif state == "low_composite":
            priority = "high" if dur >= 2 else "medium"
            pip_options = None
            if has_30:
                action_type = "cognitive_load_callout"
                pip_options = _build_pip_options_bundle(float(s_t), float(e_t), dur)
                card_edit = {
                    "strategy": "visual_summary_callout_preserve_aroll",
                    "concat_steps": [
                        {
                            "tool": "title_add",
                            "args_template": {
                                "start": float(s_t),
                                "duration": float(dur),
                                "above": True,
                                "offsetY": -0.22,
                                "style": {
                                    "content": "<提煉本段核心重點／條列關鍵詞>",
                                    "fontSize": 0.06,
                                    "fontWeight": 700,
                                    "color": "#FFFFFF",
                                    "background": "#0F172ACC",
                                },
                            },
                            "follow_up": "取得 createdId 後可加上 motion: {'in': {'kind': 'rise', 'seconds': 0.25}}",
                        }
                    ],
                }
                if pip_mode in pip_options:
                    primary_edit = pip_options[pip_mode]
                    fallback_edit = card_edit
                else:
                    primary_edit = card_edit
                    fallback_edit = {
                        "strategy": "optional_broll_cutaway",
                        "note": "若創作者允許放寬 A-Roll 保留比例（rho_a），此區段亦可改切入 B-Roll 或選用 pip_options。",
                    }
            elif has_29 and not has_qc:
                action_type = "audio_emphasis"
                primary_edit = {
                    "strategy": "sfx_or_keyword_accent",
                    "concat_steps": [
                        {
                            "tool": "title_add",
                            "args_template": {
                                "start": float(s_t),
                                "duration": float(max(1.2, dur)),
                                "above": True,
                                "offsetY": 0.20,
                                "style": {
                                    "content": "<強調關鍵詞>",
                                    "fontSize": 0.065,
                                    "fontWeight": 800,
                                    "color": "#FDE68A",
                                    "background": "#0F172ACC",
                                },
                            },
                        }
                    ],
                    "audio_tip": "可於此時間點插入短促提示音效（SFX）補足語調重音。",
                }
                fallback_edit = {
                    "strategy": "optional_broll_cutaway",
                    "note": "若創作者允許放寬 A-Roll 保留比例（rho_a），此區段亦可改切入 B-Roll。",
                }
            else:
                action_type = "visual_rhythm_punch_in"
                primary_edit = {
                    "strategy": "aroll_punch_in_preserve_ratio",
                    "concat_steps": [
                        {
                            "tool": "keyframe_set",
                            "args_template": {
                                "property": "scale",
                                "keyframes": punch_keyframes,
                                "note": "因 A-Roll 保留率上限（rho_a）未自動排入 B-Roll，改以局部縮放維持節奏。",
                            },
                        }
                    ],
                }
                fallback_edit = {
                    "strategy": "optional_broll_cutaway",
                    "note": "若創作者允許放寬 A-Roll 保留比例（rho_a），此區段亦可改切入 B-Roll。",
                }
            enhancements = ["維持人聲清晰，避免背景音效蓋過講解重點。"]
        else:
            # `feature_issue` with genuine local issues remaining
            min_local_z = min((float(it.get("z_score", 0.0)) for it in filtered_issues), default=0.0)
            priority = "medium" if (dur >= 2 or min_local_z <= -1.5) else "low"
            pip_options = None

            if has_30:
                action_type = "cognitive_load_callout"
                pip_options = _build_pip_options_bundle(float(s_t), float(e_t), dur)
                card_edit = {
                    "strategy": "keyword_callout_card",
                    "concat_steps": [
                        {
                            "tool": "title_add",
                            "args_template": {
                                "start": float(s_t),
                                "duration": float(dur),
                                "above": True,
                                "offsetY": -0.22,
                                "style": {
                                    "content": "<關鍵名詞／步驟重點摘要>",
                                    "fontSize": 0.058,
                                    "fontWeight": 700,
                                    "color": "#FFFFFF",
                                    "background": "#0F172ACC",
                                },
                            },
                        }
                    ],
                }
                if pip_mode in pip_options:
                    primary_edit = pip_options[pip_mode]
                    fallback_edit = card_edit
                else:
                    primary_edit = card_edit
                    fallback_edit = {
                        "strategy": "split_clip_and_transform",
                        "note": "亦可於起訖點執行 clips_split 後對中間段設定 clip_transform(scale=1.06)，或改採 pip_options。",
                    }
            elif has_29 and not has_vis and not has_qc:
                action_type = "audio_emphasis"
                primary_edit = {
                    "strategy": "keyword_pop_or_sfx",
                    "concat_steps": [
                        {
                            "tool": "title_add",
                            "args_template": {
                                "start": float(s_t),
                                "duration": float(max(1.2, dur)),
                                "above": True,
                                "offsetY": 0.20,
                                "style": {
                                    "content": "<重點詞彙>",
                                    "fontSize": 0.062,
                                    "fontWeight": 800,
                                    "color": "#FDE68A",
                                    "background": "#0F172ACC",
                                },
                            },
                        }
                    ],
                }
                fallback_edit = {
                    "strategy": "split_clip_and_transform",
                    "note": "亦可於起訖點執行 clips_split 後對中間段設定 clip_transform(scale=1.06)。",
                }
            elif has_vis:
                action_type = "local_color_grade"
                vis_local = [
                    {
                        "index": int(it.get("index", -1)),
                        "avg_z": float(it.get("z_score", -1.0)),
                    }
                    for it in filtered_issues
                    if int(it.get("index", -1)) in VISUAL_INDICES
                ]
                local_chain = _map_visual_deficits_to_concat_chain(vis_local)
                adj_params = next((c["params"] for c in local_chain if c["id"] == "concat.adjust"), {"exposure": 0.15})
                primary_edit = {
                    "strategy": "local_adjustment_layer",
                    "concat_steps": [
                        {
                            "tool": "effect_layer_add",
                            "args_template": {
                                "start": float(s_t),
                                "duration": float(dur),
                                "effectId": "concat.adjust",
                                "name": f"局部光影修正_{s_t}s_{e_t}s",
                            },
                            "follow_up": {
                                "tool": "clip_update",
                                "patch": {"videoEffects": [{"id": "concat.adjust", "params": adj_params}]},
                                "note": "effect_layer_add 建立時採預設值，必須接著用 clip_update 套用指定 params。",
                            },
                        }
                    ],
                }
                fallback_edit = {
                    "strategy": "split_clip_and_transform",
                    "note": "亦可於起訖點執行 clips_split 後對中間段設定 clip_transform(scale=1.06)。",
                }
            else:
                action_type = "visual_rhythm_punch_in"
                primary_edit = {
                    "strategy": "subtle_punch_in_zoom",
                    "concat_steps": [
                        {
                            "tool": "keyframe_set",
                            "args_template": {
                                "property": "scale",
                                "keyframes": [
                                    {"timeline_sec": float(s_t), "approx_at_if_full_clip": at_start, "value": 1.0},
                                    {"timeline_sec": round(s_t + min(0.35, dur * 0.25), 2), "approx_at_if_full_clip": at_in, "value": 1.06},
                                    {"timeline_sec": round(e_t - min(0.35, dur * 0.25), 2), "approx_at_if_full_clip": at_out, "value": 1.06},
                                    {"timeline_sec": float(e_t), "approx_at_if_full_clip": at_end, "value": 1.0},
                                ],
                                "note": "以微幅推鏡（1.00 -> 1.06）補充局部畫面動態感。",
                            },
                        }
                    ],
                }
                fallback_edit = {
                    "strategy": "split_clip_and_transform",
                    "note": "亦可於起訖點執行 clips_split 後對中間段設定 clip_transform(scale=1.06)。",
                }
            enhancements = []

        action_item = {
            "start_sec": float(s_t),
            "end_sec": float(e_t),
            "duration_sec": dur,
            "priority": priority,
            "action_type": action_type,
            "source_state": state,
            "composite_score_avg": round(float(seg.get("avg_composite_score", 0.0)), 4),
            "composite_score_min": round(float(seg.get("min_composite_score", 0.0)), 4),
            "broll_gain": round(float(seg.get("broll_gain", 0.0)), 4),
            "root_issues": root_issues,
            "facial_qc_summary": qc_summary,
            "primary_edit": primary_edit,
            "fallback_edit": fallback_edit,
            "optional_enhancements": enhancements,
        }
        if pip_options is not None:
            action_item["pip_options"] = pip_options
        raw_actions.append(action_item)

    # Sort chronologically and assign action IDs
    raw_actions.sort(key=lambda x: (x["start_sec"], x["end_sec"], 0 if x["priority"] == "high" else 1))
    timeline_actions: list[dict[str, Any]] = []
    for idx_a, act in enumerate(raw_actions, 1):
        ordered = {"action_id": f"act_{idx_a:02d}"}
        ordered.update(act)
        timeline_actions.append(ordered)

    # 4) Keep A-roll anchors & peak moments
    keep_anchors, top_peaks = _compute_aroll_anchors(sec_scores_raw, threshold, broll_intervals)

    # 5) Executive summary
    broll_count = sum(1 for a in timeline_actions if a["action_type"] == "broll_cutaway")
    broll_total_sec = int(sum(e - s for s, e in broll_intervals))
    actual_aroll_ratio = round((duration_sec - broll_total_sec) / max(1, duration_sec), 3)

    summary_parts = [
        f"Transformer 預測分級為 {predicted_tier}（Good 機率 {float(tier_probs.get('good', 0.0)) * 100:.1f}%）。"
    ]
    if video_effect_chain:
        summary_parts.append(f"偵測到 {len(global_visual_items)} 項全片性光影／色彩偏差，已整合為全片調色鏈（global_adjustments.video_grade）。")
    if audio_mastering_block["recommended"]:
        summary_parts.append("建議進行全片人聲響度與清晰度強化（global_adjustments.audio_mastering）。")
    if broll_count > 0:
        summary_parts.append(f"時間軸已規劃 {broll_count} 段優先 B-Roll 切鏡（共 {broll_total_sec}s），A-Roll 保留率 {actual_aroll_ratio * 100:.1f}%。")
    else:
        summary_parts.append("無須強制插入排程 B-Roll，請依 timeline_actions 處理局部節奏與字幕強化。")

    # Score stats for telemetry
    score_stats: dict[str, Any] = {}
    if sec_scores_raw:
        arr_s = np.array(sec_scores_raw, dtype=np.float32)
        score_stats = {
            "mean": round(float(arr_s.mean()), 4),
            "min": round(float(arr_s.min()), 4),
            "max": round(float(arr_s.max()), 4),
            "below_threshold_seconds": int(np.sum(arr_s < threshold)),
        }

    broll_sec_mask = [False] * duration_sec
    for s_t, e_t in broll_intervals:
        for t_i in range(max(0, s_t), min(duration_sec, e_t)):
            broll_sec_mask[t_i] = True

    return {
        "schema_version": "reels-concat-guide/1.1",
        "target_editor": "concat",
        "purpose": "以多模態 Transformer 診斷與 GOOD 基準 Z-score 結果作為 Concat AI 剪輯決策參考之一（須與實片畫面、口播文意及創作者美感合併考量）。",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_video": {
            "video_path": video_path_str,
            "duration_sec": duration_sec,
            "exact_duration_sec": video_metadata.get("exact_duration_sec"),
            "fps": video_metadata.get("fps"),
            "width": video_metadata.get("width"),
            "height": video_metadata.get("height"),
            "aspect_ratio": video_metadata.get("aspect_ratio"),
            "face_valid_ratio": face_cov_ratio,
        },
        "transformer_summary": {
            "model_name": "ReelsDiagnosticTransformer (33-dim multimodal)",
            "predicted_tier": predicted_tier,
            "tier_probabilities": {
                "bad": round(float(tier_probs.get("bad", 0.0)), 4),
                "neutral": round(float(tier_probs.get("neutral", 0.0)), 4),
                "good": round(float(tier_probs.get("good", 0.0)), 4),
            },
            "constraints": {
                "target_min_aroll_ratio": rho_a,
                "actual_aroll_ratio": actual_aroll_ratio,
                "broll_total_sec": broll_total_sec,
                "composite_threshold": threshold,
                "feature_z_threshold": feat_threshold,
                "global_promote_ratio": global_promote_ratio,
                "preferred_pip_mode": pip_mode,
            },
            "executive_summary": "".join(summary_parts),
        },
        "ai_editing_policy": {
            "role_of_this_guide": "本檔提供統計模型觀測到的畫質、微表情動態、人聲與認知負荷指標及最佳化切鏡排程，為 AI 剪輯參考訊號之一，而非強制覆寫腳本。",
            "recommended_workflow": [
                "1. 先呼叫 `timeline_read` 取得現有軌道（tracks）、主片 clipId、起始時間與長度，以及素材庫（media bin）。",
                "2. 若 `global_adjustments.video_grade.recommended` 或 `audio_mastering.recommended` 為 true，優先使用 `clip_update` 對主片套用保守全片調色與人聲響度基準。",
                "3. 依 `timeline_actions` 由高優先序（high -> medium -> low）與時間順序逐項檢查；優先處理 `hook_reinforcement` 與 `broll_cutaway`，並視構圖需求參考 `pip_layering_recipes` 與 `pip_options`（置於人像前、夾於人像與原背景間、或人像去背縮小置角落＋插圖當背景），同時保留 `keep_aroll_anchors` 區段。",
                "4. 若套用 `effect_layer_add`，務必接續對回傳的 `createdId` 呼叫 `clip_update` 寫入目標參數。",
                "5. 關鍵段落剪輯完成後呼叫 `preview_frame` 抽樣檢查人像去背邊緣、文字排版與色彩自然度，確認無誤再 `project_save`。",
            ],
            "concat_conventions": {
                "timeline_units": "start / duration / time 皆為時間軸秒數（seconds）",
                "keyframe_at_unit": "keyframe_set 的 `at` 為該 clip 自身長度的比例（0.0 ~ 1.0），換算公式：at = (timeline_sec - clip.start) / clip.duration",
                "text_offsetY_unit": "title_add 的 `offsetY` 為畫面高度比例，0 為正中、負數向上、正數向下（建議安全避開底部字幕區 0.30~0.42）",
                "temperature_direction": "concat.adjust 與 concat.white-balance 的 `temperature` 基準為 6500K；低於 6500K 偏暖、高於 6500K 偏冷",
                "effect_layer_note": "effect_layer_add 會以套件預設值建立圖層，自訂參數需用 clip_update 更新該圖層的 videoEffects / filters",
                "cutout_capability": {
                    "model": "rvm-mobilenetv3.onnx（Concat 內建 AI 人像前後景分離）",
                    "tool": "edit_apply",
                    "command_template": {
                        "op": "setClipCutout",
                        "clipId": "<clipId>",
                        "cutout": {"mode": "auto", "subject": "person", "feather": 0.01},
                    },
                    "related_tools": ["clip_frame (framing='fill'|'fit')", "clip_masks (rectangle/circle + roundness)", "clip_transform (scale, offsetX, offsetY)"],
                },
                "verified_effect_catalog": CONCAT_EFFECT_CATALOG,
            },
            "safety_guardrails": [
                "開場 0–2 秒優先保留講者臉部畫面，避免全螢幕 B-Roll 蓋過真人建立信任感；若需開場配圖，優先使用 sandwich_behind_person 將插圖夾於去背人像後方。",
                "調色與銳化建議循序微調，避免過曝、膚色過橘或銳化出現白邊。",
                "B-Roll／PiP／去背人像分身片段預設應 `muted: true`，僅保留底層連續 A-Roll 的主音軌以免雙重回音。",
            ],
        },
        "pip_layering_recipes": _build_pip_layering_recipes(),
        "global_adjustments": {
            "video_grade": video_grade_block,
            "audio_mastering": audio_mastering_block,
            "pacing_guidance": pacing_block,
            "non_post_fixable_notes": non_post_notes,
        },
        "timeline_actions": timeline_actions,
        "keep_aroll_anchors": keep_anchors,
        "top_peak_moments": top_peaks,
        "second_level_telemetry": {
            "score_stats": score_stats,
            "second_level_scores": [round(v, 4) for v in sec_scores_raw],
            "frame_risk_scores": [round(v, 4) for v in frame_risks_raw],
            "scheduled_broll_mask": broll_sec_mask,
        },
    }


# ==============================================================================
# 5. Standalone Converter & CLI
# ==============================================================================
def convert_diagnostic_json_to_concat_guide(
    diagnostic_json_path: Path | str,
    out_path: Path | str | None = None,
    global_promote_ratio: float = 0.70,
    pip_mode: str = "auto",
) -> Path:
    """Convert an existing `*_diagnostic.json` file into a `*_concat_guide.json` file."""
    in_path = Path(diagnostic_json_path)
    if not in_path.exists():
        raise FileNotFoundError(f"找不到診斷 JSON 檔案: {in_path}")

    with open(in_path, "r", encoding="utf-8") as f:
        diagnostic_report = json.load(f)

    if out_path is None:
        name = in_path.name
        if name.endswith("_diagnostic.json"):
            out_name = name[:-len("_diagnostic.json")] + "_concat_guide.json"
        else:
            out_name = f"{in_path.stem}_concat_guide.json"
        target_path = in_path.with_name(out_name)
    else:
        target_path = Path(out_path)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    video_meta = probe_video_metadata(diagnostic_report.get("video_path"))
    guide = build_concat_edit_guide(
        diagnostic_report=diagnostic_report,
        video_metadata=video_meta,
        face_valid_mask=None,
        z_mat=None,
        global_promote_ratio=global_promote_ratio,
        pip_mode=pip_mode,
    )

    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(guide, f, indent=2, ensure_ascii=False)

    return target_path


def main():
    parser = argparse.ArgumentParser(
        description="將 Reels 多模態診斷報告 (*_diagnostic.json) 轉換為 Concat AI 剪輯指引 JSON"
    )
    parser.add_argument("diagnostic_json", type=str, help="輸入的 *_diagnostic.json 路徑")
    parser.add_argument("--out", type=str, default=None, help="自訂輸出 *_concat_guide.json 路徑")
    parser.add_argument(
        "--global-promote-ratio",
        type=float,
        default=0.70,
        help="將全片性視覺/音訊瑕疵自動提升為全域調整的時長比例門檻 (預設 0.70)",
    )
    parser.add_argument(
        "--pip-mode",
        type=str,
        choices=list(VALID_PIP_MODES),
        default="auto",
        help="指定預設畫中畫與人像前後景分離模式 (預設 auto)",
    )
    args = parser.parse_args()

    out_file = convert_diagnostic_json_to_concat_guide(
        diagnostic_json_path=args.diagnostic_json,
        out_path=args.out,
        global_promote_ratio=args.global_promote_ratio,
        pip_mode=args.pip_mode,
    )
    with open(out_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    ga = data["global_adjustments"]
    print("=" * 80)
    print(f"[+] Concat AI 剪輯指引已產生: {out_file}")
    print(f"    預測分級: {data['transformer_summary']['predicted_tier']} | PiP 模式: {args.pip_mode}")
    print(
        f"    全域調色: {'建議' if ga['video_grade']['recommended'] else '略過'} | "
        f"全片音訊: {'建議' if ga['audio_mastering']['recommended'] else '略過'} | "
        f"時間軸動作數: {len(data['timeline_actions'])} | "
        f"保留 A-Roll 亮點段: {len(data['keep_aroll_anchors'])}"
    )
    print("=" * 80)


if __name__ == "__main__":
    main()
