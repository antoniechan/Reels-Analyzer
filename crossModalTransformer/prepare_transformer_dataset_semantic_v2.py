#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Non-Destructive Semantic v2 Multimodal Dataset Builder for Transformer
----------------------------------------------------------------------
Reads the existing `transformer_multimodal_dataset_all_features.pt` (preserving exact
3,000-video order for apples-to-apples splits) and merges upgraded Semantic v2 per-second
and video-level features from `D:\\NewReels\\*\\*_audio_saliency.json` and `*_semantic.json`
in strict READ-ONLY mode.

Outputs to `crossModalTransformer/semantic_v2_experiments/transformer_multimodal_dataset_semantic_v2.pt`:
  - `time_series` (T, 33): [vis_8, qc_20, aud_5_v2] (drop-in Semantic v2 upgrade)
  - `time_series_41d` (T, 41): [vis_8, qc_20, aud_13_v2] (with 8 extra Semantic v2 channels)
  - `global_semantic_29d` (29,): 29D video-level Semantic v2 summary features
  - `global_derived_features` (143,): leak-free within-video temporal & cross-modal summary stats
"""

import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_REELS_CLASS_JSON, NEW_REELS_DIR, TRANSFORMER_DIR

BASE_PT_PATH = Path(TRANSFORMER_DIR) / "transformer_engine_all_features" / "transformer_multimodal_dataset_all_features.pt"
OUTPUT_DIR = Path(TRANSFORMER_DIR) / "semantic_v2_experiments"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PT_PATH = OUTPUT_DIR / "transformer_multimodal_dataset_semantic_v2.pt"

VIS_8_COLS = [f"vis_dim_{i}" for i in range(8)]
ROI_NAMES = ["brow_forehead", "eyes_duchenne", "nasolabial_shear", "mouth_zygomaticus", "global_face"]
ROI_STAT_SUFFIXES = ["mu_mean", "mu_p90", "dt_mean", "dt_p90"]
ROI_20_COLS = [f"{r}_{s}" for r in ROI_NAMES for s in ROI_STAT_SUFFIXES]

AUD_5_V2_KEYS = [
    "engagement_score",
    "acoustic_score",
    "semantic_score",
    "saliency_grad_mean",
    "char_density",
]

AUD_8_SEM_V2_KEYS = [
    "centered_semantic_drift",
    "centered_topic_coherence",
    "cognitive_load_proxy",
    "rhetorical_engagement_signal",
    "numerical_evidence_signal",
    "lecture_filler_penalty",
    "is_silence",
    "is_semantic_peak",
]

AUD_13_V2_KEYS = AUD_5_V2_KEYS + AUD_8_SEM_V2_KEYS

SEMANTIC_29D_KEYS = [
    "mean_abs_semantic_density",
    "std_abs_semantic_density",
    "max_abs_semantic_density",
    "hook_5s_abs_semantic_density",
    "mean_centered_drift",
    "std_centered_drift",
    "mean_centered_coherence",
    "hook_to_body_novelty",
    "abs_semantic_peak_rate",
    "mean_cognitive_load_proxy",
    "silence_ratio",
    "speech_rate_tps",
    "speech_rate_cv",
    "first_speech_sec",
    "lexical_diversity_bigram",
    "action_lecture_density",
    "filler_density",
    "cta_density",
    "tail_has_cta",
    "question_density",
    "second_person_density",
    "numerical_evidence_density",
    "evidence_authority_density",
    "list_structure_count",
    "myth_neg_density",
    "pain_density",
    "hook_5s_has_number",
    "hook_5s_has_second_person",
    "hook_5s_strength_score",
]


def safe_float(val, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or len(b) < 3:
        return 0.0
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < 1e-6 or sb < 1e-6:
        return 0.0
    c = float(np.corrcoef(a, b)[0, 1])
    return c if math.isfinite(c) else 0.0


def build_json_indices(reels_dir: Path, class_json_path: Path):
    """Read-only index of *_audio_saliency.json and *_semantic.json under NEW_REELS_DIR."""
    audio_idx = {}
    sem_idx = {}
    for dirpath, dirs, filenames in os.walk(reels_dir):
        dirs[:] = [d for d in dirs if not d.startswith("_quarantined")]
        acc = os.path.basename(dirpath).lower().strip()
        if not acc:
            continue
        for fname in filenames:
            flow = fname.lower()
            full_p = Path(dirpath) / fname
            if flow.endswith("_audio_saliency.json"):
                audio_idx[(acc, flow[:-20])] = full_p
            elif flow.endswith("_semantic.json"):
                sem_idx[(acc, flow[:-14])] = full_p

    stem_map = {}
    if class_json_path.exists():
        cdata = json.loads(class_json_path.read_text(encoding="utf-8"))
        videos = cdata.get("videos", cdata) if isinstance(cdata, dict) else cdata
        for item in videos:
            if not isinstance(item, dict):
                continue
            acc = str(item.get("account_id", "")).lower().strip()
            vid = str(item.get("video_id", "")).lower().strip()
            loc = str(item.get("local_index_name", "")).lower().strip()
            if acc and vid and loc:
                stem_map[(acc, vid)] = loc

    return audio_idx, sem_idx, stem_map


def read_json_safe(path: Path, max_retries: int = 4) -> dict | None:
    if path is None or not path.exists():
        return None
    for attempt in range(1, max_retries + 1):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, PermissionError):
            if attempt == max_retries:
                return None
            time.sleep(0.4 * attempt)
        except Exception:
            return None
    return None


def extract_aud_13_and_sem_29(audio_path: Path | None, sem_path: Path | None, target_t: int):
    """Align per-second 13D audio/semantic sequence to target_t and extract 29D summary + num_clauses."""
    aud_13 = np.zeros((target_t, len(AUD_13_V2_KEYS)), dtype=np.float32)
    sem_29_dict = {}
    num_clauses = 0.0

    adata = read_json_safe(audio_path) if audio_path is not None else None
    if adata is not None:
        sbs = adata.get("second_by_second_metrics", [])
        for idx, row in enumerate(sbs):
            sec = int(round(safe_float(row.get("second", idx), float(idx))))
            if 0 <= sec < target_t:
                for k_i, k_name in enumerate(AUD_13_V2_KEYS):
                    aud_13[sec, k_i] = safe_float(row.get(k_name, 0.0), 0.0)
        # Fill any trailing seconds up to target_t if sbs was slightly shorter
        if 0 < len(sbs) < target_t:
            last_sec = min(target_t - 1, max(0, int(round(safe_float(sbs[-1].get("second", len(sbs) - 1))))))
            if last_sec < target_t - 1:
                aud_13[last_sec + 1 : target_t] = aud_13[last_sec]

        sm = adata.get("summary_metrics", {})
        if isinstance(sm.get("semantic_summary_features"), dict):
            sem_29_dict = sm["semantic_summary_features"]

    sdata = read_json_safe(sem_path) if sem_path is not None else None
    if sdata is not None:
        num_clauses = safe_float(sdata.get("num_clauses", 0.0), 0.0)
        if not sem_29_dict and isinstance(sdata.get("summary_features"), dict):
            sem_29_dict = sdata["summary_features"]

    sem_29 = np.array([safe_float(sem_29_dict.get(k, 0.0), 0.0) for k in SEMANTIC_29D_KEYS], dtype=np.float32)
    aud_13 = np.nan_to_num(aud_13, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    sem_29 = np.nan_to_num(sem_29, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return aud_13, sem_29, num_clauses


def summarize_channel(series: np.ndarray) -> list[float]:
    if len(series) == 0:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    mean_v = float(np.mean(series))
    std_v = float(np.std(series)) if len(series) > 1 else 0.0
    iqr_v = float(np.percentile(series, 90) - np.percentile(series, 10)) if len(series) > 1 else 0.0
    hook_k = min(5, len(series))
    hook_v = float(np.mean(series[:hook_k]))
    tail_v = float(np.mean(series[-hook_k:]))
    hook_minus_body = float(hook_v - np.mean(series[hook_k:])) if len(series) > hook_k else 0.0
    return [mean_v, std_v, iqr_v, hook_v, tail_v, hook_minus_body]


def compute_derived_global_features(
    vis_8: np.ndarray,
    qc_20: np.ndarray,
    aud_13: np.ndarray,
    face_mask: np.ndarray,
    duration: int,
    num_clauses: float,
):
    """Compute strictly per-video leak-free temporal & cross-modal summary vector."""
    vals = []
    names = []

    # 1. Structural (4)
    face_ratio = float(np.mean(face_mask)) if len(face_mask) > 0 else 0.0
    clauses_per_min = float(num_clauses / max(duration / 60.0, 0.05))
    struct_pairs = [
        ("log1p_duration", math.log1p(max(0, duration))),
        ("face_valid_ratio", face_ratio),
        ("log1p_num_clauses", math.log1p(max(0.0, num_clauses))),
        ("clauses_per_min", clauses_per_min),
    ]
    for n, v in struct_pairs:
        names.append(n)
        vals.append(v)

    stat_labels = ["mean", "std", "p90_p10", "hook5", "tail5", "hook_minus_body"]

    # 2. Visual 8 channels (48)
    for i in range(8):
        feats = summarize_channel(vis_8[:, i])
        for sl, fv in zip(stat_labels, feats):
            names.append(f"vis_{i}_{sl}")
            vals.append(fv)

    # 3. Key QC 4 channels over valid face frames (24)
    qc_targets = [
        ("qc_brow_mu_mean", 0),
        ("qc_eyes_mu_p90", 5),
        ("qc_mouth_mu_mean", 12),
        ("qc_global_dt_mean", 18),
    ]
    valid_idx = np.where(face_mask > 0.5)[0]
    for qname, qcol in qc_targets:
        series = qc_20[valid_idx, qcol] if len(valid_idx) > 0 else np.array([], dtype=np.float32)
        feats = summarize_channel(series)
        for sl, fv in zip(stat_labels, feats):
            names.append(f"{qname}_{sl}")
            vals.append(fv)

    # 4. Core Audio/Semantic 10 channels (60)
    aud_targets = list(range(10))  # 0..4 (A5) + 5..9 (drift, coherence, cog_load, rhet, num_evid)
    for acol in aud_targets:
        aname = AUD_13_V2_KEYS[acol]
        feats = summarize_channel(aud_13[:, acol])
        for sl, fv in zip(stat_labels, feats):
            names.append(f"aud_{aname}_{sl}")
            vals.append(fv)

    # 5. Cross-modal synchronization correlations (7)
    if len(valid_idx) >= 3:
        c_ac_qc = safe_pearson(aud_13[valid_idx, 1], qc_20[valid_idx, 18])
        c_eng_mouth = safe_pearson(aud_13[valid_idx, 0], qc_20[valid_idx, 12])
        c_sem_eyes = safe_pearson(aud_13[valid_idx, 2], qc_20[valid_idx, 5])
        c_grad_qc = safe_pearson(aud_13[valid_idx, 3], qc_20[valid_idx, 18])
    else:
        c_ac_qc = c_eng_mouth = c_sem_eyes = c_grad_qc = 0.0

    c_eng_vis0 = safe_pearson(aud_13[:, 0], vis_8[:, 0])
    c_ac_vis2 = safe_pearson(aud_13[:, 1], vis_8[:, 2])
    c_sem_ac = safe_pearson(aud_13[:, 2], aud_13[:, 1])

    corr_pairs = [
        ("corr_acoustic_qc_global_dt", c_ac_qc),
        ("corr_engagement_qc_mouth_mu", c_eng_mouth),
        ("corr_semantic_qc_eyes_mu_p90", c_sem_eyes),
        ("corr_grad_qc_global_dt", c_grad_qc),
        ("corr_engagement_vis_colorfulness", c_eng_vis0),
        ("corr_acoustic_vis_face_contrast", c_ac_vis2),
        ("corr_semantic_acoustic", c_sem_ac),
    ]
    for n, v in corr_pairs:
        names.append(n)
        vals.append(v)

    arr = np.nan_to_num(np.array(vals, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return arr, names


def main():
    print("=" * 92)
    print("【Non-Destructive Semantic v2 Multimodal Dataset Builder】")
    print("=" * 92)

    if not BASE_PT_PATH.exists():
        raise FileNotFoundError(f"Base dataset not found: {BASE_PT_PATH}")

    base_records = torch.load(BASE_PT_PATH, map_location="cpu", weights_only=False)
    print(f"[*] Loaded baseline dataset: {len(base_records)} videos from {BASE_PT_PATH}")

    audio_idx, sem_idx, stem_map = build_json_indices(Path(NEW_REELS_DIR), Path(DEFAULT_REELS_CLASS_JSON))
    print(f"[*] Indexed read-only files in {NEW_REELS_DIR}: audio_saliency={len(audio_idx)}, semantic={len(sem_idx)}")

    upgraded_records = []
    matched_audio = 0
    matched_sem = 0
    derived_names_ref = None
    feature_names_33d = VIS_8_COLS + ROI_20_COLS + AUD_5_V2_KEYS
    feature_names_41d = VIS_8_COLS + ROI_20_COLS + AUD_13_V2_KEYS

    def _upgrade_one(pair):
        idx, rec = pair
        acc = str(rec["account_id"]).lower().strip()
        vid = str(rec["video_id"]).lower().strip()
        loc = stem_map.get((acc, vid), "")
        cands = [s for s in (vid, loc) if s]

        a_path = next((audio_idx.get((acc, s)) for s in cands if audio_idx.get((acc, s))), None)
        s_path = next((sem_idx.get((acc, s)) for s in cands if sem_idx.get((acc, s))), None)

        ts_old = rec["time_series"].numpy().astype(np.float32)
        T = int(ts_old.shape[0])
        vis_8 = ts_old[:, :8]
        qc_20 = ts_old[:, 8:28]

        aud_13, sem_29, num_clauses = extract_aud_13_and_sem_29(a_path, s_path, target_t=T)
        ts_33_v2 = np.hstack([vis_8, qc_20, aud_13[:, :5]]).astype(np.float32)
        ts_41_v2 = np.hstack([vis_8, qc_20, aud_13]).astype(np.float32)

        fmask = rec.get("face_valid_mask")
        if fmask is not None and len(fmask) >= T:
            face_mask_np = fmask[:T].numpy().astype(np.float32)
        else:
            face_mask_np = np.ones(T, dtype=np.float32)

        derived_arr, derived_names = compute_derived_global_features(
            vis_8=vis_8,
            qc_20=qc_20,
            aud_13=aud_13,
            face_mask=face_mask_np,
            duration=T,
            num_clauses=num_clauses,
        )

        new_rec = {
            "account_id": rec["account_id"],
            "video_id": rec["video_id"],
            "tier_label": int(rec["tier_label"]),
            "quality_score": float(rec.get("quality_score", 50.0)),
            "duration": T,
            "face_valid_mask": rec["face_valid_mask"],
            "time_series": torch.tensor(ts_33_v2, dtype=torch.float32),
            "time_series_41d": torch.tensor(ts_41_v2, dtype=torch.float32),
            "global_semantic_29d": torch.tensor(sem_29, dtype=torch.float32),
            "global_derived_features": torch.tensor(derived_arr, dtype=torch.float32),
            "semantic_29d_names": SEMANTIC_29D_KEYS,
            "derived_feature_names": derived_names,
            "feature_names": feature_names_33d,
            "feature_names_41d": feature_names_41d,
            "modality_dims": {"vis_dim": 8, "geom_dim": 20, "aud_dim": 5},
            "modality_dims_41d": {"vis_dim": 8, "geom_dim": 20, "aud_dim": 13},
        }
        return idx, new_rec, (a_path is not None), (s_path is not None), derived_names

    print("[*] Upgrading records via 8-thread parallel I/O...", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for fut in as_completed([ex.submit(_upgrade_one, pair) for pair in enumerate(base_records)]):
            results.append(fut.result())
    results.sort(key=lambda x: x[0])

    for _idx, new_rec, has_a, has_s, d_names in results:
        if has_a:
            matched_audio += 1
        if has_s:
            matched_sem += 1
        if derived_names_ref is None:
            derived_names_ref = d_names
        upgraded_records.append(new_rec)

    # Sanity verification
    non_finite_count = 0
    vis_qc_max_diff = 0.0
    aud_changed_count = 0
    for old_r, new_r in zip(base_records, upgraded_records):
        for k in ("time_series", "time_series_41d", "global_semantic_29d", "global_derived_features"):
            if not torch.isfinite(new_r[k]).all():
                non_finite_count += 1
        diff_vq = float((old_r["time_series"][:, :28] - new_r["time_series"][:, :28]).abs().max().item())
        vis_qc_max_diff = max(vis_qc_max_diff, diff_vq)
        if float((old_r["time_series"][:, 28:33] - new_r["time_series"][:, 28:33]).abs().max().item()) > 1e-6:
            aud_changed_count += 1

    torch.save(upgraded_records, OUTPUT_PT_PATH)
    size_mb = OUTPUT_PT_PATH.stat().st_size / (1024 * 1024)

    print(f"[*] Matched audio_saliency: {matched_audio}/{len(upgraded_records)} | semantic: {matched_sem}/{len(upgraded_records)}")
    print(f"[*] Non-finite tensors: {non_finite_count} | Vis+QC max diff vs v1: {vis_qc_max_diff:.6f} | Aud changed videos: {aud_changed_count}/{len(upgraded_records)}")
    print(f"[*] Dimensions -> 33D seq, 41D seq, 29D semantic summary, {len(derived_names_ref)}D derived summary")
    print(f"[+] Saved Semantic v2 dataset to: {OUTPUT_PT_PATH} ({size_mb:.2f} MB)")
    print("=" * 92)


if __name__ == "__main__":
    main()
