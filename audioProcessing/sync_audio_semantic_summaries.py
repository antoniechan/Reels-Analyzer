#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fast Parallel Audio & Semantic Summary Sync (3,369 Videos)
----------------------------------------------------------
Reads existing `*_semantic.json` and `*_audio_saliency.json` under `NEW_REELS_DIR`
(without re-running BGE-M3) plus `DEFAULT_REELS_CLASS_JSON`, and rebuilds:
  1. `audioProcessing/semantic_features_summary.csv` (34 columns)
  2. `audioProcessing/dual_stream_audio_saliency_all_records.json`
"""

import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import AUDIO_PROC_DIR, DEFAULT_REELS_CLASS_JSON, NEW_REELS_DIR

SEM_COLUMNS = [
    "folder",
    "stem",
    "record_id",
    "duration_sec",
    "num_clauses",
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

SCALAR_SM_KEYS = (
    "mean_engagement_score",
    "std_engagement_score",
    "mean_acoustic_score",
    "mean_semantic_score",
    "max_engagement_score",
    "min_engagement_score",
    "hook_first_5s_score",
    "top_peak_seconds",
    "mean_saliency_gradient",
    "max_saliency_gradient",
)


def read_json_safe(path: Path, max_retries: int = 4) -> dict | None:
    if not path.exists():
        return None
    for attempt in range(1, max_retries + 1):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, PermissionError):
            if attempt == max_retries:
                return None
            time.sleep(0.4 * attempt)
        except Exception:
            return None
    return None


def compute_tier_stats(videos_list: list) -> dict:
    tiers = ["good", "neutral", "bad", "unclassified"]
    metrics = [
        "mean_engagement_score",
        "hook_first_5s_score",
        "mean_acoustic_score",
        "mean_semantic_score",
        "max_engagement_score",
        "std_engagement_score",
        "mean_saliency_gradient",
    ]
    report = {}
    for t in tiers:
        sub = [x for x in videos_list if str(x.get("video_classification", "unclassified")).lower() == t]
        if not sub:
            continue
        report[t] = {"video_count": len(sub), "metrics": {}}
        for m in metrics:
            vals = np.array([float(x[m]) for x in sub if x.get(m) is not None], dtype=np.float64)
            if len(vals) > 0:
                report[t]["metrics"][m] = {
                    "mean": round(float(np.mean(vals)), 6),
                    "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 6),
                    "min": round(float(np.min(vals)), 6),
                    "max": round(float(np.max(vals)), 6),
                }
    return report


def process_one(idx: int, v_info: dict, reels_dir: Path):
    acc = str(v_info.get("account_id", "")).strip()
    vid = str(v_info.get("video_id", "")).strip()
    loc = str(v_info.get("local_index_name", "")).strip()
    stem = loc if (loc and (reels_dir / acc / f"{loc}_audio_saliency.json").exists()) else vid

    acc_dir = reels_dir / acc
    sem_path = acc_dir / f"{stem}_semantic.json"
    aud_path = acc_dir / f"{stem}_audio_saliency.json"

    sem_doc = read_json_safe(sem_path)
    aud_doc = read_json_safe(aud_path)

    sem_row = None
    if sem_doc is not None:
        sf = sem_doc.get("summary_features") or {}
        sem_row = {
            "folder": acc,
            "stem": stem,
            "record_id": str(sem_doc.get("record_id") or f"{acc}_{stem}"),
            "duration_sec": sem_doc.get("duration_sec", 0.0),
            "num_clauses": sem_doc.get("num_clauses", 0),
        }
        for col in SEM_COLUMNS[5:]:
            sem_row[col] = sf.get(col, 0.0)

    aud_rec = None
    if aud_doc is not None:
        sm = aud_doc.get("summary_metrics") or {}
        aud_rec = {
            "video_id": vid,
            "account_id": acc,
            "video_classification": v_info.get("video_classification", "unclassified"),
            "video_quality_score": v_info.get("video_quality_score"),
            "shares": v_info.get("shares"),
            "VFR": v_info.get("VFR"),
            "ERV": v_info.get("ERV"),
            "CLR": v_info.get("CLR"),
            "SRV": v_info.get("SRV"),
            "SLR": v_info.get("SLR"),
            "duration_seconds": aud_doc.get("duration_seconds"),
        }
        for k in SCALAR_SM_KEYS:
            if k in sm:
                aud_rec[k] = sm.get(k)
        aud_rec["semantic_engine"] = sm.get("semantic_engine", "")
        sem_sf = sm.get("semantic_summary_features")
        if not isinstance(sem_sf, dict) and sem_doc is not None:
            sem_sf = sem_doc.get("summary_features")
        if isinstance(sem_sf, dict):
            for sk, sv in sem_sf.items():
                if isinstance(sv, (int, float)):
                    aud_rec[f"sem_{sk}"] = sv

    return idx, sem_row, aud_rec, (acc, stem)


def main():
    t0 = time.time()
    reels_dir = Path(NEW_REELS_DIR)
    cdata = json.loads(Path(DEFAULT_REELS_CLASS_JSON).read_text(encoding="utf-8"))
    videos = cdata.get("videos", cdata) if isinstance(cdata, dict) else cdata
    total = len(videos)
    print(f"[*] Syncing audio & semantic summaries for {total} videos from {reels_dir} (8 threads)...", flush=True)

    results = []
    missing_sem = []
    missing_aud = []
    done = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(process_one, idx, v, reels_dir) for idx, v in enumerate(videos)]
        for fut in as_completed(futs):
            idx, sem_row, aud_rec, key = fut.result()
            results.append((idx, sem_row, aud_rec, key))
            if sem_row is None:
                missing_sem.append(key)
            if aud_rec is None:
                missing_aud.append(key)
            done += 1
            if done % 500 == 0 or done == total:
                print(f"  progress: [{done}/{total}] ({time.time() - t0:.1f}s) | miss_sem={len(missing_sem)}, miss_aud={len(missing_aud)}", flush=True)

    results.sort(key=lambda x: x[0])
    sem_rows = [r[1] for r in results if r[1] is not None]
    aud_recs = [r[2] for r in results if r[2] is not None]

    sem_csv = Path(AUDIO_PROC_DIR) / "semantic_features_summary.csv"
    with open(sem_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SEM_COLUMNS)
        writer.writeheader()
        writer.writerows(sem_rows)

    all_json = Path(AUDIO_PROC_DIR) / "dual_stream_audio_saliency_all_records.json"
    master = {
        "transcript_source_dir": str(reels_dir),
        "classification_source": str(DEFAULT_REELS_CLASS_JSON),
        "total_matched": len(aud_recs),
        "newly_processed": len(aud_recs),
        "skipped_existing": 0,
        "failed_count": len(missing_aud),
        "tier_group_statistics": compute_tier_stats(aud_recs),
        "failed_files": [f"{a}/{s}" for a, s in missing_aud],
        "videos": aud_recs,
    }
    all_json.write_text(json.dumps(master, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[+] Wrote {sem_csv}: {len(sem_rows)} rows x {len(SEM_COLUMNS)} cols (missing={len(missing_sem)})")
    print(f"[+] Wrote {all_json}: {len(aud_recs)} videos (missing={len(missing_aud)})")
    print(f"[+] Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
