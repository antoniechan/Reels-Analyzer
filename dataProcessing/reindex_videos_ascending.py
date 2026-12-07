#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chronological Ascending Re-Index Migration Tool (174 Accounts, 3,000 Videos)
----------------------------------------------------------------------------
Safely renames and re-orders ALL existing video bundles from descending
chronological order (`video_001` = newest) to ascending chronological order
(`video_001` = oldest, `video_N` = newest), synchronizing:
  1. `D:\\NewReels\\<acc>\\video_XXX*` (all 9 suffixes + internal per-video JSON headers)
  2. `D:\\reelsData\\<acc>.json` and `reelsData\\<acc>.json`
  3. 3 master JSONs (`reels_classification_summary.json`,
     `dual_stream_audio_saliency_all_records.json`,
     `multimodal_transformer_dataset_manifest.json`)
  4. 9 downstream CSVs (preserving string formatting via `dtype=str`)
  5. 3 PyTorch `.pt` datasets (preserving exact sample order)

Usage:
  uv run --no-sync python dataProcessing/reindex_videos_ascending.py --dry-run
  uv run --no-sync python dataProcessing/reindex_videos_ascending.py --execute
  uv run --no-sync python dataProcessing/reindex_videos_ascending.py --verify-only
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    AUDIO_PROC_DIR,
    CROSS_MODAL_PROC_DIR,
    DATA_PROC_DIR,
    DEFAULT_REELS_CLASS_JSON,
    NEW_REELS_DATA_DIR,
    NEW_REELS_DIR,
    REELS_DATA_DIR,
    TRANSFORMER_DIR,
    VIDEO_PROC_DIR,
)

MAPPING_LOG_PATH = Path(DATA_PROC_DIR) / "video_reindex_mapping.json"

PER_VIDEO_JSON_SUFFIXES = (
    "_audio_saliency.json",
    "_color_lighting.json",
    "_face_aligned.json",
    "_qc.json",
    "_semantic.json",
    "_transcript.json",
)

HEADER_STOP_MARKERS = (
    b'"transcript":',
    b'"consecutive_qc_metrics":',
    b'"landmarks":',
    b'"per_second_scores":',
    b'"second_level_time_series":',
    b'"summary_features":',
    b'"video_classification_info":',
    b'"whole_video_summary":',
    b'"topology":',
)

STEM_FILE_RE = re.compile(r"^(video_\d+)(.*)$")


def atomic_write_text(path: Path, text: str):
    tmp = path.with_name(f"{path.name}.__tmp__")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, data):
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2))


def atomic_save_torch(path: Path, obj):
    tmp = path.with_name(f"{path.name}.__tmp__")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def extract_old_stem(rec: dict) -> str:
    lv = str(rec.get("local_video_file") or "").strip()
    if lv:
        return Path(lv).stem
    return str(rec.get("video_id") or "").strip()


def sort_key_asc(rec: dict):
    return (
        str(rec.get("timestamp") or ""),
        str(rec.get("id") or ""),
        str(rec.get("shortCode") or ""),
    )


def compute_migration_plan():
    ext_dir = Path(NEW_REELS_DATA_DIR)
    loc_dir = Path(REELS_DATA_DIR)
    reels_dir = Path(NEW_REELS_DIR)

    if not ext_dir.exists():
        raise FileNotFoundError(f"External reelsData directory missing: {ext_dir}")
    if not reels_dir.exists():
        raise FileNotFoundError(f"External NewReels directory missing: {reels_dir}")

    ext_jsons = sorted(ext_dir.glob("*.json"))
    loc_jsons = sorted(loc_dir.glob("*.json")) if loc_dir.exists() else []
    ext_names = [p.stem for p in ext_jsons]
    loc_names = [p.stem for p in loc_jsons]
    if ext_names != loc_names:
        raise RuntimeError(
            f"Account mismatch between {ext_dir} ({len(ext_names)}) and {loc_dir} ({len(loc_names)})"
        )

    plan_accounts = []
    lookup = {}
    total_videos = 0
    changed_videos = 0
    changed_accounts = 0

    for p_ext in ext_jsons:
        acc = p_ext.stem
        p_loc = loc_dir / f"{acc}.json"
        d_ext = json.loads(p_ext.read_text(encoding="utf-8"))
        d_loc = json.loads(p_loc.read_text(encoding="utf-8"))
        if len(d_ext) != len(d_loc):
            raise RuntimeError(f"Record count mismatch in {acc}: ext={len(d_ext)} vs loc={len(d_loc)}")

        acc_dir = reels_dir / acc
        if not acc_dir.exists():
            raise FileNotFoundError(f"Missing media directory: {acc_dir}")

        # Check leftover tmp files or invalid stems
        disk_mp4_stems = set()
        disk_all_stems = set()
        for f in acc_dir.iterdir():
            if not f.is_file():
                continue
            if f.name.startswith("__reindex_tmp__"):
                raise RuntimeError(f"Leftover temp file detected in {acc_dir}: {f.name}")
            m = STEM_FILE_RE.match(f.name)
            if not m:
                raise RuntimeError(f"Unexpected non-video file in {acc_dir}: {f.name}")
            disk_all_stems.add(m.group(1))
            if m.group(2) == ".mp4":
                disk_mp4_stems.add(m.group(1))

        old_stems = []
        for rec in d_ext:
            ts = str(rec.get("timestamp") or "").strip()
            if not ts:
                raise RuntimeError(f"Missing timestamp in {acc}.json record id={rec.get('id')}")
            st = extract_old_stem(rec)
            if not st or len(st) != 9 or not st.startswith("video_"):
                raise RuntimeError(f"Unexpected stem '{st}' in {acc}.json")
            old_stems.append(st)

        if len(set(old_stems)) != len(old_stems):
            raise RuntimeError(f"Duplicate stems in {acc}.json")
        if set(old_stems) != disk_mp4_stems or set(old_stems) != disk_all_stems:
            raise RuntimeError(
                f"Disk vs JSON stem mismatch in {acc}: json={len(old_stems)}, mp4={len(disk_mp4_stems)}, all={len(disk_all_stems)}"
            )

        sorted_recs = sorted(d_ext, key=sort_key_asc)
        mappings = []
        acc_has_change = False
        for idx, rec in enumerate(sorted_recs, 1):
            old_stem = extract_old_stem(rec)
            new_stem = f"video_{idx:03d}"
            if len(new_stem) != 9:
                raise RuntimeError(f"Generated stem length != 9 for {acc}: {new_stem}")
            if old_stem != new_stem:
                acc_has_change = True
                changed_videos += 1
            lookup[(acc.lower(), old_stem.lower())] = new_stem
            mappings.append(
                {
                    "old_stem": old_stem,
                    "new_stem": new_stem,
                    "id": str(rec.get("id") or ""),
                    "shortCode": str(rec.get("shortCode") or ""),
                    "timestamp": str(rec.get("timestamp") or ""),
                }
            )

        # Also flag account change if record order in JSON wasn't ascending
        if [extract_old_stem(r) for r in d_ext] != [m["new_stem"] for m in mappings]:
            acc_has_change = True
        if acc_has_change:
            changed_accounts += 1

        total_videos += len(sorted_recs)
        plan_accounts.append(
            {
                "account_id": acc,
                "acc_dir": acc_dir,
                "p_ext": p_ext,
                "p_loc": p_loc,
                "sorted_recs": sorted_recs,
                "mappings": mappings,
                "has_change": acc_has_change,
            }
        )

    return {
        "accounts": plan_accounts,
        "lookup": lookup,
        "total_accounts": len(plan_accounts),
        "total_videos": total_videos,
        "changed_accounts": changed_accounts,
        "changed_videos": changed_videos,
    }


def patch_per_video_json_header(file_path: Path, old_stem: str, new_stem: str):
    """Fast O(1) in-place ASCII header byte patch (never rewrites 15MB QC arrays)."""
    old_b = old_stem.encode("ascii")
    new_b = new_stem.encode("ascii")

    if len(old_b) == len(new_b):
        with open(file_path, "r+b") as f:
            head = f.read(1024)
            limit = len(head)
            for marker in HEADER_STOP_MARKERS:
                pos = head.find(marker)
                if pos != -1 and pos < limit:
                    limit = pos
            header_slice = head[:limit]
            if old_b in header_slice:
                new_header_slice = header_slice.replace(old_b, new_b)
                if len(new_header_slice) == len(header_slice):
                    f.seek(0)
                    f.write(new_header_slice)
                    return

    # Fallback: full JSON update
    data = json.loads(file_path.read_text(encoding="utf-8"))
    if data.get("video_id") == old_stem:
        data["video_id"] = new_stem
    for k in ("audio_path", "local_audio_file", "video_name", "video_path", "source_file", "audio_file"):
        val = data.get(k)
        if isinstance(val, str) and old_stem in val:
            # Replace only basename stem
            data[k] = val.replace(old_stem, new_stem)
    atomic_write_json(file_path, data)


def rename_account_media(acc_entry: dict) -> int:
    acc_dir: Path = acc_entry["acc_dir"]
    old_to_new = {m["old_stem"]: m["new_stem"] for m in acc_entry["mappings"]}
    if all(k == v for k, v in old_to_new.items()):
        return 0

    files_to_move = []
    for f in sorted(acc_dir.iterdir()):
        if not f.is_file():
            continue
        m = STEM_FILE_RE.match(f.name)
        if not m:
            continue
        old_stem, suffix = m.group(1), m.group(2)
        new_stem = old_to_new[old_stem]
        files_to_move.append((f, old_stem, new_stem, suffix))

    # Phase 1: old -> __reindex_tmp__new
    tmp_records = []
    for f, old_stem, new_stem, suffix in files_to_move:
        tmp_path = acc_dir / f"__reindex_tmp__{new_stem}{suffix}"
        if tmp_path.exists():
            raise RuntimeError(f"Temp collision: {tmp_path}")
        os.rename(f, tmp_path)
        tmp_records.append((tmp_path, old_stem, new_stem, suffix))

    # Phase 2: __reindex_tmp__new -> new
    final_records = []
    for tmp_path, old_stem, new_stem, suffix in tmp_records:
        final_path = acc_dir / f"{new_stem}{suffix}"
        if final_path.exists():
            raise RuntimeError(f"Final collision: {final_path}")
        os.rename(tmp_path, final_path)
        final_records.append((final_path, old_stem, new_stem, suffix))

    # Phase 3: patch per-video JSON headers
    for final_path, old_stem, new_stem, suffix in final_records:
        if old_stem != new_stem and suffix in PER_VIDEO_JSON_SUFFIXES:
            patch_per_video_json_header(final_path, old_stem, new_stem)

    return len(final_records)


def update_account_jsons(acc_entry: dict):
    updated = []
    for rec, m in zip(acc_entry["sorted_recs"], acc_entry["mappings"]):
        new_stem = m["new_stem"]
        r = dict(rec)
        r["video_id"] = new_stem
        r["local_video_file"] = f"{new_stem}.mp4"
        r["local_audio_file"] = f"{new_stem}.mp3"
        updated.append(r)

    text = json.dumps(updated, ensure_ascii=False, indent=2)
    atomic_write_text(acc_entry["p_ext"], text)
    atomic_write_text(acc_entry["p_loc"], text)


def replace_npz_stem(npz_path_str: str, old_stem: str, new_stem: str) -> str:
    if not npz_path_str:
        return npz_path_str
    # Preserve Windows backslash path format
    parts = npz_path_str.rsplit("\\", 1)
    if len(parts) == 2:
        folder, fname = parts
        if fname.lower().startswith(old_stem.lower()):
            return f"{folder}\\{new_stem}{fname[len(old_stem):]}"
    parts_fwd = npz_path_str.rsplit("/", 1)
    if len(parts_fwd) == 2:
        folder, fname = parts_fwd
        if fname.lower().startswith(old_stem.lower()):
            return f"{folder}/{new_stem}{fname[len(old_stem):]}"
    return npz_path_str.replace(old_stem, new_stem)


def update_master_jsons(lookup: dict):
    # 1. reels_classification_summary.json
    p1 = Path(DEFAULT_REELS_CLASS_JSON)
    j1 = json.loads(p1.read_text(encoding="utf-8"))
    for v in j1.get("videos", []):
        acc = str(v.get("account_id", "")).lower().strip()
        old_vid = str(v.get("local_index_name") or v.get("video_id") or "").lower().strip()
        new_stem = lookup[(acc, old_vid)]
        v["video_id"] = new_stem
        v["local_index_name"] = new_stem
    atomic_write_json(p1, j1)
    print(f"  [+] Updated {p1} ({len(j1.get('videos', []))} videos)")

    # 2. dual_stream_audio_saliency_all_records.json
    p2 = Path(AUDIO_PROC_DIR) / "dual_stream_audio_saliency_all_records.json"
    j2 = json.loads(p2.read_text(encoding="utf-8"))
    for v in j2.get("videos", []):
        acc = str(v.get("account_id", "")).lower().strip()
        old_vid = str(v.get("video_id", "")).lower().strip()
        v["video_id"] = lookup[(acc, old_vid)]
    atomic_write_json(p2, j2)
    print(f"  [+] Updated {p2} ({len(j2.get('videos', []))} videos)")

    # 3. multimodal_transformer_dataset_manifest.json
    p3 = Path(CROSS_MODAL_PROC_DIR) / "multimodal_dataset" / "multimodal_transformer_dataset_manifest.json"
    j3 = json.loads(p3.read_text(encoding="utf-8"))
    for s in j3.get("samples", []):
        acc = str(s.get("account_id", "")).lower().strip()
        old_vid = str(s.get("video_stem") or s.get("video_id") or "").lower().strip()
        new_stem = lookup[(acc, old_vid)]
        s["video_id"] = new_stem
        s["video_stem"] = new_stem
        if "npz_path" in s:
            s["npz_path"] = replace_npz_stem(str(s["npz_path"]), old_vid, new_stem)
    atomic_write_json(p3, j3)
    print(f"  [+] Updated {p3} ({len(j3.get('samples', []))} samples)")


def update_downstream_csvs(lookup: dict):
    csv_specs = [
        (Path(AUDIO_PROC_DIR) / "audio_metrics_dataset.csv", "account_id", ["video_id"], None, False),
        (Path(AUDIO_PROC_DIR) / "semantic_features_summary.csv", "folder", ["stem"], None, True),
        (Path(AUDIO_PROC_DIR) / "semantic_features_summary_no_minmax.csv", "folder", ["stem"], None, True),
        (Path(CROSS_MODAL_PROC_DIR) / "cross_modal_dataset.csv", "account_id", ["video_id"], None, False),
        (Path(CROSS_MODAL_PROC_DIR) / "master_dataset_results" / "comprehensive_master_dataset.csv", "account_id", ["video_id", "video_stem", "local_index_name"], "npz_path", False),
        (Path(CROSS_MODAL_PROC_DIR) / "multimodal_dataset" / "multimodal_video_level_summary.csv", "account_id", ["video_id", "video_stem"], "npz_path", False),
        (Path(CROSS_MODAL_PROC_DIR) / "tri_factor_results" / "tri_modal_master_dataset.csv", "account_id", ["video_id", "video_stem", "local_index_name"], "npz_path", False),
        (Path(VIDEO_PROC_DIR) / "color_lighting_analysis" / "visual_color_lighting_dataset.csv", "account_id", ["video_id", "local_index_name"], None, False),
        # Note: head_yaw_video_dataset.csv is a legacy 1,339-row pre-pruning snapshot; regenerate via videoProcessing/analyze_head_yaw.py if needed.
    ]

    for csv_path, acc_col, vid_cols, npz_col, resort in csv_specs:
        if not csv_path.exists():
            print(f"  [!] Missing CSV (skipped): {csv_path}")
            continue
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        primary_col = vid_cols[0]
        old_keys = [
            (str(acc).lower().strip(), str(vid).lower().strip())
            for acc, vid in zip(df[acc_col], df[primary_col])
        ]
        new_stems = [lookup[k] for k in old_keys]
        for vc in vid_cols:
            if vc in df.columns:
                df[vc] = new_stems
        if npz_col and npz_col in df.columns:
            df[npz_col] = [
                replace_npz_stem(str(orig_npz), old_k[1], new_s)
                for orig_npz, old_k, new_s in zip(df[npz_col], old_keys, new_stems)
            ]
        if resort:
            df = df.sort_values(by=[acc_col, primary_col], ascending=[True, True]).reset_index(drop=True)

        tmp_csv = csv_path.with_name(f"{csv_path.name}.__tmp__")
        df.to_csv(tmp_csv, index=False, encoding="utf-8-sig" if csv_path.read_bytes().startswith(b"\xef\xbb\xbf") else "utf-8")
        os.replace(tmp_csv, csv_path)
        print(f"  [+] Updated {csv_path} ({len(df)} rows)")


def update_pt_datasets(lookup: dict):
    pt_paths = [
        Path(TRANSFORMER_DIR) / "transformer_engine" / "transformer_multimodal_dataset.pt",
        Path(TRANSFORMER_DIR) / "transformer_engine_all_features" / "transformer_multimodal_dataset_all_features.pt",
        Path(TRANSFORMER_DIR) / "semantic_v2_experiments" / "transformer_multimodal_dataset_semantic_v2.pt",
    ]
    for pt_path in pt_paths:
        if not pt_path.exists():
            continue
        data = torch.load(pt_path, map_location="cpu", weights_only=False)
        for rec in data:
            acc = str(rec["account_id"]).lower().strip()
            old_vid = str(rec["video_id"]).lower().strip()
            rec["video_id"] = lookup[(acc, old_vid)]
        atomic_save_torch(pt_path, data)
        print(f"  [+] Updated {pt_path} ({len(data)} records, order preserved)")


def verify_all() -> dict:
    ext_dir = Path(NEW_REELS_DATA_DIR)
    loc_dir = Path(REELS_DATA_DIR)
    reels_dir = Path(NEW_REELS_DIR)

    ext_jsons = sorted(ext_dir.glob("*.json"))
    asc_accounts = 0
    total_records = 0
    valid_pairs = set()
    errors = []

    expected_suffixes = (
        ".mp3",
        ".mp4",
        "_audio_saliency.json",
        "_color_lighting.json",
        "_face_aligned.json",
        "_multimodal_seq.npz",
        "_qc.json",
        "_semantic.json",
        "_transcript.json",
    )

    for p_ext in ext_jsons:
        acc = p_ext.stem
        p_loc = loc_dir / f"{acc}.json"
        d_ext = json.loads(p_ext.read_text(encoding="utf-8"))
        d_loc = json.loads(p_loc.read_text(encoding="utf-8"))
        if d_ext != d_loc:
            errors.append(f"reelsData mismatch: {acc}")

        tss = [str(r.get("timestamp", "")) for r in d_ext]
        if tss == sorted(tss):
            asc_accounts += 1
        else:
            errors.append(f"Not ascending timestamps: {acc}")

        acc_dir = reels_dir / acc
        for f in acc_dir.iterdir():
            if f.name.startswith("__reindex_tmp__"):
                errors.append(f"Leftover tmp file: {f}")

        for idx, rec in enumerate(d_ext, 1):
            total_records += 1
            exp_stem = f"video_{idx:03d}"
            rid = str(rec.get("id") or "")
            valid_pairs.add((acc.lower(), exp_stem))

            if rec.get("video_id") != exp_stem or rec.get("local_video_file") != f"{exp_stem}.mp4" or rec.get("local_audio_file") != f"{exp_stem}.mp3":
                errors.append(f"JSON stem mismatch in {acc}[{idx}]: {rec.get('video_id')} vs {exp_stem}")
                continue

            for suf in expected_suffixes:
                fp = acc_dir / f"{exp_stem}{suf}"
                if not fp.exists():
                    errors.append(f"Missing file: {fp}")

            # Mathematical proof of zero swap: record_id in _semantic.json & _transcript.json MUST equal reelsData id
            sem_p = acc_dir / f"{exp_stem}_semantic.json"
            sem_j = json.loads(sem_p.read_text(encoding="utf-8"))
            if str(sem_j.get("record_id")) != rid or sem_j.get("audio_file") != f"{exp_stem}.mp3":
                errors.append(f"Semantic ID/audio mismatch: {sem_p} (got {sem_j.get('record_id')}, expected {rid})")

            tr_p = acc_dir / f"{exp_stem}_transcript.json"
            tr_j = json.loads(tr_p.read_text(encoding="utf-8"))
            if str(tr_j.get("record_id")) != rid or tr_j.get("audio_file") != f"{exp_stem}.mp3":
                errors.append(f"Transcript ID/audio mismatch: {tr_p}")

            # Verify header tokens in other 4 per-video JSONs
            for suf, expected_tok in [
                ("_audio_saliency.json", f'\\\\{exp_stem}.mp3"'),
                ("_color_lighting.json", f'"{exp_stem}.mp4"'),
                ("_face_aligned.json", f'"{exp_stem}.mp4"'),
                ("_qc.json", f'"{exp_stem}_face_aligned.json"'),
            ]:
                fp = acc_dir / f"{exp_stem}{suf}"
                with open(fp, "rb") as fh:
                    head = fh.read(512).decode("utf-8", errors="replace")
                if expected_tok not in head:
                    errors.append(f"Header mismatch in {fp}: missing {expected_tok}")

    # Verify downstream master JSONs, CSVs, and .pt datasets
    rc = json.loads(Path(DEFAULT_REELS_CLASS_JSON).read_text(encoding="utf-8"))
    for v in rc.get("videos", []):
        if (str(v["account_id"]).lower(), str(v["video_id"]).lower()) not in valid_pairs:
            errors.append(f"reels_classification_summary invalid pair: {v['account_id']}/{v['video_id']}")

    ds = json.loads((Path(AUDIO_PROC_DIR) / "dual_stream_audio_saliency_all_records.json").read_text(encoding="utf-8"))
    for v in ds.get("videos", []):
        if (str(v["account_id"]).lower(), str(v["video_id"]).lower()) not in valid_pairs:
            errors.append(f"dual_stream_audio_saliency invalid pair: {v['account_id']}/{v['video_id']}")

    man = json.loads((Path(CROSS_MODAL_PROC_DIR) / "multimodal_dataset" / "multimodal_transformer_dataset_manifest.json").read_text(encoding="utf-8"))
    for s in man.get("samples", []):
        pair = (str(s["account_id"]).lower(), str(s["video_id"]).lower())
        if pair not in valid_pairs or not Path(s["npz_path"]).exists():
            errors.append(f"manifest invalid sample: {pair} / {s.get('npz_path')}")

    for csv_p, ac, vc in [
        (Path(AUDIO_PROC_DIR) / "audio_metrics_dataset.csv", "account_id", "video_id"),
        (Path(AUDIO_PROC_DIR) / "semantic_features_summary.csv", "folder", "stem"),
        (Path(AUDIO_PROC_DIR) / "semantic_features_summary_no_minmax.csv", "folder", "stem"),
        (Path(CROSS_MODAL_PROC_DIR) / "cross_modal_dataset.csv", "account_id", "video_id"),
        (Path(CROSS_MODAL_PROC_DIR) / "master_dataset_results" / "comprehensive_master_dataset.csv", "account_id", "video_id"),
        (Path(CROSS_MODAL_PROC_DIR) / "multimodal_dataset" / "multimodal_video_level_summary.csv", "account_id", "video_id"),
        (Path(CROSS_MODAL_PROC_DIR) / "tri_factor_results" / "tri_modal_master_dataset.csv", "account_id", "video_id"),
        (Path(VIDEO_PROC_DIR) / "color_lighting_analysis" / "visual_color_lighting_dataset.csv", "account_id", "video_id"),
    ]:
        df = pd.read_csv(csv_p, dtype=str, keep_default_na=False)
        bad_rows = sum(1 for a, v in zip(df[ac], df[vc]) if (a.lower(), v.lower()) not in valid_pairs)
        if bad_rows > 0:
            errors.append(f"{csv_p} has {bad_rows} unmapped rows")

    for pt_p in [
        Path(TRANSFORMER_DIR) / "transformer_engine" / "transformer_multimodal_dataset.pt",
        Path(TRANSFORMER_DIR) / "transformer_engine_all_features" / "transformer_multimodal_dataset_all_features.pt",
        Path(TRANSFORMER_DIR) / "semantic_v2_experiments" / "transformer_multimodal_dataset_semantic_v2.pt",
    ]:
        data = torch.load(pt_p, map_location="cpu", weights_only=False)
        bad_pt = sum(1 for r in data if (str(r["account_id"]).lower(), str(r["video_id"]).lower()) not in valid_pairs)
        if bad_pt > 0:
            errors.append(f"{pt_p} has {bad_pt} unmapped records")

    return {
        "total_accounts": len(ext_jsons),
        "ascending_accounts": asc_accounts,
        "total_videos": total_records,
        "error_count": len(errors),
        "errors_sample": errors[:20],
    }


def main():
    parser = argparse.ArgumentParser(description="Re-index all 3,000 videos into chronological ascending order.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", help="Pre-flight check & preview without mutating files (default).")
    group.add_argument("--execute", action="store_true", help="Execute full re-indexing migration and verify.")
    group.add_argument("--finish-from-mapping", action="store_true", help="Resume .pt updates & verification from saved video_reindex_mapping.json.")
    group.add_argument("--verify-only", action="store_true", help="Run post-migration verification checks only.")
    args = parser.parse_args()

    if args.finish_from_mapping:
        print("=" * 88)
        print("【Resuming .pt Updates & Full Verification from Saved Mapping】")
        print("=" * 88)
        m_data = json.loads(MAPPING_LOG_PATH.read_text(encoding="utf-8"))
        lookup = {
            (acc.lower(), item["old_stem"].lower()): item["new_stem"]
            for acc, items in m_data["accounts"].items()
            for item in items
        }
        update_pt_datasets(lookup)
        ver = verify_all()
        print(json.dumps(ver, ensure_ascii=False, indent=2))
        if ver["error_count"] > 0:
            sys.exit(1)
        print("[+] RESUME & VERIFICATION SUCCEEDED WITH 0 ERRORS!")
        return

    if args.verify_only:
        print("=" * 88)
        print("【Verification Only: Ascending Re-Index Integrity Check】")
        print("=" * 88)
        res = verify_all()
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if res["error_count"] > 0:
            sys.exit(1)
        return

    print("=" * 88)
    print("【Chronological Ascending Re-Index Migration Tool】")
    print("=" * 88)
    plan = compute_migration_plan()
    print(
        f"[*] Pre-flight OK: accounts={plan['total_accounts']}, total_videos={plan['total_videos']}, "
        f"accounts_to_update={plan['changed_accounts']}, videos_renamed={plan['changed_videos']}"
    )

    if plan["changed_accounts"] == 0 and plan["changed_videos"] == 0:
        print("[+] All 174 accounts are already in strict ascending chronological order. Nothing to change.")
        return

    # Show preview of first 2 accounts
    for entry in plan["accounts"][:2]:
        acc = entry["account_id"]
        first_m = entry["mappings"][0]
        last_m = entry["mappings"][-1]
        print(
            f"  Preview [{acc}] ({len(entry['mappings'])} videos): "
            f"oldest {first_m['old_stem']} ({first_m['timestamp']}) -> {first_m['new_stem']} | "
            f"newest {last_m['old_stem']} ({last_m['timestamp']}) -> {last_m['new_stem']}"
        )

    if not args.execute:
        print("\n[DRY-RUN] No files were modified. Re-run with `--execute` to apply migration.")
        return

    # 1. Write reversible mapping log BEFORE any mutation
    mapping_payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_accounts": plan["total_accounts"],
        "total_videos": plan["total_videos"],
        "accounts": {
            e["account_id"]: e["mappings"]
            for e in plan["accounts"]
        },
    }
    atomic_write_json(MAPPING_LOG_PATH, mapping_payload)
    print(f"\n[+] Saved reversible mapping log: {MAPPING_LOG_PATH}")

    # 2. Rename media bundles & patch internal headers in D:\NewReels
    total_files_renamed = 0
    for idx, entry in enumerate(plan["accounts"], 1):
        moved = rename_account_media(entry)
        total_files_renamed += moved
        update_account_jsons(entry)
        if idx % 30 == 0 or idx == len(plan["accounts"]):
            print(f"  [*] Progress: {idx}/{len(plan['accounts'])} accounts updated (files renamed={total_files_renamed})")

    # 3. Update downstream master JSONs, CSVs, and .pt datasets
    print("\n[*] Updating downstream master JSONs, CSVs, and PyTorch .pt datasets...")
    update_master_jsons(plan["lookup"])
    update_downstream_csvs(plan["lookup"])
    update_pt_datasets(plan["lookup"])

    # 4. Run full mathematical verification
    print("\n[*] Running full 3,000/3,000 mathematical integrity verification...")
    ver = verify_all()
    print(json.dumps(ver, ensure_ascii=False, indent=2))
    if ver["error_count"] > 0:
        print("[-] VERIFICATION FAILED! Inspect errors_sample above.")
        sys.exit(1)
    print("[+] MIGRATION & VERIFICATION SUCCEEDED WITH 0 ERRORS!")
    print("=" * 88)


if __name__ == "__main__":
    main()
