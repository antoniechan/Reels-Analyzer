#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Incremental 6-File Multimodal Feature Extractor & Auto-Pruner for New Reels
----------------------------------------------------------------------------
針對新採集入庫（預設 2026-10-02 至 2026-10-31）的每一支影片，於本機暫存區
計算並嚴格驗證下列 6 份 JSON（結構與數值口徑 100% 對齊既有 3,000 支資料庫）：
  1. `<stem>_transcript.json`      (VAD 語音能量對齊與逐字／逐句／每秒時間戳)
  2. `<stem>_semantic.json`        (FP32 CLS-pooled BGE-M3 + 1024D 全庫中心化語意 v2)
  3. `<stem>_audio_saliency.json`  (ResNet-18 聲學流 + Semantic v2 融合顯著性)
  4. `<stem>_color_lighting.json`  (MediaPipe 人臉光影／色彩豐富度／前景背景分離)
  5. `<stem>_face_aligned.json`    (MediaPipe 478 點 + Kabsch 剛體對齊)
  6. `<stem>_qc.json`              (Beltrami / Teichmüller 準共形臉部形變)

若任何一關失敗（音軌空白／損毀、語意全零／NaN、人臉偵測失敗或覆蓋率過低、QC 無效過渡過高），
立即刪除該筆影片之所有實體檔案與 JSON 紀錄，將 `id`/`shortCode` 加入 `scrape_state.json`
的 `rejected_ids`，並將該帳號後續所有影片依序前移重新連號（同步更新本機與 Google Drive）。
"""

import argparse
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    AUDIO_PROC_DIR,
    CANONICAL_TRIANGLES_FILE,
    DATA_CURATOR_DIR,
    DATA_PROC_DIR,
    HF_MODELS_DIR,
    MODEL_FILE_NAME,
    NEW_REELS_DATA_DIR,
    NEW_REELS_DIR,
    REELS_DATA_DIR,
    VIDEO_PROC_DIR,
)

# Bare-import compatibility for videoProcessing/check_qc_with_repair.py
if str(VIDEO_PROC_DIR) not in sys.path:
    sys.path.insert(0, str(VIDEO_PROC_DIR))

from audioProcessing.compute_transcript_with_timestamps import (
    estimate_single_video,
    load_mp3_mono,
)
from audioProcessing.compute_semantics import (
    MultilingualSemanticEncoder,
    RE_TOKEN,
    analyze_transcript_semantics,
)
from audioProcessing.compute_dual_stream_audio_saliency import (
    LocalTranscriptTimestampAligner,
    TranscriptAcousticDualStreamModel,
    analyze_single_audio_with_local_transcript,
)
from videoProcessing.compute_color_lighting import (
    process_single_video as compute_color_lighting_single,
)
from videoProcessing.compute_face_landmark import process_and_align_video
from videoProcessing.compute_qc_deformation import (
    get_canonical_triangles,
    process_video_quasi_conformal,
)
from videoProcessing.check_qc_with_repair import check_single_qc_json

# 6 expected sidecar JSON suffixes
REQUIRED_SUFFIXES = (
    "_transcript.json",
    "_semantic.json",
    "_audio_saliency.json",
    "_color_lighting.json",
    "_face_aligned.json",
    "_qc.json",
)

STATE_FILE = Path(DATA_CURATOR_DIR) / "scrape_state.json"
SUMMARY_REPORT_FILE = Path(DATA_CURATOR_DIR) / "curated_summary.json"
FEATURE_REPORT_FILE = Path(DATA_PROC_DIR) / "new_reels_feature_report.json"

MIN_VALID_WEIGHT_BYTES = 1_048_576  # 1 MB


# ---------------------------------------------------------------------------
# Google Drive Retry-Safe File Helpers
# ---------------------------------------------------------------------------
def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def atomic_write_json(path: Path, data: Any, max_retries: int = 5) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.__tmp__")
    payload = json.dumps(data, ensure_ascii=False, indent=2)
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, path)
            return
        except (PermissionError, OSError) as e:
            last_err = e
            if attempt < max_retries:
                time.sleep(0.5 * attempt)
    raise last_err


def safe_copy_file(src: Path, dst: Path, max_retries: int = 5) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.__tmp__")
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
            return
        except (PermissionError, OSError) as e:
            last_err = e
            if attempt < max_retries:
                time.sleep(0.5 * attempt)
    if tmp.exists():
        try:
            tmp.unlink()
        except OSError:
            pass
    raise last_err


def safe_rename(src: Path, dst: Path, max_retries: int = 5) -> None:
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            os.replace(src, dst)
            return
        except (PermissionError, OSError) as e:
            last_err = e
            if attempt < max_retries:
                time.sleep(0.5 * attempt)
    raise last_err


def safe_unlink(path: Path, max_retries: int = 5) -> None:
    if not path.exists():
        return
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            path.unlink()
            return
        except FileNotFoundError:
            return
        except (PermissionError, OSError) as e:
            last_err = e
            if attempt < max_retries:
                time.sleep(0.5 * attempt)
    raise last_err


def _is_finite_deep(obj: Any) -> bool:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return True
    if isinstance(obj, (int, float, np.floating, np.integer)):
        return math.isfinite(float(obj))
    if isinstance(obj, dict):
        return all(_is_finite_deep(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_is_finite_deep(v) for v in obj)
    return True


# ---------------------------------------------------------------------------
# Model & Resource Loading (Strict 1024D BGE-M3 + Centroid Verification)
# ---------------------------------------------------------------------------
def _has_valid_weights_resolved(model_dir: Path) -> bool:
    """Resolve symlinks (HF cache snapshots) and verify real weights > 1 MB."""
    if not model_dir.is_dir() or not (model_dir / "config.json").exists():
        return False
    candidates = []
    for name in ("pytorch_model.bin", "model.safetensors"):
        p = model_dir / name
        if p.exists():
            candidates.append(p)
    candidates.extend(model_dir.glob("*.safetensors"))
    candidates.extend(model_dir.glob("pytorch_model-*.bin"))
    for wf in candidates:
        try:
            resolved = wf.resolve(strict=True)
            if resolved.is_file() and resolved.stat().st_size > MIN_VALID_WEIGHT_BYTES:
                return True
        except OSError:
            continue
    return False


def discover_bge_m3_dir(allow_hf_download: bool = False) -> str:
    """Prefer HF_MODELS_DIR/bge-m3, then $HF_HOME / local Hugging Face Hub cache snapshot."""
    search_dirs: list[Path] = []
    if HF_MODELS_DIR.exists():
        search_dirs.append(HF_MODELS_DIR / "bge-m3")
        search_dirs.append(HF_MODELS_DIR / "BGE-M3")

    hf_home_env = os.environ.get("HF_HOME", "").strip()
    if hf_home_env:
        hf_home_p = Path(hf_home_env)
        if hf_home_p.exists():
            search_dirs.append(hf_home_p / "bge-m3")
            hf_home_snaps = hf_home_p / "hub" / "models--BAAI--bge-m3" / "snapshots"
            if hf_home_snaps.exists():
                for snap in sorted(hf_home_snaps.iterdir(), reverse=True):
                    if snap.is_dir():
                        search_dirs.append(snap)

    hf_cache_snaps = Path.home() / ".cache" / "huggingface" / "hub" / "models--BAAI--bge-m3" / "snapshots"
    if hf_cache_snaps.exists():
        for snap in sorted(hf_cache_snaps.iterdir(), reverse=True):
            if snap.is_dir():
                search_dirs.append(snap)

    for cand in search_dirs:
        if any(part.lower() == "onnx" for part in cand.parts):
            continue
        if _has_valid_weights_resolved(cand):
            return str(cand.resolve())

    if allow_hf_download:
        from huggingface_hub import snapshot_download
        target_dir = HF_MODELS_DIR / "bge-m3"
        target_dir.mkdir(parents=True, exist_ok=True)
        print(f"[*] 本機尚未快取 BGE-M3，正在下載 BAAI/bge-m3 至 {target_dir} ...", flush=True)
        snapshot_download(repo_id="BAAI/bge-m3", local_dir=str(target_dir))
        if _has_valid_weights_resolved(target_dir):
            return str(target_dir.resolve())
        raise RuntimeError(f"下載完成後仍驗證失敗（權重缺失或 <=1MB）：{target_dir}")

    raise RuntimeError(
        "找不到具備完整權重 (>1MB) 的本機 BGE-M3 目錄！已檢查 "
        f"`{HF_MODELS_DIR}`、`$HF_HOME` 與 `{hf_cache_snaps}`；"
        "若在 Colab 執行可加上 `--allow-hf-download` 自動下載。"
    )


def load_models_and_resources(allow_hf_download: bool = False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bge_dir = discover_bge_m3_dir(allow_hf_download=allow_hf_download)
    print(f"[*] 載入 BGE-M3: {bge_dir} (device={device})")
    bge_encoder = MultilingualSemanticEncoder(model_candidates=[bge_dir], device=device)
    if getattr(bge_encoder, "_use_fallback", True):
        raise RuntimeError("BGE-M3 載入失敗（意外退回 char-ngram 備援），中止執行以保護資料一致性。")

    centroid_path = Path(AUDIO_PROC_DIR) / "semantic_corpus_centroid.npy"
    if not centroid_path.is_file():
        raise RuntimeError(f"找不到全庫語意中心檔案: {centroid_path}")
    centroid = np.load(centroid_path).astype(np.float32).reshape(-1)
    if centroid.shape != (1024,):
        raise RuntimeError(f"預期 1024D 語意中心，實際為 {centroid.shape}")
    print(f"[+] 已載入 1024D 語意中心: {centroid_path} (norm={float(np.linalg.norm(centroid)):.4f})")

    print("[*] 載入 ResNet-18 雙流音訊顯著性模型...")
    dual_model = TranscriptAcousticDualStreamModel().to(device)
    dual_model.eval()
    aligner = LocalTranscriptTimestampAligner(device=device)

    print("[*] 載入 Canonical Face Mesh 三角拓撲...")
    canonical_triangles = get_canonical_triangles()
    print(f"[+] Canonical 三角面片數: {len(canonical_triangles)}")

    if not Path(MODEL_FILE_NAME).is_file():
        raise RuntimeError(f"找不到 MediaPipe 模型: {MODEL_FILE_NAME}")
    model_buffer = Path(MODEL_FILE_NAME).read_bytes()
    base_options = mp_python.BaseOptions(model_asset_buffer=model_buffer)
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
    )
    landmarker = mp_vision.FaceLandmarker.create_from_options(options)
    return device, bge_encoder, centroid, dual_model, aligner, canonical_triangles, landmarker


# ---------------------------------------------------------------------------
# State & Renumbering Helpers
# ---------------------------------------------------------------------------
def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "accounts" in data:
                return data
        except Exception:
            pass
    return {"accounts": {}}


def save_state(state: dict) -> None:
    atomic_write_json(STATE_FILE, state)


def _patch_json_header_stem(json_path: Path, old_stem: str, new_stem: str) -> None:
    """Update stem references inside a renamed sidecar JSON file."""
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return
    if not isinstance(data, dict):
        return

    changed = False
    for key in ("video_id", "audio_file", "local_audio_file", "audio_path", "video_path", "video_name", "source_file"):
        val = data.get(key)
        if isinstance(val, str) and old_stem in val:
            new_val = val.replace(old_stem, new_stem)
            if new_val != val:
                data[key] = new_val
                changed = True
    if changed:
        atomic_write_json(json_path, data)


def remove_and_renumber(
    acc: str,
    failed_idx: int,
    records: list[dict],
    state: dict,
    reason: str,
) -> tuple[str, dict]:
    """
    Delete all media + sidecar files for `records[failed_idx]`, record its id/shortCode
    into `scrape_state.json` `rejected_ids`, and shift all subsequent videos down by 1
    in ascending order so numbering stays strictly contiguous (`video_001 .. video_N`).
    """
    acc_dir = Path(NEW_REELS_DIR) / acc
    failed_rec = records.pop(failed_idx)
    failed_stem = str(failed_rec.get("video_id") or f"video_{failed_idx + 1:03d}")

    # 1. Remove every file belonging to failed_stem
    if acc_dir.exists():
        for p in sorted(acc_dir.iterdir()):
            if p.is_file() and (p.name.startswith(f"{failed_stem}.") or p.name.startswith(f"{failed_stem}_")):
                safe_unlink(p)

    # 2. Blacklist id/shortCode so monthly scraper won't re-ingest it
    acc_state = state["accounts"].setdefault(acc, {})
    rejected = set(acc_state.get("rejected_ids", []))
    if failed_rec.get("id"):
        rejected.add(str(failed_rec["id"]).strip())
    if failed_rec.get("shortCode"):
        rejected.add(str(failed_rec["shortCode"]).strip())
    acc_state["rejected_ids"] = sorted(rejected)
    save_state(state)

    # 3. Shift subsequent videos down strictly in ascending order to prevent collisions
    for old_num in range(failed_idx + 2, len(records) + 2):
        new_num = old_num - 1
        old_stem = f"video_{old_num:03d}"
        new_stem = f"video_{new_num:03d}"

        if acc_dir.exists():
            to_rename = [
                p for p in sorted(acc_dir.iterdir())
                if p.is_file() and (p.name.startswith(f"{old_stem}.") or p.name.startswith(f"{old_stem}_"))
            ]
            for src in to_rename:
                dst_name = new_stem + src.name[len(old_stem):]
                dst = acc_dir / dst_name
                safe_rename(src, dst)
                if dst.suffix.lower() == ".json":
                    _patch_json_header_stem(dst, old_stem, new_stem)

        rec = records[new_num - 1]
        rec["video_id"] = new_stem
        rec["local_video_file"] = f"{new_stem}.mp4"
        rec["local_audio_file"] = f"{new_stem}.mp3"

    # 4. Sync both local reelsData and Google Drive reelsData atomically
    atomic_write_json(Path(REELS_DATA_DIR) / f"{acc}.json", records)
    if Path(NEW_REELS_DATA_DIR).exists():
        atomic_write_json(Path(NEW_REELS_DATA_DIR) / f"{acc}.json", records)

    print(f"    [✂ 已移除並重編] @{acc} {failed_stem} ({reason}) -> 後續 {len(records) - failed_idx} 支已依序前移補號")
    return failed_stem, failed_rec


def all_six_exist(acc_dir: Path, stem: str) -> bool:
    for sfx in REQUIRED_SUFFIXES:
        p = acc_dir / f"{stem}{sfx}"
        if not (p.exists() and p.stat().st_size > 100):
            return False
    return True


# ---------------------------------------------------------------------------
# Per-Video 6-File Extraction + Strict Quality Gates
# ---------------------------------------------------------------------------
def process_and_validate_video(
    acc: str,
    rec: dict,
    device: str,
    bge_encoder,
    centroid: np.ndarray,
    dual_model,
    aligner,
    canonical_triangles: np.ndarray,
    landmarker,
) -> tuple[bool, str, dict]:
    stem = str(rec.get("video_id") or "")
    acc_dir = Path(NEW_REELS_DIR) / acc
    ext_mp4 = acc_dir / f"{stem}.mp4"
    ext_mp3 = acc_dir / f"{stem}.mp3"

    # Gate 0: Media & transcript presence
    if not (ext_mp4.is_file() and ext_mp4.stat().st_size > 10_240):
        return False, "gate0_missing_or_empty_mp4", {}
    if not (ext_mp3.is_file() and ext_mp3.stat().st_size > 1_024):
        return False, "gate0_missing_or_empty_mp3", {}
    transcript_text = str(rec.get("transcript") or "").strip()
    if len(RE_TOKEN.findall(transcript_text)) < 5:
        return False, "gate0_empty_or_short_transcript", {}

    metrics: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix=f"feat_{acc}_{stem}_") as stage_str:
        stage_dir = Path(stage_str)
        stage_mp4 = stage_dir / f"{stem}.mp4"
        stage_mp3 = stage_dir / f"{stem}.mp3"
        shutil.copy2(ext_mp4, stage_mp4)
        shutil.copy2(ext_mp3, stage_mp3)

        stage_tx = stage_dir / f"{stem}_transcript.json"
        stage_sem = stage_dir / f"{stem}_semantic.json"
        stage_aud = stage_dir / f"{stem}_audio_saliency.json"
        stage_col = stage_dir / f"{stem}_color_lighting.json"
        stage_face = stage_dir / f"{stem}_face_aligned.json"
        stage_qc = stage_dir / f"{stem}_qc.json"

        # Gate 1: _transcript.json + non-blank audio check
        try:
            wav = load_mp3_mono(stage_mp3, sr=16000)
            rms = float(np.sqrt(np.mean(wav ** 2)))
            peak = float(np.max(np.abs(wav)))
            metrics["audio_rms"] = round(rms, 6)
            metrics["audio_peak"] = round(peak, 6)
            if rms < 1e-4 or peak < 1e-3:
                return False, f"gate1_blank_audio(rms={rms:.2e},peak={peak:.2e})", metrics

            tx_body = estimate_single_video(stage_mp3, transcript_text, sr=16000)
            if (
                float(tx_body.get("duration_sec", 0.0)) < 2.0
                or float(tx_body.get("active_speech_sec", 0.0)) < 1.0
                or int(tx_body.get("total_tokens", 0)) < 5
                or not tx_body.get("clause_segments")
                or not tx_body.get("per_second_timeline")
            ):
                return False, f"gate1_invalid_transcript_alignment(dur={tx_body.get('duration_sec')},active={tx_body.get('active_speech_sec')},tok={tx_body.get('total_tokens')})", metrics

            tx_doc = {
                "source_json": f"{acc}.json",
                "record_id": str(rec.get("id") or ""),
                "local_audio_file": str(ext_mp3),
                **tx_body,
            }
            stage_tx.write_text(json.dumps(tx_doc, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            return False, f"gate1_transcript_exception:{e}", metrics

        # Gate 2: _semantic.json (1024D CLS-pooled BGE-M3 + corpus centroid)
        try:
            sem_body = analyze_transcript_semantics(tx_doc, encoder=bge_encoder, corpus_centroid=centroid)
            sf = sem_body.get("summary_features") or {}
            mean_dens = float(sf.get("mean_abs_semantic_density", 0.0))
            metrics["num_clauses"] = int(sem_body.get("num_clauses", 0))
            metrics["mean_abs_semantic_density"] = round(mean_dens, 4)
            if (
                int(sem_body.get("num_clauses", 0)) < 1
                or not sem_body.get("per_second_semantic")
                or not _is_finite_deep(sf)
                or mean_dens <= 0.0
            ):
                return False, f"gate2_invalid_semantic(clauses={sem_body.get('num_clauses')},mean_dens={mean_dens})", metrics

            sem_doc = {
                "source_json": f"{acc}.json",
                "record_id": str(rec.get("id") or ""),
                "audio_file": f"{stem}.mp3",
                "duration_sec": tx_doc["duration_sec"],
                **sem_body,
            }
            # Saved inside stage_dir so Gate 3 automatically fuses Semantic v2!
            stage_sem.write_text(json.dumps(sem_doc, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            return False, f"gate2_semantic_exception:{e}", metrics

        # Gate 3: _audio_saliency.json (ResNet-18 acoustic + Semantic v2)
        try:
            class_info = {}
            aud_doc = analyze_single_audio_with_local_transcript(
                audio_path=str(stage_mp3),
                transcript_record=rec,
                class_info=class_info,
                model=dual_model,
                aligner=aligner,
                device=device,
            )
            aud_doc["account_id"] = acc
            aud_doc["video_id"] = stem
            aud_doc["audio_path"] = str(ext_mp3)

            sm = aud_doc.get("summary_metrics") or {}
            sbs = aud_doc.get("second_by_second_metrics") or []
            mean_ac = float(sm.get("mean_acoustic_score", 0.0))
            mean_eng = float(sm.get("mean_engagement_score", 0.0))
            nz_ac_ratio = float(np.mean([1.0 if float(x.get("acoustic_score", 0.0)) > 1e-6 else 0.0 for x in sbs])) if sbs else 0.0
            metrics["mean_acoustic_score"] = round(mean_ac, 4)
            metrics["mean_engagement_score"] = round(mean_eng, 4)
            metrics["nonzero_acoustic_ratio"] = round(nz_ac_ratio, 4)

            if (
                int(aud_doc.get("duration_seconds", 0)) < 2
                or not sbs
                or not _is_finite_deep(sm)
                or mean_ac <= 1e-6
                or mean_eng <= 1e-6
                or nz_ac_ratio < 0.20
            ):
                return False, f"gate3_invalid_audio_saliency(ac={mean_ac:.4f},eng={mean_eng:.4f},nz={nz_ac_ratio:.2f})", metrics

            stage_aud.write_text(json.dumps(aud_doc, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            return False, f"gate3_audio_saliency_exception:{e}", metrics

        # Gate 4: _color_lighting.json
        try:
            col_doc = compute_color_lighting_single(stage_mp4)
            if not col_doc:
                return False, "gate4_color_lighting_returned_none", metrics
            ts_list = col_doc.get("second_level_time_series") or []
            wv = col_doc.get("whole_video_summary") or {}
            face_lum_mean = float(wv.get("face_luminance_mean_mean", 0.0))
            nz_lum_ratio = float(np.mean([1.0 if float(x.get("face_luminance_mean", 0.0)) > 0.0 else 0.0 for x in ts_list])) if ts_list else 0.0
            metrics["face_lum_mean"] = round(face_lum_mean, 2)
            metrics["nonzero_lum_ratio"] = round(nz_lum_ratio, 4)

            if (
                len(ts_list) < 2
                or not _is_finite_deep(wv)
                or face_lum_mean <= 1e-6
                or nz_lum_ratio < 0.20
            ):
                return False, f"gate4_invalid_color_lighting(lum={face_lum_mean:.2f},nz={nz_lum_ratio:.2f})", metrics

            col_doc["video_name"] = f"{stem}.mp4"
            stage_col.write_text(json.dumps(col_doc, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            return False, f"gate4_color_lighting_exception:{e}", metrics

        # Gate 5: _face_aligned.json
        try:
            face_doc = process_and_align_video(str(stage_mp4), landmarker, class_info=None)
            if not face_doc:
                return False, "gate5_face_aligned_returned_none", metrics
            face_doc["account_id"] = acc
            face_doc["video_id"] = stem
            face_doc["video_path"] = f"{stem}.mp4"

            sampled_sec = int(face_doc.get("sampled_seconds", 0))
            aligned_cnt = int(face_doc.get("aligned_frames_count", 0))
            fpr = float(face_doc.get("face_presence_ratio", 0.0))
            metrics["face_presence_ratio"] = round(fpr, 4)
            metrics["aligned_frames_count"] = aligned_cnt

            if sampled_sec < 2 or aligned_cnt < 2 or fpr < 0.30:
                return False, f"gate5_low_face_presence(ratio={fpr:.2f},aligned={aligned_cnt},sampled={sampled_sec})", metrics

            stage_face.write_text(json.dumps(face_doc, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            return False, f"gate5_face_aligned_exception:{e}", metrics

        # Gate 6: _qc.json (Beltrami / Teichmüller + check_single_qc_json)
        try:
            ok = process_video_quasi_conformal(
                str(stage_face), canonical_triangles, output_json_path=str(stage_qc)
            )
            if not ok or not stage_qc.exists():
                return False, "gate6_qc_generation_failed", metrics

            is_valid, issues, qc_summary = check_single_qc_json(str(stage_qc))
            vtr = float(qc_summary.get("valid_transition_ratio", 0.0))
            mean_mu = float(qc_summary.get("mean_mu", 0.0))
            metrics["qc_valid_transition_ratio"] = round(vtr, 4)
            metrics["qc_mean_mu"] = round(mean_mu, 6)

            if (not is_valid) or vtr < 0.25 or mean_mu <= 1e-8:
                return False, f"gate6_invalid_qc(valid={is_valid},vtr={vtr:.2f},mean_mu={mean_mu:.6f},issues={issues[:2]})", metrics
        except Exception as e:
            return False, f"gate6_qc_exception:{e}", metrics

        # ALL 6 GATES PASSED -> copy to Google Drive atomically
        for src_p, sfx in (
            (stage_tx, "_transcript.json"),
            (stage_sem, "_semantic.json"),
            (stage_aud, "_audio_saliency.json"),
            (stage_col, "_color_lighting.json"),
            (stage_face, "_face_aligned.json"),
            (stage_qc, "_qc.json"),
        ):
            safe_copy_file(src_p, acc_dir / f"{stem}{sfx}")

    return True, "ok", metrics


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def main() -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Extract & validate 6 JSON features for newly added reels.")
    parser.add_argument("--start-date", type=str, default="2026-10-02")
    parser.add_argument("--end-date", type=str, default="2026-10-31")
    parser.add_argument("--accounts", type=str, default=None, help="逗號分隔指定帳號 (測試用)")
    parser.add_argument("--overwrite", action="store_true", help="重新計算即使 6 份 JSON 已存在")
    parser.add_argument("--allow-hf-download", action="store_true", help="本機無快取時允許自動從 HuggingFace 下載 BAAI/bge-m3 至 HF_MODELS_DIR")
    parser.add_argument("--dry-run", action="store_true", help="僅列出待處理帳號與新片數")
    args = parser.parse_args()

    start_iso = f"{args.start_date.strip()}T00:00:00.000Z" if "T" not in args.start_date else args.start_date
    end_iso = f"{args.end_date.strip()}T23:59:59.999Z" if "T" not in args.end_date else args.end_date

    if args.accounts:
        accounts = [a.strip().lstrip("@").lower() for a in args.accounts.split(",") if a.strip()]
    else:
        accounts = sorted(p.stem.lower() for p in Path(REELS_DATA_DIR).glob("*.json"))

    # Find accounts containing reels in [start_iso, end_iso]
    work_accounts: list[tuple[str, int, int]] = []
    total_target = 0
    total_already_done = 0
    for acc in accounts:
        jp = Path(REELS_DATA_DIR) / f"{acc}.json"
        if not jp.exists():
            continue
        recs = json.loads(jp.read_text(encoding="utf-8"))
        in_win = [r for r in recs if start_iso <= str(r.get("timestamp") or "") <= end_iso]
        if not in_win:
            continue
        done_cnt = sum(
            1 for r in in_win
            if (not args.overwrite) and all_six_exist(Path(NEW_REELS_DIR) / acc, str(r.get("video_id") or ""))
        )
        total_target += len(in_win)
        total_already_done += done_cnt
        work_accounts.append((acc, len(in_win), done_cnt))

    print("=" * 84)
    print("【新增影片 6 份多模態 JSON 特徵萃取與自動淘汰重編引擎】")
    print("=" * 84)
    print(f"  - 視窗範圍: {start_iso}  -->  {end_iso}")
    print(f"  - 媒體目錄: {NEW_REELS_DIR}")
    print(f"  - 命中帳號: {len(work_accounts)} 個 | 視窗影片: {total_target} 支 | 已完成可跳過: {total_already_done} 支 | 待處理: {total_target - total_already_done} 支")

    if args.dry_run:
        for acc, tot, dn in work_accounts[:15]:
            print(f"    @{acc:22s}: in_win={tot}, done={dn}")
        if len(work_accounts) > 15:
            print(f"    ... ({len(work_accounts) - 15} more accounts)")
        return 0

    if total_target == total_already_done and not args.overwrite:
        print("[+] 所有目標影片皆已完成 6 份 JSON！")
        return 0

    device, bge_encoder, centroid, dual_model, aligner, canonical_triangles, landmarker = load_models_and_resources(
        allow_hf_download=args.allow_hf_download
    )
    state = load_state()

    # Load previous report if resuming
    report: dict[str, Any] = {
        "window": {"start_iso": start_iso, "end_iso": end_iso},
        "kept": [],
        "removed": [],
        "skipped_existing": 0,
    }
    if FEATURE_REPORT_FILE.exists():
        try:
            prev = json.loads(FEATURE_REPORT_FILE.read_text(encoding="utf-8"))
            if isinstance(prev, dict) and prev.get("window") == report["window"]:
                report = prev
        except Exception:
            pass

    kept_now = 0
    removed_now = 0
    skipped_now = 0
    processed_counter = 0
    t_global = time.time()

    try:
        for acc_i, (acc, _init_tot, _init_dn) in enumerate(work_accounts, 1):
            jp = Path(REELS_DATA_DIR) / f"{acc}.json"
            records = json.loads(jp.read_text(encoding="utf-8"))
            acc_dir = Path(NEW_REELS_DIR) / acc

            idx = 0
            while idx < len(records):
                rec = records[idx]
                ts = str(rec.get("timestamp") or "")
                if not (start_iso <= ts <= end_iso):
                    idx += 1
                    continue

                stem = str(rec.get("video_id") or f"video_{idx + 1:03d}")
                if (not args.overwrite) and all_six_exist(acc_dir, stem):
                    skipped_now += 1
                    idx += 1
                    continue

                processed_counter += 1
                t0 = time.time()
                print(f"\n[{acc_i}/{len(work_accounts)} | #{processed_counter}] @{acc}/{stem} (ts={ts[:10]}) ...", flush=True)
                ok, reason, metrics = process_and_validate_video(
                    acc=acc,
                    rec=rec,
                    device=device,
                    bge_encoder=bge_encoder,
                    centroid=centroid,
                    dual_model=dual_model,
                    aligner=aligner,
                    canonical_triangles=canonical_triangles,
                    landmarker=landmarker,
                )
                dt = time.time() - t0

                if ok:
                    kept_now += 1
                    print(
                        f"    [✓ 6/6 完成] {dt:.1f}s | sem={metrics.get('mean_abs_semantic_density')} | "
                        f"ac={metrics.get('mean_acoustic_score')} | face={metrics.get('face_presence_ratio')} | "
                        f"qc_vtr={metrics.get('qc_valid_transition_ratio')}",
                        flush=True,
                    )
                    report["kept"].append({
                        "account_id": acc,
                        "video_id": stem,
                        "id": str(rec.get("id") or ""),
                        "shortCode": str(rec.get("shortCode") or ""),
                        "timestamp": ts,
                        "elapsed_sec": round(dt, 2),
                        **metrics,
                    })
                    idx += 1
                else:
                    removed_now += 1
                    failed_stem, failed_rec = remove_and_renumber(acc, idx, records, state, reason)
                    report["removed"].append({
                        "account_id": acc,
                        "removed_video_id": failed_stem,
                        "id": str(failed_rec.get("id") or ""),
                        "shortCode": str(failed_rec.get("shortCode") or ""),
                        "timestamp": ts,
                        "reason": reason,
                        **metrics,
                    })
                    # Do NOT increment idx: the newly shifted-in video is now at index `idx`

                report["skipped_existing"] = skipped_now
                atomic_write_json(FEATURE_REPORT_FILE, report)
    finally:
        landmarker.close()

    # Refresh curated_summary.json across all 174 accounts
    summary = {}
    for jp in sorted(Path(REELS_DATA_DIR).glob("*.json")):
        try:
            summary[jp.stem] = len(json.loads(jp.read_text(encoding="utf-8")))
        except Exception:
            pass
    atomic_write_json(SUMMARY_REPORT_FILE, summary)

    elapsed_min = (time.time() - t_global) / 60.0
    print("\n" + "=" * 84)
    print(f"[+] 本次執行完畢 ({elapsed_min:.1f} min) | 跳過已完成: {skipped_now} | 新完成(6/6): {kept_now} | 淘汰並重編: {removed_now}")
    print(f"[+] 全庫累計合格影片總數: {sum(summary.values())} 支 | 報告已寫入: {FEATURE_REPORT_FILE}")
    print("=" * 84)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
