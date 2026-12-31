#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Monthly Incremental Instagram Reels Scraper & Ascending Dataset Curator
---------------------------------------------------------------------
針對已建置好的 174 位創作者資料庫，提供「每月手動增量更新」與「最小化 Apify Token 消耗」機制：
1. **智慧月度視窗（預設回推兩個月）**：
   - 例如於 12 月 1 日執行且未指定 `--month`，自動鎖定 `10-01` 至 `10-31`（保留 1 個月流量成熟期）；
   - 亦可透過 `--month YYYY-MM` 或 `--start-date` / `--end-date` 指定任意區間。
2. **官方 Apify 參數與 Token 節省設計**：
   - 使用 `apify/instagram-reel-scraper` 官方欄位 `onlyPostsNewerThan`（讓爬蟲在日期邊界立即停手，不回溯舊片）
     與 `skipPinnedPosts=True`（跳過頂置舊片）。
   - 支援 `--batch-size 20` 批次合併呼叫 Actor，減少冷啟動消耗。
   - 依既有資料庫自動推算該批次最早仍需補齊的起算時間 `effective_newer_than`。
3. **跨次狀態記憶與多鍵去重 (`dataCurator/scrape_state.json`)**：
   - 記錄已完成抓取的視窗 (`completed_windows`)，中斷續跑絕不重複扣款。
   - 記錄曾經審查淘汰的 `id` / `shortCode` (`rejected_ids`)，不再重複下載或送審 Gemini。
   - 結合 `D:\\reelsData\\<acc>.json` 的 `id` / `shortCode` / `timestamp` 進行三重去重。
4. **時間升冪 (Ascending) 入庫與雙目錄同步**：
   - 新合格影片依 `timestamp` **升冪**排序（由舊到新），接續既有最高編號 (`video_{N+1:03d}`) 往後附加，
   - 並原子同步寫入 `D:\\reelsData\\<acc>.json` 與專案內 `reelsData\\<acc>.json`。
"""

import argparse
import calendar
from datetime import date
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

from apify_client import ApifyClient
import cv2
from dotenv import load_dotenv
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    DATA_CURATOR_DIR,
    MODEL_FILE_NAME,
    NEW_REELS_DATA_DIR,
    NEW_REELS_DIR,
    REELS_DATA_DIR,
    ROOT_DIR,
)
from dataProcessing.sensevoice_engine import transcribe_chinese_with_sensevoice

ENV_PATH = ROOT_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)

FACE_MODEL_PATH = str(MODEL_FILE_NAME)
EVALUATOR_ENDPOINT = "https://reelsanalyzercuratorservice.netlify.app/.netlify/functions/evaluate_reels"

# Curator defaults
MIN_FACE_PRESENCE_RATIO = 0.40
TARGET_WIDTH = 720
TARGET_HEIGHT = 1280

RAW_DATA_DIR = DATA_CURATOR_DIR / "raw_data"
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_REELS_DIR = Path(NEW_REELS_DIR)
OUTPUT_REELS_DATA_DIR = Path(NEW_REELS_DATA_DIR)
LOCAL_REELS_DATA_DIR = Path(REELS_DATA_DIR)
STATE_FILE = Path(DATA_CURATOR_DIR) / "scrape_state.json"
SUMMARY_REPORT_FILE = Path(DATA_CURATOR_DIR) / "curated_summary.json"

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    )
}


def atomic_write_json(path: Path, data, max_retries: int = 5):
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


def safe_copy_file(src: Path, dst: Path, max_retries: int = 5):
    """Copy a finished local temp file to destination (e.g. Google Drive) with retry on transient locks."""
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


def default_target_month(today: date | None = None) -> str:
    """Default to 2 calendar months prior (e.g. Dec 1 -> 2026-10)."""
    d = today or date.today()
    y, m = d.year, d.month - 2
    if m <= 0:
        m += 12
        y -= 1
    return f"{y:04d}-{m:02d}"


def resolve_window(month_str: str | None, start_date: str | None, end_date: str | None):
    if start_date and end_date:
        s_date, e_date = start_date.strip(), end_date.strip()
        window_tag = f"{s_date}_to_{e_date}"
    else:
        m_str = (month_str or default_target_month()).strip()
        m_match = re.match(r"^(\d{4})-(\d{2})$", m_str)
        if not m_match:
            raise ValueError(f"Invalid --month format '{m_str}', expected YYYY-MM")
        year, month = int(m_match.group(1)), int(m_match.group(2))
        last_day = calendar.monthrange(year, month)[1]
        s_date = f"{year:04d}-{month:02d}-01"
        e_date = f"{year:04d}-{month:02d}-{last_day:02d}"
        window_tag = m_str

    start_iso = s_date if "T" in s_date else f"{s_date}T00:00:00.000Z"
    end_iso = e_date if "T" in e_date else f"{e_date}T23:59:59.999Z"
    return window_tag, s_date, e_date, start_iso, end_iso


def load_accounts(accounts_arg: str | None, accounts_file: str | None) -> list[str]:
    if accounts_arg:
        return [a.strip().lstrip("@").lower() for a in accounts_arg.split(",") if a.strip()]
    if accounts_file:
        p = Path(accounts_file)
        if not p.exists():
            raise FileNotFoundError(f"Accounts file not found: {p}")
        return [
            ln.strip().lstrip("@").lower()
            for ln in p.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
    # Auto-discover from curated database (D:\reelsData, fallback reelsData/)
    src_dir = OUTPUT_REELS_DATA_DIR if OUTPUT_REELS_DATA_DIR.exists() else LOCAL_REELS_DATA_DIR
    if src_dir.exists():
        found = sorted(p.stem.lower() for p in src_dir.glob("*.json"))
        if found:
            return found
    default_txt = Path(DATA_CURATOR_DIR) / "accounts.txt"
    if default_txt.exists():
        return [
            ln.strip().lstrip("@").lower()
            for ln in default_txt.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
    return []


def load_scrape_state() -> dict:
    if STATE_FILE.exists():
        try:
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "accounts" in data:
                return data
        except Exception:
            pass
    return {"accounts": {}}


def save_scrape_state(state: dict):
    atomic_write_json(STATE_FILE, state)


def get_account_db_profile(account_id: str) -> dict:
    """Read existing curated JSON (prefer local reelsData/ for fast scanning, fallback external GDrive)."""
    curated_path = LOCAL_REELS_DATA_DIR / f"{account_id}.json"
    if not curated_path.exists():
        curated_path = OUTPUT_REELS_DATA_DIR / f"{account_id}.json"

    records = []
    if curated_path.exists():
        try:
            records = json.loads(curated_path.read_text(encoding="utf-8"))
        except Exception:
            records = []

    ids = {str(r.get("id")).strip() for r in records if r.get("id")}
    shortcodes = {str(r.get("shortCode")).strip() for r in records if r.get("shortCode")}
    timestamps = {str(r.get("timestamp")).strip() for r in records if r.get("timestamp")}
    latest_ts = max(timestamps) if timestamps else ""
    next_idx = 1
    for r in records:
        m = re.search(r"video_(\d+)", str(r.get("video_id") or ""))
        if m:
            next_idx = max(next_idx, int(m.group(1)) + 1)

    return {
        "records": records,
        "ids": ids,
        "shortcodes": shortcodes,
        "timestamps": timestamps,
        "latest_ts": latest_ts,
        "next_video_idx": next_idx,
    }


def compute_effective_newer_than(batch_accounts: list[str], start_date: str, db_profiles: dict[str, dict]) -> str:
    """
    Use the tightest safe `onlyPostsNewerThan` for the batch:
    if every account in the batch already has curated data newer than `start_date`,
    start from the earliest `latest_ts` in the batch (as YYYY-MM-DD or ISO without trailing Z);
    otherwise fall back to `start_date`.
    """
    start_iso = f"{start_date}T00:00:00"
    latest_list = []
    for acc in batch_accounts:
        lts = db_profiles[acc]["latest_ts"]
        if not lts:
            return start_date
        lts_clean = lts.split(".")[0].rstrip("Z")
        if lts_clean <= start_iso:
            return start_date
        latest_list.append(lts_clean)
    if not latest_list:
        return start_date
    return min(latest_list)


# ---------------------------------------------------------------------------
# Media & Curation Helpers
# ---------------------------------------------------------------------------
def download_file(url: str, dest_path: Path, timeout: int = 40) -> bool:
    try:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(url, headers=REQUEST_HEADERS, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            with open(dest_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 64):
                    if chunk:
                        f.write(chunk)
        return True
    except Exception as e:
        print(f"      [!] 下載失敗: {e}")
        if dest_path.exists():
            dest_path.unlink()
        return False


def evaluate_transcript_via_gemini(transcript_text: str, duration_sec: float, max_retries: int = 3) -> dict:
    payload = {"transcript_text": transcript_text, "duration_sec": duration_sec}
    for attempt in range(1, max_retries + 1):
        try:
            res = requests.post(EVALUATOR_ENDPOINT, json=payload, timeout=25)
            res.raise_for_status()
            return res.json()
        except Exception as e:
            if attempt < max_retries:
                time.sleep(1.5)
            else:
                return {"qualified": False, "reasoning": f"遠端連線異常: {e}"}


def check_audio_stream_exists(audio_file_path: Path) -> bool:
    if not audio_file_path.exists() or audio_file_path.stat().st_size == 0:
        return False
    if shutil.which("ffprobe") is not None:
        cmd = [
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=codec_type",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(audio_file_path),
        ]
        try:
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=True)
            return "audio" in res.stdout.strip().lower()
        except Exception:
            pass
    if shutil.which("ffmpeg") is not None:
        try:
            res = subprocess.run(["ffmpeg", "-i", str(audio_file_path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            output = res.stderr.lower()
            return "audio:" in output or "stream #0:1" in output or "stream #0:0: audio" in output
        except Exception:
            pass
    return audio_file_path.stat().st_size > 2048


def is_talking_head_video(video_url: str, min_presence_ratio: float = MIN_FACE_PRESENCE_RATIO) -> tuple[bool, str]:
    cap = cv2.VideoCapture(video_url)
    if not cap.isOpened():
        return True, "無法讀取視訊串流，跳過視覺快篩"
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or total_frames <= 0 or not Path(FACE_MODEL_PATH).exists():
        cap.release()
        return True, "缺少模型或畫面無效，跳過快篩"

    duration_sec = total_frames / fps
    num_samples = min(25, max(8, int(duration_sec)))
    step = max(1, total_frames // num_samples)
    face_detected_count = 0
    checked_count = 0

    try:
        base_options = python.BaseOptions(model_asset_path=FACE_MODEL_PATH)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
        )
        with vision.FaceLandmarker.create_from_options(options) as detector:
            for i in range(num_samples):
                cap.set(cv2.CAP_PROP_POS_FRAMES, i * step)
                ret, frame = cap.read()
                if not ret or frame is None:
                    continue
                checked_count += 1
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                detection = detector.detect(mp_image)
                if detection.face_landmarks:
                    face_detected_count += 1
    except Exception as e:
        cap.release()
        return True, f"視覺快篩異常 ({e})，跳過"

    cap.release()
    if checked_count == 0:
        return True, "抽樣幀為空"
    face_ratio = face_detected_count / checked_count
    if face_ratio < min_presence_ratio:
        return False, f"非真人持續口播 (人臉出鏡率僅 {face_ratio*100:.1f}%，低於 {min_presence_ratio*100:.0f}% 門檻)"
    return True, f"通過口播檢驗 (人臉出鏡率: {face_ratio*100:.1f}%)"


def resize_and_pad_frame(frame, target_w, target_h):
    h, w = frame.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)
    top = (target_h - new_h) // 2
    bottom = target_h - new_h - top
    left = (target_w - new_w) // 2
    right = target_w - new_w - left
    return cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[0, 0, 0])


def ensure_video_aligned(video_path: Path) -> bool:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if w != TARGET_WIDTH or h != TARGET_HEIGHT:
        print(f"   📐 檢測到原始解析度為 {w}x{h}，正在對齊至 {TARGET_WIDTH}x{TARGET_HEIGHT}...")
        temp_output = video_path.parent / f"{video_path.stem}_temp_aligned.mp4"
        if shutil.which("ffmpeg") is not None:
            vf = (
                f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=decrease,"
                f"pad={TARGET_WIDTH}:{TARGET_HEIGHT}:(ow-iw)/2:(oh-ih)/2:black"
            )
            cmd = [
                "ffmpeg", "-y", "-i", str(video_path),
                "-vf", vf, "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-c:a", "copy",
                str(temp_output),
            ]
            try:
                subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                video_path.unlink()
                temp_output.rename(video_path)
                return True
            except Exception:
                pass
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        out = cv2.VideoWriter(str(temp_output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (TARGET_WIDTH, TARGET_HEIGHT))
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            out.write(resize_and_pad_frame(frame, TARGET_WIDTH, TARGET_HEIGHT))
        cap.release()
        out.release()
        video_path.unlink()
        temp_output.rename(video_path)
    return True


# ---------------------------------------------------------------------------
# Apify Batch Scraper (Official Schema + Token Minimized)
# ---------------------------------------------------------------------------
def build_apify_run_input(
    batch_accounts: list[str],
    effective_newer_than: str,
    max_reels: int,
    skip_pinned: bool,
    include_shares_count: bool = False,
) -> dict:
    return {
        "username": [f"https://www.instagram.com/{acc}/" for acc in batch_accounts],
        "resultsLimit": max_reels,
        "onlyPostsNewerThan": effective_newer_than,
        "skipPinnedPosts": skip_pinned,
        "skipTrialReels": True,
        "includeSharesCount": include_shares_count,
        "includeTranscript": False,
        "includeDownloadedVideo": False,
    }


def scrape_batch_reels(
    batch_accounts: list[str],
    effective_newer_than: str,
    max_reels: int,
    skip_pinned: bool,
    apify_token: str,
    window_raw_dir: Path,
    include_shares_count: bool = False,
) -> dict[str, Path]:
    """Call Apify once for up to batch_size creators and archive raw JSONs per account."""
    client = ApifyClient(apify_token)
    run_input = build_apify_run_input(
        batch_accounts, effective_newer_than, max_reels, skip_pinned, include_shares_count=include_shares_count
    )

    print("\n" + "=" * 80)
    print(f"🚀 [Scraper] 啟動 Apify 批次爬取 ({len(batch_accounts)} 帳號): {', '.join(batch_accounts[:5])}{'...' if len(batch_accounts) > 5 else ''}")
    print(
        f"   - onlyPostsNewerThan: {effective_newer_than} | resultsLimit/profile: {max_reels} | "
        f"skipPinnedPosts: {skip_pinned} | includeSharesCount: {include_shares_count}"
    )
    print("=" * 80)

    run = client.actor("apify/instagram-reel-scraper").call(run_input=run_input)
    dataset_id = getattr(run, "default_dataset_id", None) or getattr(run, "defaultDatasetId", None)
    if dataset_id is None and isinstance(run, dict):
        dataset_id = run.get("defaultDatasetId")

    dataset_items = list(client.dataset(dataset_id).iterate_items())
    print(f"[+] Apify 批次完成 (Dataset ID: {dataset_id})，共回傳 {len(dataset_items)} 筆原始項目。")

    grouped = {acc.lower(): [] for acc in batch_accounts}
    for item in dataset_items:
        owner = str(item.get("ownerUsername") or "").strip().lower()
        if owner in grouped:
            grouped[owner].append(item)

    out_paths = {}
    for acc in batch_accounts:
        acc_l = acc.lower()
        out_fp = window_raw_dir / f"{acc_l}.json"
        atomic_write_json(out_fp, grouped[acc_l])
        out_paths[acc_l] = out_fp
    return out_paths


def backfill_shares_count_for_window(
    accounts: list[str],
    start_iso: str,
    end_iso: str,
    apify_token: str,
    batch_size: int = 50,
) -> tuple[int, int]:
    """
    Stage 2 token-minimized backfill: fetch `sharesCount` ONLY for qualified reels in [start_iso, end_iso]
    whose `sharesCount` is currently None, via direct reel URLs.
    Returns (updated_records_count, target_records_count).
    """
    acc_records: dict[str, list[dict]] = {}
    targets: list[tuple[str, int, str, str, str]] = []  # (acc, rec_idx, url, id, shortCode)

    for acc in accounts:
        src = LOCAL_REELS_DATA_DIR / f"{acc}.json"
        if not src.exists():
            src = OUTPUT_REELS_DATA_DIR / f"{acc}.json"
        if not src.exists():
            continue
        try:
            recs = json.loads(src.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(recs, list):
            continue
        acc_records[acc] = recs
        for r_idx, r in enumerate(recs):
            ts = str(r.get("timestamp") or "").strip()
            if not ts or ts < start_iso or ts > end_iso:
                continue
            if r.get("sharesCount") is not None:
                continue
            rid = str(r.get("id") or "").strip()
            sc = str(r.get("shortCode") or "").strip()
            url = str(r.get("url") or "").strip() or (f"https://www.instagram.com/reel/{sc}/" if sc else "")
            if url:
                targets.append((acc, r_idx, url, rid, sc))

    if not targets:
        print("\n[+] [Stage 2 sharesCount] 視窗內所有合格影片皆已具備 sharesCount，無需補抓。")
        return 0, 0

    print("\n" + "=" * 80)
    print(f"💎 [Stage 2 sharesCount] 僅針對視窗內 {len(targets)} 支合格影片補抓 sharesCount (省下未入選與非視窗影片之 $0.006/支費用)")
    print("=" * 80)

    client = ApifyClient(apify_token)
    updated_total = 0
    touched_accounts: set[str] = set()

    for b_start in range(0, len(targets), max(1, batch_size)):
        chunk = targets[b_start : b_start + max(1, batch_size)]
        b_num = (b_start // max(1, batch_size)) + 1
        b_total = (len(targets) + max(1, batch_size) - 1) // max(1, batch_size)
        url_batch = [t[2] for t in chunk]

        run_input = {
            "username": url_batch,
            "resultsLimit": 1,
            "includeSharesCount": True,
            "includeTranscript": False,
            "includeDownloadedVideo": False,
        }
        print(f"  >>> Stage 2 Batch [{b_num}/{b_total}] ({len(url_batch)} 支合格影片 URL)")
        try:
            run = client.actor("apify/instagram-reel-scraper").call(run_input=run_input)
            dataset_id = getattr(run, "default_dataset_id", None) or getattr(run, "defaultDatasetId", None)
            if dataset_id is None and isinstance(run, dict):
                dataset_id = run.get("defaultDatasetId")
            items = list(client.dataset(dataset_id).iterate_items())
        except Exception as e:
            print(f"  [-] Stage 2 Batch {b_num} Apify 失敗: {e}")
            continue

        by_id = {}
        by_sc = {}
        for it in items:
            iid = str(it.get("id") or "").strip()
            isc = str(it.get("shortCode") or "").strip()
            if iid:
                by_id[iid] = it
            if isc:
                by_sc[isc] = it

        batch_updated = 0
        for acc, r_idx, _url, rid, sc in chunk:
            hit = by_id.get(rid) or by_sc.get(sc)
            if not hit:
                continue
            rec = acc_records[acc][r_idx]
            if hit.get("sharesCount") is not None:
                rec["sharesCount"] = hit["sharesCount"]
                batch_updated += 1
                updated_total += 1
                touched_accounts.add(acc)
            for metric_k in ("videoPlayCount", "likesCount", "commentsCount"):
                if hit.get(metric_k) is not None:
                    rec[metric_k] = hit[metric_k]

        print(f"  [+] Stage 2 Batch {b_num} 回傳 {len(items)} 筆，成功補齊 sharesCount: {batch_updated}/{len(chunk)}")

    for acc in sorted(touched_accounts):
        if OUTPUT_REELS_DATA_DIR.exists():
            atomic_write_json(OUTPUT_REELS_DATA_DIR / f"{acc}.json", acc_records[acc])
        if LOCAL_REELS_DATA_DIR.exists():
            atomic_write_json(LOCAL_REELS_DATA_DIR / f"{acc}.json", acc_records[acc])

    print(f"[+] Stage 2 完成：共補齊 {updated_total}/{len(targets)} 支合格影片 sharesCount（同步 {len(touched_accounts)} 個帳號 JSON）。")
    return updated_total, len(targets)


# ---------------------------------------------------------------------------
# Incremental Ascending Curator
# ---------------------------------------------------------------------------
def curate_account_window(
    account_id: str,
    raw_json_path: Path,
    start_iso: str,
    end_iso: str,
    state: dict,
) -> tuple[int, int]:
    """
    Filter raw items to [start_iso, end_iso], deduplicate against existing DB + rejected_ids,
    sort ASCENDING, and append as video_{N+1:03d} to D:\\reelsData and reelsData/.
    Returns (newly_added_count, total_curated_count).
    """
    try:
        raw_items = json.loads(raw_json_path.read_text(encoding="utf-8"))
    except Exception:
        content = raw_json_path.read_text(encoding="utf-8", errors="replace")
        raw_items = json.loads(re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", content), strict=False)

    if not isinstance(raw_items, list):
        return 0, get_account_db_profile(account_id)["next_video_idx"] - 1

    db = get_account_db_profile(account_id)
    curated_records = list(db["records"])
    next_video_idx = db["next_video_idx"]

    acc_state = state["accounts"].setdefault(account_id, {})
    rejected_ids = set(acc_state.get("rejected_ids", []))

    # 1. Strict window + ownerUsername + deduplication filter
    candidates = []
    seen_in_batch = set()
    for item in raw_items:
        owner = str(item.get("ownerUsername") or "").strip().lower()
        if owner != account_id.lower():
            continue
        ts = str(item.get("timestamp") or "").strip()
        if not ts or ts < start_iso or ts > end_iso:
            continue

        rid = str(item.get("id") or "").strip()
        sc = str(item.get("shortCode") or "").strip()
        dedup_key = rid or sc or ts
        if dedup_key in seen_in_batch:
            continue
        if (rid and rid in db["ids"]) or (sc and sc in db["shortcodes"]) or (ts in db["timestamps"]):
            continue
        if (rid and rid in rejected_ids) or (sc and sc in rejected_ids):
            continue

        seen_in_batch.add(dedup_key)
        candidates.append(item)

    # 2. Sort ASCENDING by (timestamp, id, shortCode)
    candidates.sort(key=lambda x: (str(x.get("timestamp") or ""), str(x.get("id") or ""), str(x.get("shortCode") or "")))

    print(f"\n🔍 [Curator] @{account_id}: 視窗內去重後共有 {len(candidates)} 支待審查新片 (現有累計 {len(curated_records)} 支)")
    if not candidates:
        return 0, len(curated_records)

    account_dest_dir = OUTPUT_REELS_DIR / account_id
    account_dest_dir.mkdir(parents=True, exist_ok=True)
    ext_json_path = OUTPUT_REELS_DATA_DIR / f"{account_id}.json"
    loc_json_path = LOCAL_REELS_DATA_DIR / f"{account_id}.json"

    # Guard against overwriting any existing video_NNN.mp4 on disk
    for existing_mp4 in account_dest_dir.glob("video_*.mp4"):
        m = re.search(r"video_(\d+)", existing_mp4.stem)
        if m:
            next_video_idx = max(next_video_idx, int(m.group(1)) + 1)

    passed_count = 0
    for idx, item in enumerate(candidates, 1):
        item_ts = str(item.get("timestamp") or "")
        rid = str(item.get("id") or "").strip()
        sc = str(item.get("shortCode") or "").strip()
        duration = float(item.get("videoDuration", 0.0) or 0.0)
        audio_url = item.get("audioUrl") or item.get("videoUrl")
        video_url = item.get("videoUrl")

        print(f"  [{idx}/{len(candidates)}] 審查新片 (時間: {item_ts}, 長度: {duration:.1f}s)")
        music_info = item.get("musicInfo") or {}
        if music_info.get("should_mute_audio") is True or not audio_url:
            print("    [✗ 排除] 音訊無效或靜音")
            if rid:
                rejected_ids.add(rid)
            if sc:
                rejected_ids.add(sc)
            continue

        if video_url:
            has_person, visual_reason = is_talking_head_video(video_url)
            if not has_person:
                print(f"    [✗ 排除] {visual_reason}")
                if rid:
                    rejected_ids.add(rid)
                if sc:
                    rejected_ids.add(sc)
                continue

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_audio:
            tmp_audio_path = Path(tmp_audio.name)

        try:
            if not download_file(audio_url, tmp_audio_path):
                print("    [✗ 排除] 音軌下載失敗")
                continue
            if not check_audio_stream_exists(tmp_audio_path):
                print("    [✗ 排除] 無有效音軌")
                if rid:
                    rejected_ids.add(rid)
                continue

            segments = transcribe_chinese_with_sensevoice(tmp_audio_path)
            text_chunks = []
            for s in segments:
                t = s.get("text", "") if isinstance(s, dict) else s
                if isinstance(t, (tuple, list)):
                    text_chunks.append(" ".join(str(x) for x in t))
                elif t:
                    text_chunks.append(str(t))
            full_text = "".join(text_chunks).strip()
            if not full_text:
                print("    [✗ 排除] 逐字稿為空")
                if rid:
                    rejected_ids.add(rid)
                continue

            eval_res = evaluate_transcript_via_gemini(full_text, duration)
            is_qualified = eval_res.get("qualified", False) and eval_res.get("confidence_score", 0.0) >= 0.70
            reasoning = eval_res.get("reasoning", "無說明")
            topic = eval_res.get("primary_topic", "未分類")
        finally:
            if tmp_audio_path.exists():
                tmp_audio_path.unlink()

        if is_qualified:
            video_prefix = f"video_{next_video_idx:03d}"
            video_filename = f"{video_prefix}.mp4"
            audio_filename = f"{video_prefix}.mp3"

            print(f"    [✓ 合格入庫] 升冪接續編號: {video_prefix} | 主題: {topic}")
            final_video_path = account_dest_dir / video_filename
            final_audio_path = account_dest_dir / audio_filename

            v_ok = False
            a_ok = False
            with tempfile.TemporaryDirectory(prefix="reels_stage_") as stage_dir_str:
                stage_dir = Path(stage_dir_str)
                stage_video = stage_dir / video_filename
                stage_audio = stage_dir / audio_filename

                v_ok = download_file(video_url, stage_video) if video_url else False
                if v_ok and stage_video.exists():
                    ensure_video_aligned(stage_video)

                if item.get("audioUrl"):
                    a_ok = download_file(item["audioUrl"], stage_audio)
                if (not a_ok) and v_ok and stage_video.exists() and shutil.which("ffmpeg") is not None:
                    try:
                        subprocess.run(
                            ["ffmpeg", "-y", "-i", str(stage_video), "-vn", "-q:a", "2", str(stage_audio)],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            check=True,
                        )
                        a_ok = stage_audio.exists() and stage_audio.stat().st_size > 0
                    except Exception as e:
                        print(f"      [!] 由影片抽取音軌失敗: {e}")

                if v_ok and stage_video.exists():
                    safe_copy_file(stage_video, final_video_path)
                if a_ok and stage_audio.exists():
                    safe_copy_file(stage_audio, final_audio_path)

            record = dict(item)
            record.update(
                {
                    "video_id": video_prefix,
                    "local_video_file": video_filename,
                    "local_audio_file": audio_filename,
                    "video_file_exists": v_ok,
                    "audio_file_exists": a_ok,
                    "transcript": full_text,
                    "curation_result": eval_res,
                }
            )
            curated_records.append(record)
            if rid:
                db["ids"].add(rid)
            if sc:
                db["shortcodes"].add(sc)
            if item_ts:
                db["timestamps"].add(item_ts)

            passed_count += 1
            next_video_idx += 1

            # Sync both external GDrive reelsData and local reelsData/
            if OUTPUT_REELS_DATA_DIR.exists():
                atomic_write_json(ext_json_path, curated_records)
            if LOCAL_REELS_DATA_DIR.exists():
                atomic_write_json(loc_json_path, curated_records)
        else:
            is_transient_err = any(
                marker in str(reasoning)
                for marker in ("遠端連線異常", "Server Error", "缺少 GEMINI_API_KEY")
            )
            if is_transient_err:
                print(f"    [! 暫時性錯誤，不列入黑名單] 理由: {reasoning}")
            else:
                print(f"    [✗ 排除] 理由: {reasoning}")
                if rid:
                    rejected_ids.add(rid)
                if sc:
                    rejected_ids.add(sc)

        time.sleep(0.4)

    acc_state["rejected_ids"] = sorted(rejected_ids)
    save_scrape_state(state)
    return passed_count, len(curated_records)


def main():
    parser = argparse.ArgumentParser(description="Monthly incremental IG Reels scraper & ascending curator.")
    parser.add_argument("--month", type=str, default=None, help="目標月份 (YYYY-MM，例如 2026-10)；預設自動取前兩個月。")
    parser.add_argument("--start-date", type=str, default=None, help="自訂起始日 (YYYY-MM-DD)，需搭配 --end-date。")
    parser.add_argument("--end-date", type=str, default=None, help="自訂結束日 (YYYY-MM-DD)，需搭配 --start-date。")
    parser.add_argument("--max-reels", type=int, default=30, help="每個帳號單月抓取上限 (預設 30)。")
    parser.add_argument("--batch-size", type=int, default=20, help="單次 Apify Actor 合併抓取的帳號數 (預設 20)。")
    parser.add_argument("--include-pinned", action="store_true", help="是否包含置頂影片 (預設跳過以省 tokens)。")
    parser.add_argument("--accounts", type=str, default=None, help="逗號分隔之指定帳號列表。")
    parser.add_argument("--accounts-file", type=str, default=None, help="指定帳號清單 .txt 檔案。")
    parser.add_argument("--curate-only", action="store_true", help="跳過 Apify，直接清洗 raw_data/<window_tag>/ 現有 JSON。")
    parser.add_argument("--single-stage-shares", action="store_true", help="停用兩階段省費模式，在 Stage 1 即開啟 includeSharesCount。")
    parser.add_argument("--backfill-shares-only", action="store_true", help="僅執行 Stage 2：對視窗內缺 sharesCount 的合格影片補抓 sharesCount。")
    parser.add_argument("--shares-batch-size", type=int, default=50, help="Stage 2 直接 URL 補抓 sharesCount 的每批數量 (預設 50)。")
    parser.add_argument("--force-rescrape", action="store_true", help="忽略 scrape_state.json 的已完成紀錄重新爬取。")
    parser.add_argument("--dry-run", action="store_true", help="僅預覽目標視窗、批次、去重與 Apify input，不執行任何網路請求。")
    args = parser.parse_args()

    window_tag, start_date, end_date, start_iso, end_iso = resolve_window(args.month, args.start_date, args.end_date)
    skip_pinned = not args.include_pinned
    stage1_shares = bool(args.single_stage_shares)
    accounts = load_accounts(args.accounts, args.accounts_file)
    if not accounts:
        print("[-] 找不到任何有效創作者帳號。")
        return

    if args.backfill_shares_only:
        apify_token = os.getenv("APIFY_API_TOKEN")
        if not apify_token:
            apify_token = input("👉 請輸入你的 Apify API Token (或在 .env 設定 APIFY_API_TOKEN): ").strip()
            if not apify_token:
                print("[-] 缺少 Apify Token，終止。")
                return
        backfill_shares_count_for_window(
            accounts=accounts,
            start_iso=start_iso,
            end_iso=end_iso,
            apify_token=apify_token,
            batch_size=args.shares_batch_size,
        )
        return

    state = load_scrape_state()
    db_profiles = {acc: get_account_db_profile(acc) for acc in accounts}

    pending_accounts = []
    skipped_completed = []
    for acc in accounts:
        completed = state["accounts"].get(acc, {}).get("completed_windows", [])
        if (window_tag in completed) and not args.force_rescrape:
            skipped_completed.append(acc)
        else:
            pending_accounts.append(acc)

    window_raw_dir = RAW_DATA_DIR / window_tag
    cached_accounts = []
    scrape_needed_accounts = []
    for acc in pending_accounts:
        rp = window_raw_dir / f"{acc}.json"
        if (not args.curate_only) and (not args.force_rescrape) and rp.exists():
            cached_accounts.append(acc)
        else:
            scrape_needed_accounts.append(acc)

    apify_targets = pending_accounts if args.curate_only else scrape_needed_accounts
    batches = [
        apify_targets[i : i + max(1, args.batch_size)]
        for i in range(0, len(apify_targets), max(1, args.batch_size))
    ]

    print("=" * 88)
    print("【Instagram Reels 每月增量採集與升冪入庫引擎】")
    print("=" * 88)
    print(f"  - 目標視窗 ({window_tag}): {start_iso}  -->  {end_iso}")
    print(f"  - 創作者總數: {len(accounts)} | 已完成略過: {len(skipped_completed)} | 快取待清洗: {len(cached_accounts)} | 待抓取: {len(scrape_needed_accounts)}")
    print(f"  - Apify 設定: batch_size={args.batch_size} ({len(batches)} batches) | resultsLimit={args.max_reels} | skipPinnedPosts={skip_pinned} | stage1_includeSharesCount={stage1_shares}")
    print(f"  - Raw 暫存目錄: {window_raw_dir}")

    if args.dry_run:
        print("\n[DRY-RUN] 預覽前 2 個批次之 Apify run_input (不發送任何網路請求):")
        for b_idx, batch in enumerate(batches[:2], 1):
            eff_newer = compute_effective_newer_than(batch, start_date, db_profiles)
            sample_input = build_apify_run_input(
                batch, eff_newer, args.max_reels, skip_pinned, include_shares_count=stage1_shares
            )
            print(f"\n--- Batch {b_idx}/{len(batches)} (size={len(batch)}, effective_onlyPostsNewerThan={eff_newer}) ---")
            print(json.dumps({**sample_input, "username": sample_input["username"][:3] + (["..."] if len(batch) > 3 else [])}, ensure_ascii=False, indent=2))
        print("\n[DRY-RUN] 檢查完成，未消耗任何 Apify/Gemini tokens。")
        return

    if not args.curate_only:
        # First curate any cached raw JSONs without spending Apify credits
        for acc in cached_accounts:
            rp = window_raw_dir / f"{acc}.json"
            curate_account_window(acc, rp, start_iso, end_iso, state)
            acc_st = state["accounts"].setdefault(acc, {})
            cw = set(acc_st.get("completed_windows", []))
            cw.add(window_tag)
            acc_st["completed_windows"] = sorted(cw)
            save_scrape_state(state)

        apify_token = None
        if batches:
            apify_token = os.getenv("APIFY_API_TOKEN")
            if not apify_token:
                apify_token = input("👉 請輸入你的 Apify API Token (或在 .env 設定 APIFY_API_TOKEN): ").strip()
                if not apify_token:
                    print("[-] 缺少 Apify Token，終止。")
                    return

            window_raw_dir.mkdir(parents=True, exist_ok=True)
            for b_idx, batch in enumerate(batches, 1):
                eff_newer = compute_effective_newer_than(batch, start_date, db_profiles)
                print(f"\n>>> Batch [{b_idx}/{len(batches)}]")
                try:
                    raw_paths = scrape_batch_reels(
                        batch_accounts=batch,
                        effective_newer_than=eff_newer,
                        max_reels=args.max_reels,
                        skip_pinned=skip_pinned,
                        apify_token=apify_token,
                        window_raw_dir=window_raw_dir,
                        include_shares_count=stage1_shares,
                    )
                except Exception as e:
                    print(f"[-] Batch {b_idx} Apify 失敗: {e}")
                    continue

                for acc in batch:
                    rp = raw_paths.get(acc)
                    if rp and rp.exists():
                        curate_account_window(acc, rp, start_iso, end_iso, state)
                        acc_st = state["accounts"].setdefault(acc, {})
                        cw = set(acc_st.get("completed_windows", []))
                        cw.add(window_tag)
                        acc_st["completed_windows"] = sorted(cw)
                        save_scrape_state(state)

        # Stage 2: Backfill sharesCount ONLY for newly qualified reels in the window
        if not stage1_shares:
            if not apify_token:
                apify_token = os.getenv("APIFY_API_TOKEN")
            if apify_token:
                backfill_shares_count_for_window(
                    accounts=accounts,
                    start_iso=start_iso,
                    end_iso=end_iso,
                    apify_token=apify_token,
                    batch_size=args.shares_batch_size,
                )
    else:
        for acc in pending_accounts:
            rp = window_raw_dir / f"{acc}.json"
            if not rp.exists():
                continue
            curate_account_window(acc, rp, start_iso, end_iso, state)
            acc_st = state["accounts"].setdefault(acc, {})
            cw = set(acc_st.get("completed_windows", []))
            cw.add(window_tag)
            acc_st["completed_windows"] = sorted(cw)
            save_scrape_state(state)

    # Update summary
    summary = {acc: len(get_account_db_profile(acc)["records"]) for acc in accounts}
    atomic_write_json(SUMMARY_REPORT_FILE, summary)
    print("\n" + "=" * 88)
    print(f"[+] 本次視窗 ({window_tag}) 處理完成！累計合格影片總數: {sum(summary.values())} 支")
    print("=" * 88)


if __name__ == "__main__":
    main()
