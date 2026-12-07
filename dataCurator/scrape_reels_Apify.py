#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Instagram Reels Apify Scraper Integration (Official Schema)
-----------------------------------------------------------
使用 `apify/instagram-reel-scraper` 官方輸入參數 (`onlyPostsNewerThan`, `skipPinnedPosts`)
抓取單一帳號指定日期之後的 Reels，並輸出為 `raw_data/<username>.json`。
"""

import argparse
import json
import os
from pathlib import Path
import sys

from apify_client import ApifyClient
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DATA_CURATOR_DIR, ROOT_DIR

ENV_PATH = ROOT_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)

TARGET_USERNAME = "dd_hea1th"
MAX_REELS_PER_PROFILE = 30
NEWER_THAN_DATE = "2026-10-01"

SKIP_TRIAL_REELS = True
SKIP_PINNED_POSTS = True
INCLUDE_SHARES_COUNT = True

OUTPUT_DIR = DATA_CURATOR_DIR / "raw_data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def scrape_reels_for_user(
    username: str,
    max_reels: int = MAX_REELS_PER_PROFILE,
    newer_than: str = NEWER_THAN_DATE,
    skip_pinned: bool = SKIP_PINNED_POSTS,
    output_dir: Path = OUTPUT_DIR,
    dry_run: bool = False,
):
    target_url = f"https://www.instagram.com/{username}/"
    run_input = {
        "username": [target_url],
        "resultsLimit": max_reels,
        "onlyPostsNewerThan": newer_than,
        "skipTrialReels": SKIP_TRIAL_REELS,
        "skipPinnedPosts": skip_pinned,
        "includeSharesCount": INCLUDE_SHARES_COUNT,
        "includeTranscript": False,
        "includeDownloadedVideo": False,
    }

    print("=" * 70)
    print("🚀 Apify Instagram Reel Scraper")
    print(f"  - 目標帳號:         {username}")
    print(f"  - 抓取上限:         {max_reels} 支")
    print(f"  - 發布日期大於:     {newer_than} (onlyPostsNewerThan)")
    print(f"  - 略過置頂影片:     {skip_pinned} (skipPinnedPosts)")
    print(f"  - 略過試播影片:     {SKIP_TRIAL_REELS}")
    print(f"  - 包含分享數統計:   {INCLUDE_SHARES_COUNT}")
    print("=" * 70)

    if dry_run:
        print("[DRY-RUN] run_input 預覽（不執行任何 Apify 請求）:")
        print(json.dumps(run_input, ensure_ascii=False, indent=2))
        return None

    api_token = os.getenv("APIFY_API_TOKEN")
    if not api_token:
        api_token = input("👉 請輸入你的 Apify API Token (或在 .env 設定 APIFY_API_TOKEN): ").strip()
        if not api_token:
            print("[-] 錯誤：缺少 Apify API Token，終止執行。")
            return None

    client = ApifyClient(api_token)
    try:
        print("[*] 正在向 Apify 提交任務並等待執行完成...")
        run = client.actor("apify/instagram-reel-scraper").call(run_input=run_input)
        dataset_id = getattr(run, "default_dataset_id", None) or getattr(run, "defaultDatasetId", None)
        if dataset_id is None and isinstance(run, dict):
            dataset_id = run.get("defaultDatasetId")

        dataset_items = client.dataset(dataset_id).list_items().items
        print(f"[+] 成功獲取 {len(dataset_items)} 筆 Reels 數據。")

        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / f"{username}.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(dataset_items, f, ensure_ascii=False, indent=2)

        print(f"🎉 檔案已成功儲存至: {output_file.resolve()}")
        return output_file
    except Exception as e:
        print(f"[-] Apify 爬取失敗: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description="Single-account Apify IG Reel Scraper")
    parser.add_argument("--username", type=str, default=TARGET_USERNAME)
    parser.add_argument("--newer-than", type=str, default=NEWER_THAN_DATE)
    parser.add_argument("--max-reels", type=int, default=MAX_REELS_PER_PROFILE)
    parser.add_argument("--include-pinned", action="store_true")
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    scrape_reels_for_user(
        username=args.username.strip().lstrip("@"),
        max_reels=args.max_reels,
        newer_than=args.newer_than,
        skip_pinned=not args.include_pinned,
        output_dir=Path(args.output_dir),
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
