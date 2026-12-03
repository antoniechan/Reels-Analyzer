#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Resilient MP3 + Transcript Timestamp Estimator (D:\reelsData -> D:\\NewReels\\)
-----------------------------------------------------------------------------
更新重點：
1. **徹底消除 `mpg123` 65536 bytes junk 訊息與無效檔案报错刷屏**：
   - 在呼叫任何音訊解碼器前，先驗證路徑為真實存在的一般檔案（`is_file()`）、非 reparse/pipe 問題且檔案大小 `> 0` bytes。
   - 優先使用 `ffmpeg` 將 `.mp3` 解碼為 16kHz 單聲道 `s16le` PCM（容錯度高於 `libmpg123`）；若退回 `librosa` 或 `soundfile`，同步遮蔽底層 C 層 `stderr`（包含 `mpg123` / `libsndfile` 警告）。
2. **精準對應 `D:\\NewReels\\` 資料夾結構**：
   - 支援 `local_audio_file`、`audio_file`、`local_video_file`、`video_file`、`video_id`、`id`、`shortcode` 與 JSON 檔名等多種鍵值比對。
   - 在 `D:\\NewReels`（含子資料夾）中尋找有效 `.mp3`，並將估算後的逐字稿與 timestamp 儲存到對應的 `D:\\NewReels\\<對應資料夾>\\<stem>_transcript.json`。
3. **安靜彙總統計**：
   - 預設關閉逐筆錯誤洗版（`VERBOSE_ERRORS = False`），批次結束時統一印出總筆數、成功數、缺 transcript 數、缺/空音檔數與損毀無法解碼數。
"""

import os
import re
import sys
import json
import math
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import NEW_REELS_DIR, NEW_REELS_DATA_DIR

try:
    import librosa
    HAS_LIBROSA = True
except ImportError:
    HAS_LIBROSA = False

VERBOSE_ERRORS = True


@contextmanager
def suppress_c_stderr():
    """暫時將 C/OS 層級的 stderr (fd=2) 導向 os.devnull，避免 mpg123/ffmpeg 原生訊息刷屏。"""
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    old_stderr_fd = os.dup(2)
    try:
        os.dup2(devnull_fd, 2)
        yield
    finally:
        try:
            os.dup2(old_stderr_fd, 2)
        finally:
            os.close(devnull_fd)
            os.close(old_stderr_fd)


# ==============================================================================
# 1. 穩健的 MP3 音軌讀取（檔案有效性預檢 + ffmpeg 優先 + 遮蔽底層 stderr）
# ==============================================================================
def is_valid_audio_file(p: Path) -> bool:
    """檢查路徑是否為真實存在、可讀取且大小大於 0 bytes 的一般檔案。"""
    if p is None:
        return False
    try:
        if not p.exists():
            return False
        st = p.stat()
        if st.st_size <= 0:
            return False
        if not p.is_file():
            return False
        with open(p, "rb") as fh:
            header = fh.read(16)
        return len(header) > 0
    except OSError:
        return False


def load_mp3_mono(mp3_path: Path, sr: int = 16000) -> np.ndarray:
    """安全讀取 .mp3 轉為單聲道 float32 波形陣列；失敗時拋出 ValueError。"""
    if not is_valid_audio_file(mp3_path):
        raise ValueError(f"無效或不存在的音訊檔案: {mp3_path}")

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        cmd = [
            ffmpeg_bin,
            "-nostdin",
            "-loglevel", "quiet",
            "-threads", "0",
            "-i", str(mp3_path),
            "-f", "s16le",
            "-ac", "1",
            "-acodec", "pcm_s16le",
            "-ar", str(sr),
            "-",
        ]
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if proc.returncode == 0 and len(proc.stdout) >= 2:
                audio = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
                if audio.size > 0 and np.isfinite(audio).all():
                    return audio
        except Exception:
            pass

    if HAS_LIBROSA:
        try:
            with suppress_c_stderr():
                y, _ = librosa.load(str(mp3_path), sr=sr, mono=True)
            y = np.asarray(y, dtype=np.float32)
            if y.size > 0 and np.isfinite(y).all():
                return y
        except Exception as e:
            raise ValueError(f"無法解碼音訊 {mp3_path.name}: {e}") from e

    raise ValueError(f"無法解碼音訊檔案: {mp3_path}")


# ==============================================================================
# 2. 自適應 RMS 能量 VAD 與純文字時間戳估算
# ==============================================================================
def detect_speech_segments(
    y: np.ndarray,
    sr: int = 16000,
    hop_ms: float = 20.0,
    win_ms: float = 40.0,
    min_speech_sec: float = 0.16,
    merge_gap_sec: float = 0.22,
    energy_percentile: float = 25.0,
):
    """基於自適應短時 RMS 能量的語音活動偵測（VAD），回傳 [(start_s, end_s), ...] 與總時長。"""
    duration_sec = len(y) / float(sr)
    if duration_sec <= 0.05:
        return [], round(duration_sec, 3)

    hop_len = max(1, int(sr * hop_ms / 1000.0))
    win_len = max(hop_len, int(sr * win_ms / 1000.0))

    padded = np.pad(y, (win_len // 2, win_len // 2), mode="reflect")
    sq = padded ** 2
    cumsum = np.cumsum(np.insert(sq, 0, 0.0))
    win_energy = (cumsum[win_len:] - cumsum[:-win_len]) / float(win_len)
    rms = np.sqrt(np.maximum(win_energy[::hop_len], 1e-12))

    db = 20.0 * np.log10(rms)
    noise_floor = np.percentile(db, energy_percentile)
    peak_db = np.percentile(db, 95)
    dynamic_range = max(6.0, peak_db - noise_floor)
    threshold_db = noise_floor + 0.28 * dynamic_range

    is_speech = db > threshold_db
    times = np.arange(len(is_speech)) * (hop_len / float(sr))

    raw_segments = []
    in_seg = False
    seg_start = 0.0
    for t, active in zip(times, is_speech):
        if active and not in_seg:
            in_seg = True
            seg_start = float(t)
        elif not active and in_seg:
            in_seg = False
            raw_segments.append([seg_start, float(t)])
    if in_seg:
        raw_segments.append([seg_start, duration_sec])

    if not raw_segments:
        margin = min(0.2, 0.02 * duration_sec)
        return [(round(margin, 3), round(max(margin + 0.05, duration_sec - margin), 3))], round(duration_sec, 3)

    merged = [raw_segments[0]]
    for st, ed in raw_segments[1:]:
        if st - merged[-1][1] <= merge_gap_sec:
            merged[-1][1] = ed
        else:
            merged.append([st, ed])

    filtered = [(round(st, 3), round(min(duration_sec, ed), 3)) for st, ed in merged if (ed - st) >= min_speech_sec]
    if not filtered:
        filtered = [(round(st, 3), round(min(duration_sec, ed), 3)) for st, ed in merged]

    return filtered, round(duration_sec, 3)


TOKEN_PATTERN = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")
CLAUSE_SPLIT_PATTERN = re.compile(r"(?<=[。！？；!?;\n，,、：:])\s*")


def tokenize_with_weights(text: str):
    """拆解中文字元與英數詞元並給予相對發音權重。"""
    tokens = []
    for match in TOKEN_PATTERN.finditer(text):
        tok = match.group(0)
        if re.match(r"[\u4e00-\u9fff]", tok):
            weight = 1.0
        else:
            weight = max(1.0, len(tok) / 3.0)
        tokens.append({
            "token": tok,
            "char_start": match.start(),
            "char_end": match.end(),
            "weight": weight,
        })
    return tokens


def align_transcript_to_segments(transcript: str, speech_segments: list, duration_sec: float):
    """將純文字逐字稿按有效發聲區段權重映射為逐字、逐句與每秒時間戳。"""
    clean_text = transcript.strip()
    if not clean_text or not speech_segments:
        return [], [], []

    tokens = tokenize_with_weights(clean_text)
    if not tokens:
        return [], [], []

    seg_durations = [max(1e-3, ed - st) for st, ed in speech_segments]
    total_speech_time = sum(seg_durations)

    raw_clauses = [c.strip() for c in CLAUSE_SPLIT_PATTERN.split(clean_text) if c.strip()]
    clause_infos = []
    cursor = 0
    for cl in raw_clauses:
        idx = clean_text.find(cl, cursor)
        if idx == -1:
            idx = cursor
        cl_tokens = tokenize_with_weights(cl)
        if cl_tokens:
            clause_infos.append({
                "text": cl,
                "char_start": idx,
                "char_end": idx + len(cl),
                "tokens": cl_tokens,
            })
        cursor = idx + len(cl)

    cum_seg_speech = np.cumsum([0.0] + seg_durations)

    def speech_time_to_real_time(s_time: float) -> float:
        s_clamped = min(max(0.0, s_time), total_speech_time)
        seg_idx = int(np.searchsorted(cum_seg_speech, s_clamped, side="right")) - 1
        seg_idx = min(max(0, seg_idx), len(speech_segments) - 1)
        offset_in_seg = s_clamped - cum_seg_speech[seg_idx]
        return speech_segments[seg_idx][0] + offset_in_seg

    total_weight = sum(t["weight"] for t in tokens)
    char_timestamps = []
    acc_weight = 0.0

    for tok in tokens:
        s_start = (acc_weight / total_weight) * total_speech_time
        acc_weight += tok["weight"]
        s_end = (acc_weight / total_weight) * total_speech_time

        r_start = speech_time_to_real_time(s_start)
        r_end = speech_time_to_real_time(s_end)
        r_mid = 0.5 * (r_start + r_end)

        char_timestamps.append({
            "token": tok["token"],
            "start": round(r_start, 3),
            "end": round(r_end, 3),
            "mid": round(r_mid, 3),
            "char_start": tok["char_start"],
            "char_end": tok["char_end"],
        })

    clause_segments = []
    tok_ptr = 0
    for cl in clause_infos:
        n_tok = len(cl["tokens"])
        if tok_ptr + n_tok <= len(char_timestamps):
            sub_toks = char_timestamps[tok_ptr:tok_ptr + n_tok]
            clause_segments.append({
                "text": cl["text"],
                "start": sub_toks[0]["start"],
                "end": sub_toks[-1]["end"],
                "token_count": n_tok,
            })
            tok_ptr += n_tok

    num_secs = max(1, int(math.ceil(duration_sec)))
    per_second = []
    for sec in range(num_secs):
        sec_start, sec_end = float(sec), float(sec + 1)
        active_toks = [
            ct["token"] for ct in char_timestamps
            if ct["mid"] >= sec_start and ct["mid"] < sec_end
        ]
        speech_overlap = 0.0
        for st, ed in speech_segments:
            overlap = max(0.0, min(sec_end, ed) - max(sec_start, st))
            speech_overlap += overlap

        per_second.append({
            "second": sec,
            "speech_ratio": round(min(1.0, speech_overlap), 3),
            "token_count": len(active_toks),
            "text_snippet": "".join(active_toks),
        })

    return char_timestamps, clause_segments, per_second


def estimate_single_video(mp3_path: Path, transcript_text: str, sr: int = 16000) -> dict:
    """估算單支 MP3 與純文字逐字稿的逐字、逐句及每秒時間戳。"""
    y = load_mp3_mono(mp3_path, sr=sr)
    speech_segments, duration_sec = detect_speech_segments(y, sr=sr)
    char_ts, clause_ts, per_second = align_transcript_to_segments(transcript_text, speech_segments, duration_sec)

    total_speech_sec = round(sum(ed - st for st, ed in speech_segments), 3)
    speaking_rate = round(len(char_ts) / max(0.1, total_speech_sec), 2)

    return {
        "audio_file": mp3_path.name,
        "transcript": transcript_text.strip(),
        "duration_sec": duration_sec,
        "active_speech_sec": total_speech_sec,
        "speech_ratio_overall": round(total_speech_sec / max(0.1, duration_sec), 3),
        "total_tokens": len(char_ts),
        "speaking_rate_tokens_per_sec": speaking_rate,
        "speech_segments": [{"start": st, "end": ed} for st, ed in speech_segments],
        "clause_segments": clause_ts,
        "char_timestamps": char_ts,
        "per_second_timeline": per_second,
    }


# ==============================================================================
# 3. D:\reelsData 逐檔逐筆讀取 transcript 並對應儲存至 D:\NewReels\
# ==============================================================================
def _iter_records_from_json(data):
    if isinstance(data, list):
        for idx, rec in enumerate(data):
            if isinstance(rec, dict):
                yield idx, rec
    elif isinstance(data, dict):
        for key in ("data", "items", "reels", "videos", "records"):
            if isinstance(data.get(key), list):
                for idx, rec in enumerate(data[key]):
                    if isinstance(rec, dict):
                        yield idx, rec
                return
        for k, v in data.items():
            if isinstance(v, dict):
                yield k, v


def _sanitize_name(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|]+', "_", str(name).strip())


def _build_rglob_index(search_dirs: list) -> dict:
    """預先建立檔名（小寫）-> 有效音訊路徑清單的索引，避免每次查詢反覆遞迴掃描硬碟。"""
    index = {}
    for base in search_dirs:
        if not base.exists():
            continue
        try:
            for p in base.rglob("*.mp3"):
                if is_valid_audio_file(p):
                    index.setdefault(p.name.lower(), []).append(p)
        except OSError:
            continue
    return index


def _resolve_mp3_and_target_dir(
    rec: dict,
    json_path: Path,
    rec_key,
    audio_search_dirs: list,
    new_reels_root: Path,
    rglob_index: dict,
):
    safe_json_stem = _sanitize_name(json_path.stem)
    rel_candidates = []
    name_candidates = []

    for field in ("local_audio_file", "audio_file", "mp3_file", "local_video_file", "video_file", "video_id", "id", "shortcode"):
        val = rec.get(field)
        if not val:
            continue
        raw_str = str(val).strip().replace("\\", "/")
        p = Path(raw_str)

        if p.is_absolute():
            cand_abs = p.with_suffix(".mp3")
            if is_valid_audio_file(cand_abs):
                rel_sub = Path(safe_json_stem)
                for b in audio_search_dirs:
                    try:
                        rel = cand_abs.parent.resolve().relative_to(b.resolve())
                        rel_sub = Path(safe_json_stem) if str(rel) == "." else rel
                        break
                    except ValueError:
                        continue
                return cand_abs, new_reels_root / rel_sub / f"{cand_abs.stem}_transcript.json"

            parts_lower = [pt.lower() for pt in p.parts]
            for anchor in ("newreels", "reels", "reelsdata"):
                if anchor in parts_lower:
                    idx = parts_lower.index(anchor)
                    sub_rel = Path(*p.parts[idx + 1:]).with_suffix(".mp3")
                    rel_candidates.append(sub_rel)
                    break

        mp3_name = p.name if p.suffix.lower() == ".mp3" else f"{p.stem}.mp3"
        name_candidates.append(mp3_name)
        if len(p.parts) > 1 and not p.is_absolute():
            rel_candidates.append(p.with_suffix(".mp3"))

    for nm in list(name_candidates):
        rel_candidates.append(Path(safe_json_stem) / nm)

    name_candidates.append(f"{safe_json_stem}.mp3")
    name_candidates.append(f"{safe_json_stem}_{rec_key}.mp3")

    found_mp3 = None
    for base_dir in audio_search_dirs:
        if not base_dir.exists():
            continue
        for rel in rel_candidates:
            cand = base_dir / rel
            if is_valid_audio_file(cand):
                found_mp3 = cand
                break
        if found_mp3:
            break

        for nm in name_candidates:
            cand = base_dir / nm
            if is_valid_audio_file(cand):
                found_mp3 = cand
                break
        if found_mp3:
            break

    if found_mp3 is None:
        for nm in name_candidates:
            matches = rglob_index.get(nm.lower())
            if matches:
                # 優先挑選路徑中包含 safe_json_stem 的匹配項
                preferred = [m for m in matches if safe_json_stem.lower() in [pt.lower() for pt in m.parts]]
                found_mp3 = preferred[0] if preferred else matches[0]
                break

    if found_mp3 is not None:
        mirrored_sub = None
        for base_dir in audio_search_dirs:
            try:
                rel_parent = found_mp3.parent.resolve().relative_to(base_dir.resolve())
                if str(rel_parent) != ".":
                    mirrored_sub = rel_parent
                break
            except ValueError:
                continue

        target_dir = new_reels_root / (mirrored_sub if mirrored_sub is not None else safe_json_stem)
        out_stem = found_mp3.stem
    else:
        target_dir = new_reels_root / safe_json_stem
        rec_id = rec.get("id") or rec.get("video_id") or rec.get("shortcode") or f"{safe_json_stem}_{rec_key}"
        out_stem = _sanitize_name(str(rec_id))

    return found_mp3, target_dir / f"{out_stem}_transcript.json"


def batch_export_to_new_reels(
    reels_data_dir: str = str(NEW_REELS_DATA_DIR),
    new_reels_dir: str = str(NEW_REELS_DIR),
    extra_audio_dirs: list = None,
    save_plain_txt_alongside: bool = False,
):
    """走訪 D:\reelsData 所有 .json 的每筆資料，提取 transcript 並估算時間戳存入 D:\\NewReels\\。"""
    reels_data_root = Path(reels_data_dir)
    new_reels_root = Path(new_reels_dir)
    new_reels_root.mkdir(parents=True, exist_ok=True)

    audio_search_dirs = []
    if extra_audio_dirs:
        for d in extra_audio_dirs:
            p = Path(d)
            if p not in audio_search_dirs:
                audio_search_dirs.append(p)
    else:
        for cand in (NEW_REELS_DIR, new_reels_root):
            if cand not in audio_search_dirs:
                audio_search_dirs.append(cand)

    json_files = sorted(reels_data_root.rglob("*.json"))
    print(f"[*] 在 {reels_data_root} 找到 {len(json_files)} 個 .json 檔案，建立音檔索引中...")
    rglob_index = _build_rglob_index(audio_search_dirs)
    print(f"[*] 音檔索引完成（共收錄 {sum(len(v) for v in rglob_index.values())} 個有效 .mp3），開始處理...")

    total_records = 0
    processed_records = 0
    missing_transcript = 0
    missing_or_empty_audio = 0
    corrupt_audio = 0

    for jf in json_files:
        try:
            with open(jf, "r", encoding="utf-8") as f:
                raw_json = json.load(f)
        except Exception as e:
            if VERBOSE_ERRORS:
                print(f"[!] 讀取 {jf.name} 失敗：{e}")
            continue

        for rec_key, rec in _iter_records_from_json(raw_json):
            total_records += 1
            transcript = rec.get("transcript")
            if not isinstance(transcript, str) or not transcript.strip():
                missing_transcript += 1
                continue

            mp3_path, out_json_path = _resolve_mp3_and_target_dir(
                rec=rec,
                json_path=jf,
                rec_key=rec_key,
                audio_search_dirs=audio_search_dirs,
                new_reels_root=new_reels_root,
                rglob_index=rglob_index,
            )

            if mp3_path is None or not is_valid_audio_file(mp3_path):
                missing_or_empty_audio += 1
                continue

            try:
                est = estimate_single_video(mp3_path, transcript)
            except Exception as e:
                corrupt_audio += 1
                if VERBOSE_ERRORS:
                    print(f"[!] 音訊無法解碼（{jf.name} / {mp3_path}）：{e}")
                continue

            out_json_path.parent.mkdir(parents=True, exist_ok=True)
            rec_id = rec.get("id") or rec.get("video_id") or rec.get("shortcode") or f"{jf.stem}_{rec_key}"

            payload = {
                "source_json": jf.name,
                "record_id": rec_id,
                "local_audio_file": str(mp3_path),
                **est,
            }
            with open(out_json_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)

            if save_plain_txt_alongside:
                out_json_path.with_suffix(".txt").write_text(transcript.strip(), encoding="utf-8")

            processed_records += 1
            if processed_records % 100 == 0:
                print(f"    已處理並儲存 {processed_records} 筆至 {new_reels_root}...")

    print("-" * 95)
    print(
        f"[+] 批次處理完成：總資料筆數={total_records} | 成功輸出={processed_records} | "
        f"無 transcript={missing_transcript} | 找不到/空音檔={missing_or_empty_audio} | 損毀無法解碼={corrupt_audio}"
    )
    print(f"[+] 所有逐字稿與時間戳已對應儲存於：{new_reels_root}")


if __name__ == "__main__":
    batch_export_to_new_reels(
        reels_data_dir=str(NEW_REELS_DATA_DIR),
        new_reels_dir=str(NEW_REELS_DIR),
        extra_audio_dirs=[str(NEW_REELS_DIR)],
        save_plain_txt_alongside=False,
    )
