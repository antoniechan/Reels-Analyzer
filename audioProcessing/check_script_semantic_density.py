#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Standalone Script Semantic Density & Discourse Checker (No Audio/Video Required)
--------------------------------------------------------------------------------
針對輸入的一段繁體中文／粵語口播講稿文字，獨立執行與 `compute_semantics.py`
完全同源的 Semantic Feature Engine v2 分析，不需影片或音訊檔案：
1. 以自然標點停頓模型與可調預設語速將講稿對齊至逐句與逐秒時間軸。
2. 優先載入本機完整權重 BGE-M3（CLS pooling）+ 全庫語意中心 `semantic_corpus_centroid.npy`
   進行去偏誤編碼；無本機大模型或指定 `--fallback` 時自動切換確定性 2/3-gram 編碼。
3. 對照全庫 GOOD-tier（Top 25%, n=750）實證基準，計算：
   - 語意健康總評分（0-100）與四大面向子分數
   - 逐項指標與 Z-score 狀態（GOOD / WARN / ISSUE / INFO）
   - 句段級異常診斷（重複贅述、主題跳針、過載長句、說教／贅字過密）與連續低密度區間
   - 具體可執行的講稿改寫建議
4. 支援 CLI（文字參數 / 文字檔 / 管線 stdin / 互動輸入）、JSON 輸出與診斷圖表匯出。
"""

import argparse
import csv
import io
import json
import math
import os
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import AUDIO_PROC_DIR, DEFAULT_REELS_CLASS_JSON, HF_MODELS_DIR, ROOT_DIR
from audioProcessing.compute_semantics import (
    HAS_TRANSFORMERS,
    MultilingualSemanticEncoder,
    RE_ACTION_LECTURE,
    RE_CTA,
    RE_EVIDENCE_AUTH,
    RE_FILLER,
    RE_HOOK_STRONG,
    RE_LIST_STRUCT,
    RE_MYTH_NEG,
    RE_NUMBER,
    RE_PAIN_POINT,
    RE_QUESTION,
    RE_SECOND_PERSON,
    RE_TOKEN,
    RE_ZH_CHAR,
    analyze_transcript_semantics,
)

# 預設語速源自全庫 GOOD-tier 平均語速 (4.9119 tokens/s)
DEFAULT_SPEECH_RATE_TPS = 4.91
MIN_VALID_WEIGHT_BYTES = 1_048_576  # 1 MB，過濾 0-byte placeholder 權重檔

TOKEN_PATTERN = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")
CLAUSE_SPLIT_PATTERN = re.compile(r"(?<=[。！？；!?;\n，,、：:])\s*")
MAJOR_PAUSE_CHARS = frozenset("。！？!?\n")
MINOR_PAUSE_CHARS = frozenset("，,、；;：:")

# 備援實證基準（當 CSV/JSON 暫缺時使用，數值源自全庫 n=3,000 Semantic v2 稽核表）
EMBEDDED_BENCHMARKS: dict[str, dict[str, float]] = {
    "std_abs_semantic_density": {"good_mean": 0.1088, "good_std": 0.0317, "bad_mean": 0.1217, "bad_std": 0.0391, "cohen_d": -0.3629},
    "action_lecture_density": {"good_mean": 0.8679, "good_std": 0.7922, "bad_mean": 1.1545, "bad_std": 0.9826, "cohen_d": -0.3209},
    "silence_ratio": {"good_mean": 0.0185, "good_std": 0.0268, "bad_mean": 0.0286, "bad_std": 0.0376, "cohen_d": -0.3064},
    "filler_density": {"good_mean": 0.6529, "good_std": 0.8725, "bad_mean": 0.9700, "bad_std": 1.1873, "cohen_d": -0.3042},
    "hook_to_body_novelty": {"good_mean": 0.1873, "good_std": 0.0423, "bad_mean": 0.2009, "bad_std": 0.0494, "cohen_d": -0.2956},
    "hook_5s_strength_score": {"good_mean": 1.1227, "good_std": 1.1768, "bad_mean": 0.8413, "bad_std": 0.9509, "cohen_d": 0.2628},
    "speech_rate_cv": {"good_mean": 0.2832, "good_std": 0.0790, "bad_mean": 0.3039, "bad_std": 0.0813, "cohen_d": -0.2581},
    "second_person_density": {"good_mean": 1.6964, "good_std": 1.4311, "bad_mean": 1.3804, "bad_std": 1.1053, "cohen_d": 0.2470},
    "question_density": {"good_mean": 1.0423, "good_std": 0.9737, "bad_mean": 1.3088, "bad_std": 1.1798, "cohen_d": -0.2462},
    "tail_has_cta": {"good_mean": 0.3040, "good_std": 0.4600, "bad_mean": 0.2053, "bad_std": 0.4039, "cohen_d": 0.2278},
    "cta_density": {"good_mean": 0.2042, "good_std": 0.3078, "bad_mean": 0.1384, "bad_std": 0.2832, "cohen_d": 0.2226},
    "std_centered_drift": {"good_mean": 0.0986, "good_std": 0.0167, "bad_mean": 0.1021, "bad_std": 0.0170, "cohen_d": -0.2026},
    "hook_5s_has_number": {"good_mean": 0.3333, "good_std": 0.4714, "bad_mean": 0.2467, "bad_std": 0.4311, "cohen_d": 0.1917},
    "hook_5s_has_second_person": {"good_mean": 0.4853, "good_std": 0.4998, "bad_mean": 0.3933, "bad_std": 0.4885, "cohen_d": 0.1860},
    "lexical_diversity_bigram": {"good_mean": 0.8592, "good_std": 0.0539, "bad_mean": 0.8500, "bad_std": 0.0727, "cohen_d": 0.1432},
    "myth_neg_density": {"good_mean": 0.4657, "good_std": 0.5284, "bad_mean": 0.5413, "bad_std": 0.5754, "cohen_d": -0.1369},
    "num_clauses": {"good_mean": 23.7907, "good_std": 10.7335, "bad_mean": 22.3653, "bad_std": 11.0819, "cohen_d": 0.1306},
    "numerical_evidence_density": {"good_mean": 1.5917, "good_std": 1.4457, "bad_mean": 1.4237, "bad_std": 1.2434, "cohen_d": 0.1245},
    "first_speech_sec": {"good_mean": 0.0693, "good_std": 0.3472, "bad_mean": 0.1320, "bad_std": 0.6303, "cohen_d": -0.1231},
    "mean_abs_semantic_density": {"good_mean": 0.6101, "good_std": 0.0653, "bad_mean": 0.6021, "bad_std": 0.0678, "cohen_d": 0.1197},
    "duration_sec": {"good_mean": 64.5989, "good_std": 25.9066, "bad_mean": 69.7231, "bad_std": 59.2865, "cohen_d": -0.1119},
    "list_structure_count": {"good_mean": 1.3840, "good_std": 1.8444, "bad_mean": 1.1893, "bad_std": 1.7683, "cohen_d": 0.1077},
    "mean_cognitive_load_proxy": {"good_mean": 0.5814, "good_std": 0.0944, "bad_mean": 0.5713, "bad_std": 0.0950, "cohen_d": 0.1064},
    "speech_rate_tps": {"good_mean": 4.9119, "good_std": 1.1373, "bad_mean": 4.8048, "bad_std": 1.1304, "cohen_d": 0.0944},
    "pain_density": {"good_mean": 0.3789, "good_std": 0.7665, "bad_mean": 0.4393, "bad_std": 0.7767, "cohen_d": -0.0783},
    "evidence_authority_density": {"good_mean": 0.2549, "good_std": 0.4135, "bad_mean": 0.2851, "bad_std": 0.4373, "cohen_d": -0.0710},
    "abs_semantic_peak_rate": {"good_mean": 0.7719, "good_std": 0.2087, "bad_mean": 0.7599, "bad_std": 0.2135, "cohen_d": 0.0570},
    "mean_centered_coherence": {"good_mean": 0.5435, "good_std": 0.0590, "bad_mean": 0.5405, "bad_std": 0.0550, "cohen_d": 0.0517},
    "mean_centered_drift": {"good_mean": 0.3324, "good_std": 0.0330, "bad_mean": 0.3328, "bad_std": 0.0309, "cohen_d": -0.0111},
    "hook_5s_abs_semantic_density": {"good_mean": 0.4974, "good_std": 0.1183, "bad_mean": 0.4966, "bad_std": 0.1298, "cohen_d": 0.0068},
    "max_abs_semantic_density": {"good_mean": 0.7460, "good_std": 0.0598, "bad_mean": 0.7460, "bad_std": 0.0596, "cohen_d": 0.0009},
}

# 指標檢查定義：(key, 中文名稱, 方向模式, 群組, 是否依賴預設語速)
# direction:
#   "lower": 越低越佳（高於 GOOD + 門檻時警示）
#   "higher": 越高越佳（低於 GOOD - 門檻時警示）
#   "target": 落在 GOOD 區間內為佳（過高或過低皆警示）
#   "info": 參考指標（不作強制優劣扣分，僅標註偏高／偏低／一般）
METRIC_SPECS: list[tuple[str, str, str, str, bool]] = [
    ("mean_abs_semantic_density", "平均絕對語意密度", "target", "語意密度與節奏", True),
    ("std_abs_semantic_density", "語意密度波動度 (Std)", "lower", "語意密度與節奏", True),
    ("max_abs_semantic_density", "峰值語意密度", "target", "語意密度與節奏", True),
    ("abs_semantic_peak_rate", "高密度秒數佔比 (>=0.55)", "higher", "語意密度與節奏", True),
    ("mean_cognitive_load_proxy", "平均認知負荷代理指標", "target", "語意密度與節奏", True),
    ("hook_5s_abs_semantic_density", "前 5 秒絕對語意密度", "target", "前 5 秒鉤子與結尾", True),
    ("hook_to_body_novelty", "開場－正文語意落差", "lower", "語意連貫與聚焦", False),
    ("mean_centered_coherence", "主題集中度 (Coherence)", "higher", "語意連貫與聚焦", False),
    ("mean_centered_drift", "平均句間語意推進 (Drift)", "target", "語意連貫與聚焦", False),
    ("std_centered_drift", "句間推進波動度 (Drift Std)", "lower", "語意連貫與聚焦", False),
    ("lexical_diversity_bigram", "雙字詞彙多樣性 (Distinct-2)", "higher", "文字表達與修辭", False),
    ("action_lecture_density", "說教／指令詞密度 (每百字)", "lower", "文字表達與修辭", False),
    ("filler_density", "口語贅字密度 (每百字)", "lower", "文字表達與修辭", False),
    ("second_person_density", "第二人稱互動詞密度 (每百字)", "higher", "文字表達與修辭", False),
    ("question_density", "疑問句式密度 (每百字)", "lower", "文字表達與修辭", False),
    ("myth_neg_density", "恐嚇／迷思否定詞密度 (每百字)", "lower", "文字表達與修辭", False),
    ("numerical_evidence_density", "量化數字證據密度 (每百字)", "higher", "文字表達與修辭", False),
    ("evidence_authority_density", "專業權威／文獻詞密度 (每百字)", "info", "文字表達與修辭", False),
    ("list_structure_count", "條列結構標記次數", "higher", "文字表達與修辭", False),
    ("pain_density", "痛點／症狀詞密度 (每百字)", "info", "文字表達與修辭", False),
    ("hook_5s_strength_score", "前 5 秒鉤子強度分數", "higher", "前 5 秒鉤子與結尾", True),
    ("hook_5s_has_number", "前 5 秒含數字證據", "higher", "前 5 秒鉤子與結尾", True),
    ("hook_5s_has_second_person", "前 5 秒含第二人稱「你」", "higher", "前 5 秒鉤子與結尾", True),
    ("cta_density", "全文 CTA 行動呼籲密度 (每百字)", "higher", "前 5 秒鉤子與結尾", False),
    ("tail_has_cta", "結尾含 CTA 收束", "higher", "前 5 秒鉤子與結尾", True),
    ("speech_rate_tps", "估計語速 (tokens/s)", "target", "語速與模擬節奏", True),
    ("speech_rate_cv", "模擬語速變異係數 (CV)", "lower", "語速與模擬節奏", True),
    ("silence_ratio", "模擬標點停頓比例", "lower", "語速與模擬節奏", True),
    ("first_speech_sec", "估計開口時間 (秒)", "info", "語速與模擬節奏", True),
    ("num_clauses", "切分句段數", "info", "講稿基礎結構", False),
    ("duration_sec", "預估朗讀時長 (秒)", "info", "講稿基礎結構", True),
]


def _configure_stdio_utf8() -> None:
    """確保 Windows 主控台在輸出繁體中文與 JSON 時不會發生編碼錯誤。"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def has_valid_model_weights(model_dir: Path) -> bool:
    """確認目錄內存在 config.json 且至少有一個大於 1 MB 的實質權重檔（排除 0-byte 佔位檔）。"""
    if not model_dir.is_dir() or not (model_dir / "config.json").is_file():
        return False

    weight_files: list[Path] = []
    for name in ("pytorch_model.bin", "model.safetensors"):
        p = model_dir / name
        if p.is_file():
            weight_files.append(p)
    weight_files.extend(p for p in model_dir.glob("*.safetensors") if p.is_file())
    weight_files.extend(p for p in model_dir.glob("pytorch_model-*.bin") if p.is_file())

    for wf in weight_files:
        try:
            if wf.stat().st_size > MIN_VALID_WEIGHT_BYTES:
                return True
        except OSError:
            continue
    return False


def discover_valid_local_models(
    explicit_model: str | None = None,
    allow_download: bool = False,
) -> list[str]:
    """搜尋具備有效權重檔的本機語意模型目錄；預設絕不觸發網路下載。"""
    candidates: list[str] = []
    seen: set[str] = set()

    def _add_if_valid(p: Path) -> None:
        if any(part.lower() == "onnx" for part in p.parts):
            return
        if has_valid_model_weights(p):
            s = str(p.resolve())
            if s not in seen:
                seen.add(s)
                candidates.append(s)

    if explicit_model:
        ep = Path(explicit_model)
        if ep.exists():
            _add_if_valid(ep)
            for cfg in ep.rglob("config.json"):
                _add_if_valid(cfg.parent)
        elif allow_download:
            candidates.append(explicit_model)
        else:
            raise FileNotFoundError(
                f"找不到指定的本機模型路徑 `{explicit_model}`；若要從 Hugging Face 下載，請加上 `--allow-download`。"
            )
        return candidates

    preferred_names = (
        "bge-m3",
        "BGE-M3",
        "BAAI_bge-m3",
        "BAAI--bge-m3",
        "models--BAAI--bge-m3",
        "multilingual-e5-large",
        "multilingual-e5-base",
    )
    for root in (HF_MODELS_DIR, AUDIO_PROC_DIR, ROOT_DIR):
        if not root.exists():
            continue
        for sub_name in preferred_names:
            sub = root / sub_name
            if not sub.exists():
                continue
            _add_if_valid(sub)
            try:
                for cfg in sub.rglob("config.json"):
                    _add_if_valid(cfg.parent)
            except OSError:
                pass
        try:
            for cfg in root.rglob("config.json"):
                parent_lower = str(cfg.parent).lower()
                if any(k in parent_lower for k in ("bge", "m3", "e5")):
                    _add_if_valid(cfg.parent)
        except OSError:
            pass

    if allow_download:
        for remote_name in (
            "BAAI/bge-m3",
            "intfloat/multilingual-e5-large",
            "intfloat/multilingual-e5-base",
        ):
            if remote_name not in seen:
                seen.add(remote_name)
                candidates.append(remote_name)

    return candidates


def load_corpus_centroid(centroid_path: Path | None = None) -> np.ndarray | None:
    """載入全庫 1024 維語意中心向量（用於解除健康領域文字餘弦擠壓）。"""
    target = centroid_path or (AUDIO_PROC_DIR / "semantic_corpus_centroid.npy")
    if not target.is_file():
        return None
    try:
        vec = np.load(target)
        return vec.astype(np.float32).reshape(-1)
    except Exception:
        return None


def _compute_benchmarks_from_summary_csv(
    summary_csv: Path,
    class_json: Path,
) -> dict[str, dict[str, float]] | None:
    """由全庫 `semantic_features_summary.csv` 與分類標籤動態核算 GOOD/BAD 基準。"""
    if not summary_csv.is_file() or not class_json.is_file():
        return None
    try:
        cls_data = json.loads(class_json.read_text(encoding="utf-8"))
        videos = cls_data.get("videos", cls_data) if isinstance(cls_data, dict) else cls_data
        cls_map: dict[tuple[str, str], str] = {}
        for v in videos:
            acc = str(v.get("account_id", "")).lower().strip()
            vid = str(v.get("local_index_name", "") or v.get("video_id", "")).lower().strip()
            tier = str(v.get("video_classification", "")).lower().strip()
            if acc and vid and tier in ("good", "bad", "neutral"):
                cls_map[(acc, vid)] = tier

        with open(summary_csv, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            num_cols = [c for c in fieldnames if c not in ("folder", "stem", "record_id")]
            good_buckets: dict[str, list[float]] = {c: [] for c in num_cols}
            bad_buckets: dict[str, list[float]] = {c: [] for c in num_cols}

            for row in reader:
                key = (str(row.get("folder", "")).lower().strip(), str(row.get("stem", "")).lower().strip())
                tier = cls_map.get(key)
                if tier not in ("good", "bad"):
                    continue
                target_bucket = good_buckets if tier == "good" else bad_buckets
                for c in num_cols:
                    raw_val = row.get(c)
                    if raw_val in (None, ""):
                        continue
                    try:
                        target_bucket[c].append(float(raw_val))
                    except ValueError:
                        continue

        benchmarks: dict[str, dict[str, float]] = {}
        for c in num_cols:
            g_arr = np.asarray(good_buckets[c], dtype=np.float64)
            b_arr = np.asarray(bad_buckets[c], dtype=np.float64)
            if len(g_arr) < 10 or len(b_arr) < 10:
                continue
            g_mean = float(np.mean(g_arr))
            g_std = float(np.std(g_arr, ddof=1))
            b_mean = float(np.mean(b_arr))
            b_std = float(np.std(b_arr, ddof=1))
            pooled = math.sqrt(
                ((len(g_arr) - 1) * (g_std ** 2) + (len(b_arr) - 1) * (b_std ** 2))
                / max(1, len(g_arr) + len(b_arr) - 2)
            )
            cohen_d = (g_mean - b_mean) / (pooled + 1e-12)
            benchmarks[c] = {
                "good_mean": round(g_mean, 4),
                "good_std": round(g_std, 4),
                "good_p25": round(float(np.percentile(g_arr, 25)), 4),
                "good_p50": round(float(np.percentile(g_arr, 50)), 4),
                "good_p75": round(float(np.percentile(g_arr, 75)), 4),
                "bad_mean": round(b_mean, 4),
                "bad_std": round(b_std, 4),
                "cohen_d": round(float(cohen_d), 4),
                "n_good": float(len(g_arr)),
                "n_bad": float(len(b_arr)),
            }
        return benchmarks or None
    except Exception:
        return None


def _load_benchmarks_from_comparison_csv(comp_csv: Path) -> dict[str, dict[str, float]] | None:
    if not comp_csv.is_file():
        return None
    try:
        benchmarks: dict[str, dict[str, float]] = {}
        with open(comp_csv, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row.get("version") != "semantic_v2":
                    continue
                feat = row.get("feature", "").strip()
                if not feat:
                    continue
                benchmarks[feat] = {
                    "good_mean": float(row.get("good_mean", 0.0)),
                    "good_std": float(row.get("good_std", 0.0)),
                    "bad_mean": float(row.get("bad_mean", 0.0)),
                    "bad_std": float(row.get("bad_std", 0.0)),
                    "cohen_d": float(row.get("cohen_d", 0.0)),
                }
        return benchmarks or None
    except Exception:
        return None


def load_empirical_benchmarks() -> tuple[dict[str, dict[str, float]], str]:
    """依序從全庫統計 CSV → 比較表 CSV → 內建備援載入 GOOD/BAD 基準。"""
    summary_csv = AUDIO_PROC_DIR / "semantic_features_summary.csv"
    comp_csv = AUDIO_PROC_DIR / "semantic_features_comparison.csv"

    bm = _compute_benchmarks_from_summary_csv(summary_csv, DEFAULT_REELS_CLASS_JSON)
    if bm:
        n_good = int(next(iter(bm.values())).get("n_good", 750))
        return bm, f"動態全庫實證基準 ({summary_csv.name}, GOOD n={n_good})"

    bm = _load_benchmarks_from_comparison_csv(comp_csv)
    if bm:
        return bm, f"靜態統計比較表 ({comp_csv.name})"

    return {k: dict(v) for k, v in EMBEDDED_BENCHMARKS.items()}, "內建實證備援基準 (n=3,000)"


def _normalize_script_text(transcript: str) -> str:
    text = (transcript or "").replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t\u3000]+", " ", ln).strip() for ln in text.split("\n")]
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
    return normalized


def _tokenize_weighted(text: str) -> list[dict[str, Any]]:
    tokens: list[dict[str, Any]] = []
    for match in TOKEN_PATTERN.finditer(text):
        tok = match.group(0)
        weight = 1.0 if re.match(r"[\u4e00-\u9fff]", tok) else max(1.0, len(tok) / 3.0)
        tokens.append({
            "token": tok,
            "weight": float(weight),
            "char_start": match.start(),
            "char_end": match.end(),
        })
    return tokens


def _trailing_pause_seconds(gap_text: str) -> float:
    """依句末標點與空行決定口播自然微停頓秒數。"""
    if not gap_text:
        return 0.0
    if re.search(r"\n\s*\n", gap_text):
        return 0.50
    if any(ch in MAJOR_PAUSE_CHARS for ch in gap_text):
        return 0.28
    if any(ch in MINOR_PAUSE_CHARS for ch in gap_text):
        return 0.12
    return 0.0


def build_script_doc(
    transcript: str,
    speech_rate_tps: float = DEFAULT_SPEECH_RATE_TPS,
    duration_sec: float | None = None,
) -> dict[str, Any]:
    """
    將純講稿文字轉換為與 `compute_semantics.analyze_transcript_semantics()` 相容的檔案結構，
    包含 `clause_segments` 與 `per_second_timeline`。
    """
    if speech_rate_tps <= 0:
        raise ValueError("語速參數 `--speech-rate` 必須大於 0。")
    if duration_sec is not None and duration_sec <= 0:
        raise ValueError("時長參數 `--duration` 必須大於 0。")

    clean_text = _normalize_script_text(transcript)
    all_tokens = _tokenize_weighted(clean_text)
    if not clean_text or not all_tokens:
        raise ValueError("輸入講稿為空白或不含可辨識中英數詞元。")

    raw_clauses = [c.strip() for c in CLAUSE_SPLIT_PATTERN.split(clean_text) if c.strip()]
    parsed_clauses: list[dict[str, Any]] = []
    cursor = 0
    for cl in raw_clauses:
        idx = clean_text.find(cl, cursor)
        if idx == -1:
            idx = cursor
        end_pos = idx + len(cl)
        cl_tokens = _tokenize_weighted(cl)
        cursor = end_pos
        if not cl_tokens:
            continue
        parsed_clauses.append({
            "text": cl,
            "char_start": idx,
            "char_end": end_pos,
            "tokens": cl_tokens,
        })

    # 在僅剩純標點片段時保底回傳單句
    if not parsed_clauses:
        parsed_clauses.append({
            "text": clean_text,
            "char_start": 0,
            "char_end": len(clean_text),
            "tokens": all_tokens,
        })

    # 依詞元權重與句間標點停頓建立發聲時間軸
    cursor_time = 0.0
    pause_total_raw = 0.0
    speech_intervals: list[tuple[float, float]] = []
    token_events: list[dict[str, Any]] = []
    clause_segments_raw: list[dict[str, Any]] = []

    for idx, cl in enumerate(parsed_clauses):
        cl_start = cursor_time
        for tok in cl["tokens"]:
            tok_dur = tok["weight"] / float(speech_rate_tps)
            t_st = cursor_time
            t_ed = cursor_time + tok_dur
            token_events.append({
                "token": tok["token"],
                "start": t_st,
                "end": t_ed,
                "mid": 0.5 * (t_st + t_ed),
            })
            cursor_time = t_ed
        cl_end = cursor_time
        speech_intervals.append((cl_start, cl_end))
        clause_segments_raw.append({
            "text": cl["text"],
            "start": cl_start,
            "end": cl_end,
            "token_count": len(cl["tokens"]),
        })
        if idx + 1 < len(parsed_clauses):
            gap_text = clean_text[cl["char_end"]:parsed_clauses[idx + 1]["char_start"]]
            pause_sec = _trailing_pause_seconds(cl["text"][-2:] + gap_text)
            if pause_sec > 0.0:
                cursor_time += pause_sec
                pause_total_raw += pause_sec

    # 若最後句尾也有結束標點，保留微幅尾韻緩衝
    last_cl = parsed_clauses[-1]
    tail_gap = last_cl["text"][-2:] + clean_text[last_cl["char_end"]:]
    tail_pause = _trailing_pause_seconds(tail_gap) if tail_gap else 0.0
    if tail_pause > 0.0:
        applied_tail = min(0.20, tail_pause)
        cursor_time += applied_tail
        pause_total_raw += applied_tail

    raw_total_duration = max(0.5, cursor_time)
    if duration_sec is not None:
        scale = float(duration_sec) / raw_total_duration
        total_duration = float(duration_sec)
    else:
        scale = 1.0
        total_duration = raw_total_duration

    clause_segments = [
        {
            "text": cs["text"],
            "start": round(cs["start"] * scale, 3),
            "end": round(cs["end"] * scale, 3),
            "token_count": cs["token_count"],
        }
        for cs in clause_segments_raw
    ]
    scaled_tokens = [
        {
            "token": te["token"],
            "start": te["start"] * scale,
            "end": te["end"] * scale,
            "mid": te["mid"] * scale,
        }
        for te in token_events
    ]
    scaled_intervals = [(st * scale, ed * scale) for st, ed in speech_intervals]

    num_secs = max(1, int(math.ceil(total_duration)))
    per_second_timeline: list[dict[str, Any]] = []
    for sec in range(num_secs):
        sec_start = float(sec)
        sec_end = float(sec + 1)
        active_toks = [
            te["token"] for te in scaled_tokens
            if sec_start <= te["mid"] < sec_end
        ]
        overlap = sum(
            max(0.0, min(sec_end, ed) - max(sec_start, st))
            for st, ed in scaled_intervals
        )
        per_second_timeline.append({
            "second": sec,
            "speech_ratio": round(min(1.0, overlap), 3),
            "token_count": len(active_toks),
            "text_snippet": "".join(active_toks),
        })

    # Re-use RE_TOKEN / RE_ZH_CHAR counts so discourse summary matches compute_semantics
    total_tokens = len(RE_TOKEN.findall(clean_text))
    total_zh_chars = len(RE_ZH_CHAR.findall(clean_text))
    effective_tps = total_tokens / max(1e-6, total_duration)

    return {
        "transcript": clean_text,
        "duration_sec": round(total_duration, 3),
        "clause_segments": clause_segments,
        "per_second_timeline": per_second_timeline,
        "script_meta": {
            "assumed_speech_rate_tps": round(float(speech_rate_tps), 3),
            "effective_speech_rate_tps": round(float(effective_tps), 3),
            "duration_override_sec": round(float(duration_sec), 3) if duration_sec is not None else None,
            "punctuation_pause_sec": round(float(pause_total_raw * scale), 3),
            "raw_clause_count": len(clause_segments),
            "total_tokens": total_tokens,
            "total_zh_chars": total_zh_chars,
            "char_length_no_space": len(re.sub(r"\s+", "", clean_text)),
        },
    }


def _collect_matches(pattern: re.Pattern, text: str) -> dict[str, Any]:
    hits = [m.group(0) for m in pattern.finditer(text)]
    counts: dict[str, int] = {}
    for h in hits:
        counts[h] = counts.get(h, 0) + 1
    unique_ordered = [f"{word}×{cnt}" if cnt > 1 else word for word, cnt in counts.items()]
    return {
        "count": len(hits),
        "examples": unique_ordered[:12],
        "all_hits": hits,
    }


def extract_matched_keywords(raw_text: str, hook_text: str, tail_text: str) -> dict[str, dict[str, Any]]:
    """擷取講稿各修辭／語篇類別的實際命中詞彙。"""
    return {
        "action_lecture": _collect_matches(RE_ACTION_LECTURE, raw_text),
        "filler": _collect_matches(RE_FILLER, raw_text),
        "question": _collect_matches(RE_QUESTION, raw_text),
        "myth_neg": _collect_matches(RE_MYTH_NEG, raw_text),
        "second_person": _collect_matches(RE_SECOND_PERSON, raw_text),
        "numerical_evidence": _collect_matches(RE_NUMBER, raw_text),
        "evidence_authority": _collect_matches(RE_EVIDENCE_AUTH, raw_text),
        "list_structure": _collect_matches(RE_LIST_STRUCT, raw_text),
        "pain_point": _collect_matches(RE_PAIN_POINT, raw_text),
        "cta": _collect_matches(RE_CTA, raw_text),
        "hook_strong": _collect_matches(RE_HOOK_STRONG, hook_text),
        "tail_cta": _collect_matches(RE_CTA, tail_text),
    }


def _assess_metric(
    key: str,
    val: float,
    direction: str,
    bm: dict[str, float] | None,
) -> tuple[str, float | None, str]:
    """依據 GOOD-tier 均值與標準差評估單項指標狀態與 Z-score。"""
    if not bm:
        return "INFO", None, "無基準"

    g_mean = float(bm.get("good_mean", 0.0))
    g_std = max(1e-4, float(bm.get("good_std", 0.0)))
    z = (val - g_mean) / g_std

    if direction == "info":
        if abs(z) >= 1.5:
            note = "顯著高於常模" if z > 0 else "顯著低於常模"
        else:
            note = "接近 GOOD 均值"
        return "INFO", round(z, 2), note

    if direction == "lower":
        # 針對密度/波動類指標：高於 GOOD 很多才提示偏高風險；特別處理 binary-like 無明顯低值問題
        if z >= 1.0:
            return "ISSUE", round(z, 2), "偏高（建議壓低）"
        if z >= 0.45:
            return "WARN", round(z, 2), "略高於 GOOD"
        return "GOOD", round(z, 2), "理想區間"

    if direction == "higher":
        if key in ("tail_has_cta", "hook_5s_has_number", "hook_5s_has_second_person"):
            return ("GOOD", round(z, 2), "已具備") if val >= 0.5 else ("WARN", round(z, 2), "未命中（建議補上）")
        if z <= -1.0:
            return "ISSUE", round(z, 2), "偏低（建議強化）"
        if z <= -0.45:
            return "WARN", round(z, 2), "略低於 GOOD"
        return "GOOD", round(z, 2), "理想區間"

    # direction == "target"
    if abs(z) >= 1.5:
        return "ISSUE", round(z, 2), "過高（建議降載）" if z > 0 else "過低（建議充實）"
    if abs(z) >= 0.85:
        return "WARN", round(z, 2), "略偏高" if z > 0 else "略偏低"
    return "GOOD", round(z, 2), "落在核心甜區"


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, float(val)))


def _score_to_grade(score: float) -> str:
    if score >= 80.0:
        return "A"
    if score >= 65.0:
        return "B"
    if score >= 50.0:
        return "C"
    return "D"


def _analyze_clauses_and_spans(
    sem_res: dict[str, Any],
    doc: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """標記逐句問題並找出連續低密度區間（>=3 秒 < 0.45）。"""
    valid_clauses_map = {
        round(float(c["start"]), 3): c["text"]
        for c in doc.get("clause_segments", [])
    }
    raw_clauses = doc.get("clause_segments", [])
    per_sec = sem_res.get("per_second_semantic", [])
    clause_metrics = sem_res.get("clause_semantic_metrics", [])

    # Check if ensure_granular_clauses re-windowed clauses (e.g. punctuation-free)
    re_windowed_texts: dict[int, str] = {}
    if len(clause_metrics) != len(raw_clauses):
        # Match text approximately from per_second_timeline slices
        ps_tl = doc.get("per_second_timeline", [])
        for cm in clause_metrics:
            st, ed = cm["start"], cm["end"]
            snips = [
                p.get("text_snippet", "")
                for p in ps_tl
                if (p["second"] + 0.5) >= st and (p["second"] + 0.5) < ed
            ]
            re_windowed_texts[cm["clause_index"]] = "".join(snips) or "(長句切窗片段)"

    clause_diagnostics: list[dict[str, Any]] = []
    for idx, cm in enumerate(clause_metrics):
        if len(clause_metrics) == len(raw_clauses):
            text = raw_clauses[idx]["text"]
        else:
            text = valid_clauses_map.get(cm["start"], re_windowed_texts.get(idx, ""))

        st, ed = float(cm["start"]), float(cm["end"])
        sec_rows = [
            s for s in per_sec
            if st <= (s["second"] + 0.5) < ed
        ]
        if not sec_rows and per_sec:
            mid = 0.5 * (st + ed)
            sec_rows = [min(per_sec, key=lambda s: abs((s["second"] + 0.5) - mid))]

        mean_density = float(np.mean([s["abs_semantic_density"] for s in sec_rows])) if sec_rows else 0.0
        mean_cog = float(np.mean([s["cognitive_load_proxy"] for s in sec_rows])) if sec_rows else 0.0

        lec_hits = [m.group(0) for m in RE_ACTION_LECTURE.finditer(text)]
        fil_hits = [m.group(0) for m in RE_FILLER.finditer(text)]

        flags: list[str] = []
        if idx > 0 and cm["centered_semantic_drift"] < 0.20:
            flags.append("redundant_clause")
        if idx > 0 and (cm["centered_semantic_drift"] > 0.50 or cm["centered_topic_coherence"] < 0.35):
            flags.append("abrupt_jump_or_offtopic")
        if cm["token_count"] > 32 or mean_cog > 0.78:
            flags.append("overloaded_clause")
        if len(lec_hits) + len(fil_hits) >= 2:
            flags.append("lecture_or_filler_heavy")

        clause_diagnostics.append({
            "clause_index": idx,
            "start": cm["start"],
            "end": cm["end"],
            "token_count": cm["token_count"],
            "speaking_pace_tps": cm["speaking_pace_tps"],
            "centered_semantic_drift": cm["centered_semantic_drift"],
            "centered_topic_coherence": cm["centered_topic_coherence"],
            "mean_abs_semantic_density": round(mean_density, 4),
            "mean_cognitive_load_proxy": round(mean_cog, 4),
            "lecture_hits": lec_hits,
            "filler_hits": fil_hits,
            "flags": flags,
            "text": text,
        })

    # Find contiguous low-density spans (>= 3 consecutive seconds with abs_semantic_density < 0.45)
    low_density_spans: list[dict[str, Any]] = []
    ps_tl = {int(p["second"]): p.get("text_snippet", "") for p in doc.get("per_second_timeline", [])}
    run: list[dict[str, Any]] = []

    def _flush_run(cur_run: list[dict[str, Any]]) -> None:
        if len(cur_run) >= 3:
            s0 = cur_run[0]["second"]
            s1 = cur_run[-1]["second"]
            snippet = "".join(ps_tl.get(x["second"], "") for x in cur_run).strip()
            low_density_spans.append({
                "start_sec": s0,
                "end_sec": s1 + 1,
                "duration_sec": len(cur_run),
                "mean_density": round(float(np.mean([x["abs_semantic_density"] for x in cur_run])), 4),
                "snippet": snippet,
            })

    for s in per_sec:
        # 句首第 1 句因無前句可算 drift（drift=0），正常語速密度約 0.38-0.42；改以 0.30 門檻僅抓過慢或空白
        thresh = 0.30 if float(s.get("centered_semantic_drift", 0.0)) <= 1e-6 else 0.45
        if float(s.get("abs_semantic_density", 0.0)) < thresh:
            run.append(s)
        else:
            _flush_run(run)
            run = []
    _flush_run(run)

    return clause_diagnostics, low_density_spans


def _build_recommendations(
    summary: dict[str, Any],
    benchmarks: dict[str, dict[str, float]],
    keywords: dict[str, dict[str, Any]],
    clause_diagnostics: list[dict[str, Any]],
    low_density_spans: list[dict[str, Any]],
    is_centered: bool,
) -> list[dict[str, str]]:
    """產生具體、可執行且附帶實測數值與命中詞例的繁體中文修改建議。"""
    recs: list[dict[str, str]] = []

    def _bm_mean(key: str, default: float) -> float:
        return float((benchmarks.get(key) or {}).get("good_mean", default))

    # 1. Hook 強度、數字與第二人稱
    if summary.get("hook_5s_strength_score", 0.0) < 1.0 or summary.get("hook_5s_has_second_person", 0.0) < 0.5:
        recs.append({
            "priority": "HIGH",
            "category": "前 5 秒鉤子",
            "message": (
                f"前 5 秒鉤子強度為 {summary['hook_5s_strength_score']:.1f}（GOOD 均值 {_bm_mean('hook_5s_strength_score', 1.12):.2f}），"
                f"含「你」={int(summary['hook_5s_has_second_person'])}、含數字={int(summary['hook_5s_has_number'])}。"
                "建議前 1–2 句直接放入「你／大家」與具體量化反差或時間數字（例如「你每天喝這 1 杯，其實…」），提升停看率。"
            ),
        })

    # 2. 說教詞與贅字
    act_val = summary.get("action_lecture_density", 0.0)
    act_target = _bm_mean("action_lecture_density", 0.87)
    if act_val > act_target * 1.35 and keywords["action_lecture"]["count"] > 0:
        ex = "、".join(keywords["action_lecture"]["examples"][:8])
        recs.append({
            "priority": "HIGH",
            "category": "口播精煉度",
            "message": (
                f"說教／指令詞密度偏高（{act_val:.2f}/百字 vs GOOD {act_target:.2f}），"
                f"命中詞：[{ex}]。建議將密集的「建議／可以／記得／多吃」改為原因推演或畫面示範，減少教科書說教感。"
            ),
        })

    fil_val = summary.get("filler_density", 0.0)
    fil_target = _bm_mean("filler_density", 0.65)
    if fil_val > fil_target * 1.4 and keywords["filler"]["count"] > 0:
        ex = "、".join(keywords["filler"]["examples"][:8])
        recs.append({
            "priority": "HIGH",
            "category": "口語贅字",
            "message": (
                f"口語贅字偏多（{fil_val:.2f}/百字 vs GOOD {fil_target:.2f}），"
                f"命中詞：[{ex}]。建議錄製前剪掉冗餘的「那個／就是／然後／其實呢」，直接切入因果重點。"
            ),
        })

    # 3. 密度穩定度波動
    std_dens = summary.get("std_abs_semantic_density", 0.0)
    std_target = _bm_mean("std_abs_semantic_density", 0.1088)
    if std_dens > std_target + 0.032:
        recs.append({
            "priority": "HIGH",
            "category": "節奏與密度穩定",
            "message": (
                f"語意密度波動度過高（std={std_dens:.4f} vs GOOD {std_target:.4f}），代表節奏忽快忽慢或句間資訊跳躍。"
                "請檢查下方的連續低密度片段或冗長子句，將單句資訊量拉齊。"
            ),
        })

    # 4. 平均密度過低或過高
    mean_dens = summary.get("mean_abs_semantic_density", 0.0)
    mean_target = _bm_mean("mean_abs_semantic_density", 0.6101)
    if mean_dens < mean_target - 0.08:
        recs.append({
            "priority": "MEDIUM",
            "category": "資訊含量",
            "message": (
                f"平均絕對語意密度偏低（{mean_dens:.4f} vs GOOD {mean_target:.4f}），口播資訊較鬆散。"
                "建議精簡過渡寒暄並每句保留明確新概念或數字。"
            ),
        })
    elif mean_dens > mean_target + 0.11:
        recs.append({
            "priority": "MEDIUM",
            "category": "認知負荷",
            "message": (
                f"平均絕對語意密度偏高（{mean_dens:.4f} vs GOOD {mean_target:.4f}，認知負荷={summary['mean_cognitive_load_proxy']:.4f}），"
                "觀眾吸收壓力較大，建議在關鍵結論處加 0.3 秒短停頓或拆成兩句短句。"
            ),
        })

    # 5. 開場與正文主題脫節 & 中心化主題連貫
    hb_nov = summary.get("hook_to_body_novelty", 0.0)
    hb_target = _bm_mean("hook_to_body_novelty", 0.1873)
    if hb_nov > hb_target + 0.045:
        recs.append({
            "priority": "MEDIUM",
            "category": "開場－正文銜接",
            "message": (
                f"開場與正文語意落差偏大（hook_to_body_novelty={hb_nov:.4f} vs GOOD {hb_target:.4f}）。"
                "注意不要用與主題無關的標題黨反差開場，第 5 秒後要立刻緊扣同一個核心名詞與解法。"
            ),
        })

    coh_val = summary.get("mean_centered_coherence", 0.0)
    coh_target = _bm_mean("mean_centered_coherence", 0.5435)
    if is_centered and coh_val < coh_target - 0.06:
        recs.append({
            "priority": "MEDIUM",
            "category": "主題聚焦度",
            "message": (
                f"全篇去偏主題集中度偏低（coherence={coh_val:.4f} vs GOOD {coh_target:.4f}），話題略顯發散。"
                "建議刪去旁支例子，確保每一段都圍繞單一核心機制展開。"
            ),
        })

    # 6. 第二人稱、數字證據與疑問句過多
    sp_val = summary.get("second_person_density", 0.0)
    sp_target = _bm_mean("second_person_density", 1.70)
    if sp_val < sp_target * 0.55:
        recs.append({
            "priority": "MEDIUM",
            "category": "對話感",
            "message": (
                f"第二人稱互動詞偏少（{sp_val:.2f}/百字 vs GOOD {sp_target:.2f}），較像單向報告。"
                "可在轉折處增加「你有沒有發現／對你來說」建立一對一對話感。"
            ),
        })

    q_val = summary.get("question_density", 0.0)
    q_target = _bm_mean("question_density", 1.04)
    if q_val > q_target * 1.55 and keywords["question"]["count"] >= 2:
        ex = "、".join(keywords["question"]["examples"][:6])
        recs.append({
            "priority": "LOW",
            "category": "句式節奏",
            "message": (
                f"疑問句／反問句略多（{q_val:.2f}/百字 vs GOOD {q_target:.2f}），命中：[{ex}]。"
                "連續拋問會拖慢解惑節奏，建議把部分反問直接改寫為乾脆的斷言結論。"
            ),
        })

    num_val = summary.get("numerical_evidence_density", 0.0)
    num_target = _bm_mean("numerical_evidence_density", 1.59)
    if num_val < 0.70:
        recs.append({
            "priority": "LOW",
            "category": "量化證據",
            "message": (
                f"量化數字證據偏少（{num_val:.2f}/百字 vs GOOD {num_target:.2f}，同創作者內顯著正相關 ***）。"
                "若能補充具體劑量、比例或時間範圍（例如克數、分鐘、天數），會大幅提升可信度。"
            ),
        })

    # 7. 結尾 CTA
    if summary.get("tail_has_cta", 0.0) < 0.5:
        recs.append({
            "priority": "MEDIUM",
            "category": "結尾收束 (CTA)",
            "message": (
                f"最後 8 秒未偵測到 CTA 行動呼籲（GOOD 影片具備率 {_bm_mean('tail_has_cta', 0.304) * 100:.1f}%）。"
                "建議結尾加上明確輕量指令，如「先收藏這支給家人看」或「留言告訴我你中了幾項」。"
            ),
        })

    # 8. 句段異常與連續低密度區段點名
    for cd in clause_diagnostics:
        if "redundant_clause" in cd["flags"]:
            recs.append({
                "priority": "LOW",
                "category": "句段冗餘",
                "message": (
                    f"第 {cd['clause_index'] + 1} 句（{cd['start']:.1f}s–{cd['end']:.1f}s）與前句語意幾乎重複"
                    f"（drift={cd['centered_semantic_drift']:.3f} < 0.20）：「{cd['text']}」，可考慮合併或精簡。"
                ),
            })
        elif "abrupt_jump_or_offtopic" in cd["flags"]:
            recs.append({
                "priority": "MEDIUM",
                "category": "句段跳躍",
                "message": (
                    f"第 {cd['clause_index'] + 1} 句（{cd['start']:.1f}s–{cd['end']:.1f}s）語意跳躍或離題"
                    f"（drift={cd['centered_semantic_drift']:.3f}, coh={cd['centered_topic_coherence']:.3f}）："
                    f"「{cd['text']}」，建議補一句轉折橋接句。"
                ),
            })
        if "overloaded_clause" in cd["flags"]:
            recs.append({
                "priority": "MEDIUM",
                "category": "長句過載",
                "message": (
                    f"第 {cd['clause_index'] + 1} 句（{cd['start']:.1f}s–{cd['end']:.1f}s）偏長或負荷過高"
                    f"（{cd['token_count']} tokens, cog_load={cd['mean_cognitive_load_proxy']:.3f}）："
                    f"「{cd['text']}」，建議加逗號或斷句。"
                ),
            })

    for span in low_density_spans:
        recs.append({
            "priority": "MEDIUM",
            "category": "連續低密度區段",
            "message": (
                f"{span['start_sec']}s–{span['end_sec']}s（連續 {span['duration_sec']} 秒）"
                f"平均語意密度僅 {span['mean_density']:.3f}（< 0.45）：「{span['snippet']}」，"
                "若非刻意視覺停頓，建議刪去空話或緊縮節奏。"
            ),
        })

    if not recs:
        recs.append({
            "priority": "GOOD",
            "category": "整體評估",
            "message": "這份講稿在語意密度穩定度、主題聚焦、前 5 秒鉤子與口語精煉度上都已達到全庫 GOOD-tier 水準，可直接試錄！",
        })

    order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2, "GOOD": 3}
    recs.sort(key=lambda r: order.get(r["priority"], 9))
    return recs


def evaluate_metrics_and_score(
    sem_res: dict[str, Any],
    doc: dict[str, Any],
    benchmarks: dict[str, dict[str, float]],
    keywords: dict[str, dict[str, Any]],
    is_centered: bool,
) -> dict[str, Any]:
    """統整指標比較表、0-100 健康分數、句段問題與改寫建議。"""
    summary = dict(sem_res["summary_features"])
    summary["num_clauses"] = float(sem_res["num_clauses"])
    summary["duration_sec"] = float(doc["duration_sec"])

    metric_rows: list[dict[str, Any]] = []
    z_map: dict[str, float] = {}
    for key, label, direction, group, is_pacing in METRIC_SPECS:
        val = float(summary.get(key, 0.0))
        bm = benchmarks.get(key)
        status, z_score, note = _assess_metric(key, val, direction, bm)
        if z_score is not None:
            z_map[key] = z_score
        metric_rows.append({
            "key": key,
            "label": label,
            "group": group,
            "direction": direction,
            "is_pacing_estimated": is_pacing,
            "value": round(val, 4),
            "good_mean": bm.get("good_mean") if bm else None,
            "good_std": bm.get("good_std") if bm else None,
            "bad_mean": bm.get("bad_mean") if bm else None,
            "cohen_d": bm.get("cohen_d") if bm else None,
            "z_vs_good": z_score,
            "status": status,
            "note": note,
        })

    # 透明 4 面向計分（每個面向從 78~85 基準線依 GOOD-tier 偏離加減分，直覺好讀）
    def _bm_val(k: str, fallback: float) -> float:
        return float((benchmarks.get(k) or {}).get("good_mean", fallback))

    # 1. 語意密度與穩定度
    s_density = 82.0
    s_density -= max(0.0, (summary["std_abs_semantic_density"] - _bm_val("std_abs_semantic_density", 0.1088)) / 0.032) * 14.0
    s_density -= abs(summary["mean_abs_semantic_density"] - _bm_val("mean_abs_semantic_density", 0.6101)) / 0.065 * 8.0
    s_density += np.clip((summary["abs_semantic_peak_rate"] - _bm_val("abs_semantic_peak_rate", 0.7719)) / 0.21, -1.0, 0.6) * 8.0
    s_density = _clamp(s_density)

    # 2. 主題聚焦與開場銜接
    s_coherence = 82.0
    s_coherence -= max(0.0, (summary["hook_to_body_novelty"] - _bm_val("hook_to_body_novelty", 0.1873)) / 0.042) * 13.0
    s_coherence -= max(0.0, (summary["std_centered_drift"] - _bm_val("std_centered_drift", 0.0986)) / 0.017) * 7.0
    s_coherence += np.clip((summary["mean_centered_coherence"] - _bm_val("mean_centered_coherence", 0.5435)) / 0.059, -1.5, 1.0) * 10.0
    s_coherence = _clamp(s_coherence)

    # 3. 前 5 秒鉤子與結尾收束
    s_hook = 58.0
    s_hook += min(2.0, summary["hook_5s_strength_score"]) * 8.0
    s_hook += 9.0 if summary["hook_5s_has_second_person"] >= 0.5 else 0.0
    s_hook += 8.0 if summary["hook_5s_has_number"] >= 0.5 else 0.0
    s_hook += 10.0 if summary["tail_has_cta"] >= 0.5 else (-4.0 if summary["cta_density"] <= 0.0 else 4.0)
    s_hook -= abs(summary["hook_5s_abs_semantic_density"] - _bm_val("hook_5s_abs_semantic_density", 0.4974)) / 0.12 * 5.0
    s_hook = _clamp(s_hook)

    # 4. 口播精煉度與互動感
    s_rhetoric = 78.0
    s_rhetoric -= max(0.0, (summary["action_lecture_density"] - _bm_val("action_lecture_density", 0.8679)) / 0.79) * 13.0
    s_rhetoric -= max(0.0, (summary["filler_density"] - _bm_val("filler_density", 0.6529)) / 0.87) * 12.0
    s_rhetoric -= max(0.0, (summary["question_density"] - _bm_val("question_density", 1.0423)) / 0.97) * 6.0
    s_rhetoric -= max(0.0, (summary["myth_neg_density"] - _bm_val("myth_neg_density", 0.4657)) / 0.53) * 4.0
    s_rhetoric += np.clip((summary["second_person_density"] - _bm_val("second_person_density", 1.6964)) / 1.43, -0.8, 1.0) * 8.0
    s_rhetoric += np.clip((summary["numerical_evidence_density"] - _bm_val("numerical_evidence_density", 1.5917)) / 1.45, -0.6, 0.8) * 6.0
    s_rhetoric += np.clip((summary["lexical_diversity_bigram"] - _bm_val("lexical_diversity_bigram", 0.8592)) / 0.054, -1.0, 0.8) * 5.0
    s_rhetoric = _clamp(s_rhetoric)

    overall_score = round(0.25 * (s_density + s_coherence + s_hook + s_rhetoric), 1)
    clause_diagnostics, low_density_spans = _analyze_clauses_and_spans(sem_res, doc)
    recommendations = _build_recommendations(
        summary=summary,
        benchmarks=benchmarks,
        keywords=keywords,
        clause_diagnostics=clause_diagnostics,
        low_density_spans=low_density_spans,
        is_centered=is_centered,
    )

    return {
        "semantic_health_score": overall_score,
        "grade": _score_to_grade(overall_score),
        "subscores": {
            "density_stability": round(s_density, 1),
            "coherence_alignment": round(s_coherence, 1),
            "hook_and_cta": round(s_hook, 1),
            "delivery_rhetoric": round(s_rhetoric, 1),
        },
        "metric_comparison": metric_rows,
        "clause_diagnostics": clause_diagnostics,
        "low_density_spans": low_density_spans,
        "recommendations": recommendations,
    }


def load_semantic_encoder(
    explicit_model: str | None = None,
    use_fallback: bool = False,
    allow_download: bool = False,
    quiet: bool = False,
) -> MultilingualSemanticEncoder:
    """建立或載入語意編碼器；確保安全跳過 0-byte placeholder 權重檔。"""
    candidates = [] if use_fallback else discover_valid_local_models(
        explicit_model=explicit_model,
        allow_download=allow_download,
    )
    if quiet:
        with redirect_stdout(io.StringIO()):
            return MultilingualSemanticEncoder(model_candidates=candidates)
    with redirect_stdout(sys.stderr):
        return MultilingualSemanticEncoder(model_candidates=candidates)


def check_script_semantics(
    transcript: str,
    speech_rate_tps: float = DEFAULT_SPEECH_RATE_TPS,
    duration_sec: float | None = None,
    explicit_model: str | None = None,
    use_fallback: bool = False,
    allow_download: bool = False,
    encoder: MultilingualSemanticEncoder | None = None,
    corpus_centroid: np.ndarray | None = None,
    benchmarks: dict[str, dict[str, float]] | None = None,
    benchmark_source: str | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """
    核心可重用 API：對輸入講稿執行完整 Semantic v2 密度與語篇檢查，回傳結構化報告字典。
    """
    doc = build_script_doc(transcript, speech_rate_tps=speech_rate_tps, duration_sec=duration_sec)
    if encoder is None:
        encoder = load_semantic_encoder(
            explicit_model=explicit_model,
            use_fallback=use_fallback,
            allow_download=allow_download,
            quiet=quiet,
        )
    if corpus_centroid is None and not getattr(encoder, "_use_fallback", False):
        corpus_centroid = load_corpus_centroid()

    if benchmarks is None:
        benchmarks, benchmark_source = load_empirical_benchmarks()
    elif benchmark_source is None:
        benchmark_source = "自訂基準字典"

    sem_res = analyze_transcript_semantics(
        doc=doc,
        encoder=encoder,
        corpus_centroid=corpus_centroid,
    )

    is_centered = (
        corpus_centroid is not None
        and not getattr(encoder, "_use_fallback", False)
        and int(corpus_centroid.shape[0]) == 1024
    )
    per_second = doc["per_second_timeline"]
    hook_text = "".join((p.get("text_snippet") or "") for p in per_second[:5])
    tail_text = "".join((p.get("text_snippet") or "") for p in per_second[-8:])
    keywords = extract_matched_keywords(doc["transcript"], hook_text, tail_text)

    eval_res = evaluate_metrics_and_score(
        sem_res=sem_res,
        doc=doc,
        benchmarks=benchmarks,
        keywords=keywords,
        is_centered=is_centered,
    )

    return {
        "engine_info": {
            "embedding_model": sem_res.get("embedding_model"),
            "pooling_mode": getattr(encoder, "pooling_mode", "n/a") if not getattr(encoder, "_use_fallback", False) else "char_ngram_crc32",
            "is_fallback": bool(getattr(encoder, "_use_fallback", False)),
            "corpus_centroid_centered": is_centered,
            "centroid_dim": int(corpus_centroid.shape[0]) if corpus_centroid is not None else 0,
            "benchmark_source": benchmark_source,
        },
        "script_meta": doc["script_meta"],
        "hook_preview_5s": hook_text,
        "tail_preview_8s": tail_text,
        "summary_features": {
            **sem_res["summary_features"],
            "num_clauses": sem_res["num_clauses"],
            "duration_sec": doc["duration_sec"],
        },
        "matched_keywords": {
            k: {"count": v["count"], "examples": v["examples"]}
            for k, v in keywords.items()
        },
        **eval_res,
        "per_second_semantic": sem_res["per_second_semantic"],
        "per_second_timeline": per_second,
    }


def format_text_report(
    report: dict[str, Any],
    show_clauses: bool = True,
    show_timeline: bool = False,
) -> str:
    """格式化清晰易讀的繁體中文終端機檢查報告。"""
    eng = report["engine_info"]
    meta = report["script_meta"]
    subs = report["subscores"]
    lines: list[str] = []

    sep = "=" * 88
    lines.append(sep)
    lines.append("短影音講稿語意密度檢查報告 (Semantic Feature Engine v2 — Standalone)")
    lines.append(sep)
    centroid_tag = f"已啟用 ({eng['centroid_dim']}D 去偏誤中心)" if eng["corpus_centroid_centered"] else "未啟用（備援模式跳過 1024D 中心化）"
    lines.append(f"• 語意編碼引擎：{eng['embedding_model']} | pooling={eng['pooling_mode']} | 全庫中心化：{centroid_tag}")
    lines.append(f"• 對照基準來源：{eng['benchmark_source']}")
    lines.append(
        f"• 講稿規模：{meta['total_tokens']} tokens（中文字 {meta['total_zh_chars']}）| "
        f"{int(report['summary_features']['num_clauses'])} 句段 | "
        f"預估時長 {report['summary_features']['duration_sec']:.1f}s"
        f"（預設語速 {meta['assumed_speech_rate_tps']:.2f} tok/s，標點停頓 {meta['punctuation_pause_sec']:.2f}s）"
    )
    lines.append(
        "• 提醒：純文字模式下的「停頓比／開口秒數／語速 CV」係依標點停頓與預設語速推算；"
        "真實音檔停頓節奏需待錄音後由 VAD 實測。"
    )
    lines.append("")
    lines.append(
        f"【整體語意健康評分】 {report['semantic_health_score']:.1f} / 100  (Grade {report['grade']})"
    )
    lines.append(
        f"  ├─ 語意密度與節奏穩定度：{subs['density_stability']:5.1f} / 100"
        f"   │  主題聚焦與開場銜接：{subs['coherence_alignment']:5.1f} / 100"
    )
    lines.append(
        f"  └─ 前 5 秒鉤子與結尾收束：{subs['hook_and_cta']:5.1f} / 100"
        f"   │  口播精煉度與互動感：{subs['delivery_rhetoric']:5.1f} / 100"
    )
    lines.append("")
    lines.append(f"• 前 5 秒估算片段：「{report['hook_preview_5s']}」")
    lines.append(f"• 最後 8 秒估算片段：「{report['tail_preview_8s']}」")
    lines.append("")

    # Metric breakdown grouped by category
    lines.append("【核心指標對照（對齊全庫 GOOD Top 25% 常模）】")
    header = f"  {'指標名稱':<28} {'本稿數值':>9}  {'GOOD均值':>9}  {'BAD均值':>9}  {'Z值':>6}  {'狀態':<6} 判讀"
    current_group = None
    for row in report["metric_comparison"]:
        if row["group"] != current_group:
            current_group = row["group"]
            lines.append(f"\n  [{current_group}]")
            lines.append(header)
            lines.append("  " + "-" * 82)
        gm = f"{row['good_mean']:.4f}" if row["good_mean"] is not None else "    n/a"
        bm = f"{row['bad_mean']:.4f}" if row["bad_mean"] is not None else "    n/a"
        zv = f"{row['z_vs_good']:+6.2f}" if row["z_vs_good"] is not None else "   n/a"
        pac = "*" if row["is_pacing_estimated"] else " "
        lines.append(
            f" {pac}{row['label']:<28} {row['value']:>9.4f}  {gm:>9}  {bm:>9}  {zv}  [{row['status']:<5}] {row['note']}"
        )
    lines.append("  （註：左側標有 * 者為依模擬語速／標點停頓換算之節奏估計值）")
    lines.append("")

    # Matched keywords
    kw = report["matched_keywords"]
    kw_labels = [
        ("action_lecture", "說教／指令詞"),
        ("filler", "口語贅字"),
        ("second_person", "第二人稱互動詞"),
        ("question", "疑問句式"),
        ("numerical_evidence", "量化數字證據"),
        ("evidence_authority", "專業權威詞"),
        ("myth_neg", "恐嚇／迷思詞"),
        ("pain_point", "痛點／症狀詞"),
        ("list_structure", "條列結構標記"),
        ("cta", "全文 CTA"),
        ("hook_strong", "前 5 秒鉤子強詞"),
    ]
    lines.append("【命中關鍵詞彙統計】")
    for k, title in kw_labels:
        info = kw[k]
        ex = ", ".join(info["examples"]) if info["examples"] else "無"
        lines.append(f"  • {title:<14} ({info['count']:>2} 次)：{ex}")
    lines.append("")

    if show_clauses:
        lines.append("【逐句語意診斷】")
        for cd in report["clause_diagnostics"]:
            flag_str = f" [! {', '.join(cd['flags'])}]" if cd["flags"] else ""
            lines.append(
                f"  #{cd['clause_index'] + 1:02d} ({cd['start']:4.1f}-{cd['end']:4.1f}s | "
                f"{cd['token_count']:>2} tok | 密度={cd['mean_abs_semantic_density']:.3f} | "
                f"Drift={cd['centered_semantic_drift']:.3f} | Coh={cd['centered_topic_coherence']:.3f}){flag_str}"
            )
            lines.append(f"      「{cd['text']}」")
        if report["low_density_spans"]:
            lines.append("\n  [連續低密度區段 (>=3s, 密度 < 0.45)]")
            for sp in report["low_density_spans"]:
                lines.append(
                    f"  • {sp['start_sec']}s–{sp['end_sec']}s ({sp['duration_sec']}s, mean={sp['mean_density']:.3f}): 「{sp['snippet']}」"
                )
        lines.append("")

    if show_timeline:
        lines.append("【逐秒語意密度軌跡】")
        tl_map = {int(x["second"]): x.get("text_snippet", "") for x in report["per_second_timeline"]}
        for ps in report["per_second_semantic"]:
            sec = int(ps["second"])
            pk = "*" if ps["is_semantic_peak"] else " "
            lines.append(
                f"  t={sec:>3d}s {pk} dens={ps['abs_semantic_density']:.3f} | "
                f"cog={ps['cognitive_load_proxy']:.3f} | drift={ps['centered_semantic_drift']:.3f} | "
                f"tok={ps['token_count']:>2d} | {tl_map.get(sec, '')}"
            )
        lines.append("")

    lines.append("【優先改寫建議】")
    for idx, rec in enumerate(report["recommendations"], start=1):
        lines.append(f"  {idx}. [{rec['priority']}] ({rec['category']}) {rec['message']}")
    lines.append(sep)
    return "\n".join(lines)


def _configure_cjk_matplotlib_font() -> None:
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for font_path in (
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"),
    ):
        if font_path.is_file():
            try:
                font_manager.fontManager.addfont(str(font_path))
            except Exception:
                pass
    plt.rcParams["font.sans-serif"] = [
        "Microsoft JhengHei",
        "Noto Sans CJK TC",
        "PingFang TC",
        "WenQuanYi Zen Hei",
        "SimHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def save_diagnostic_chart(report: dict[str, Any], out_path: Path) -> Path:
    """匯出雙面板講稿語意密度與句間推進診斷圖（PNG）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _configure_cjk_matplotlib_font()

    per_sec = report["per_second_semantic"]
    clauses = report["clause_diagnostics"]
    low_spans = report["low_density_spans"]

    secs = [int(p["second"]) for p in per_sec]
    dens = [float(p["abs_semantic_density"]) for p in per_sec]
    cog = [float(p["cognitive_load_proxy"]) for p in per_sec]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.2), dpi=150)

    # Top panel: Per-second density & cognitive load
    ax1.axvspan(0, min(5, max(secs) + 1 if secs else 5), color="#fef3c7", alpha=0.55, label="前 5 秒鉤子區")
    for sp in low_spans:
        ax1.axvspan(sp["start_sec"], sp["end_sec"], color="#fee2e2", alpha=0.65)
    ax1.axhline(0.6101, color="#10b981", linestyle="--", linewidth=1.1, label="GOOD 平均密度 (0.610)")
    ax1.axhline(0.55, color="#64748b", linestyle=":", linewidth=1.0, label="高密度峰值門檻 (0.550)")
    ax1.plot(secs, dens, color="#2563eb", linewidth=2.0, marker="o", markersize=3, label="絕對語意密度 (abs_semantic_density)")
    ax1.plot(secs, cog, color="#f97316", linewidth=1.4, linestyle="-.", label="認知負荷代理 (cognitive_load_proxy)")
    ax1.set_ylim(0.0, 1.02)
    ax1.set_xlabel("預估時間軸 (秒)")
    ax1.set_ylabel("分數 (0–1)")
    ax1.set_title(
        f"講稿逐秒語意密度軌跡 — 評分 {report['semantic_health_score']:.1f}/100 (Grade {report['grade']})",
        fontsize=11,
        fontweight="bold",
    )
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8, ncol=2)

    # Bottom panel: Per-clause drift & coherence
    c_idx = [c["clause_index"] + 1 for c in clauses]
    drifts = [c["centered_semantic_drift"] for c in clauses]
    cohs = [c["centered_topic_coherence"] for c in clauses]
    if c_idx:
        ax2.plot(c_idx, cohs, color="#059669", linewidth=2.0, marker="s", markersize=4, label="主題集中度 (Coherence)")
        ax2.plot(c_idx, drifts, color="#7c3aed", linewidth=1.8, marker="^", markersize=4, label="句間語意推進 (Drift)")
        ax2.axhline(0.35, color="#ef4444", linestyle=":", linewidth=1.0, label="離題警示線 (Coh < 0.35)")
        ax2.axhline(0.20, color="#94a3b8", linestyle="--", linewidth=1.0, label="冗餘下限 (Drift < 0.20)")
        for c in clauses:
            if c["flags"]:
                ax2.scatter(c["clause_index"] + 1, c["centered_semantic_drift"], color="#dc2626", s=55, zorder=5)
    ax2.set_ylim(0.0, 1.02)
    ax2.set_xlabel("句段編號 (#)")
    ax2.set_ylabel("語意向量指標 (0–1)")
    ax2.set_title("逐句主題集中度與語意推進分析（紅點為異常句段）", fontsize=11, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8, ncol=2)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _resolve_input_text(args: argparse.Namespace) -> tuple[str, str]:
    """依據 CLI 參數讀取講稿文字（檔案 / --text / 管線 stdin / 互動輸入）。"""
    if args.file:
        p = Path(args.file)
        if not p.is_file():
            raise FileNotFoundError(f"找不到輸入文字檔：{p}")
        return p.read_text(encoding="utf-8-sig"), f"file:{p}"

    if args.text is not None:
        return args.text, "cli:--text"

    if args.input:
        candidate = Path(args.input)
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8-sig"), f"file:{candidate}"
        return args.input, "cli:positional"

    if args.stdin or not sys.stdin.isatty():
        if hasattr(sys.stdin, "reconfigure"):
            try:
                sys.stdin.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
        data = sys.stdin.read()
        if data.strip():
            return data, "stdin"

    print("請貼上講稿文字（輸入完成後，Windows 請按 Ctrl+Z 再按 Enter；macOS/Linux 請按 Ctrl+D）：", file=sys.stderr)
    data = sys.stdin.read()
    return data, "interactive"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="獨立檢查講稿文字之 Semantic v2 語意密度、連貫性、鉤子強度與口播修辭結構。",
    )
    parser.add_argument(
        "input",
        nargs="?",
        default=None,
        help="講稿文字檔路徑（.txt）或直接傳入一段講稿字串。",
    )
    parser.add_argument("--text", type=str, default=None, help="直接以字串形式傳入講稿內容。")
    parser.add_argument("--file", type=str, default=None, help="從 UTF-8 純文字檔讀取講稿。")
    parser.add_argument("--stdin", action="store_true", help="明確從標準輸入（stdin）讀取講稿。")
    parser.add_argument(
        "--speech-rate",
        type=float,
        default=DEFAULT_SPEECH_RATE_TPS,
        help=f"預設口播語速（tokens/sec，預設 {DEFAULT_SPEECH_RATE_TPS}，對應全庫 GOOD-tier 均值）。",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="若已知目標影片總秒數，指定總時長以依比例對齊逐秒時間軸。",
    )
    parser.add_argument("--model", type=str, default=None, help="指定本機語意模型目錄（例如 D:\\hf_models\\bge-m3）。")
    parser.add_argument(
        "--fallback",
        action="store_true",
        help="強制使用輕量字元 2/3-gram 確定性備援編碼（不載入 2.2GB BGE-M3，秒級完成）。",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="本機無有效權重時允許從 Hugging Face 下載模型（預設停用，避免意外下載 2GB+）。",
    )
    parser.add_argument(
        "--json",
        dest="json_out",
        type=str,
        default=None,
        help="匯出 JSON 報告至指定路徑；傳入 `-` 則直接將純 JSON 輸出至 stdout。",
    )
    parser.add_argument("--chart", type=str, default=None, help="匯出逐秒密度與逐句推進診斷圖（PNG 路徑）。")
    parser.add_argument("--timeline", action="store_true", help="在文字報告中列出逐秒語意密度軌跡。")
    parser.add_argument("--no-clauses", action="store_true", help="不在文字報告中列出逐句細節。")
    parser.add_argument("--quiet", action="store_true", help="減少非必要的載入記錄輸出。")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    _configure_stdio_utf8()
    args = parse_args(argv)
    try:
        transcript, source_kind = _resolve_input_text(args)
        report = check_script_semantics(
            transcript=transcript,
            speech_rate_tps=args.speech_rate,
            duration_sec=args.duration,
            explicit_model=args.model,
            use_fallback=args.fallback,
            allow_download=args.allow_download,
            quiet=args.quiet or (args.json_out == "-"),
        )
    except Exception as exc:
        print(f"[ERROR] 檢查失敗：{exc}", file=sys.stderr)
        return 1

    report["input_source"] = source_kind

    if args.chart:
        chart_path = save_diagnostic_chart(report, Path(args.chart))
        if args.json_out != "-" and not args.quiet:
            print(f"[+] 已匯出診斷圖表：{chart_path}", file=sys.stderr)

    if args.json_out:
        payload = json.dumps(report, ensure_ascii=False, indent=2)
        if args.json_out == "-":
            print(payload)
            return 0
        out_json = Path(args.json_out)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(payload, encoding="utf-8")
        if not args.quiet:
            print(f"[+] 已匯出 JSON 報告：{out_json}", file=sys.stderr)

    print(format_text_report(report, show_clauses=not args.no_clauses, show_timeline=args.timeline))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
