#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Local BGE-M3 Multilingual Semantic Analysis for D:\\NewReels\\Transcripts
--------------------------------------------------------------------------
讀取 `D:\\NewReels\\` 底下各子資料夾中已生成的 `*_transcript.json`，
優先載入本機快取／本機模型目錄（如 `D:\\hf_models`、專案 `audioProcessing` 內模型或 `BAAI/bge-m3`），
搭配句子去重與 GPU 半精度（FP16）推論加速，計算動態語意新穎度（semantic_drift）、
主題內聚度（topic_coherence）、逐秒語意密度（semantic_density）與認知負荷代理指標，
並將逐片結果存回對應 `D:\\NewReels\\<子資料夾>\\<stem>_semantic.json`，
影片級彙總表存至本機專案 `audioProcessing\\semantic_features_summary.csv`。
"""

import csv
import json
import math
import re
from pathlib import Path
import numpy as np
from config import NEW_REELS_DIR

try:
    import torch
    from transformers import AutoModel, AutoTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


def _find_project_root() -> Path:
    here = Path(__file__).resolve().parent
    for cand in (here, here.parent, Path.cwd()):
        if (cand / "audioProcessing").exists() or (cand / "config.py").exists() or (cand / "pyproject.toml").exists():
            return cand
    return here


def _default_summary_csv() -> Path:
    return _find_project_root() / "audioProcessing" / "semantic_features_summary.csv"


def _discover_model_candidates() -> list:
    """依序搜尋本機已下載的 BGE-M3 / 多語言 Embedding 目錄，再退回 HF 名稱。"""
    candidates = []
    seen = set()

    def _add(p_str: str):
        s = str(p_str)
        if s not in seen:
            seen.add(s)
            candidates.append(s)

    search_roots = [
        Path(r"D:\hf_models"),
        _find_project_root() / "audioProcessing",
        _find_project_root(),
    ]

    for root in search_roots:
        if not root.exists():
            continue
        for sub_name in (
            "bge-m3",
            "BGE-M3",
            "BAAI_bge-m3",
            "BAAI--bge-m3",
            "models--BAAI--bge-m3",
            "multilingual-e5-large",
            "multilingual-e5-base",
        ):
            p = root / sub_name
            if p.exists():
                if (p / "config.json").exists():
                    _add(str(p))
                for cfg in p.rglob("config.json"):
                    _add(str(cfg.parent))

        try:
            for cfg in root.rglob("config.json"):
                parent_lower = str(cfg.parent).lower()
                if any(k in parent_lower for k in ("bge", "m3", "e5")):
                    _add(str(cfg.parent))
        except OSError:
            pass

    for remote_name in (
        "BAAI/bge-m3",
        "intfloat/multilingual-e5-large",
        "intfloat/multilingual-e5-base",
    ):
        _add(remote_name)

    return candidates


class MultilingualSemanticEncoder:
    def __init__(
        self,
        model_candidates=None,
        device: str = None,
        batch_size: int = 64,
        max_length: int = 192,
    ):
        if model_candidates is None:
            model_candidates = _discover_model_candidates()
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model_name = None
        self.tokenizer = None
        self.model = None
        self._use_fallback = False

        if HAS_TRANSFORMERS:
            for name in model_candidates:
                is_local = Path(name).exists()
                try:
                    self.tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=is_local)
                    model_obj = AutoModel.from_pretrained(name, local_files_only=is_local)
                    if self.device.type == "cuda":
                        model_obj = model_obj.half()
                    self.model = model_obj.to(self.device)
                    self.model.eval()
                    self.model_name = name
                    print(f"[*] 已載入語意模型：{self.model_name} | 裝置：{self.device} | 本機離線={is_local}")
                    break
                except Exception:
                    continue

        if self.model is None:
            self._use_fallback = True
            self.model_name = "char_ngram_cosine_fallback"
            print("[!] 未找到可用 Transformer 模型，改用字元 n-gram 分佈式表徵備援。")

    def _encode_hf(self, texts: list) -> np.ndarray:
        all_vecs = []
        prefix = "query: " if "e5" in (self.model_name or "").lower() else ""
        for i in range(0, len(texts), self.batch_size):
            batch_texts = [prefix + t for t in texts[i:i + self.batch_size]]
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                out = self.model(**encoded)
                mask = encoded["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
                sum_emb = torch.sum(out.last_hidden_state * mask, dim=1)
                sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
                emb = sum_emb / sum_mask
                emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
                all_vecs.append(emb.float().cpu().numpy())
        return np.vstack(all_vecs) if all_vecs else np.zeros((0, 1024), dtype=np.float32)

    def _encode_fallback(self, texts: list, dim: int = 256) -> np.ndarray:
        vecs = np.zeros((len(texts), dim), dtype=np.float32)
        for idx, txt in enumerate(texts):
            s = re.sub(r"\s+", "", txt)
            if not s:
                continue
            for n in (1, 2, 3):
                for j in range(len(s) - n + 1):
                    gram = s[j:j + n]
                    h = hash(gram) % dim
                    sign = 1.0 if (hash(gram + "_s") % 2 == 0) else -1.0
                    vecs[idx, h] += sign / math.sqrt(n)
            norm = np.linalg.norm(vecs[idx])
            if norm > 1e-8:
                vecs[idx] /= norm
        return vecs

    def encode(self, texts: list) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        unique_texts = list(dict.fromkeys(texts))
        if not self._use_fallback:
            unique_vecs = self._encode_hf(unique_texts)
        else:
            unique_vecs = self._encode_fallback(unique_texts)
        vec_map = {t: unique_vecs[i] for i, t in enumerate(unique_texts)}
        return np.vstack([vec_map[t] for t in texts]).astype(np.float32)


def _cosine_sim(u: np.ndarray, v: np.ndarray) -> float:
    nu = np.linalg.norm(u)
    nv = np.linalg.norm(v)
    if nu < 1e-8 or nv < 1e-8:
        return 0.0
    return float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))


def analyze_transcript_semantics(doc: dict, encoder: MultilingualSemanticEncoder) -> dict:
    clauses = doc.get("clause_segments") or []
    per_second = doc.get("per_second_timeline") or []
    duration_sec = float(doc.get("duration_sec") or max(1, len(per_second)))
    num_secs = max(1, len(per_second) if per_second else int(math.ceil(duration_sec)))

    if not clauses and per_second:
        clauses = [
            {
                "text": ps.get("text_snippet", ""),
                "start": float(ps.get("second", i)),
                "end": float(ps.get("second", i) + 1),
                "token_count": int(ps.get("token_count", 0)),
            }
            for i, ps in enumerate(per_second)
            if (ps.get("text_snippet") or "").strip()
        ]

    valid_clauses = [c for c in clauses if (c.get("text") or "").strip()]
    clause_texts = [c["text"].strip() for c in valid_clauses]

    if not clause_texts:
        empty_sec = [
            {
                "second": s,
                "token_count": 0,
                "semantic_drift": 0.0,
                "topic_coherence": 0.0,
                "semantic_density": 0.0,
                "cognitive_load_proxy": 0.0,
                "is_semantic_peak": 0,
            }
            for s in range(num_secs)
        ]
        return {
            "embedding_model": encoder.model_name,
            "num_clauses": 0,
            "summary_features": {
                "mean_semantic_density": 0.0,
                "std_semantic_density": 0.0,
                "max_semantic_density": 0.0,
                "hook_5s_semantic_density": 0.0,
                "mean_semantic_drift": 0.0,
                "mean_topic_coherence": 0.0,
                "semantic_peak_rate": 0.0,
                "mean_cognitive_load_proxy": 0.0,
            },
            "clause_semantic_metrics": [],
            "per_second_semantic": empty_sec,
        }

    emb = encoder.encode(clause_texts)
    centroid = np.mean(emb, axis=0)
    c_norm = np.linalg.norm(centroid)
    if c_norm > 1e-8:
        centroid = centroid / c_norm

    clause_metrics = []
    for idx, (cl, vec) in enumerate(zip(valid_clauses, emb)):
        st = float(cl.get("start", 0.0))
        ed = float(cl.get("end", st + 1.0))
        dur = max(0.1, ed - st)
        tok_cnt = int(cl.get("token_count", len(re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9]+", cl.get("text", "")))))
        pace = tok_cnt / dur
        drift = 0.0 if idx == 0 else 0.5 * (1.0 - _cosine_sim(vec, emb[idx - 1]))
        coherence = max(0.0, _cosine_sim(vec, centroid))

        clause_metrics.append({
            "clause_index": idx,
            "start": round(st, 3),
            "end": round(ed, 3),
            "token_count": tok_cnt,
            "speaking_pace_tps": round(pace, 3),
            "semantic_drift": round(drift, 4),
            "topic_coherence": round(coherence, 4),
        })

    ps_map = {int(ps.get("second", i)): ps for i, ps in enumerate(per_second)}
    raw_densities = []
    sec_rows = []

    for sec in range(num_secs):
        sec_mid = sec + 0.5
        ps = ps_map.get(sec, {})
        sec_tokens = int(ps.get("token_count", 0))

        active_cm = None
        for cm in clause_metrics:
            if cm["start"] <= sec_mid < cm["end"]:
                active_cm = cm
                break
        if active_cm is None and clause_metrics:
            active_cm = min(clause_metrics, key=lambda c: abs(0.5 * (c["start"] + c["end"]) - sec_mid))

        drift_val = active_cm["semantic_drift"] if active_cm else 0.0
        coh_val = active_cm["topic_coherence"] if active_cm else 0.0

        tok_norm = min(1.0, sec_tokens / 6.0)
        raw_density = (0.45 * tok_norm + 0.35 * min(1.0, drift_val * 2.0) + 0.20 * coh_val) * (
            1.0 if sec_tokens > 0 else 0.15
        )
        raw_densities.append(raw_density)
        cog_load = min(1.0, (sec_tokens / 6.0) * (0.5 + 0.5 * raw_density))

        sec_rows.append({
            "second": sec,
            "token_count": sec_tokens,
            "semantic_drift": round(drift_val, 4),
            "topic_coherence": round(coh_val, 4),
            "raw_density": raw_density,
            "cognitive_load_proxy": round(cog_load, 4),
        })

    d_arr = np.array(raw_densities, dtype=np.float32)
    if d_arr.max() > d_arr.min():
        d_norm = (d_arr - d_arr.min()) / (d_arr.max() - d_arr.min())
    else:
        d_norm = np.zeros_like(d_arr)

    peak_threshold = float(np.percentile(d_norm, 75)) if len(d_norm) > 0 else 0.75
    per_second_semantic = []
    for i, row in enumerate(sec_rows):
        sd = float(d_norm[i])
        is_peak = 1 if (sd >= peak_threshold and row["token_count"] > 0) else 0
        per_second_semantic.append({
            "second": row["second"],
            "token_count": row["token_count"],
            "semantic_drift": row["semantic_drift"],
            "topic_coherence": row["topic_coherence"],
            "semantic_density": round(sd, 4),
            "cognitive_load_proxy": row["cognitive_load_proxy"],
            "is_semantic_peak": is_peak,
        })

    hook_5s_vals = [r["semantic_density"] for r in per_second_semantic[:5]]
    summary = {
        "mean_semantic_density": round(float(np.mean(d_norm)), 4) if len(d_norm) else 0.0,
        "std_semantic_density": round(float(np.std(d_norm)), 4) if len(d_norm) else 0.0,
        "max_semantic_density": round(float(np.max(d_norm)), 4) if len(d_norm) else 0.0,
        "hook_5s_semantic_density": round(float(np.mean(hook_5s_vals)), 4) if hook_5s_vals else 0.0,
        "mean_semantic_drift": round(float(np.mean([c["semantic_drift"] for c in clause_metrics])), 4),
        "mean_topic_coherence": round(float(np.mean([c["topic_coherence"] for c in clause_metrics])), 4),
        "semantic_peak_rate": round(float(np.mean([r["is_semantic_peak"] for r in per_second_semantic])), 4),
        "mean_cognitive_load_proxy": round(float(np.mean([r["cognitive_load_proxy"] for r in per_second_semantic])), 4),
    }

    return {
        "embedding_model": encoder.model_name,
        "num_clauses": len(clause_metrics),
        "summary_features": summary,
        "clause_semantic_metrics": clause_metrics,
        "per_second_semantic": per_second_semantic,
    }


def batch_analyze_new_reels_semantics(
    new_reels_dir: str = r"D:\NewReels",
    model_candidates=None,
    summary_csv_path: str = None,
    batch_size: int = 64,
    max_length: int = 192,
):
    if summary_csv_path is None:
        summary_csv_path = str(_default_summary_csv())

    root = Path(new_reels_dir)
    if not root.exists():
        print(f"[-] 找不到目錄：{root}")
        return

    transcript_files = sorted(root.rglob("*_transcript.json"))
    print(f"[*] 在 {root} 找到 {len(transcript_files)} 份 *_transcript.json，開始多語言 Embedding 語意分析...")
    if not transcript_files:
        return

    encoder = MultilingualSemanticEncoder(
        model_candidates=model_candidates,
        batch_size=batch_size,
        max_length=max_length,
    )
    summary_rows = []
    processed = 0

    for tf in transcript_files:
        try:
            with open(tf, "r", encoding="utf-8") as f:
                doc = json.load(f)
        except Exception as e:
            print(f"[!] 讀取 {tf.name} 失敗：{e}")
            continue

        sem_res = analyze_transcript_semantics(doc, encoder=encoder)
        out_stem = tf.name[:-len("_transcript.json")] if tf.name.endswith("_transcript.json") else tf.stem
        out_path = tf.parent / f"{out_stem}_semantic.json"

        payload = {
            "source_json": doc.get("source_json", ""),
            "record_id": doc.get("record_id", out_stem),
            "audio_file": doc.get("audio_file", ""),
            "duration_sec": doc.get("duration_sec", 0.0),
            **sem_res,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        sf = sem_res["summary_features"]
        summary_rows.append({
            "folder": str(tf.parent.relative_to(root)),
            "stem": out_stem,
            "record_id": doc.get("record_id", out_stem),
            "duration_sec": doc.get("duration_sec", 0.0),
            "num_clauses": sem_res["num_clauses"],
            **sf,
        })

        processed += 1
        if processed % 100 == 0:
            print(f"    已完成 {processed} 支影片的語意分析...")

    if summary_rows and summary_csv_path:
        csv_p = Path(summary_csv_path)
        csv_p.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_p, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"[+] 影片級語意摘要表已儲存至：{csv_p}")

    print("-" * 85)
    print(f"[+] 多語言 Embedding 語意分析完成！共處理 {processed} 支影片。")


if __name__ == "__main__":
    batch_analyze_new_reels_semantics(
        new_reels_dir=str(NEW_REELS_DIR),
        model_candidates=_discover_model_candidates(),
        summary_csv_path=str(_default_summary_csv()),
        batch_size=64,
        max_length=192,
    )