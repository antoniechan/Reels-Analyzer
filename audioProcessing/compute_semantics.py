#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Semantic Feature Engine v2 for Traditional Chinese Health/Medical Reels
-----------------------------------------------------------------------
針對 v1 低分辨力問題之全面修正：
1. 修正 BGE-M3 Pooling 設定：優先讀取 `1_Pooling/config.json`（BGE-M3 官方為 CLS pooling，而非 mean pooling），
   無 `transformers` 時以確定性（CRC32）全庫 IDF 加權字元 2/3-gram 投射向量作為語意編碼備援。
2. 修正無標點短句崩塌：當 `clause_segments` < 5 段時，依 `per_second_timeline`（約 4 秒窗）或約 18 token 切分。
3. 全庫語意中心去偏誤（Corpus-Centroid Centering）：雙階段計算並扣除醫療健康領域共同語意中心 `mu_corpus`，
   解除餘弦相似度擠在 0.85–0.88 窄帶的各向異性（anisotropy）。
4. 移除單片內 Min-Max 正規化與自相抵公式：保留跨影片可比的絕對語意密度 `abs_semantic_density`（不壓成 `max=1.0`），
   改以非飽和對數語速 + 去偏新穎度計算，並以絕對門檻 `>= 0.55` 判定高峰秒數。
5. 納入高分辨力繁中口播語篇、修辭、節奏與前 5 秒鉤子特徵（行動說教詞、停頓靜音比、贅字、CTA、問句、第二人稱、數字證據、開頭強度等）。
"""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
import zlib
from collections import Counter
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import ROOT_DIR, AUDIO_PROC_DIR, NEW_REELS_DIR, HF_MODELS_DIR

try:
    import torch
    from transformers import AutoModel, AutoTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    torch = None
    AutoModel = None
    AutoTokenizer = None
    HAS_TRANSFORMERS = False

# 繁中與廣東話健康科普短影音語篇與修辭詞典
RE_ZH_CHAR = re.compile(r"[\u4e00-\u9fff]")
RE_TOKEN = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+")
RE_NUMBER = re.compile(
    r"\d+(?:\.\d+)?%?|百分之[一二三四五六七八九十百]+|"
    r"[一二兩三四五六七八九十百千萬]+[個種點招步分鐘小時天週月年歲克毫克大卡倍成%]"
)
RE_QUESTION = re.compile(r"[？?]|嗎|呢|為什麼|為何|怎麼|如何|是不是|有沒有|到底|你知道|你以為|點解|點樣|有冇|[係系]咪|會唔會|邊個")
RE_MYTH_NEG = re.compile(r"千萬別|千祈唔好|不要|別再|其實|錯了|迷思|誤會|陷阱|錯覺|誤區|原來|真相|反而|竟然|居然|小心|危險|傷身|致癌|發炎|老化|變胖|暴漲")
RE_SECOND_PERSON = re.compile(r"你|妳|大家|朋友|爸媽|父母|長輩|屋企人|家人")
RE_CTA = re.compile(r"留言|分享|收藏|轉發|按讚|讚好|追蹤|關注|告訴我|話我知|評論|底下|私訊")
RE_FILLER = re.compile(r"那個|嗰個|就是|即[係系]|然後|其實呢|對啊|喔|嗯|啊|呃|齁|嘛|吧|咁樣")
RE_LIST_STRUCT = re.compile(r"第一|第二|第三|首先|其次|仲有|跟住|最後|第[1-9一二三四五]|[1-9一二三][、.：:]")
RE_ACTION_LECTURE = re.compile(r"建議|可以|記得|每天|每日|多吃|少吃|多食|少食|多飲|少飲|補充|攝取|避免|改成|變成|換成|改換|試試|試吓|配搭|搭配|只要")
RE_EVIDENCE_AUTH = re.compile(r"研究|醫學|臨床|醫師|醫生|營養師|營養學|中醫|科學|實測|數據|報告|證實|發現|期刊|教授|專家")
RE_PAIN_POINT = re.compile(
    r"痛|累|攰|疲勞|失眠|睡不著|[瞓訓]唔[着著]|便秘|水腫|掉髮|脫髮|禿頭|老化|發胖|肥胖|糖尿病|濕疹|皮膚炎|暗瘡|飛滋|口腔炎|牙痛|牙周病|"
    r"高血壓|高血脂|膽固醇|脂肪肝|三高|癌症|失智|中風|心肌梗塞|胃食道逆流|過敏|焦慮|憂鬱|痠痛|抽筋|肚瀉"
)
RE_HOOK_STRONG = re.compile(r"你|妳|千萬|千祈|不要|別再|唔好|為什麼|點解|點樣|有冇|[係系]咪|你知道|注意|小心|其實|竟然|居然|只要|每天|每日|[0-9]+|三選一|第一")


def _default_summary_csv() -> Path:
    return AUDIO_PROC_DIR / "semantic_features_summary.csv"


def _default_centroid_path() -> Path:
    return AUDIO_PROC_DIR / "semantic_corpus_centroid.npy"


def _default_cache_path() -> Path:
    return AUDIO_PROC_DIR / "bge_m3_clause_embeddings_cache.npz"


def _discover_model_candidates() -> list:
    """依序搜尋本機已下載的 BGE-M3 / 多語言 Embedding 目錄，再退回 HF 名稱。"""
    candidates = []
    seen = set()

    def _add(p_str: str):
        s = str(p_str)
        # 跳過 onnx 子目錄，避免 AutoModel.from_pretrained 誤讀 onnx/config.json
        if any(part.lower() == "onnx" for part in Path(s).parts):
            return
        if s not in seen:
            seen.add(s)
            candidates.append(s)

    search_roots = [HF_MODELS_DIR, AUDIO_PROC_DIR, ROOT_DIR]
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


def _detect_pooling_mode(model_name: str) -> str:
    """優先讀取模型目錄內 `1_Pooling/config.json`，BGE 系列預設使用 CLS pooling。"""
    p = Path(model_name)
    if p.exists():
        pool_cfg = p / "1_Pooling" / "config.json"
        if not pool_cfg.exists():
            pool_cfg = p.parent / "1_Pooling" / "config.json"
        if pool_cfg.exists():
            try:
                cfg = json.loads(pool_cfg.read_text(encoding="utf-8"))
                if cfg.get("pooling_mode_cls_token", False):
                    return "cls"
                if cfg.get("pooling_mode_mean_tokens", False):
                    return "mean"
            except Exception:
                pass
    return "cls" if "bge" in str(model_name).lower() else "mean"


def _normalize_vec(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm > 1e-8:
        return (v / norm).astype(np.float32)
    return v.astype(np.float32)


def _cosine_sim(u: np.ndarray, v: np.ndarray) -> float:
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < 1e-8 or nv < 1e-8:
        return 0.0
    return float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))


class MultilingualSemanticEncoder:
    def __init__(
        self,
        model_candidates=None,
        device: str = None,
        batch_size: int = 32,
        max_length: int = 96,
        fallback_dim: int = 512,
    ):
        if model_candidates is None:
            model_candidates = _discover_model_candidates()
        self.batch_size = batch_size
        self.max_length = max_length
        self.fallback_dim = fallback_dim
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")) if HAS_TRANSFORMERS else None
        if HAS_TRANSFORMERS and self.device is not None and self.device.type == "cpu":
            torch.set_num_threads(os.cpu_count() or 8)
        self.model_name = None
        self.pooling_mode = "cls"
        self.tokenizer = None
        self.model = None
        self._use_fallback = False
        self._idf_weights = {}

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
                    self.pooling_mode = _detect_pooling_mode(name)
                    print(
                        f"[*] 已載入語意模型：{self.model_name} | pooling={self.pooling_mode} "
                        f"| 裝置：{self.device} | 本機離線={is_local}"
                    )
                    break
                except Exception:
                    continue

        if self.model is None:
            self._use_fallback = True
            self.model_name = "corpus_tfidf_char_ngram_v2"
            print("[*] 環境未掛載 transformers，啟用確定性全庫 IDF 加權字元 2/3-gram 語意編碼器 (dim=512)。")

    @staticmethod
    def _extract_char_ngrams(text: str) -> list:
        s = re.sub(r"[\s，。！？、；：,.!?;:「」『』（）()]+", "", text or "")
        if not s:
            return []
        grams = []
        for n in (2, 3):
            if len(s) >= n:
                for j in range(len(s) - n + 1):
                    grams.append(s[j:j + n])
        if not grams:
            grams = list(s)
        return grams

    def fit_corpus_idf(self, texts: list):
        """統計全庫句子的字元 2/3-gram IDF 權重，避免高頻醫藥/口語助詞淹沒語意。"""
        if not texts:
            self._idf_weights = {}
            return
        df = Counter()
        n_docs = len(texts)
        for txt in texts:
            for g in set(self._extract_char_ngrams(txt)):
                df[g] += 1
        self._idf_weights = {
            g: math.log((n_docs + 1.0) / (cnt + 1.0)) + 1.0
            for g, cnt in df.items()
        }

    @staticmethod
    def _text_hash(text: str) -> str:
        return hashlib.sha1((text or "").encode("utf-8")).hexdigest()[:32]

    def _load_embedding_cache(self, cache_path: Path) -> dict:
        cache_map = {}
        if cache_path is None or not cache_path.exists():
            return cache_map
        try:
            with np.load(cache_path, allow_pickle=False) as data:
                c_model = str(data["model_name"].item()) if "model_name" in data else ""
                c_pool = str(data["pooling_mode"].item()) if "pooling_mode" in data else ""
                if c_model != str(self.model_name) or c_pool != str(self.pooling_mode):
                    print(f"[*] 快取模型設定不一致 ({c_model}/{c_pool})，將重建快取。")
                    return {}
                hashes = data["hashes"]
                embs = data["embeddings"]
                for h_val, vec in zip(hashes, embs):
                    cache_map[str(h_val)] = vec.astype(np.float32)
            print(f"[*] 已載入句段向量快取：{len(cache_map)} 筆（{cache_path}）")
        except Exception as e:
            print(f"[!] 讀取向量快取失敗，將重新編碼：{e}")
            return {}
        return cache_map

    def _save_embedding_cache(self, cache_path: Path, cache_map: dict):
        if cache_path is None or not cache_map:
            return
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        hashes = np.array(list(cache_map.keys()), dtype="<U32")
        embs = np.vstack([v.astype(np.float16) for v in cache_map.values()])
        tmp_path = cache_path.with_name(cache_path.stem + ".tmp.npz")
        np.savez(
            tmp_path,
            model_name=np.array(str(self.model_name)),
            pooling_mode=np.array(str(self.pooling_mode)),
            hashes=hashes,
            embeddings=embs,
        )
        os.replace(tmp_path, cache_path)

    def _encode_hf(self, texts: list, cache_path: Path = None, checkpoint_every: int = 4096) -> np.ndarray:
        cache_map = self._load_embedding_cache(cache_path) if cache_path is not None else {}
        text_hashes = [self._text_hash(t) for t in texts]
        uncached_pairs = [
            (h_val, t) for h_val, t in zip(text_hashes, texts)
            if h_val not in cache_map
        ]

        if uncached_pairs:
            # 依字串長度升序排列，極小化動態 padding 計算量
            uncached_pairs.sort(key=lambda pair: len(pair[1]))
            total_todo = len(uncached_pairs)
            prefix = "query: " if "e5" in (self.model_name or "").lower() else ""
            start_t = time.time()
            next_log_at = 1024
            since_ckpt = 0
            print(f"[*] 開始編碼未快取短句：共 {total_todo} 句（快取命中 {len(texts) - total_todo} 句），batch={self.batch_size}, max_len={self.max_length}", flush=True)

            for i in range(0, total_todo, self.batch_size):
                batch_pairs = uncached_pairs[i:i + self.batch_size]
                batch_texts = [prefix + pair[1] for pair in batch_pairs]
                encoded = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                with torch.no_grad():
                    out = self.model(**encoded)
                    if self.pooling_mode == "cls":
                        emb = out.last_hidden_state[:, 0]
                    else:
                        mask = encoded["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
                        sum_emb = torch.sum(out.last_hidden_state * mask, dim=1)
                        sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
                        emb = sum_emb / sum_mask
                    emb = torch.nn.functional.normalize(emb.float(), p=2, dim=-1)
                    batch_np = emb.cpu().numpy().astype(np.float32)

                for (h_val, _), vec in zip(batch_pairs, batch_np):
                    cache_map[h_val] = vec

                done = min(i + len(batch_pairs), total_todo)
                since_ckpt += len(batch_pairs)
                if done >= next_log_at or done == total_todo:
                    elapsed = max(1e-6, time.time() - start_t)
                    rate = done / elapsed
                    eta_min = (total_todo - done) / max(1e-6, rate) / 60.0
                    pct = 100.0 * done / total_todo
                    print(
                        f"[BGE-M3] {done}/{total_todo} ({pct:.1f}%) | "
                        f"{rate:.1f} cl/s | elapsed {elapsed / 60.0:.1f}m | ETA {eta_min:.1f}m",
                        flush=True,
                    )
                    next_log_at += 1024

                if cache_path is not None and since_ckpt >= checkpoint_every and done < total_todo:
                    self._save_embedding_cache(cache_path, cache_map)
                    since_ckpt = 0

            if cache_path is not None:
                self._save_embedding_cache(cache_path, cache_map)
                print(f"[+] 句段向量快取已更新：{len(cache_map)} 筆 -> {cache_path}", flush=True)

        if not texts:
            return np.zeros((0, 1024), dtype=np.float32)
        return np.vstack([cache_map[h_val] for h_val in text_hashes]).astype(np.float32)

    def _encode_fallback(self, texts: list) -> np.ndarray:
        dim = self.fallback_dim
        vecs = np.zeros((len(texts), dim), dtype=np.float32)
        for idx, txt in enumerate(texts):
            grams = self._extract_char_ngrams(txt)
            if not grams:
                continue
            tf_cnt = Counter(grams)
            for gram, cnt in tf_cnt.items():
                raw = gram.encode("utf-8")
                h = zlib.crc32(raw) % dim
                sign = 1.0 if (zlib.crc32(raw + b"_s") & 1) == 0 else -1.0
                tf_w = 1.0 + math.log(cnt)
                idf_w = self._idf_weights.get(gram, 1.0)
                vecs[idx, h] += sign * tf_w * idf_w / math.sqrt(len(gram))
            norm = float(np.linalg.norm(vecs[idx]))
            if norm > 1e-8:
                vecs[idx] /= norm
        return vecs

    def encode(self, texts: list, cache_path: Path = None, checkpoint_every: int = 4096) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        unique_texts = list(dict.fromkeys(texts))
        if not self._use_fallback:
            unique_vecs = self._encode_hf(unique_texts, cache_path=cache_path, checkpoint_every=checkpoint_every)
        else:
            unique_vecs = self._encode_fallback(unique_texts)
        vec_map = {t: unique_vecs[i] for i, t in enumerate(unique_texts)}
        return np.vstack([vec_map[t] for t in texts]).astype(np.float32)


def ensure_granular_clauses(doc: dict) -> tuple[list, int, list]:
    """
    確保短片有足夠細粒度的語意句段：
    若因無標點導致原始 `clause_segments` 少於 5 段，改以 `per_second_timeline` 每 4 秒或每 18 token 切窗。
    """
    clauses = doc.get("clause_segments") or []
    per_second = doc.get("per_second_timeline") or []
    duration_sec = float(doc.get("duration_sec") or max(1, len(per_second)))
    num_secs = max(1, len(per_second) if per_second else int(math.ceil(duration_sec)))

    valid_clauses = [c for c in clauses if (c.get("text") or "").strip()]
    if len(valid_clauses) >= 5:
        return valid_clauses, num_secs, per_second

    # 若無標點造成短句崩塌，從逐秒時間軸以約 4 秒視窗切分
    if per_second:
        windowed = []
        win_sec = 4
        for start_i in range(0, len(per_second), win_sec):
            chunk = per_second[start_i:start_i + win_sec]
            txt = "".join((p.get("text_snippet") or "").strip() for p in chunk).strip()
            if txt:
                st = float(chunk[0].get("second", start_i))
                ed = float(chunk[-1].get("second", start_i + len(chunk) - 1) + 1)
                tok_cnt = sum(int(p.get("token_count", 0)) for p in chunk)
                windowed.append({"text": txt, "start": st, "end": ed, "token_count": tok_cnt})
        if len(windowed) >= 2:
            return windowed, num_secs, per_second

    # 最後備援：直接依純文字 18 token 切分
    raw_text = (doc.get("transcript") or "").strip()
    if raw_text:
        toks = RE_TOKEN.findall(raw_text)
        if len(toks) > 18:
            step = 18
            n_chunks = max(2, math.ceil(len(toks) / step))
            chunk_dur = duration_sec / n_chunks
            chunked = []
            for k in range(n_chunks):
                sub_toks = toks[k * step:(k + 1) * step]
                if sub_toks:
                    chunked.append({
                        "text": "".join(sub_toks),
                        "start": round(k * chunk_dur, 3),
                        "end": round((k + 1) * chunk_dur, 3),
                        "token_count": len(sub_toks),
                    })
            if chunked:
                return chunked, num_secs, per_second

    return valid_clauses, num_secs, per_second


def compute_discourse_summary(doc: dict, per_second: list, num_secs: int) -> dict:
    """從逐字稿與發聲時間軸擷取具高分辨力的語篇、修辭、節奏與前 5 秒鉤子特徵。"""
    raw_text = (doc.get("transcript") or "").strip()
    duration_sec = max(1.0, float(doc.get("duration_sec") or num_secs or 1.0))
    toks = RE_TOKEN.findall(raw_text)
    zh_chars = RE_ZH_CHAR.findall(raw_text)
    n_tok = max(1, len(toks))

    bigrams = [zh_chars[i] + zh_chars[i + 1] for i in range(len(zh_chars) - 1)]
    distinct_2 = len(set(bigrams)) / max(1, len(bigrams))

    sec_toks = (
        np.array([float(p.get("token_count", 0)) for p in per_second], dtype=np.float32)
        if per_second else np.full(num_secs, len(toks) / duration_sec, dtype=np.float32)
    )
    silence_ratio = float(np.mean(sec_toks <= 0.0)) if len(sec_toks) else 0.0
    speech_rate_tps = float(len(toks) / duration_sec)
    speech_rate_cv = float(np.std(sec_toks) / (np.mean(sec_toks) + 1e-6)) if len(sec_toks) else 0.0
    first_speech_sec = float(next((i for i, v in enumerate(sec_toks) if v > 0), len(sec_toks)))

    hook_text = "".join((p.get("text_snippet") or "") for p in per_second[:5]) if per_second else raw_text[:28]
    tail_text = "".join((p.get("text_snippet") or "") for p in per_second[-8:]) if per_second else raw_text[-45:]

    per_100 = n_tok / 100.0
    action_density = len(RE_ACTION_LECTURE.findall(raw_text)) / per_100
    filler_density = len(RE_FILLER.findall(raw_text)) / per_100
    cta_density = len(RE_CTA.findall(raw_text)) / per_100
    tail_has_cta = 1.0 if RE_CTA.search(tail_text) else 0.0
    question_density = len(RE_QUESTION.findall(raw_text)) / per_100
    second_person_density = len(RE_SECOND_PERSON.findall(raw_text)) / per_100
    num_density = len(RE_NUMBER.findall(raw_text)) / per_100
    evidence_density = len(RE_EVIDENCE_AUTH.findall(raw_text)) / per_100
    list_count = float(len(RE_LIST_STRUCT.findall(raw_text)))
    myth_neg_density = len(RE_MYTH_NEG.findall(raw_text)) / per_100
    pain_density = len(RE_PAIN_POINT.findall(raw_text)) / per_100

    hook_has_num = 1.0 if RE_NUMBER.search(hook_text) else 0.0
    hook_has_you = 1.0 if RE_SECOND_PERSON.search(hook_text) else 0.0
    hook_strong_cnt = float(len(RE_HOOK_STRONG.findall(hook_text)))

    return {
        "silence_ratio": round(silence_ratio, 4),
        "speech_rate_tps": round(speech_rate_tps, 4),
        "speech_rate_cv": round(speech_rate_cv, 4),
        "first_speech_sec": round(first_speech_sec, 4),
        "lexical_diversity_bigram": round(distinct_2, 4),
        "action_lecture_density": round(action_density, 4),
        "filler_density": round(filler_density, 4),
        "cta_density": round(cta_density, 4),
        "tail_has_cta": round(tail_has_cta, 4),
        "question_density": round(question_density, 4),
        "second_person_density": round(second_person_density, 4),
        "numerical_evidence_density": round(num_density, 4),
        "evidence_authority_density": round(evidence_density, 4),
        "list_structure_count": round(list_count, 4),
        "myth_neg_density": round(myth_neg_density, 4),
        "pain_density": round(pain_density, 4),
        "hook_5s_has_number": round(hook_has_num, 4),
        "hook_5s_has_second_person": round(hook_has_you, 4),
        "hook_5s_strength_score": round(hook_strong_cnt, 4),
    }


def analyze_transcript_semantics(
    doc: dict,
    encoder: MultilingualSemanticEncoder = None,
    corpus_centroid: np.ndarray = None,
    precomputed_clause_vecs: dict = None,
    legacy_bge_info: dict = None,
) -> dict:
    """
    對單支影片計算去偏誤後的逐句／逐秒語意與語篇特徵（無單片 Min-Max 壓縮）。
    """
    valid_clauses, num_secs, per_second = ensure_granular_clauses(doc)
    clause_texts = [c["text"].strip() for c in valid_clauses]
    discourse_summary = compute_discourse_summary(doc, per_second, num_secs)

    if not clause_texts:
        empty_sec = [
            {
                "second": s,
                "token_count": 0,
                "is_silence": 1,
                "centered_semantic_drift": 0.0,
                "centered_topic_coherence": 0.0,
                "abs_semantic_density": 0.0,
                "semantic_density": 0.0,
                "cognitive_load_proxy": 0.0,
                "rhetorical_engagement_signal": 0.0,
                "numerical_evidence_signal": 0.0,
                "lecture_filler_penalty": 0.0,
                "is_semantic_peak": 0,
            }
            for s in range(num_secs)
        ]
        summary = {
            "mean_abs_semantic_density": 0.0,
            "std_abs_semantic_density": 0.0,
            "max_abs_semantic_density": 0.0,
            "hook_5s_abs_semantic_density": 0.0,
            "mean_centered_drift": 0.0,
            "std_centered_drift": 0.0,
            "mean_centered_coherence": 0.0,
            "hook_to_body_novelty": 0.0,
            "abs_semantic_peak_rate": 0.0,
            "mean_cognitive_load_proxy": 0.0,
            **discourse_summary,
        }
        if legacy_bge_info:
            summary.update(legacy_bge_info)
        return {
            "embedding_model": encoder.model_name if encoder else "none",
            "num_clauses": 0,
            "summary_features": summary,
            "clause_semantic_metrics": [],
            "per_second_semantic": empty_sec,
        }

    if precomputed_clause_vecs is not None:
        raw_emb = np.vstack([precomputed_clause_vecs[t] for t in clause_texts]).astype(np.float32)
    else:
        raw_emb = encoder.encode(clause_texts)

    # 全庫中心去偏誤 (Corpus-Centroid Centering)
    if corpus_centroid is not None and corpus_centroid.shape[0] == raw_emb.shape[1]:
        centered_raw = raw_emb - corpus_centroid[None, :]
        norms = np.clip(np.linalg.norm(centered_raw, axis=1, keepdims=True), 1e-8, None)
        emb = (centered_raw / norms).astype(np.float32)
    else:
        emb = raw_emb

    vid_centroid = _normalize_vec(np.mean(emb, axis=0))

    # 計算前 5 秒鉤子向量與正文（>5s）向量之語意落差（Hook-to-Body Novelty）
    hook_vecs = [vec for cl, vec in zip(valid_clauses, emb) if float(cl.get("start", 0.0)) < 5.0]
    body_vecs = [vec for cl, vec in zip(valid_clauses, emb) if float(cl.get("start", 0.0)) >= 5.0]
    if hook_vecs and body_vecs:
        h_mean = _normalize_vec(np.mean(hook_vecs, axis=0))
        b_mean = _normalize_vec(np.mean(body_vecs, axis=0))
        hook_to_body_novelty = 0.5 * (1.0 - _cosine_sim(h_mean, b_mean))
    else:
        hook_to_body_novelty = 0.0

    clause_metrics = []
    for idx, (cl, vec) in enumerate(zip(valid_clauses, emb)):
        st = float(cl.get("start", 0.0))
        ed = float(cl.get("end", st + 1.0))
        dur = max(0.1, ed - st)
        tok_cnt = int(cl.get("token_count") or len(RE_TOKEN.findall(cl.get("text", ""))))
        pace = tok_cnt / dur
        drift = 0.0 if idx == 0 else 0.5 * (1.0 - _cosine_sim(vec, emb[idx - 1]))
        coherence = max(0.0, _cosine_sim(vec, vid_centroid))

        clause_metrics.append({
            "clause_index": idx,
            "start": round(st, 3),
            "end": round(ed, 3),
            "token_count": tok_cnt,
            "speaking_pace_tps": round(pace, 3),
            "centered_semantic_drift": round(drift, 4),
            "centered_topic_coherence": round(coherence, 4),
        })

    ps_map = {int(ps.get("second", i)): ps for i, ps in enumerate(per_second)}
    per_second_semantic = []
    log_denom = math.log1p(10.0)

    for sec in range(num_secs):
        sec_mid = sec + 0.5
        ps = ps_map.get(sec, {})
        sec_tokens = int(ps.get("token_count", 0))
        snippet = (ps.get("text_snippet") or "").strip()
        is_silence = 1 if sec_tokens <= 0 else 0

        active_cm = None
        for cm in clause_metrics:
            if cm["start"] <= sec_mid < cm["end"]:
                active_cm = cm
                break
        if active_cm is None and clause_metrics:
            active_cm = min(clause_metrics, key=lambda c: abs(0.5 * (c["start"] + c["end"]) - sec_mid))

        drift_val = active_cm["centered_semantic_drift"] if active_cm else 0.0
        coh_val = active_cm["centered_topic_coherence"] if active_cm else 0.0

        # 非飽和對數語速 + 去偏語意新穎度，不再混合負相關 coherence 也不做單片 min-max
        pace_norm = math.log1p(sec_tokens) / log_denom
        abs_density = (0.55 * pace_norm + 0.45 * min(1.0, drift_val * 1.5)) * (1.0 if sec_tokens > 0 else 0.15)
        cog_load = min(1.0, pace_norm * (0.5 + 0.5 * abs_density))

        rhet_sig = float(
            len(RE_SECOND_PERSON.findall(snippet))
            + 0.8 * len(RE_QUESTION.findall(snippet))
            + 1.2 * len(RE_CTA.findall(snippet))
        )
        num_sig = float(len(RE_NUMBER.findall(snippet)) + 0.8 * len(RE_EVIDENCE_AUTH.findall(snippet)))
        lec_pen = float(len(RE_ACTION_LECTURE.findall(snippet)) + 0.8 * len(RE_FILLER.findall(snippet)))
        is_peak = 1 if (abs_density >= 0.55 and sec_tokens > 0) else 0

        per_second_semantic.append({
            "second": sec,
            "token_count": sec_tokens,
            "is_silence": is_silence,
            "centered_semantic_drift": round(drift_val, 4),
            "centered_topic_coherence": round(coh_val, 4),
            "abs_semantic_density": round(abs_density, 4),
            "semantic_density": round(abs_density, 4),
            "cognitive_load_proxy": round(cog_load, 4),
            "rhetorical_engagement_signal": round(rhet_sig, 4),
            "numerical_evidence_signal": round(num_sig, 4),
            "lecture_filler_penalty": round(lec_pen, 4),
            "is_semantic_peak": is_peak,
        })

    abs_dens_arr = np.array([r["abs_semantic_density"] for r in per_second_semantic], dtype=np.float32)
    drift_arr = np.array([c["centered_semantic_drift"] for c in clause_metrics], dtype=np.float32)
    coh_arr = np.array([c["centered_topic_coherence"] for c in clause_metrics], dtype=np.float32)
    hook_vals = abs_dens_arr[:min(5, len(abs_dens_arr))]

    summary = {
        "mean_abs_semantic_density": round(float(np.mean(abs_dens_arr)), 4),
        "std_abs_semantic_density": round(float(np.std(abs_dens_arr)), 4),
        "max_abs_semantic_density": round(float(np.max(abs_dens_arr)), 4),
        "hook_5s_abs_semantic_density": round(float(np.mean(hook_vals)) if len(hook_vals) else 0.0, 4),
        "mean_centered_drift": round(float(np.mean(drift_arr)) if len(drift_arr) else 0.0, 4),
        "std_centered_drift": round(float(np.std(drift_arr)) if len(drift_arr) else 0.0, 4),
        "mean_centered_coherence": round(float(np.mean(coh_arr)) if len(coh_arr) else 0.0, 4),
        "hook_to_body_novelty": round(float(hook_to_body_novelty), 4),
        "abs_semantic_peak_rate": round(float(np.mean([r["is_semantic_peak"] for r in per_second_semantic])), 4),
        "mean_cognitive_load_proxy": round(float(np.mean([r["cognitive_load_proxy"] for r in per_second_semantic])), 4),
        **discourse_summary,
    }
    if legacy_bge_info:
        summary.update(legacy_bge_info)

    return {
        "embedding_model": encoder.model_name if encoder else "none",
        "num_clauses": len(clause_metrics),
        "summary_features": summary,
        "clause_semantic_metrics": clause_metrics,
        "per_second_semantic": per_second_semantic,
    }


def update_audio_saliency_json(saliency_path: Path, sem_res: dict) -> dict | None:
    """
    將新版 Semantic Feature Engine v2 結果直接寫回既有 `*_audio_saliency.json`：
    保留原有 ResNet-18 `acoustic_score` 與 `saliency_grad_mean`，替換 `semantic_score` 為
    `abs_semantic_density`，重算 `engagement_score`、`per_second_scores` 與 `summary_metrics`。
    """
    if not saliency_path.exists():
        return None
    try:
        sal_doc = json.loads(saliency_path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[!] 讀取 {saliency_path} 失敗：{e}")
        return None

    sbs = sal_doc.get("second_by_second_metrics") or []
    per_sec_sem = sem_res.get("per_second_semantic") or []
    if not sbs:
        return None

    eng_vals = []
    ac_vals = []
    sem_vals = []
    for idx, item in enumerate(sbs):
        ac = float(item.get("acoustic_score", 0.0) or 0.0)
        if per_sec_sem:
            sem_sec = per_sec_sem[min(idx, len(per_sec_sem) - 1)]
            sem_val = float(sem_sec.get("abs_semantic_density", 0.0) or 0.0)
            item["centered_semantic_drift"] = round(float(sem_sec.get("centered_semantic_drift", 0.0) or 0.0), 4)
            item["centered_topic_coherence"] = round(float(sem_sec.get("centered_topic_coherence", 0.0) or 0.0), 4)
            item["cognitive_load_proxy"] = round(float(sem_sec.get("cognitive_load_proxy", 0.0) or 0.0), 4)
            item["rhetorical_engagement_signal"] = round(float(sem_sec.get("rhetorical_engagement_signal", 0.0) or 0.0), 4)
            item["numerical_evidence_signal"] = round(float(sem_sec.get("numerical_evidence_signal", 0.0) or 0.0), 4)
            item["lecture_filler_penalty"] = round(float(sem_sec.get("lecture_filler_penalty", 0.0) or 0.0), 4)
            item["is_silence"] = int(sem_sec.get("is_silence", 0))
            item["is_semantic_peak"] = int(sem_sec.get("is_semantic_peak", 0))
        else:
            sem_val = float(item.get("semantic_score", 0.0) or 0.0)

        eng = 0.5 * ac + 0.5 * sem_val
        item["semantic_score"] = round(sem_val, 6)
        item["engagement_score"] = round(eng, 6)
        eng_vals.append(item["engagement_score"])
        ac_vals.append(ac)
        sem_vals.append(item["semantic_score"])

    eng_arr = np.array(eng_vals, dtype=np.float64)
    ac_arr = np.array(ac_vals, dtype=np.float64)
    sem_arr = np.array(sem_vals, dtype=np.float64)
    hook_w = min(5, len(eng_arr))
    top_k = min(3, len(eng_arr))
    top_peaks = [int(i + 1) for i in np.argsort(eng_arr)[-top_k:][::-1]]

    sal_doc["per_second_scores"] = [round(float(x), 6) for x in eng_arr]
    old_sm = sal_doc.get("summary_metrics") or {}
    sal_doc["summary_metrics"] = {
        "mean_engagement_score": round(float(np.mean(eng_arr)), 6),
        "std_engagement_score": round(float(np.std(eng_arr)), 6),
        "mean_acoustic_score": round(float(np.mean(ac_arr)), 6),
        "mean_semantic_score": round(float(np.mean(sem_arr)), 6),
        "max_engagement_score": round(float(np.max(eng_arr)), 6),
        "min_engagement_score": round(float(np.min(eng_arr)), 6),
        "hook_first_5s_score": round(float(np.mean(eng_arr[:hook_w])) if hook_w > 0 else 0.0, 6),
        "top_peak_seconds": top_peaks,
        "mean_saliency_gradient": old_sm.get("mean_saliency_gradient", 0.0),
        "max_saliency_gradient": old_sm.get("max_saliency_gradient", 0.0),
        "semantic_engine": sem_res.get("embedding_model", ""),
        "semantic_summary_features": sem_res.get("summary_features", {}),
    }

    saliency_path.write_text(json.dumps(sal_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return sal_doc


def _compute_all_records_tier_stats(videos_list: list) -> dict:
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


def sync_all_audio_saliency_records(updated_saliency_docs: list, all_records_path: Path):
    """將各片更新後的 *_audio_saliency.json 統計指標同步回 `dual_stream_audio_saliency_all_records.json`。"""
    if not updated_saliency_docs:
        return
    master = {}
    if all_records_path.exists():
        try:
            master = json.loads(all_records_path.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[!] 讀取既有 {all_records_path.name} 失敗，將建立新總表：{e}")
            master = {}

    existing_videos = master.get("videos") or []
    existing_map = {}
    for idx, rec in enumerate(existing_videos):
        acc_k = str(rec.get("account_id", "")).lower().strip()
        vid_k = str(rec.get("video_id", "")).lower().strip()
        if acc_k and vid_k:
            existing_map[(acc_k, vid_k)] = idx

    scalar_sm_keys = (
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

    for doc in updated_saliency_docs:
        acc = str(doc.get("account_id", "")).strip()
        vid = str(doc.get("video_id", "")).strip()
        key = (acc.lower(), vid.lower())
        sm = doc.get("summary_metrics") or {}
        v_info = doc.get("video_classification_info") or {}

        flat_update = {k: sm.get(k) for k in scalar_sm_keys if k in sm}
        flat_update["duration_seconds"] = doc.get("duration_seconds")
        flat_update["semantic_engine"] = sm.get("semantic_engine", "")
        sem_sf = sm.get("semantic_summary_features")
        if isinstance(sem_sf, dict):
            for sk, sv in sem_sf.items():
                if isinstance(sv, (int, float)):
                    flat_update[f"sem_{sk}"] = sv

        if key in existing_map:
            existing_videos[existing_map[key]].update(flat_update)
        else:
            rec_new = {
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
                **flat_update,
            }
            existing_map[key] = len(existing_videos)
            existing_videos.append(rec_new)

    master["total_matched"] = len(existing_videos)
    master["newly_processed"] = len(updated_saliency_docs)
    master["tier_group_statistics"] = _compute_all_records_tier_stats(existing_videos)
    master["videos"] = existing_videos

    all_records_path.parent.mkdir(parents=True, exist_ok=True)
    all_records_path.write_text(json.dumps(master, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[+] 全庫音訊顯著性彙總已同步：{all_records_path}（{len(existing_videos)} 筆）")


def batch_analyze_new_reels_semantics(
    new_reels_dir: str = str(NEW_REELS_DIR),
    model_candidates=None,
    summary_csv_path: str = None,
    centroid_path: str = None,
    cache_path: str = None,
    batch_size: int = 32,
    max_length: int = 96,
    write_json: bool = True,
    update_audio_saliency: bool = True,
    sync_all_records: bool = True,
    max_videos: int = None,
):
    if summary_csv_path is None:
        summary_csv_path = str(_default_summary_csv())
    if centroid_path is None:
        centroid_path = str(_default_centroid_path())
    if cache_path is None:
        cache_path = str(_default_cache_path())

    root = Path(new_reels_dir)
    if not root.exists():
        print(f"[-] 找不到目錄：{root}")
        return

    transcript_files = sorted(root.rglob("*_transcript.json"))
    if max_videos is not None:
        transcript_files = transcript_files[:max_videos]
    print(f"[*] 在 {root} 找到 {len(transcript_files)} 份 *_transcript.json，啟動 Semantic Feature Engine v2...")
    if not transcript_files:
        return

    encoder = MultilingualSemanticEncoder(
        model_candidates=model_candidates,
        batch_size=batch_size,
        max_length=max_length,
    )

    # Pass 1: 讀取逐字稿、切分短句並計算全庫語意中心
    docs_cache = []
    all_unique_texts = []
    seen_texts = set()

    for tf in transcript_files:
        try:
            doc = json.loads(tf.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[!] 讀取 {tf.name} 失敗：{e}")
            continue

        valid_clauses, _, _ = ensure_granular_clauses(doc)
        for cl in valid_clauses:
            t = cl["text"].strip()
            if t and t not in seen_texts:
                seen_texts.add(t)
                all_unique_texts.append(t)
        docs_cache.append((tf, doc))

    print(f"[*] Pass 1 讀取完成：{len(docs_cache)} 支影片，共 {len(all_unique_texts)} 句不重複短句，開始編碼與計算全庫中心...")
    if encoder._use_fallback:
        encoder.fit_corpus_idf(all_unique_texts)

    if all_unique_texts:
        unique_vecs = encoder.encode(
            all_unique_texts,
            cache_path=Path(cache_path) if cache_path else None,
        )
        corpus_centroid = _normalize_vec(np.mean(unique_vecs, axis=0))
        clause_vec_map = {t: unique_vecs[i] for i, t in enumerate(all_unique_texts)}
        c_path = Path(centroid_path)
        c_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(c_path, corpus_centroid)
        print(f"[+] 全庫語意中心已儲存至：{c_path}")
    else:
        corpus_centroid = None
        clause_vec_map = {}

    # Pass 2: 逐片產出 v2 語意與語篇特徵，並更新 *_audio_saliency.json
    summary_rows = []
    updated_saliency_docs = []
    saliency_updated = 0
    saliency_missing = 0
    processed = 0

    for tf, doc in docs_cache:
        out_stem = tf.name[:-len("_transcript.json")] if tf.name.endswith("_transcript.json") else tf.stem
        out_path = tf.parent / f"{out_stem}_semantic.json"
        saliency_path = tf.parent / f"{out_stem}_audio_saliency.json"

        # 若目前以備援編碼執行且磁碟已有舊版 BGE-M3 摘要，保留其參考值供對照
        legacy_bge_info = None
        if encoder._use_fallback and out_path.exists():
            try:
                old_sem = json.loads(out_path.read_text(encoding="utf-8"))
                old_sf = old_sem.get("summary_features") or {}
                if "bge" in str(old_sem.get("embedding_model", "")).lower():
                    if "mean_semantic_drift" in old_sf:
                        legacy_bge_info = {
                            "legacy_bge_drift": old_sf.get("mean_semantic_drift", 0.0),
                            "legacy_bge_coherence": old_sf.get("mean_topic_coherence", 0.0),
                        }
            except Exception:
                pass

        sem_res = analyze_transcript_semantics(
            doc,
            encoder=encoder,
            corpus_centroid=corpus_centroid,
            precomputed_clause_vecs=clause_vec_map,
            legacy_bge_info=legacy_bge_info,
        )

        if write_json:
            payload = {
                "source_json": doc.get("source_json", ""),
                "record_id": doc.get("record_id", out_stem),
                "audio_file": doc.get("audio_file", ""),
                "duration_sec": doc.get("duration_sec", 0.0),
                **sem_res,
            }
            out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        if update_audio_saliency:
            if saliency_path.exists():
                upd_doc = update_audio_saliency_json(saliency_path, sem_res)
                if upd_doc is not None:
                    saliency_updated += 1
                    updated_saliency_docs.append(upd_doc)
            else:
                saliency_missing += 1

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
        if processed % 500 == 0:
            print(f"    已完成 {processed}/{len(docs_cache)} 支影片的語意與顯著性處理...")

    if summary_rows and summary_csv_path:
        csv_p = Path(summary_csv_path)
        csv_p.parent.mkdir(parents=True, exist_ok=True)
        # 確保所有列的 fieldnames 一致（聯集保序）
        fieldnames = []
        seen_cols = set()
        for r in summary_rows:
            for k in r.keys():
                if k not in seen_cols:
                    seen_cols.add(k)
                    fieldnames.append(k)
        with open(csv_p, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"[+] 影片級語意摘要表 v2 已儲存至：{csv_p}")

    if update_audio_saliency:
        print(f"[+] 已替換更新 {saliency_updated} 份 *_audio_saliency.json（缺漏未找到：{saliency_missing} 份）")

    if sync_all_records and update_audio_saliency and max_videos is None and updated_saliency_docs:
        sync_all_audio_saliency_records(
            updated_saliency_docs,
            AUDIO_PROC_DIR / "dual_stream_audio_saliency_all_records.json",
        )
    elif max_videos is not None and sync_all_records:
        print("[*] --max-videos 測試模式：略過覆寫 dual_stream_audio_saliency_all_records.json 主總表。")

    print("-" * 85)
    print(f"[+] Semantic Feature Engine v2 完成！共處理 {processed} 支影片。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="繁中健康科普短影音 Semantic Feature Engine v2")
    parser.add_argument("--reels-dir", type=str, default=str(NEW_REELS_DIR), help="影片與逐字稿根目錄")
    parser.add_argument("--summary-csv", type=str, default=str(_default_summary_csv()), help="彙總 CSV 輸出路徑")
    parser.add_argument("--centroid-path", type=str, default=str(_default_centroid_path()), help="全庫語意中心向量 .npy 路徑")
    parser.add_argument("--cache-path", type=str, default=str(_default_cache_path()), help="BGE-M3 短句向量快取 .npz 路徑")
    parser.add_argument("--batch-size", type=int, default=32, help="Transformer 編碼批次大小")
    parser.add_argument("--max-length", type=int, default=96, help="Transformer Tokenizer 最大序列長度")
    parser.add_argument("--no-write-json", action="store_true", help="僅輸出彙總 CSV，不覆寫各片 *_semantic.json")
    parser.add_argument("--no-update-audio-saliency", action="store_true", help="不替換更新各片 *_audio_saliency.json")
    parser.add_argument("--no-sync-all-records", action="store_true", help="不同步更新 dual_stream_audio_saliency_all_records.json")
    parser.add_argument("--max-videos", type=int, default=None, help="限制處理影片數（測試用）")
    args = parser.parse_args()

    batch_analyze_new_reels_semantics(
        new_reels_dir=args.reels_dir,
        model_candidates=_discover_model_candidates(),
        summary_csv_path=args.summary_csv,
        centroid_path=args.centroid_path,
        cache_path=args.cache_path,
        batch_size=args.batch_size,
        max_length=args.max_length,
        write_json=not args.no_write_json,
        update_audio_saliency=not args.no_update_audio_saliency,
        sync_all_records=not args.no_sync_all_records,
        max_videos=args.max_videos,
    )
