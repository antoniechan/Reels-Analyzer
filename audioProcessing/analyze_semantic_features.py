#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Semantic Feature Audit & Before-vs-After Discriminative Power Benchmark
-----------------------------------------------------------------------
比較舊版語意特徵 (`semantic_features_summary_no_minmax.csv`) 與新版 v2 語意與語篇特徵
(`semantic_features_summary.csv`) 之分辨力差異：
1. 逐特徵計算 GOOD vs BAD 的 Cohen's d、Welch t-test p-value、全體 Spearman rho，
   以及「同帳號內去均值（Within-Account Demeaned）」Spearman rho（排除創作者身份混淆）。
2. 以嚴謹的 5-Fold Video-Level CV 與 5-Fold Account-Group CV（未見過的創作者）
   比較各特徵組對 GOOD vs BAD 的線性可分性（ROC-AUC 與準確率）。
3. 匯出 `semantic_features_audit_report.txt` 與 `semantic_features_comparison.csv`。
"""

import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import AUDIO_PROC_DIR, DEFAULT_REELS_CLASS_JSON, NEW_REELS_DIR

RE_ZH = re.compile(r"[\u4e00-\u9fff]")

LEGACY_CSV = AUDIO_PROC_DIR / "semantic_features_summary_no_minmax.csv"
V2_CSV = AUDIO_PROC_DIR / "semantic_features_summary.csv"
OUT_REPORT = AUDIO_PROC_DIR / "semantic_features_audit_report.txt"
OUT_COMPARE_CSV = AUDIO_PROC_DIR / "semantic_features_comparison.csv"

LEGACY_CORE_COLS = [
    "mean_abs_semantic_density",
    "std_abs_semantic_density",
    "max_abs_semantic_density",
    "hook_5s_abs_semantic_density",
    "mean_semantic_drift",
    "mean_topic_coherence",
    "abs_semantic_peak_rate",
    "mean_cognitive_load_proxy",
]


def load_classification_map(class_json: Path) -> dict:
    data = json.loads(class_json.read_text(encoding="utf-8"))
    videos = data.get("videos", data) if isinstance(data, dict) else data
    cls_map = {}
    for v in videos:
        acc = str(v.get("account_id", "")).lower().strip()
        vid = str(v.get("local_index_name", "") or v.get("video_id", "")).lower().strip()
        if acc and vid:
            cls_map[(acc, vid)] = v
    return cls_map


def load_summary_rows(csv_path: Path, cls_map: dict) -> tuple[list, list]:
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        matched = []
        for r in reader:
            k = (str(r.get("folder", "")).lower().strip(), str(r.get("stem", "")).lower().strip())
            meta = cls_map.get(k)
            if meta is not None:
                matched.append((r, meta))
    return fieldnames, matched


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    pos = y_true == 1
    n1 = int(pos.sum())
    n0 = len(y_true) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def evaluate_per_feature(fieldnames: list, matched: list, version_tag: str) -> list:
    skip = {"folder", "stem", "record_id"}
    num_cols = [c for c in fieldnames if c not in skip]

    acc_groups = {}
    for r, meta in matched:
        acc = str(meta.get("account_id", "")).lower().strip()
        acc_groups.setdefault(acc, []).append((r, meta))

    stats_rows = []
    for col in num_cols:
        g_vals = np.array([float(r.get(col, 0.0) or 0.0) for r, m in matched if m["video_classification"] == "good"], dtype=np.float64)
        b_vals = np.array([float(r.get(col, 0.0) or 0.0) for r, m in matched if m["video_classification"] == "bad"], dtype=np.float64)
        all_x = np.array([float(r.get(col, 0.0) or 0.0) for r, _ in matched], dtype=np.float64)
        all_q = np.array([float(m.get("video_quality_score", 50.0)) for _, m in matched], dtype=np.float64)

        g_mean, g_std = float(np.mean(g_vals)), float(np.std(g_vals))
        b_mean, b_std = float(np.mean(b_vals)), float(np.std(b_vals))
        all_std = float(np.std(all_x))

        if all_std < 1e-12:
            cohen_d = 0.0
            p_val = 1.0
            rho_q = 0.0
            rho_within = 0.0
            p_within = 1.0
        else:
            pooled = math.sqrt(
                ((len(g_vals) - 1) * np.var(g_vals, ddof=1) + (len(b_vals) - 1) * np.var(b_vals, ddof=1))
                / max(1, len(g_vals) + len(b_vals) - 2)
            )
            cohen_d = (g_mean - b_mean) / (pooled + 1e-12)
            _, p_val = stats.ttest_ind(g_vals, b_vals, equal_var=False)
            p_val = 1.0 if np.isnan(p_val) else float(p_val)
            rho_q, _ = stats.spearmanr(all_x, all_q)
            rho_q = 0.0 if np.isnan(rho_q) else float(rho_q)

            wx, wq = [], []
            for grp in acc_groups.values():
                if len(grp) < 3:
                    continue
                xs = np.array([float(r.get(col, 0.0) or 0.0) for r, _ in grp], dtype=np.float64)
                qs = np.array([float(m.get("video_quality_score", 50.0)) for _, m in grp], dtype=np.float64)
                wx.extend(xs - xs.mean())
                wq.extend(qs - qs.mean())
            if np.std(wx) > 1e-12:
                rho_within, p_within = stats.spearmanr(wx, wq)
                rho_within = 0.0 if np.isnan(rho_within) else float(rho_within)
                p_within = 1.0 if np.isnan(p_within) else float(p_within)
            else:
                rho_within, p_within = 0.0, 1.0

        stats_rows.append({
            "version": version_tag,
            "feature": col,
            "good_mean": round(g_mean, 4),
            "good_std": round(g_std, 4),
            "bad_mean": round(b_mean, 4),
            "bad_std": round(b_std, 4),
            "overall_std": round(all_std, 4),
            "cohen_d": round(float(cohen_d), 4),
            "abs_cohen_d": round(abs(float(cohen_d)), 4),
            "welch_p": float(f"{p_val:.4e}"),
            "spearman_q": round(float(rho_q), 4),
            "within_account_rho": round(float(rho_within), 4),
            "within_account_p": float(f"{p_within:.4e}"),
        })

    stats_rows.sort(key=lambda x: x["abs_cohen_d"], reverse=True)
    return stats_rows


def ridge_cv_benchmark(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray = None,
    alpha: float = 50.0,
    k: int = 5,
    extra_texts: list = None,
    tfidf_max_feats: int = 1500,
) -> tuple[float, float]:
    """5-Fold L2 迴歸基準測試（若提供 extra_texts，嚴格僅在訓練折建立詞表與 IDF）。"""
    rng = np.random.default_rng(42)
    n = len(y)
    if groups is None:
        idx = np.arange(n)
        rng.shuffle(idx)
        folds = np.array_split(idx, k)
    else:
        uniq = np.unique(groups)
        rng.shuffle(uniq)
        g_folds = np.array_split(uniq, k)
        folds = [np.where(np.isin(groups, gf))[0] for gf in g_folds]

    oof = np.zeros(n, dtype=np.float64)
    for f in range(k):
        va = folds[f]
        tr = np.setdiff1d(np.arange(n), va)

        mu = X[tr].mean(axis=0)
        sd = np.clip(X[tr].std(axis=0), 1e-6, None)
        Xtr = (X[tr] - mu) / sd
        Xva = (X[va] - mu) / sd

        if extra_texts is not None:
            tr_bgs = []
            df_cnt = Counter()
            for idx_i in tr:
                zh = RE_ZH.findall(extra_texts[idx_i])
                bgs = [zh[j] + zh[j + 1] for j in range(len(zh) - 1)]
                tr_bgs.append(bgs)
                for bg in set(bgs):
                    df_cnt[bg] += 1
            vocab = [w for w, c in df_cnt.most_common(tfidf_max_feats) if c >= 5]
            vmap = {w: j for j, w in enumerate(vocab)}
            idf = np.array([math.log((len(tr) + 1.0) / (df_cnt[w] + 1.0)) + 1.0 for w in vocab], dtype=np.float32)

            def _encode_bgs(bgs_list):
                mat = np.zeros((len(bgs_list), len(vocab)), dtype=np.float32)
                for row_i, bgs in enumerate(bgs_list):
                    if not bgs:
                        continue
                    cnt = Counter(bgs)
                    for w, c in cnt.items():
                        col_j = vmap.get(w)
                        if col_j is not None:
                            mat[row_i, col_j] = (1.0 + math.log(c)) * idf[col_j]
                    nrm = float(np.linalg.norm(mat[row_i]))
                    if nrm > 1e-8:
                        mat[row_i] /= nrm
                return mat

            va_bgs = []
            for idx_i in va:
                zh = RE_ZH.findall(extra_texts[idx_i])
                va_bgs.append([zh[j] + zh[j + 1] for j in range(len(zh) - 1)])

            Xtr = np.hstack([Xtr, _encode_bgs(tr_bgs)])
            Xva = np.hstack([Xva, _encode_bgs(va_bgs)])

        Xtr_b = np.hstack([Xtr, np.ones((len(tr), 1))])
        Xva_b = np.hstack([Xva, np.ones((len(va), 1))])
        reg = alpha * np.eye(Xtr_b.shape[1])
        reg[-1, -1] = 0.0
        w = np.linalg.solve(Xtr_b.T @ Xtr_b + reg, Xtr_b.T @ y[tr])
        oof[va] = Xva_b @ w

    return compute_roc_auc(y, oof), float(np.mean((oof >= 0.5) == y))


def main():
    cls_map = load_classification_map(DEFAULT_REELS_CLASS_JSON)
    leg_fields, leg_matched = load_summary_rows(LEGACY_CSV, cls_map)
    v2_fields, v2_matched = load_summary_rows(V2_CSV, cls_map)

    leg_stats = evaluate_per_feature(leg_fields, leg_matched, "legacy_v1_no_minmax")
    v2_stats = evaluate_per_feature(v2_fields, v2_matched, "semantic_v2")

    # 檢查常數欄或 NaN
    zero_std_v2 = [s["feature"] for s in v2_stats if s["overall_std"] < 1e-9]

    # 準備 GOOD vs BAD 資料矩陣做嚴格 CV 基準
    leg_lookup = {(r["folder"].lower().strip(), r["stem"].lower().strip()): r for r, _ in leg_matched}
    v2_feature_cols = [
        c for c in v2_fields
        if c not in {"folder", "stem", "record_id", "duration_sec", "num_clauses", "legacy_bge_drift", "legacy_bge_coherence"}
    ]

    X_leg, X_v2, y_bin, acc_bin, texts_bin = [], [], [], [], []
    for r2, meta in v2_matched:
        tier = meta["video_classification"]
        if tier not in ("good", "bad"):
            continue
        key = (r2["folder"].lower().strip(), r2["stem"].lower().strip())
        r1 = leg_lookup.get(key)
        if r1 is None:
            continue

        tf = NEW_REELS_DIR / r2["folder"] / f"{r2['stem']}_transcript.json"
        txt = ""
        if tf.exists():
            try:
                txt = (json.loads(tf.read_text(encoding="utf-8")).get("transcript") or "").strip()
            except Exception:
                txt = ""

        X_leg.append([float(r1.get(c, 0.0) or 0.0) for c in LEGACY_CORE_COLS])
        X_v2.append([float(r2.get(c, 0.0) or 0.0) for c in v2_feature_cols])
        y_bin.append(1 if tier == "good" else 0)
        acc_bin.append(str(meta.get("account_id", "")).lower().strip())
        texts_bin.append(txt)

    X_leg = np.array(X_leg, dtype=np.float64)
    X_v2 = np.array(X_v2, dtype=np.float64)
    y_bin = np.array(y_bin, dtype=np.int32)
    acc_bin = np.array(acc_bin)

    cv_results = []
    for label, Xm, alpha, use_txt in [
        ("Legacy 8D (semantic_features_summary_no_minmax)", X_leg, 50.0, False),
        (f"Upgraded Semantic v2 ({len(v2_feature_cols)}D)", X_v2, 80.0, False),
        (f"Semantic v2 + Fold-Safe Char-Bigram TF-IDF", X_v2, 500.0, True),
    ]:
        auc_v, acc_v = ridge_cv_benchmark(Xm, y_bin, groups=None, alpha=alpha, extra_texts=texts_bin if use_txt else None)
        auc_g, acc_g = ridge_cv_benchmark(Xm, y_bin, groups=acc_bin, alpha=alpha, extra_texts=texts_bin if use_txt else None)
        cv_results.append((label, auc_v, acc_v, auc_g, acc_g))

    # 匯出逐特徵比較 CSV
    all_compare = v2_stats + leg_stats
    with open(OUT_COMPARE_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_compare[0].keys()))
        writer.writeheader()
        writer.writerows(all_compare)

    # 撰寫繁中稽核報告
    lines = [
        "=" * 92,
        "繁中健康科普短影音 Semantic Features v1 vs. v2 分辨力稽核報告",
        f"資料規模：N = {len(v2_matched)} 支影片（GOOD vs BAD 二分類基準 N = {len(y_bin)} 支）",
        f"v2 零變異／退化欄位數：{len(zero_std_v2)} {zero_std_v2 if zero_std_v2 else '(無)'}",
        "=" * 92,
        "\n【一、5-Fold 交叉驗證線性可分性比較 (GOOD vs BAD)】",
    ]
    for label, auc_v, acc_v, auc_g, acc_g in cv_results:
        lines.append(
            f"  • {label:<48} | Video-CV: AUC={auc_v:.4f}, Acc={acc_v * 100:.2f}% "
            f"| Account-Group CV (未見創作者): AUC={auc_g:.4f}, Acc={acc_g * 100:.2f}%"
        )

    lines.append("\n【二、新版 Semantic v2 特徵分辨力排行（按 |Cohen's d| 排序，含同帳號內去均值檢定）】")
    for s in v2_stats:
        sig_d = "***" if s["welch_p"] < 0.001 else ("**" if s["welch_p"] < 0.01 else ("*" if s["welch_p"] < 0.05 else ""))
        sig_w = "***" if s["within_account_p"] < 0.001 else ("**" if s["within_account_p"] < 0.01 else ("*" if s["within_account_p"] < 0.05 else ""))
        lines.append(
            f"  {s['feature']:<30} | d={s['cohen_d']:+.4f} (p={s['welch_p']:.2e} {sig_d:<3}) "
            f"| within_acc_rho={s['within_account_rho']:+.4f} (p={s['within_account_p']:.2e} {sig_w:<3}) "
            f"| good={s['good_mean']:.4f} vs bad={s['bad_mean']:.4f}"
        )

    report_text = "\n".join(lines)
    OUT_REPORT.write_text(report_text, encoding="utf-8")
    print(report_text)
    print(f"\n[+] 比較表已儲存至：{OUT_COMPARE_CSV}")
    print(f"[+] 稽核報告已儲存至：{OUT_REPORT}")


if __name__ == "__main__":
    main()
