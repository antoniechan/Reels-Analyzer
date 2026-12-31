#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Semantic v2 Tri-Modal Econometric & Feature Contribution Analysis
-----------------------------------------------------------------
Non-destructively evaluates all 4 modality blocks after the Semantic v2 upgrade:
  1. Visual Color & Lighting (whole & hook 3s metrics)
  2. Facial Quasi-Conformal Micro-Expressions (ROI d_T & valid face ratio)
  3. Acoustic Prosody + 29D Semantic v2 (BGE-M3 CLS + Cantonese/TC discourse/rhetoric)
  4. Refreshed Semantic v2 Cross-Modal Sync (Mask-Aware audio-facial correlation & peak coincidence)

Outputs to `crossModalAnalysis/tri_factor_results_semantic_v2/`:
  - `tri_modal_semantic_v2_master_dataset.csv`
  - `tri_modal_semantic_v2_feature_matrix.csv` (all 6 targets: HC3 OLS + Pratt % + Semi-Partial dR2 + Within-Creator FE)
  - `tri_modal_semantic_v2_modality_shapley.csv` (Exact 4-block Shapley R2 across all 6 targets)
  - `tri_modal_semantic_v2_nonlinear_importance.csv` (5-Fold OOF HistGradientBoosting permutation importance)
  - `tri_modal_semantic_v2_report.txt`
  - `tri_modal_semantic_v2_summary_charts.png`
"""

import itertools
import json
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal, stats
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import AUDIO_PROC_DIR, CROSS_MODAL_PROC_DIR, TRANSFORMER_DIR, VIDEO_PROC_DIR

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

MM_CSV = Path(CROSS_MODAL_PROC_DIR) / "multimodal_dataset" / "multimodal_video_level_summary.csv"
COLOR_CSV = Path(VIDEO_PROC_DIR) / "color_lighting_analysis" / "visual_color_lighting_dataset.csv"
AUDIO_JSON = Path(AUDIO_PROC_DIR) / "dual_stream_audio_saliency_all_records.json"
SEM_CSV = Path(AUDIO_PROC_DIR) / "semantic_features_summary.csv"
V2_PT = Path(TRANSFORMER_DIR) / "semantic_v2_experiments" / "transformer_multimodal_dataset_semantic_v2.pt"
LEGACY_MATRIX_CSV = Path(CROSS_MODAL_PROC_DIR) / "tri_factor_results" / "tri_modal_feature_significance_matrix.csv"

OUT_DIR = Path(CROSS_MODAL_PROC_DIR) / "tri_factor_results_semantic_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def p_to_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    if p < 0.10:
        return "."
    return ""


# ---------------------------------------------------------------------------
# 1. Recompute Mask-Aware Cross-Modal Sync Metrics using Semantic v2
# ---------------------------------------------------------------------------
def compute_sync_pair(a_ts: np.ndarray, f_ts: np.ndarray):
    n = min(len(a_ts), len(f_ts))
    if n < 4:
        return None
    a = a_ts[:n].astype(np.float64)
    f = f_ts[:n].astype(np.float64)
    if n >= 6:
        k = np.array([0.25, 0.5, 0.25])
        a = np.convolve(a, k, mode="same")
        f = np.convolve(f, k, mode="same")

    if np.std(a) < 1e-8 or np.std(f) < 1e-8:
        return None

    r0, _ = stats.pearsonr(a, f)
    max_lag = min(5, max(1, n // 3))
    a_norm = (a - np.mean(a)) / (np.std(a) * n)
    f_norm = (f - np.mean(f)) / np.std(f)
    cc = signal.correlate(f_norm, a_norm, mode="full")
    lags = signal.correlation_lags(len(f_norm), len(a_norm), mode="full")
    vmask = (lags >= -max_lag) & (lags <= max_lag)
    max_corr = float(np.max(cc[vmask])) if np.any(vmask) else float(r0)

    a_th = np.percentile(a, 75)
    f_th = np.percentile(f, 75)
    a_peaks = np.where(a >= a_th)[0]
    f_peaks = set(np.where(f >= f_th)[0])
    coinc = sum(1 for ap in a_peaks if any((ap + d) in f_peaks for d in (-1, 0, 1)))
    peak_rate = coinc / len(a_peaks) if len(a_peaks) > 0 else 0.0
    return float(r0), float(max_corr), float(peak_rate)


def build_v2_sync_dataframe() -> pd.DataFrame:
    print(f"[*] Recomputing Mask-Aware Cross-Modal Sync (Semantic v2) from {V2_PT.name} ...")
    records = torch.load(V2_PT, map_location="cpu", weights_only=False)
    rows = []
    for rec in records:
        acc = str(rec["account_id"]).lower().strip()
        vid = str(rec["video_id"]).lower().strip()
        ts41 = rec["time_series_41d"].numpy()
        fmask = rec["face_valid_mask"].numpy()
        valid_idx = np.where(fmask > 0.5)[0]

        qc_20 = ts41[:, 8:28]
        aud_13 = ts41[:, 28:41]

        eng_r = eng_max = eng_peak = np.nan
        sem_r = sem_max = sem_peak = np.nan

        if len(valid_idx) >= 4:
            mouth_ts = qc_20[valid_idx, 12]
            expr_ts = 0.4 * qc_20[valid_idx, 12] + 0.3 * qc_20[valid_idx, 8] + 0.3 * qc_20[valid_idx, 4]
            aud_eng = aud_13[valid_idx, 0]
            aud_sem = aud_13[valid_idx, 2]

            res_e = compute_sync_pair(aud_eng, mouth_ts)
            if res_e is not None:
                eng_r, eng_max, eng_peak = res_e

            res_s = compute_sync_pair(aud_sem, expr_ts)
            if res_s is not None:
                sem_r, sem_max, sem_peak = res_s

        rows.append(
            {
                "account_id": acc,
                "video_id": vid,
                "sync_pearson_r_v2": eng_r,
                "optimal_lag_max_corr_v2": eng_max,
                "peak_coincidence_rate_v2": eng_peak,
                "semantic_facial_sync_r_v2": sem_r,
                "semantic_facial_max_corr_v2": sem_max,
                "semantic_facial_peak_coinc_v2": sem_peak,
            }
        )
    df_sync = pd.DataFrame(rows)
    print(f"  [+] Sync v2 computed: total={len(df_sync)}, valid optimal_lag_max_corr_v2={df_sync['optimal_lag_max_corr_v2'].notna().sum()}")
    return df_sync


def build_master_v2_dataset() -> pd.DataFrame:
    df_mm = pd.read_csv(MM_CSV)
    df_col = pd.read_csv(COLOR_CSV)
    df_sem = pd.read_csv(SEM_CSV)
    df_sync = build_v2_sync_dataframe()

    audio_data = json.loads(AUDIO_JSON.read_text(encoding="utf-8"))
    aud_rows = []
    for v in audio_data.get("videos", []):
        aud_rows.append(
            {
                "account_id": str(v.get("account_id", "")).lower().strip(),
                "video_id": str(v.get("video_id", "")).lower().strip(),
                "aud_mean_engagement_score_v2": v.get("mean_engagement_score"),
                "aud_std_engagement_score_v2": v.get("std_engagement_score"),
                "aud_mean_acoustic_score_v2": v.get("mean_acoustic_score"),
                "aud_mean_semantic_score_v2": v.get("mean_semantic_score"),
                "aud_hook_first_5s_score_v2": v.get("hook_first_5s_score"),
                "aud_mean_saliency_gradient_v2": v.get("mean_saliency_gradient"),
            }
        )
    df_aud = pd.DataFrame(aud_rows).drop_duplicates(subset=["account_id", "video_id"])

    for d in (df_mm, df_col):
        d["account_id"] = d["account_id"].astype(str).str.lower().str.strip()
        d["video_id"] = d["video_id"].astype(str).str.lower().str.strip()

    df_sem["account_id"] = df_sem["folder"].astype(str).str.lower().str.strip()
    df_sem["video_id"] = df_sem["stem"].astype(str).str.lower().str.strip()

    # Keep color columns not already in df_mm
    extra_col = [c for c in df_col.columns if c not in df_mm.columns]
    merged = pd.merge(df_mm, df_col[["account_id", "video_id"] + extra_col], on=["account_id", "video_id"], how="inner")
    merged = pd.merge(merged, df_aud, on=["account_id", "video_id"], how="inner")

    sem_drop = {"folder", "stem", "record_id", "duration_sec"}
    sem_keep = [c for c in df_sem.columns if c not in sem_drop and c not in merged.columns]
    merged = pd.merge(merged, df_sem[["account_id", "video_id"] + sem_keep], on=["account_id", "video_id"], how="inner")
    merged = pd.merge(merged, df_sync, on=["account_id", "video_id"], how="inner")

    # Visual column aliases
    aliases = {
        "hook_colorfulness_mean": "vis_hook_colorfulness_mean",
        "hook_face_rms_contrast_mean": "vis_hook_face_rms_contrast_mean",
        "whole_skin_warmth_cbcr_mean": "vis_whole_skin_warmth_cbcr_mean",
        "hook_figure_ground_lum_contrast_mean": "vis_hook_figure_ground_lum_contrast_mean",
    }
    for std_n, alt_n in aliases.items():
        if std_n not in merged.columns and alt_n in merged.columns:
            merged[std_n] = merged[alt_n]

    # 6 performance / engagement targets
    log_cols = {}
    for raw_c, log_c, scale in [
        ("VFR", "log_vfr", 1.0),
        ("ERV", "log_erv_bps", 10000.0),
        ("CLR", "log_clr_permille", 1000.0),
        ("SRV", "log_srv_bps", 10000.0),
        ("SLR", "log_slr_permille", 1000.0),
    ]:
        val = pd.to_numeric(merged[raw_c], errors="coerce").fillna(0.0).clip(lower=0.0)
        log_cols[log_c] = np.log1p(val * scale)
    merged = pd.concat([merged, pd.DataFrame(log_cols, index=merged.index)], axis=1)

    out_csv = OUT_DIR / "tri_modal_semantic_v2_master_dataset.csv"
    merged.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[+] Merged Semantic v2 Tri-Modal dataset: N={len(merged)}, cols={len(merged.columns)} -> {out_csv}")
    return merged


# ---------------------------------------------------------------------------
# 2. Econometric Engines (OLS + Pratt + Semi-Partial + Fixed Effects + Shapley)
# ---------------------------------------------------------------------------
TARGETS = [
    ("video_quality_score", "Model 1 — 綜合品質殘差得分 (Quality Score 0~100)"),
    ("log_vfr", "Model 2 — 觀看粉絲比 ln(1 + VFR) [破圈推流]"),
    ("log_erv_bps", "Model 3 — 觀看互動率 ln(1 + ERV×10000) [點讚共鳴]"),
    ("log_clr_permille", "Model 4 — 留言點讚比 ln(1 + CLR×1000) [討論提問]"),
    ("log_srv_bps", "Model 5 — 觀看分享率 ln(1 + SRV×10000) [實用轉發]"),
    ("log_slr_permille", "Model 6 — 分享點讚比 ln(1 + SLR×1000) [工具收藏性]"),
]


def fit_ols_stats(df: pd.DataFrame, target_col: str, feature_cols: list[str], feature_meta: dict):
    sub = df[["account_id", target_col] + feature_cols].dropna().copy().reset_index(drop=True)
    X_raw = sub[feature_cols].astype(float)
    y_raw = sub[target_col].astype(float)

    model_raw = sm.OLS(y_raw, sm.add_constant(X_raw)).fit(cov_type="HC3")
    X_std = (X_raw - X_raw.mean()) / X_raw.std(ddof=1).replace(0, 1.0)
    y_std = (y_raw - y_raw.mean()) / (y_raw.std(ddof=1) or 1.0)
    model_std = sm.OLS(y_std, sm.add_constant(X_std)).fit(cov_type="HC3")

    full_r2 = float(model_raw.rsquared)
    X_vif_const = sm.add_constant(X_raw)
    vifs = {c: float(variance_inflation_factor(X_vif_const.values, i + 1)) for i, c in enumerate(feature_cols)}

    # Within-Creator Fixed Effects (entity-demeaned + clustered SE by account_id)
    fe_sub = sub.copy()
    for col in [target_col] + feature_cols:
        fe_sub[col] = fe_sub[col].astype(float) - fe_sub.groupby("account_id")[col].transform("mean")
    fe_model = sm.OLS(fe_sub[target_col], fe_sub[feature_cols]).fit(
        cov_type="cluster", cov_kwds={"groups": fe_sub["account_id"]}
    )
    fe_std_y = fe_sub[target_col].std(ddof=1) or 1.0
    fe_r2_within = float(fe_model.rsquared)

    rows = []
    for c in feature_cols:
        std_beta = float(model_std.params[c])
        z_stat = float(model_raw.tvalues[c])
        p_val = float(model_raw.pvalues[c])
        pearson_r = float(np.corrcoef(X_raw[c].values, y_raw.values)[0, 1]) if np.std(X_raw[c].values) > 1e-12 else 0.0
        pratt_r2 = std_beta * pearson_r
        pratt_share = (100.0 * pratt_r2 / full_r2) if full_r2 > 1e-12 else 0.0

        # Unique semi-partial delta R2
        others = [x for x in feature_cols if x != c]
        r2_without = float(sm.OLS(y_raw, sm.add_constant(X_raw[others])).fit().rsquared) if others else 0.0
        semi_partial_dr2 = max(0.0, full_r2 - r2_without)

        fe_coef = float(fe_model.params[c])
        fe_std_x = float(fe_sub[c].std(ddof=1))
        fe_std_beta = fe_coef * (fe_std_x / fe_std_y)
        fe_z = float(fe_model.tvalues[c])
        fe_p = float(fe_model.pvalues[c])

        meta = feature_meta[c]
        rows.append(
            {
                "target": target_col,
                "feature": c,
                "modality": meta["modality"],
                "feature_label": meta["label"],
                "std_beta": std_beta,
                "z_stat": z_stat,
                "abs_z": abs(z_stat),
                "p_value": p_val,
                "sig": p_to_stars(p_val),
                "vif": vifs[c],
                "pearson_r": pearson_r,
                "pratt_r2": pratt_r2,
                "pratt_share_pct": pratt_share,
                "semi_partial_dr2": semi_partial_dr2,
                "semi_partial_share_pct": (100.0 * semi_partial_dr2 / full_r2) if full_r2 > 1e-12 else 0.0,
                "fe_std_beta": fe_std_beta,
                "fe_z_stat": fe_z,
                "fe_p_value": fe_p,
                "fe_sig": p_to_stars(fe_p),
                "full_r2": full_r2,
                "f_stat": float(model_raw.fvalue),
                "f_pvalue": float(model_raw.f_pvalue),
                "fe_r2_within": fe_r2_within,
                "n_obs": int(len(sub)),
            }
        )

    out_df = pd.DataFrame(rows).sort_values(by="abs_z", ascending=False).reset_index(drop=True)
    out_df["rank"] = np.arange(1, len(out_df) + 1)
    return out_df


def compute_exact_modality_shapley(df: pd.DataFrame, blocks: dict[str, list[str]]) -> pd.DataFrame:
    """Exact Shapley R2 decomposition across the 4 modality blocks for all 6 targets."""
    all_cols = [c for cols in blocks.values() for c in cols]
    block_names = list(blocks.keys())
    m = len(block_names)
    fact = {k: float(math.factorial(k)) for k in range(m + 1)}

    shap_rows = []
    for t_col, t_title in TARGETS:
        sub = df[[t_col] + all_cols].dropna().copy()
        y = sub[t_col].astype(float)
        r2_cache = {(): 0.0}
        for r in range(1, m + 1):
            for comb in itertools.combinations(block_names, r):
                cols = [c for bn in comb for c in blocks[bn]]
                r2_cache[comb] = float(sm.OLS(y, sm.add_constant(sub[cols].astype(float))).fit().rsquared)

        full_r2 = r2_cache[tuple(block_names)]
        for bn in block_names:
            others_all = [x for x in block_names if x != bn]
            solo_r2 = r2_cache[(bn,)]
            unique_dr2 = max(0.0, full_r2 - r2_cache[tuple(sorted(others_all, key=block_names.index))])
            shap_val = 0.0
            for r in range(m):
                for s_comb in itertools.combinations(others_all, r):
                    s_tuple = tuple(sorted(s_comb, key=block_names.index))
                    su_tuple = tuple(sorted(s_comb + (bn,), key=block_names.index))
                    w = fact[r] * fact[m - r - 1] / fact[m]
                    shap_val += w * (r2_cache[su_tuple] - r2_cache[s_tuple])
            shap_rows.append(
                {
                    "target": t_col,
                    "target_title": t_title,
                    "modality": bn,
                    "num_features": len(blocks[bn]),
                    "full_model_r2": full_r2,
                    "solo_r2": solo_r2,
                    "unique_delta_r2": unique_dr2,
                    "shapley_r2": shap_val,
                    "shapley_share_pct": (100.0 * shap_val / full_r2) if full_r2 > 1e-12 else 0.0,
                    "n_obs": len(sub),
                }
            )
    return pd.DataFrame(shap_rows)


# ---------------------------------------------------------------------------
# 3. Non-Linear 5-Fold Out-of-Fold Permutation Contribution
# ---------------------------------------------------------------------------
def compute_nonlinear_oof_importance(df: pd.DataFrame, feature_cols: list[str], feature_meta: dict) -> tuple[pd.DataFrame, dict]:
    clean = df[["account_id", "tier", "video_quality_score"] + feature_cols].dropna().copy().reset_index(drop=True)
    X_all = clean[feature_cols].astype(float).values
    y_q = clean["video_quality_score"].astype(float).values

    # A. 5-Fold Regression on video_quality_score
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds_q = np.zeros(len(clean))
    imp_reg_folds = []
    for tr_idx, va_idx in kf.split(X_all):
        reg = HistGradientBoostingRegressor(max_iter=200, max_depth=4, learning_rate=0.05, min_samples_leaf=30, l2_regularization=2.0, random_state=42)
        reg.fit(X_all[tr_idx], y_q[tr_idx])
        oof_preds_q[va_idx] = reg.predict(X_all[va_idx])
        pi = permutation_importance(reg, X_all[va_idx], y_q[va_idx], scoring="r2", n_repeats=10, random_state=42)
        imp_reg_folds.append(pi.importances_mean)
    reg_oof_r2 = float(r2_score(y_q, oof_preds_q))
    reg_imp_mean = np.mean(imp_reg_folds, axis=0)
    reg_imp_std = np.std(imp_reg_folds, axis=0)

    # B. 5-Fold Binary GOOD vs BAD (Stratified Video-CV & Account-Group CV)
    bin_df = clean[clean["tier"].isin(["good", "bad"])].copy().reset_index(drop=True)
    Xb = bin_df[feature_cols].astype(float).values
    yb = (bin_df["tier"] == "good").astype(int).values
    groups_b = bin_df["account_id"].values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_prob_vid = np.zeros(len(bin_df))
    imp_vid_folds = []
    for tr_idx, va_idx in skf.split(Xb, yb):
        clf = HistGradientBoostingClassifier(max_iter=200, max_depth=4, learning_rate=0.05, min_samples_leaf=25, l2_regularization=2.0, random_state=42)
        clf.fit(Xb[tr_idx], yb[tr_idx])
        oof_prob_vid[va_idx] = clf.predict_proba(Xb[va_idx])[:, 1]
        pi = permutation_importance(clf, Xb[va_idx], yb[va_idx], scoring="roc_auc", n_repeats=10, random_state=42)
        imp_vid_folds.append(pi.importances_mean)
    bin_vid_auc = float(roc_auc_score(yb, oof_prob_vid))
    bin_vid_acc = float(((oof_prob_vid >= 0.5).astype(int) == yb).mean())
    bin_vid_imp = np.mean(imp_vid_folds, axis=0)
    bin_vid_std = np.std(imp_vid_folds, axis=0)

    gkf = GroupKFold(n_splits=5)
    oof_prob_grp = np.zeros(len(bin_df))
    imp_grp_folds = []
    for tr_idx, va_idx in gkf.split(Xb, yb, groups_b):
        clf = HistGradientBoostingClassifier(max_iter=200, max_depth=4, learning_rate=0.05, min_samples_leaf=25, l2_regularization=2.0, random_state=42)
        clf.fit(Xb[tr_idx], yb[tr_idx])
        oof_prob_grp[va_idx] = clf.predict_proba(Xb[va_idx])[:, 1]
        pi = permutation_importance(clf, Xb[va_idx], yb[va_idx], scoring="roc_auc", n_repeats=10, random_state=42)
        imp_grp_folds.append(pi.importances_mean)
    bin_grp_auc = float(roc_auc_score(yb, oof_prob_grp))
    bin_grp_acc = float(((oof_prob_grp >= 0.5).astype(int) == yb).mean())
    bin_grp_imp = np.mean(imp_grp_folds, axis=0)

    rows = []
    for i, c in enumerate(feature_cols):
        rows.append(
            {
                "feature": c,
                "modality": feature_meta[c]["modality"],
                "feature_label": feature_meta[c]["label"],
                "oof_reg_r2_drop": float(reg_imp_mean[i]),
                "oof_reg_r2_drop_std": float(reg_imp_std[i]),
                "oof_bin_vid_auc_drop": float(bin_vid_imp[i]),
                "oof_bin_vid_auc_drop_std": float(bin_vid_std[i]),
                "oof_bin_grp_auc_drop": float(bin_grp_imp[i]),
            }
        )
    imp_df = pd.DataFrame(rows).sort_values(by="oof_bin_vid_auc_drop", ascending=False).reset_index(drop=True)
    summary_stats = {
        "n_reg": len(clean),
        "reg_oof_r2": reg_oof_r2,
        "n_bin": len(bin_df),
        "bin_vid_auc": bin_vid_auc,
        "bin_vid_acc_pct": bin_vid_acc * 100.0,
        "bin_grp_auc": bin_grp_auc,
        "bin_grp_acc_pct": bin_grp_acc * 100.0,
    }
    return imp_df, summary_stats


# ---------------------------------------------------------------------------
# 4. Visualization
# ---------------------------------------------------------------------------
def save_summary_chart(q_ols_df: pd.DataFrame, shap_df: pd.DataFrame, nl_df: pd.DataFrame, out_png: Path):
    mod_colors = {
        "Visual": "#f59e0b",
        "Facial_QC": "#10b981",
        "Audio_Semantic_v2": "#3b82f6",
        "CrossModal_Sync": "#8b5cf6",
    }

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.2), dpi=150)

    # Panel 1: Top-15 Features by |z| on video_quality_score (Standardized Beta)
    ax = axes[0]
    top15 = q_ols_df.head(15).iloc[::-1]
    colors1 = [mod_colors[m] for m in top15["modality"]]
    bars = ax.barh(range(len(top15)), top15["std_beta"], color=colors1, height=0.68)
    ax.axvline(0.0, color="#334155", linewidth=0.9)
    ylabels = [f"{r['feature']} ({r['sig'] or 'ns'})" for _, r in top15.iterrows()]
    ax.set_yticks(range(len(top15)))
    ax.set_yticklabels(ylabels, fontsize=7.5)
    min_b = float(top15["std_beta"].min())
    max_b = float(top15["std_beta"].max())
    ax.set_xlim(min_b - 0.045, max_b + 0.045)
    ax.set_xlabel("Standardized Beta (HC3 OLS)")
    ax.set_title("Top-15 Linear Drivers of Quality Score (N=2996)", fontsize=10.5, fontweight="bold")
    for b, val in zip(bars, top15["std_beta"]):
        offset = 0.004 if val >= 0 else -0.004
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, b.get_y() + b.get_height() / 2, f"{val:+.3f}", va="center", ha=ha, fontsize=7)

    # Panel 2: Exact Modality Shapley R2 Share across 6 Targets
    ax = axes[1]
    t_order = [t[0] for t in TARGETS]
    t_short = ["Quality\nScore", "log VFR\n(Push)", "log ERV\n(Engage)", "log CLR\n(Discuss)", "log SRV\n(Share)", "log SLR\n(Utility)"]
    mod_order = ["Visual", "Facial_QC", "Audio_Semantic_v2", "CrossModal_Sync"]
    piv = shap_df.pivot(index="target", columns="modality", values="shapley_share_pct").loc[t_order, mod_order]
    bottom = np.zeros(len(t_order))
    x = np.arange(len(t_order))
    for mod in mod_order:
        vals = piv[mod].values
        ax.bar(x, vals, bottom=bottom, label=mod, color=mod_colors[mod], width=0.58)
        for xi, v, bt in zip(x, vals, bottom):
            if v >= 7.0:
                ax.text(xi, bt + v / 2, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(t_short, fontsize=8)
    ax.set_ylabel("Exact Shapley R² Share (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Modality Contribution Share (Exact Shapley R²)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper right")

    # Panel 3: Top-15 Non-Linear 5-Fold OOF Permutation Importance (GOOD vs BAD ROC-AUC)
    ax = axes[2]
    top15_nl = nl_df.head(15).iloc[::-1]
    colors3 = [mod_colors[m] for m in top15_nl["modality"]]
    bars3 = ax.barh(range(len(top15_nl)), top15_nl["oof_bin_vid_auc_drop"] * 100.0, color=colors3, height=0.68)
    ax.set_yticks(range(len(top15_nl)))
    ax.set_yticklabels(top15_nl["feature"].tolist(), fontsize=7.5)
    ax.set_xlabel("OOF ROC-AUC Drop x100 (Permutation)")
    ax.set_title("Top-15 Non-Linear Drivers (GOOD vs BAD OOF AUC)", fontsize=10.5, fontweight="bold")
    for b, val in zip(bars3, top15_nl["oof_bin_vid_auc_drop"] * 100.0):
        ax.text(val + 0.05, b.get_y() + b.get_height() / 2, f"{val:.2f}", va="center", ha="left", fontsize=7)

    plt.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Main Pipeline
# ---------------------------------------------------------------------------
def main():
    print("=" * 96)
    print("【Semantic v2 Tri-Modal Econometric & Feature Contribution Analysis】")
    print("=" * 96)

    df = build_master_v2_dataset()

    # Controlled 12-feature v2 set (matching legacy analyze_cross_modal_tri_factor.py)
    legacy_12_v2 = [
        "semantic_facial_peak_coinc_v2",
        "optimal_lag_max_corr_v2",
        "qc_nasolabial_shear_dt_mean",
        "qc_eyes_duchenne_dt_mean",
        "qc_mouth_zygomaticus_dt_mean",
        "aud_std_engagement_score_v2",
        "aud_hook_first_5s_score_v2",
        "aud_mean_semantic_score_v2",
        "hook_colorfulness_mean",
        "hook_face_rms_contrast_mean",
        "whole_skin_warmth_cbcr_mean",
        "hook_figure_ground_lum_contrast_mean",
    ]
    legacy_12_map = {
        "semantic_facial_peak_coinc_v2": "semantic_facial_peak_coinc",
        "optimal_lag_max_corr_v2": "optimal_lag_max_corr",
        "aud_std_engagement_score_v2": "aud_std_engagement_score",
        "aud_hook_first_5s_score_v2": "aud_hook_first_5s_score",
        "aud_mean_semantic_score_v2": "aud_mean_semantic_score",
    }

    # Expanded non-redundant 4-modality feature set
    blocks = {
        "Visual": [
            "whole_skin_warmth_cbcr_mean",
            "hook_face_rms_contrast_mean",
            "hook_colorfulness_mean",
            "hook_figure_ground_lum_contrast_mean",
            "whole_face_luminance_mean_mean",
            "whole_figure_ground_sat_contrast_mean",
        ],
        "Facial_QC": [
            "qc_nasolabial_shear_dt_mean",
            "qc_eyes_duchenne_dt_mean",
            "qc_mouth_zygomaticus_dt_mean",
            "qc_brow_forehead_dt_mean",
            "qc_valid_ratio",
        ],
        "Audio_Semantic_v2": [
            "aud_mean_acoustic_score_v2",
            "aud_std_engagement_score_v2",
            "aud_hook_first_5s_score_v2",
            "aud_mean_saliency_gradient_v2",
            "std_abs_semantic_density",
            "hook_to_body_novelty",
            "mean_centered_coherence",
            "std_centered_drift",
            "silence_ratio",
            "speech_rate_tps",
            "speech_rate_cv",
            "first_speech_sec",
            "lexical_diversity_bigram",
            "action_lecture_density",
            "filler_density",
            "second_person_density",
            "question_density",
            "cta_density",
            "tail_has_cta",
            "numerical_evidence_density",
            "evidence_authority_density",
            "list_structure_count",
            "myth_neg_density",
            "pain_density",
            "hook_5s_has_number",
            "hook_5s_has_second_person",
        ],
        "CrossModal_Sync": [
            "semantic_facial_peak_coinc_v2",
            "optimal_lag_max_corr_v2",
            "semantic_facial_sync_r_v2",
        ],
    }

    feature_meta = {}
    for mod, cols in blocks.items():
        for c in cols:
            feature_meta[c] = {"modality": mod, "label": f"[{mod}] {c}"}
    all_cols = [c for cols in blocks.values() for c in cols]

    # Check centered VIF upfront and verify collinearity hygiene
    sub_vif = sm.add_constant(df[all_cols].dropna().astype(float))
    vifs = {c: float(variance_inflation_factor(sub_vif.values, i + 1)) for i, c in enumerate(all_cols)}
    max_vif_feat = max(vifs.items(), key=lambda kv: kv[1])
    print(f"[*] Expanded feature count: {len(all_cols)} | Max centered VIF: {max_vif_feat[0]} = {max_vif_feat[1]:.2f}")

    # Part A: Controlled 12-feature v1 vs v2 comparison
    v1_legacy_df = pd.read_csv(LEGACY_MATRIX_CSV)
    v2_12_meta = {c: {"modality": "12F", "label": c} for c in legacy_12_v2}
    ctrl_rows = []
    for t_col, t_title in TARGETS:
        v2_12_res = fit_ols_stats(df, t_col, legacy_12_v2, v2_12_meta)
        v1_sub = v1_legacy_df[v1_legacy_df["target"] == t_col]
        v1_r2 = float(v1_sub["r_squared"].iloc[0])
        v2_r2 = float(v2_12_res["full_r2"].iloc[0])
        ctrl_rows.append(
            {
                "target": t_col,
                "v1_12f_r2": v1_r2,
                "v2_12f_r2": v2_r2,
                "delta_r2": v2_r2 - v1_r2,
                "v2_12f_f": float(v2_12_res["f_stat"].iloc[0]),
            }
        )

    # Part B: Full Expanded OLS + Within-Creator FE + Exact Shapley R2
    all_matrix_frames = []
    for t_col, _t_title in TARGETS:
        res_df = fit_ols_stats(df, t_col, all_cols, feature_meta)
        all_matrix_frames.append(res_df)
    full_matrix_df = pd.concat(all_matrix_frames, ignore_index=True)
    full_matrix_df.to_csv(OUT_DIR / "tri_modal_semantic_v2_feature_matrix.csv", index=False, encoding="utf-8-sig")

    shap_df = compute_exact_modality_shapley(df, blocks)
    shap_df.to_csv(OUT_DIR / "tri_modal_semantic_v2_modality_shapley.csv", index=False, encoding="utf-8-sig")

    # Part C: Non-linear 5-Fold OOF Permutation Importance
    nl_df, nl_stats = compute_nonlinear_oof_importance(df, all_cols, feature_meta)
    nl_df.to_csv(OUT_DIR / "tri_modal_semantic_v2_nonlinear_importance.csv", index=False, encoding="utf-8-sig")

    # Build readable text report
    lines = []
    lines.append("=" * 112)
    n_obs_report = int(full_matrix_df["n_obs"].iloc[0])
    lines.append(f"【Semantic v2 三模態跨維度特徵顯著性與貢獻度分析報告 (N = {n_obs_report})】")
    lines.append("=" * 112)
    lines.append(f"納入模態與特徵總數: {len(all_cols)} 個 (Visual={len(blocks['Visual'])}, Facial_QC={len(blocks['Facial_QC'])}, Audio+Semantic_v2={len(blocks['Audio_Semantic_v2'])}, CrossModal_Sync={len(blocks['CrossModal_Sync'])})")
    lines.append(f"最高共線性檢查: {max_vif_feat[0]} (VIF = {max_vif_feat[1]:.2f})")
    lines.append("")

    lines.append("▶ [一、受控 12 特徵 (v1 vs v2) 與擴展全量 (40 無共線特徵) R² 對比]")
    lines.append("-" * 112)
    lines.append(f"{'應變數 (Target)':<22} | {'v1 12F R²':>10} | {'v2 12F R²':>10} | {'v2 全量 40F R²':>14} | {'v2 Within-Creator FE R²':>23} | {'F 統計量':>10}")
    lines.append("-" * 112)
    for cr in ctrl_rows:
        t = cr["target"]
        f_sub = full_matrix_df[full_matrix_df["target"] == t].iloc[0]
        lines.append(
            f"{t:<22} | {cr['v1_12f_r2']:>10.4f} | {cr['v2_12f_r2']:>10.4f} | {f_sub['full_r2']:>14.4f} | "
            f"{f_sub['fe_r2_within']:>23.4f} | {f_sub['f_stat']:>10.2f}"
        )
    lines.append("")

    lines.append("▶ [二、四大模態群組 Exact Shapley R² 解釋力貢獻拆解]")
    lines.append("-" * 112)
    lines.append(f"{'Target':<20} | {'Modality':<18} | {'Solo R²':>8} | {'Unique dR²':>10} | {'Shapley R²':>10} | {'Share %':>8}")
    lines.append("-" * 112)
    for _, r in shap_df.iterrows():
        lines.append(
            f"{r['target']:<20} | {r['modality']:<18} | {r['solo_r2']:>8.4f} | {r['unique_delta_r2']:>10.4f} | "
            f"{r['shapley_r2']:>10.4f} | {r['shapley_share_pct']:>7.1f}%"
        )
    lines.append("")

    lines.append("▶ [三、Model 1 (video_quality_score) 全體 40 個特徵完整顯著性與貢獻度排行榜]")
    lines.append("-" * 112)
    lines.append(
        f"{'Rank':<4} | {'Modality':<17} | {'Feature':<34} | {'Beta':>7} | {'z':>6} | {'p-val':>9} | {'Sig':<3} | "
        f"{'Pratt%':>6} | {'SemiP%':>6} | {'FE z':>6} | {'FE':<3} | {'VIF':>5}"
    )
    lines.append("-" * 112)
    q_df = full_matrix_df[full_matrix_df["target"] == "video_quality_score"].sort_values("abs_z", ascending=False)
    for _, r in q_df.iterrows():
        lines.append(
            f"#{int(r['rank']):<3} | {r['modality']:<17} | {r['feature']:<34} | {r['std_beta']:+7.4f} | "
            f"{r['z_stat']:+6.2f} | {r['p_value']:>9.2e} | {r['sig']:<3} | {r['pratt_share_pct']:>6.1f} | "
            f"{r['semi_partial_share_pct']:>6.1f} | {r['fe_z_stat']:+6.2f} | {r['fe_sig']:<3} | {r['vif']:>5.2f}"
        )
    lines.append("")

    for t_col, t_title in TARGETS[1:]:
        sub_t = full_matrix_df[full_matrix_df["target"] == t_col].sort_values("abs_z", ascending=False).head(12)
        lines.append(f"▶ [{t_title} — Top 12 顯著特徵 (R²={sub_t['full_r2'].iloc[0]:.4f}, FE R²={sub_t['fe_r2_within'].iloc[0]:.4f})]")
        lines.append("-" * 112)
        for _, r in sub_t.iterrows():
            lines.append(
                f"  #{int(r['rank']):<2} | {r['modality']:<17} | {r['feature']:<34} | Beta={r['std_beta']:+7.4f} | "
                f"z={r['z_stat']:+6.2f} ({r['sig']:<3}) | Pratt={r['pratt_share_pct']:>5.1f}% | FE z={r['fe_z_stat']:+6.2f} ({r['fe_sig']:<3})"
            )
        lines.append("")

    lines.append("▶ [四、非線性 5-Fold Out-of-Fold Permutation 貢獻度 (HistGradientBoosting)]")
    lines.append(
        f"  OOF Quality Score R² = {nl_stats['reg_oof_r2']:.4f} (N={nl_stats['n_reg']}) | "
        f"GOOD vs BAD Video-CV AUC = {nl_stats['bin_vid_auc']:.4f} (Acc={nl_stats['bin_vid_acc_pct']:.2f}%) | "
        f"Account-Group CV AUC = {nl_stats['bin_grp_auc']:.4f} (Acc={nl_stats['bin_grp_acc_pct']:.2f}%)"
    )
    lines.append("-" * 112)
    mod_nl = nl_df.groupby("modality")[["oof_reg_r2_drop", "oof_bin_vid_auc_drop", "oof_bin_grp_auc_drop"]].sum()
    for mod, mr in mod_nl.iterrows():
        lines.append(
            f"  [Modality Sum] {mod:<18} | Reg R² Drop={mr['oof_reg_r2_drop']:+.4f} | "
            f"Bin Video AUC Drop={mr['oof_bin_vid_auc_drop']:+.4f} | Bin Creator AUC Drop={mr['oof_bin_grp_auc_drop']:+.4f}"
        )
    lines.append("-" * 112)
    for idx, (_, r) in enumerate(nl_df.head(20).iterrows(), 1):
        lines.append(
            f"  #{idx:<2} | {r['modality']:<17} | {r['feature']:<34} | Bin Vid AUC Drop={r['oof_bin_vid_auc_drop']:+.5f} | "
            f"Creator AUC Drop={r['oof_bin_grp_auc_drop']:+.5f} | Reg R² Drop={r['oof_reg_r2_drop']:+.5f}"
        )
    lines.append("=" * 112)

    report_text = "\n".join(lines)
    report_path = OUT_DIR / "tri_modal_semantic_v2_report.txt"
    report_path.write_text(report_text, encoding="utf-8")

    chart_path = OUT_DIR / "tri_modal_semantic_v2_summary_charts.png"
    save_summary_chart(q_df, shap_df, nl_df, chart_path)

    print(f"[+] Report saved: {report_path}")
    print(f"[+] Chart saved : {chart_path}")
    print("=" * 96)


if __name__ == "__main__":
    main()
