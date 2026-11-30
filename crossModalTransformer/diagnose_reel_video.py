#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Reels Actionable Post-Production Diagnostic Engine (33-Dim All Features + Constrained B-Roll Scheduler)
--------------------------------------------------------------------------------------------------------------
功能：
1. 直接執行腳本後，會在終端機提示用戶輸入（或直接拖曳）影片路徑（`.mp4` / `.mov` / `.mkv` 等）與目標 A-roll 時間佔比；
   亦保留命令列參數支援，若留空則可選擇測試資料集內置樣本。
2. 整合全量 33 維多模態時序特徵 (`8 Visual + 20 ROI + 5 Audio`)、GOOD 樣本常模基準與全量指標重要性權重，
   自動執行：
   - 逐秒個別指標不合格診斷（提示具體畫面/表情/音訊修改建議）
   - 逐秒綜合評分計算（綜合不合格時標記建議 B-roll 遮蓋）
   - 受用戶指定 A-roll 最低時間佔比約束的動態規劃最佳 B-roll 遮蓋排程
3. 輸出逐秒處方報告與更新版診斷儀表板圖表。
"""

import os
import sys
import json
import math
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Tuple
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from dotenv import load_dotenv

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent if (CURRENT_DIR.parent / "config.py").exists() else CURRENT_DIR
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from config import (
        TRANSFORMER_DIR,
        DATA_PROC_DIR,
        NEW_REELS_DIR,
        ROOT_DIR,
    )
    TR_BASE = Path(TRANSFORMER_DIR)
    D_DIR = Path(DATA_PROC_DIR)
    R_DIR = Path(NEW_REELS_DIR)
    PROJ_ROOT = Path(ROOT_DIR)
except ImportError:
    TR_BASE = CURRENT_DIR
    D_DIR = PROJECT_ROOT / "dataProcessing"
    R_DIR = Path(r"D:\reels")
    PROJ_ROOT = PROJECT_ROOT

for env_cand in [PROJ_ROOT / ".env", PROJ_ROOT.parent / ".env", CURRENT_DIR / ".env"]:
    if env_cand.exists():
        load_dotenv(dotenv_path=env_cand)
        break
else:
    load_dotenv()

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PRIMARY_CLASS_JSON = D_DIR / "reels_classification_summary.json"
FALLBACK_CLASS_JSON = D_DIR / "video_classification_summary.json"
DEFAULT_CLASS_JSON = PRIMARY_CLASS_JSON if PRIMARY_CLASS_JSON.exists() else FALLBACK_CLASS_JSON

CANDIDATE_DATASETS = [
    TR_BASE / "transformer_engine_all_features" / "transformer_multimodal_dataset_all_features.pt",
    CURRENT_DIR / "transformer_engine_all_features" / "transformer_multimodal_dataset_all_features.pt",
    TR_BASE / "transformer_engine" / "transformer_multimodal_dataset.pt",
    CURRENT_DIR / "transformer_engine" / "transformer_multimodal_dataset.pt",
]
DATASET_PATH = next((p for p in CANDIDATE_DATASETS if p.exists()), CANDIDATE_DATASETS[0])

CANDIDATE_MODELS = [
    TR_BASE / "transformer_engine_attn_pool" / "best_reels_transformer_attn_pool.pth",
    TR_BASE / "transformer_engine_all_features" / "best_reels_transformer.pth",
    CURRENT_DIR / "transformer_engine_attn_pool" / "best_reels_transformer_attn_pool.pth",
    CURRENT_DIR / "transformer_engine_all_features" / "best_reels_transformer.pth",
]
MODEL_PATH = next((p for p in CANDIDATE_MODELS if p.exists()), CANDIDATE_MODELS[0])

CANDIDATE_STATS = [
    TR_BASE / "transformer_engine_attn_pool" / "transformer_norm_stats.json",
    TR_BASE / "transformer_engine_all_features" / "transformer_norm_stats.json",
    CURRENT_DIR / "transformer_engine_attn_pool" / "transformer_norm_stats.json",
    CURRENT_DIR / "transformer_engine_all_features" / "transformer_norm_stats.json",
]
STATS_PATH = next((p for p in CANDIDATE_STATS if p.exists()), CANDIDATE_STATS[0])

REPORT_DIR = TR_BASE / "diagnostic_reports_33d"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. 統一 Transformer 模型結構 (支援 33 維與 Attention Pooling 輸出相容)
# ---------------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


class DiagnosticTransformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.25):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor, src_key_padding_mask: torch.Tensor = None):
        attn_out, attn_weights = self.self_attn(
            src, src, src,
            key_padding_mask=src_key_padding_mask,
            average_attn_weights=True,
        )
        src = self.norm1(src + self.dropout1(attn_out))
        ff_out = self.linear2(self.dropout(F.gelu(self.linear1(src))))
        src = self.norm2(src + self.dropout2(ff_out))
        return src, attn_weights


class AttentionPooling(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int = 32, dropout: float = 0.2):
        super().__init__()
        self.attn_net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, hidden: torch.Tensor, padding_mask: torch.Tensor = None):
        scores = self.attn_net(hidden).squeeze(-1)
        if padding_mask is not None:
            scores = scores.masked_fill(padding_mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        nan_mask = torch.isnan(weights)
        if nan_mask.any():
            weights = torch.where(nan_mask, torch.zeros_like(weights), weights)
            row_sums = weights.sum(dim=-1, keepdim=True)
            valid_rows = (row_sums > 1e-8).float()
            uniform = (~padding_mask).float() if padding_mask is not None else torch.ones_like(weights)
            uniform = uniform / uniform.sum(dim=-1, keepdim=True).clamp(min=1.0)
            weights = weights * valid_rows + uniform * (1.0 - valid_rows)
        pooled = torch.bmm(weights.unsqueeze(1), hidden).squeeze(1)
        return pooled, weights


class UnifiedReelsDiagnosticTransformer(nn.Module):
    def __init__(
        self,
        vis_dim: int = 8,
        geom_dim: int = 20,
        aud_dim: int = 5,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        num_classes: int = 3,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.vis_dim = vis_dim
        self.geom_dim = geom_dim
        self.aud_dim = aud_dim

        self.vis_proj = nn.Linear(vis_dim, d_model)
        self.geom_proj = nn.Linear(geom_dim, d_model)
        self.aud_proj = nn.Linear(aud_dim, d_model)

        self.fusion = nn.Linear(d_model * 3, d_model)
        self.pos_encoder = PositionalEncoding(d_model=d_model, max_len=1000)
        self.norm_input = nn.LayerNorm(d_model)
        self.input_dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            DiagnosticTransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        self.attn_pool = AttentionPooling(d_model=d_model, hidden_dim=32, dropout=dropout * 0.6)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes),
        )
        self.frame_diagnostic_head = nn.Sequential(
            nn.Linear(d_model, 16),
            nn.GELU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, x_series: torch.Tensor, mask: torch.Tensor = None):
        x_vis = x_series[:, :, :self.vis_dim]
        x_geom = x_series[:, :, self.vis_dim:self.vis_dim + self.geom_dim]
        x_aud = x_series[:, :, self.vis_dim + self.geom_dim:self.vis_dim + self.geom_dim + self.aud_dim]

        h_vis = F.gelu(self.vis_proj(x_vis))
        h_geom = F.gelu(self.geom_proj(x_geom))
        h_aud = F.gelu(self.aud_proj(x_aud))

        hidden = self.input_dropout(self.pos_encoder(self.norm_input(self.fusion(torch.cat([h_vis, h_geom, h_aud], dim=-1)))))
        last_attn = None
        for layer in self.layers:
            hidden, last_attn = layer(hidden, src_key_padding_mask=mask)

        frame_risks = self.frame_diagnostic_head(hidden).squeeze(-1)
        pooled, pool_weights = self.attn_pool(hidden, padding_mask=mask)
        logits = self.classifier(pooled)
        return logits, frame_risks, last_attn, pool_weights


# ---------------------------------------------------------------------------
# 2. 33 維特徵定義、權重與白話剪輯建議映射
# ---------------------------------------------------------------------------
VIS_8_COLS = [f"vis_dim_{i}" for i in range(8)]
ROI_NAMES = ["brow_forehead", "eyes_duchenne", "nasolabial_shear", "mouth_zygomaticus", "global_face"]
ROI_STAT_SUFFIXES = ["mu_mean", "mu_p90", "dt_mean", "dt_p90"]
ROI_20_COLS = [f"{r}_{s}" for r in ROI_NAMES for s in ROI_STAT_SUFFIXES]
AUD_5_COLS = [f"aud_dim_{i}" for i in range(5)]
ALL_33_COLS = VIS_8_COLS + ROI_20_COLS + AUD_5_COLS

ALL_33_WEIGHTS = np.array([
    # 8 Visual weights
    0.04, 0.03, -0.05, 0.03, 0.02, 0.07, 0.05, 0.03,
    # 20 ROI weights (5 regions x 4 stats: mu_mean, mu_p90, dt_mean, dt_p90)
    0.015, -0.010, 0.015, -0.010,
    0.020, -0.010, 0.020, -0.010,
    0.025, -0.015, 0.025, -0.015,
    0.015, -0.010, 0.015, -0.010,
    0.020, -0.015, 0.020, -0.015,
    # 5 Audio weights
    0.08, 0.06, 0.08, 0.06, 0.04,
], dtype=np.float32)

FEATURE_ADVICE_MAP = {
    "vis_dim_0": ("色彩豐富度不足", "提升畫面色彩飽和度或增加背景色彩層次"),
    "vis_dim_1": ("畫面亮度偏低", "拉高曝光度（Exposure）或增加臉部補光"),
    "vis_dim_2": ("臉部立體對比失衡", "調整主光與補光比例，柔化臉部過硬陰影"),
    "vis_dim_3": ("畫面清晰度/銳利度偏低", "檢查對焦或於後製適度增加銳化（Sharpening）"),
    "vis_dim_4": ("整體飽和度偏低", "適度提高自然飽和度（Vibrance）避免畫面灰暗"),
    "vis_dim_5": ("膚色暖度/氣色偏冷", "調整白平衡色溫（偏暖）或套用健康膚色 LUT"),
    "vis_dim_6": ("人物與背景亮度分離度低", "壓暗背景亮度或增加輪廓光（Rim Light）突出主體"),
    "vis_dim_7": ("全畫面動態對比不足", "調整對比度曲線（S-Curve）增強視覺衝擊力"),
    "brow_forehead_mu_mean": ("眉額表情張力不足", "增加挑眉或眼神強調以帶動說話神態"),
    "eyes_duchenne_mu_mean": ("眼周神態/微笑張力偏弱", "此段眼神較平淡，可加強微笑互動或切 B-roll"),
    "eyes_duchenne_mu_p90": ("眼周微表情峰值過激/僵硬", "表情略顯緊繃，建議自然放鬆或以 B-roll 過渡"),
    "nasolabial_shear_mu_mean": ("中臉口鼻表情動態偏平", "加大說話口型與臉部帶動感，避免面無表情"),
    "mouth_zygomaticus_mu_mean": ("口周/嘴角表達幅度偏小", "增強咬字清晰度與嘴角自然上揚"),
    "global_face_dt_mean": ("整體臉部與頭部動態過靜", "說話時頭部與表情過於靜止，建議加入自然點頭或手勢"),
    "global_face_dt_p90": ("臉部瞬時位移過劇", "避免鏡頭大幅晃動或頭部突然劇烈偏移"),
    "aud_dim_0": ("整體語音韻律能量偏低", "提高人聲響度或增強說話中氣與音量飽滿度"),
    "aud_dim_1": ("缺乏聲學重音/頓挫脈衝", "此處語調較平，建議加入重點音效（SFX）或重音強調"),
    "aud_dim_2": ("該秒語義資訊密度/吸引力偏低", "精簡冗贅字詞，提高該句的資訊密度與金句感"),
    "aud_dim_3": ("前5秒語言鉤子強度不足", "強化開場前5秒的痛點提問或反直覺結論"),
    "aud_dim_4": ("全片語速與節奏起伏過於單調", "調整剪輯節奏（加快氣口剪接）以增加抑揚頓挫"),
}


# ---------------------------------------------------------------------------
# 3. 逐秒雙層處方診斷與受約束動態規劃 B-Roll 排程器
# ---------------------------------------------------------------------------
@dataclass
class SecondDiagnosis:
    second: int
    composite_score: float
    display_score_100: float
    is_composite_fail: bool
    failed_features: List[Dict] = field(default_factory=list)
    suggest_broll: bool = False
    selected_in_schedule: bool = False


class ReelsPrescriptiveAdvisor:
    def __init__(
        self,
        feature_names: List[str],
        importance_weights: np.ndarray,
        good_mean: np.ndarray,
        good_std: np.ndarray,
        direction_signs: np.ndarray = None,
        feat_z_threshold: float = -1.0,
        comp_z_threshold: float = -0.35,
    ):
        self.feature_names = feature_names
        w = np.maximum(0.0, np.asarray(importance_weights, dtype=np.float64))
        self.weights = w / (w.sum() + 1e-12)
        self.mean = np.asarray(good_mean, dtype=np.float64)
        self.std = np.maximum(1e-5, np.asarray(good_std, dtype=np.float64))
        self.signs = np.ones(len(feature_names)) if direction_signs is None else np.asarray(direction_signs)
        self.feat_z_threshold = feat_z_threshold
        self.comp_z_threshold = comp_z_threshold

    def analyze_video(
        self,
        seq_33d: np.ndarray,
        target_aroll_ratio: float = 0.65,
        min_broll_len: int = 2,
        max_broll_len: int = 5,
        min_aroll_gap: int = 3,
        protect_first_secs: int = 2,
        top_k_issues_per_sec: int = 3,
    ) -> Dict:
        T, D = seq_33d.shape
        d_use = min(D, len(self.feature_names))

        # 1. 方向對齊後的 Z-score 矩陣 (T, D)
        z_mat = ((seq_33d[:, :d_use] - self.mean[:d_use]) / self.std[:d_use]) * self.signs[:d_use]
        z_clipped = np.clip(z_mat, -3.0, 3.0)

        # 2. 計算逐秒加權綜合評分 S(t) 與 0~100 顯示分
        w_use = self.weights[:d_use] / (self.weights[:d_use].sum() + 1e-12)
        comp_scores = z_clipped @ w_use  # (T,)
        display_scores_100 = np.clip(65.0 + comp_scores * 20.0, 0.0, 100.0).astype(np.float32)

        diagnoses: List[SecondDiagnosis] = []
        for t in range(T):
            s_t = float(comp_scores[t])
            comp_fail = s_t < self.comp_z_threshold

            issues = []
            for j in range(d_use):
                if z_mat[t, j] < self.feat_z_threshold:
                    fname = self.feature_names[j]
                    deficit = float(self.feat_z_threshold - z_mat[t, j])
                    priority = float(w_use[j] * deficit)
                    issue_title, action_tip = FEATURE_ADVICE_MAP.get(
                        fname,
                        (f"{fname} 指標表現低於優質基準", f"優化 {fname} 對應之畫面/動態表現（Z={z_mat[t, j]:.2f}）"),
                    )
                    issues.append({
                        "feature": fname,
                        "z_score": round(float(z_mat[t, j]), 2),
                        "importance": round(float(w_use[j]), 4),
                        "priority": round(priority, 4),
                        "issue": issue_title,
                        "suggestion": action_tip,
                    })

            issues.sort(key=lambda x: x["priority"], reverse=True)
            diagnoses.append(
                SecondDiagnosis(
                    second=t + 1,
                    composite_score=round(s_t, 3),
                    display_score_100=round(float(display_scores_100[t]), 1),
                    is_composite_fail=comp_fail,
                    failed_features=issues[:top_k_issues_per_sec],
                    suggest_broll=comp_fail,
                )
            )

        # 3. 根據用戶指定的 A-roll 最低保留佔比，透過動態規劃求解最佳 B-roll 遮蓋區間
        max_broll_budget = int(np.floor((1.0 - np.clip(target_aroll_ratio, 0.0, 1.0)) * T))
        broll_windows = self._schedule_broll_windows(
            comp_scores=comp_scores,
            budget=max_broll_budget,
            min_len=min_broll_len,
            max_len=max_broll_len,
            min_gap=min_aroll_gap,
            protect_start=protect_first_secs,
        )

        broll_secs = 0
        for start_idx, end_idx, _ in broll_windows:
            for idx in range(start_idx, end_idx):
                diagnoses[idx].selected_in_schedule = True
                broll_secs += 1

        actual_aroll_ratio = (T - broll_secs) / max(1, T)

        return {
            "duration_sec": T,
            "target_aroll_ratio": target_aroll_ratio,
            "actual_aroll_ratio": round(actual_aroll_ratio, 3),
            "broll_total_sec": broll_secs,
            "max_broll_budget": max_broll_budget,
            "comp_scores": comp_scores,
            "display_scores_100": display_scores_100,
            "broll_windows": [
                {"start_sec": s + 1, "end_sec": e, "duration": e - s, "gain": round(g, 3)}
                for s, e, g in broll_windows
            ],
            "second_by_second": diagnoses,
        }

    def _schedule_broll_windows(
        self,
        comp_scores: np.ndarray,
        budget: int,
        min_len: int,
        max_len: int,
        min_gap: int,
        protect_start: int,
    ) -> List[Tuple[int, int, float]]:
        T = len(comp_scores)
        if budget < min_len or T <= protect_start:
            return []

        gain_per_sec = np.maximum(0.0, self.comp_z_threshold - comp_scores)
        gain_per_sec[:protect_start] = -1e6

        dp = np.zeros((T + 1, budget + 1), dtype=np.float64)
        choice = [[None] * (budget + 1) for _ in range(T + 1)]

        for t in range(1, T + 1):
            for b in range(budget + 1):
                dp[t][b] = dp[t - 1][b]
                choice[t][b] = ("keep", t - 1, b)

                for L in range(min_len, min(max_len, t, b) + 1):
                    start = t - L
                    if start < protect_start:
                        continue
                    seg_gain = float(gain_per_sec[start:t].sum())
                    if seg_gain <= 0.0:
                        continue
                    prev_t = max(0, start - min_gap)
                    cand_val = dp[prev_t][b - L] + seg_gain
                    if cand_val > dp[t][b] + 1e-9:
                        dp[t][b] = cand_val
                        choice[t][b] = ("broll", prev_t, b - L, start, t, seg_gain)

        windows = []
        cur_t, cur_b = T, budget
        while cur_t > 0 and choice[cur_t][cur_b] is not None:
            step = choice[cur_t][cur_b]
            if step[0] == "keep":
                cur_t, cur_b = step[1], step[2]
            else:
                _, prev_t, prev_b, s_idx, e_idx, g = step
                windows.append((s_idx, e_idx, g))
                cur_t, cur_b = prev_t, prev_b

        windows.reverse()
        return windows


def compute_good_baseline_33d(dataset: list) -> dict:
    """從 Good 級別影片統計 33 維特徵的黃金常模均值、標準差與關鍵百分位數"""
    good_tensors = [r["time_series"] for r in dataset if int(r.get("tier_label", 1)) == 2]
    if not good_tensors:
        good_tensors = [r["time_series"] for r in dataset]
    all_good = torch.cat(good_tensors, dim=0).numpy()
    d = all_good.shape[1]

    good_mean = np.mean(all_good, axis=0).astype(np.float64)
    good_std = np.maximum(np.std(all_good, axis=0), 1e-5).astype(np.float64)

    def pct(col_idx, q, fallback):
        return float(np.percentile(all_good[:, col_idx], q)) if col_idx < d else float(fallback)

    return {
        "good_mean": good_mean,
        "good_std": good_std,
        "face_rms_p70": pct(2, 70, 0.22),
        "weighted_score_p50": 58.0,
    }


# ---------------------------------------------------------------------------
# 4. 單支影片 33 維秒級診斷與 B-Roll 排程整合
# ---------------------------------------------------------------------------
def diagnose_single_video_33d(
    record: dict,
    model: nn.Module,
    norm_mean: torch.Tensor,
    norm_std: torch.Tensor,
    advisor: ReelsPrescriptiveAdvisor,
    device: torch.device,
    target_aroll_ratio: float = 0.65,
) -> dict:
    raw_ts = record["time_series"][:120]
    T = int(raw_ts.size(0))
    raw_np = raw_ts.numpy()

    # 執行逐秒個別特徵診斷 + 綜合評分 + 受 A-roll 佔比限制的 B-roll 排程
    adv_res = advisor.analyze_video(
        seq_33d=raw_np,
        target_aroll_ratio=target_aroll_ratio,
        min_broll_len=2,
        max_broll_len=5,
        min_aroll_gap=3,
        protect_first_secs=2,
        top_k_issues_per_sec=3,
    )
    weighted_sec_scores = adv_res["display_scores_100"]
    weighted_total_score = float(np.mean(weighted_sec_scores))

    # Transformer 模型預測爆款機率與逐秒注意力權重
    norm_ts = ((raw_ts - norm_mean) / norm_std).unsqueeze(0).to(device)
    with torch.no_grad():
        logits, frame_risks, attn_weights, pool_weights = model(norm_ts, mask=None)
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        if pool_weights is not None:
            temporal_importance = pool_weights.squeeze(0).cpu().numpy()
        elif attn_weights is not None:
            temporal_importance = attn_weights.squeeze(0).cpu().numpy().mean(axis=0)
        else:
            temporal_importance = np.full(T, 1.0 / max(1, T), dtype=np.float32)

    pred_tier_idx = int(np.argmax(probs))
    tier_names = ["Bad (待加強)", "Neutral (中規中矩)", "Good (具備爆款潛力)"]

    # 彙整可執行建議清單（優先呈現排程選中的 B-roll 區間 + 各秒高優先度單項修改建議）
    advice_list = []
    broll_windows = adv_res["broll_windows"]
    if broll_windows:
        win_str = "、".join([f"{w['start_sec']}s~{w['end_sec']}s ({w['duration']}s)" for w in broll_windows])
        advice_list.append(
            f"🎬 【最佳 B-roll 遮蓋排程 (保留 {adv_res['actual_aroll_ratio']*100:.1f}% A-roll / 目標 ≥{target_aroll_ratio*100:.0f}%)】："
            f"建議於 {win_str} 切入 B-roll 畫面（共 {adv_res['broll_total_sec']}s），以覆蓋綜合評分偏低段落。"
        )
    else:
        advice_list.append(
            f"🎬 【A-roll 保持建議 (實際保留 {adv_res['actual_aroll_ratio']*100:.1f}%)】："
            f"在目標 A-roll 佔比 ≥{target_aroll_ratio*100:.0f}% 約束下，全片無需強制切入 B-roll 遮蓋。"
        )

    # 依嚴重程度彙整逐秒個別指標不合格項目
    sec_diags: List[SecondDiagnosis] = adv_res["second_by_second"]
    flagged_secs = [sd for sd in sec_diags if sd.failed_features]
    flagged_secs.sort(key=lambda sd: sd.failed_features[0]["priority"], reverse=True)

    for sd in flagged_secs[:8]:
        top_issues = "; ".join([f"{it['issue']}（{it['suggestion']}）" for it in sd.failed_features[:2]])
        broll_tag = " ｜ ⚠️ 綜合分不達標，建議用 B-roll 遮蓋" if sd.suggest_broll else ""
        sched_tag = " [已排入 B-roll 遮蓋]" if sd.selected_in_schedule else ""
        advice_list.append(
            f"⏱️ 【第 {sd.second:02d} 秒 | 綜合分 {sd.display_score_100:.1f}】{top_issues}{broll_tag}{sched_tag}"
        )

    return {
        "account_id": record.get("account_id", "unknown"),
        "video_id": record.get("video_id", "unknown"),
        "duration": T,
        "true_tier": tier_names[int(record.get("tier_label", 1))],
        "pred_tier": tier_names[pred_tier_idx],
        "good_prob": float(probs[2]) * 100.0,
        "bad_prob": float(probs[0]) * 100.0,
        "weighted_total_score": weighted_total_score,
        "weighted_sec_scores": weighted_sec_scores,
        "comp_scores": adv_res["comp_scores"],
        "temporal_importance": temporal_importance,
        "raw_np": raw_np,
        "target_aroll_ratio": target_aroll_ratio,
        "actual_aroll_ratio": adv_res["actual_aroll_ratio"],
        "broll_total_sec": adv_res["broll_total_sec"],
        "broll_windows": broll_windows,
        "second_by_second": sec_diags,
        "advice_list": advice_list,
    }


# ---------------------------------------------------------------------------
# 5. 統一診斷儀表板繪圖函式
# ---------------------------------------------------------------------------
def build_diagnostic_figure(diag: dict, benchmarks: dict, fig: Figure | None = None):
    if fig is None:
        fig = plt.figure(figsize=(12, 8.5), dpi=200)
    fig.clear()
    T = diag["duration"]
    secs = np.arange(1, T + 1)
    raw_np = diag["raw_np"]

    fig.suptitle(
        f"Reels 33 維多模態秒級診斷與 B-Roll 排程 | 帳號: {diag['account_id']} | 影片: {diag['video_id']}\n"
        f"加權綜合分: {diag['weighted_total_score']:.1f}/100 | AI 爆款機率: {diag['good_prob']:.1f}% | "
        f"A-Roll 保留率: {diag['actual_aroll_ratio']*100:.1f}% (目標 ≥{diag['target_aroll_ratio']*100:.0f}%)",
        fontsize=11.5, fontweight="bold", y=0.98,
    )

    axes = fig.subplots(3, 1, sharex=True)
    fig.subplots_adjust(top=0.90, bottom=0.08, left=0.08, right=0.92, hspace=0.35)

    ax1 = axes[0]
    ax1.plot(secs, diag["weighted_sec_scores"], color="#1f77b4", lw=2, label="33 維逐秒綜合品質分 (0~100)")
    ax1.axhline(benchmarks["weighted_score_p50"], color="gray", ls="--", alpha=0.7, label="綜合合格基準線 (58.0)")

    # 標示所有綜合不合格（建議可考慮 B-roll 遮蓋）的秒數
    unsched_shown = False
    for sd in diag["second_by_second"]:
        if sd.suggest_broll and not sd.selected_in_schedule:
            ax1.axvspan(
                sd.second - 0.45, sd.second + 0.45,
                color="#ffe0b2", alpha=0.45,
                label="綜合不達標 (候補 B-roll)" if not unsched_shown else None,
            )
            unsched_shown = True

    # 標示最終受 A-roll 佔比約束選中的最佳 B-roll 窗口
    for idx, w in enumerate(diag.get("broll_windows", [])):
        ax1.axvspan(
            w["start_sec"] - 0.45, w["end_sec"] + 0.45,
            color="#ff7043", alpha=0.45,
            label="最佳排程 B-roll 遮蓋區間" if idx == 0 else None,
        )

    ax1.set_ylabel("綜合品質分", fontweight="bold", fontsize=9)
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(True, ls=":", alpha=0.5)

    ax2 = axes[1]
    aud_col = raw_np[:, 28] if raw_np.shape[1] > 28 else np.zeros(T)
    ax2.bar(secs, aud_col, color="#2ca02c", alpha=0.4, width=0.6, label="音訊韻律/互動能量")
    ax2_twin = ax2.twinx()
    ax2_twin.plot(secs, diag["temporal_importance"][:T], color="#9467bd", lw=2, label="Transformer 注意力權重")
    ax2.axvspan(1, min(3, T) + 0.45, color="gold", alpha=0.22, label="首 3 秒 Hook 區")
    ax2.set_ylabel("音訊能量", fontweight="bold", color="#2ca02c", fontsize=9)
    ax2_twin.set_ylabel("注意力權重", fontweight="bold", color="#9467bd", fontsize=9)
    ax2.legend(loc="upper left", fontsize=8)
    ax2_twin.legend(loc="upper right", fontsize=8)
    ax2.grid(True, ls=":", alpha=0.5)

    ax3 = axes[2]
    ax3.plot(secs, raw_np[:, 2], color="#d62728", lw=1.8, label="面部 RMS 對比")
    ax3.axhline(benchmarks["face_rms_p70"], color="#d62728", ls="--", alpha=0.65, label="RMS 警戒線")
    ax3.set_ylabel("RMS 對比", fontweight="bold", color="#d62728", fontsize=9)
    ax3.set_xlabel("影片秒數 (Seconds)", fontweight="bold", fontsize=9)
    ax3.legend(loc="upper right", fontsize=8)
    ax3.grid(True, ls=":", alpha=0.5)
    ax3.set_xlim(1, max(2, T))

    return fig, axes


# ---------------------------------------------------------------------------
# 6. 外部影片特徵擷取與主程序 (互動式輸入影片路徑與 A-roll 佔比)
# ---------------------------------------------------------------------------
def get_safe_cascade_classifier():
    orig_xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not orig_xml.exists():
        return None
    try:
        temp_xml = Path(tempfile.gettempdir()) / "haarcascade_frontalface_default.xml"
        if not temp_xml.exists():
            shutil.copyfile(str(orig_xml), str(temp_xml))
        clf = cv2.CascadeClassifier(str(temp_xml))
        return None if clf.empty() else clf
    except Exception:
        return None


def extract_external_33d_record(video_path: Path) -> dict:
    """從外部影片擷取 33 維特徵序列 (8 Visual + 20 ROI + 5 Audio)"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟影片檔案: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = max(3, min(int(round(total_frames / max(fps, 1.0))), 120))

    print(f"[*] 正在逐秒解析影片特徵: {video_path.name} (FPS={fps:.1f}, 時長={duration_sec}s)...")

    vis_8 = np.zeros((duration_sec, 8), dtype=np.float32)
    roi_20 = np.zeros((duration_sec, 20), dtype=np.float32)
    aud_5 = np.zeros((duration_sec, 5), dtype=np.float32)

    face_cascade = get_safe_cascade_classifier()
    prev_gray = None

    for s in range(duration_sec):
        f_idx = min(int(s * fps), max(0, total_frames - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ret, frame = cap.read()
        if not ret:
            continue
        h, w, _ = frame.shape
        ff = frame.astype(np.float32)
        B, G, R = ff[:, :, 0], ff[:, :, 1], ff[:, :, 2]

        rg = np.abs(R - G)
        yb = np.abs(0.5 * (R + G) - B)
        colorfulness = float(np.sqrt(np.std(rg) ** 2 + np.std(yb) ** 2) + 0.3 * np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        sharpness = float(np.clip(cv2.Laplacian(gray, cv2.CV_32F).var() / 500.0, 0.0, 2.0))
        saturation = float(np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 1]) / 255.0)
        global_contrast = float(np.std(gray) / 255.0)

        x1, y1, x2, y2 = int(w * 0.25), int(h * 0.20), int(w * 0.75), int(h * 0.65)
        if face_cascade is not None:
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60))
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                x1, y1, x2, y2 = fx, fy, fx + fw, fy + fh

        face_roi = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        if face_roi.size == 0:
            face_roi = frame
        face_gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
        face_rms = float(np.std(face_gray) / 255.0)

        ycrcb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        skin_warmth = float(np.mean(ycrcb[:, :, 1] - ycrcb[:, :, 2]))

        fg_mask = np.zeros((h, w), dtype=bool)
        fg_mask[int(h * 0.15):int(h * 0.85), int(w * 0.15):int(w * 0.85)] = True
        fg_l, bg_l = np.mean(gray[fg_mask]), np.mean(gray[~fg_mask])
        fg_bg_c = float(abs(fg_l - bg_l) / (fg_l + bg_l + 1e-5))

        vis_8[s] = [colorfulness, brightness, face_rms, sharpness, saturation, skin_warmth, fg_bg_c, global_contrast]

        curr_g = cv2.resize(gray[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] if face_roi.size > 0 else gray, (128, 128))
        if prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_g, None, 0.5, 2, 15, 2, 5, 1.1, 0)
            shear = np.sqrt(
                (np.gradient(flow[:, :, 0], axis=1) - np.gradient(flow[:, :, 1], axis=0)) ** 2
                + (np.gradient(flow[:, :, 0], axis=0) + np.gradient(flow[:, :, 1], axis=1)) ** 2
            )
            m_val = float(np.clip(np.mean(shear) * 0.45, 0.01, 0.45))
            dt_val = float(0.5 * np.log((1.0 + min(m_val, 0.99)) / (1.0 - min(m_val, 0.99))))
            for r_i in range(5):
                roi_20[s, r_i * 4:r_i * 4 + 2] = m_val
                roi_20[s, r_i * 4 + 2:r_i * 4 + 4] = dt_val
        prev_gray = curr_g

    cap.release()
    if duration_sec > 1:
        vis_8[0] = vis_8[1]
        roi_20[0] = roi_20[1]

    aud_5[:, 0] = 0.50
    aud_5[:, 1] = 0.20
    aud_5[:, 2] = 0.50
    aud_5[:, 3] = 0.50
    aud_5[:, 4] = 0.05

    feat_33 = np.hstack([vis_8, roi_20, aud_5]).astype(np.float32)
    return {
        "account_id": "external_test",
        "video_id": video_path.stem,
        "tier_label": 1,
        "duration": duration_sec,
        "time_series": torch.tensor(feat_33, dtype=torch.float32),
    }


def prompt_video_path() -> Path | None:
    """在執行後提示用戶輸入或拖曳影片檔案路徑，並進行防呆驗證。"""
    while True:
        raw_input = input(
            "\n👉 請輸入或拖曳要診斷的影片檔案路徑 (.mp4 / .mov)\n"
            "   (直接按 Enter 可測試資料集內置代表樣本，輸入 q 離開): "
        ).strip()

        if raw_input.lower() in {"q", "quit", "exit"}:
            return None
        if raw_input == "":
            return Path("")

        cleaned = raw_input.strip('"').strip("'").strip()
        cand = Path(cleaned)
        if cand.exists() and cand.is_file():
            return cand

        print(f"[-] 找不到指定的檔案：{cand}，請檢查路徑後重新輸入。")


def prompt_aroll_ratio(default_ratio: float = 0.65) -> float:
    """讓用戶設定全片希望保留的 A-roll 最低時間佔比（0~100%）。"""
    while True:
        raw = input(
            f"👉 請設定全片希望保持 A-roll（主講人畫面）的最低時間佔比 % (預設 {default_ratio*100:.0f}，直接按 Enter 使用預設): "
        ).strip()
        if raw == "":
            return default_ratio
        try:
            val = float(raw.rstrip("%"))
            if 0.0 <= val <= 1.0:
                return val
            if 1.0 < val <= 100.0:
                return val / 100.0
        except ValueError:
            pass
        print("[-] 請輸入 0 到 100 之間的數字（例如 65 代表保留至少 65% A-roll）。")


def main():
    print("=" * 88)
    print("【Reels 33 維多模態秒級診斷與 B-Roll 排程工具】")
    print(f"[*] 分類總表參考: {DEFAULT_CLASS_JSON}")
    print(f"[*] 影片目錄參考: {R_DIR}")
    print("=" * 88)

    if not DATASET_PATH.exists() or not MODEL_PATH.exists() or not STATS_PATH.exists():
        print("[-] 缺少必要的資料集、權重或正規化檔案，請先執行訓練流程。")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = torch.load(DATASET_PATH, weights_only=False)
    with open(STATS_PATH, "r", encoding="utf-8") as f:
        stats = json.load(f)

    norm_mean = torch.tensor(stats["mean"], dtype=torch.float32)
    norm_std = torch.tensor(stats["std"], dtype=torch.float32)
    vis_dim = int(stats.get("vis_dim", 8))
    geom_dim = int(stats.get("geom_dim", 20))
    aud_dim = int(stats.get("aud_dim", 5))

    benchmarks = compute_good_baseline_33d(dataset)
    advisor = ReelsPrescriptiveAdvisor(
        feature_names=ALL_33_COLS,
        importance_weights=np.abs(ALL_33_WEIGHTS),
        good_mean=benchmarks["good_mean"],
        good_std=benchmarks["good_std"],
        direction_signs=np.sign(ALL_33_WEIGHTS),
        feat_z_threshold=-1.0,
        comp_z_threshold=-0.35,
    )

    model = UnifiedReelsDiagnosticTransformer(
        vis_dim=vis_dim, geom_dim=geom_dim, aud_dim=aud_dim
    ).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    # 支援命令列傳入：<video_path> [aroll_ratio_pct]
    if len(sys.argv) > 1 and sys.argv[1].strip():
        chosen = Path(sys.argv[1].strip('"').strip("'").strip())
        if not chosen.exists() or not chosen.is_file():
            print(f"[-] 命令列指定的影片不存在: {chosen}")
            chosen = prompt_video_path()
    else:
        chosen = prompt_video_path()

    if chosen is None:
        print("[*] 已取消診斷並離開。")
        return

    if len(sys.argv) > 2 and sys.argv[2].strip():
        raw_r = float(sys.argv[2].strip().rstrip("%"))
        target_aroll_ratio = raw_r / 100.0 if raw_r > 1.0 else raw_r
    else:
        target_aroll_ratio = prompt_aroll_ratio(default_ratio=0.65)

    if str(chosen) != "" and chosen.exists():
        records_to_diag = [extract_external_33d_record(chosen)]
    else:
        print("[*] 未指定外部影片，改用資料集代表樣本進行示範診斷...")
        sample_indices = [0, len(dataset) // 2, max(0, len(dataset) - 1)]
        records_to_diag = [dataset[i] for i in sample_indices if i < len(dataset)]

    for rec in records_to_diag:
        diag = diagnose_single_video_33d(
            rec, model, norm_mean, norm_std, advisor, device, target_aroll_ratio=target_aroll_ratio
        )
        print("\n" + "-" * 88)
        print(f"🎬 影片: [{diag['account_id']}] {diag['video_id']} ({diag['duration']}s)")
        print(
            f"📊 33 維加權綜合得分: {diag['weighted_total_score']:.1f}/100 | "
            f"AI 爆款機率: {diag['good_prob']:.1f}% | 預測: {diag['pred_tier']} | "
            f"A-Roll 保留率: {diag['actual_aroll_ratio']*100:.1f}%"
        )
        for i, adv in enumerate(diag["advice_list"], 1):
            print(f"  {i}. {adv}")

        out_png = REPORT_DIR / f"diagnosis_33d_{diag['account_id']}_{diag['video_id']}.png"
        fig, _ = build_diagnostic_figure(diag, benchmarks)
        fig.savefig(out_png, bbox_inches="tight")
        plt.close(fig)
        print(f"📈 診斷圖表已儲存: {out_png}")


if __name__ == "__main__":
    main()