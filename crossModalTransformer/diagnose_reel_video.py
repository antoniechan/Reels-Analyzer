#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reels 33-Dim Multimodal Second-Level Diagnostic & Constrained B-Roll Scheduler
------------------------------------------------------------------------------
Aligned with `train_transformer_all_features.py` (`ReelsDiagnosticTransformer`):
1. Extracts second-level 33-dim multimodal trajectories (8 Visual + 20 Quasi-Conformal ROI + 5 Audio/Semantic).
2. Loads `best_reels_transformer.pth` and `transformer_norm_stats.json` from `transformer_engine_all_features`.
3. Computes GOOD-tier standardized z-scores z_j(t), composite frame quality S(t), and deficiency diagnostics.
4. Solves constrained B-Roll cutaway scheduling via Dynamic Programming (given A-roll retention ratio rho_A).
5. Exports diagnostic JSON report + visual timeline chart.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.io import wavfile
from scipy.signal import butter, sosfilt, stft

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from config import TRANSFORMER_DIR, VIDEO_PROC_DIR, AUDIO_PROC_DIR, HF_MODELS_DIR, MODEL_FILE_NAME
except ImportError:
    TRANSFORMER_DIR = CURRENT_DIR
    VIDEO_PROC_DIR = PROJECT_ROOT / "videoProcessing"
    AUDIO_PROC_DIR = PROJECT_ROOT / "audioProcessing"
    HF_MODELS_DIR = PROJECT_ROOT / "hf_models"
    MODEL_FILE_NAME = VIDEO_PROC_DIR / "face_landmarker.task"

try:
    from crossModalTransformer.concat_edit_guide import build_concat_edit_guide, probe_video_metadata
except ImportError:
    try:
        from concat_edit_guide import build_concat_edit_guide, probe_video_metadata
    except ImportError:
        build_concat_edit_guide = None
        probe_video_metadata = None

ENGINE_DIR = Path(TRANSFORMER_DIR) / "transformer_engine_all_features"
if not ENGINE_DIR.exists() and (CURRENT_DIR / "transformer_engine_all_features").exists():
    ENGINE_DIR = CURRENT_DIR / "transformer_engine_all_features"

MODEL_PATH = ENGINE_DIR / "best_reels_transformer.pth"
STATS_PATH = ENGINE_DIR / "transformer_norm_stats.json"
GOOD_BASELINE_PATH = ENGINE_DIR / "good_tier_baseline.json"
DATASET_PATH = ENGINE_DIR / "transformer_multimodal_dataset_all_features.pt"

ENHANCED_DIR = Path(TRANSFORMER_DIR) / "semantic_v2_experiments"
if not ENHANCED_DIR.exists() and (CURRENT_DIR / "semantic_v2_experiments").exists():
    ENHANCED_DIR = CURRENT_DIR / "semantic_v2_experiments"

ENHANCED_MODEL_PATH = ENHANCED_DIR / "best_enhanced_3class.pth"
ENHANCED_STATS_PATH = ENHANCED_DIR / "norm_stats_enhanced_3class.json"

_SEMANTIC_V2_RUNTIME = {}

FACE_MODEL_PATH = Path(MODEL_FILE_NAME)
FACE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"


def configure_cjk_matplotlib_font():
    """註冊 Linux/Colab 常見 Noto CJK 字型並設定 Matplotlib 繁體中文字型清單。"""
    from matplotlib import font_manager

    candidate_paths = [
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"),
    ]
    for font_path in candidate_paths:
        if font_path.exists():
            try:
                font_manager.fontManager.addfont(str(font_path))
            except Exception:
                pass

    plt.rcParams["font.sans-serif"] = [
        "Microsoft JhengHei",
        "Noto Sans CJK TC",
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "PingFang TC",
        "WenQuanYi Zen Hei",
        "SimHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False

TIER_NAMES = ["BAD (Bottom 25%)", "NEUTRAL (Middle 50%)", "GOOD (Top 25%)"]

# Index-aligned 33-feature metadata (0..32) — never expose raw feature codes in UI/reports
FEATURE_SPECS = [
    # 0..7: Macroscopic Visual (8 dims)
    {
        "label": "畫面色彩豐富度",
        "modality": "視覺光影",
        "unit": "色彩指標",
        "issue": "畫面色彩過於單調",
        "tip": "增加畫面色彩層次，例如在背景或服裝加入適度暖色或對比色點綴。",
    },
    {
        "label": "畫面整體亮度",
        "modality": "視覺光影",
        "unit": "亮度 (0-255)",
        "issue": "畫面整體亮度偏暗（曝光不足）",
        "tip": "提高主光亮度或拉高曝光補償，確保主體畫面明亮清晰。",
    },
    {
        "label": "臉部光影對比度",
        "modality": "視覺光影",
        "unit": "RMS 對比",
        "issue": "臉部光影陰影過硬",
        "tip": "使用柔光罩或反光板補光，軟化臉部單側生硬陰影。",
    },
    {
        "label": "畫面清晰度與銳利度",
        "modality": "視覺光影",
        "unit": "清晰度",
        "issue": "畫面清晰度／對焦銳利度不足",
        "tip": "確認鏡頭準焦於眼部並清潔鏡片，後製可適度加強銳利度。",
    },
    {
        "label": "整體色彩飽和度",
        "modality": "視覺光影",
        "unit": "飽和度",
        "issue": "畫面色彩飽和度偏低（偏灰白）",
        "tip": "適度提升自然飽和度（Vibrance），避免畫面顯得灰暗平淡。",
    },
    {
        "label": "膚色暖度與氣色",
        "modality": "視覺光影",
        "unit": "Cr-Cb 暖度",
        "issue": "臉部氣色／色溫偏冷",
        "tip": "微調白平衡至較溫潤的色溫（約 3200K–4500K），讓膚色呈現健康紅潤感。",
    },
    {
        "label": "人物與背景亮度分離度",
        "modality": "視覺光影",
        "unit": "前背景反差",
        "issue": "講者與背景明暗分離度不足",
        "tip": "壓暗背景或增加輪廓光（Rim Light）／淺景深，讓人物更立體突出。",
    },
    {
        "label": "全畫面整體對比度",
        "modality": "視覺光影",
        "unit": "標準差對比",
        "issue": "全畫面動態對比不足（偏扁平）",
        "tip": "微調對比度或套用輕微 S-Curve，增強整體視覺立體感。",
    },
    # 8..11: Brow & Forehead QC (4 dims)
    {
        "label": "眉額區平均微表情強度",
        "modality": "臉部微表情",
        "unit": "平均 |μ|",
        "issue": "眉額表情幅度偏低（語氣視覺張力較平）",
        "tip": "講到重點轉折或疑問句時，適度加入挑眉與額肌連動表情。",
    },
    {
        "label": "眉額區峰值表情張力",
        "modality": "臉部微表情",
        "unit": "P90 |μ|",
        "issue": "眉額區缺乏關鍵時刻的表情重音",
        "tip": "在核心結論處做出明顯的眉眼強調動作，強化畫面說服力。",
    },
    {
        "label": "眉額區平均動態速度",
        "modality": "臉部微表情",
        "unit": "平均 dT",
        "issue": "眉額區動態變化過於僵硬",
        "tip": "說話時讓眉毛隨語氣自然起伏，避免額頭長時間完全靜止。",
    },
    {
        "label": "眉額區峰值動態活力",
        "modality": "臉部微表情",
        "unit": "P90 dT",
        "issue": "眉額區缺乏瞬間爆發的表情節奏",
        "tip": "配合反問或驚訝語句加快眉眼動作轉換，提升前段留存感。",
    },
    # 12..15: Eyes & Duchenne QC (4 dims)
    {
        "label": "眼周平均微笑形變",
        "modality": "臉部微表情",
        "unit": "平均 |μ|",
        "issue": "眼周神態偏平淡、親和力不足",
        "tip": "保持眼神聚焦鏡頭並帶入自然微笑（眼輪匝肌帶動），拉近觀眾距離。",
    },
    {
        "label": "眼周峰值微笑張力",
        "modality": "臉部微表情",
        "unit": "P90 |μ|",
        "issue": "眼周缺乏真誠微笑或神態張力峰值",
        "tip": "適度加入真誠微笑或眼神放大強調；若語氣需嚴肅敘事可考慮穿插 B-Roll。",
    },
    {
        "label": "眼周平均眼神動態",
        "modality": "臉部微表情",
        "unit": "平均 dT",
        "issue": "眼周動態變化偏弱（眼神略顯呆滯）",
        "tip": "增加自然的眨眼節奏與視線微動，提升對鏡口播的互動感。",
    },
    {
        "label": "眼周峰值眼神活力",
        "modality": "臉部微表情",
        "unit": "P90 dT",
        "issue": "眼周缺乏即時情緒反應峰值",
        "tip": "在金句或舉例處透過眼神神情變化強化情感傳達。",
    },
    # 16..19: Nasolabial Shear QC (4 dims)
    {
        "label": "面中與鼻唇溝平均形變",
        "modality": "臉部微表情",
        "unit": "平均 |μ|",
        "issue": "面中表情牽動幅度偏小",
        "tip": "提升說話時的表情豐富度與蘋果肌帶動，避免中臉僵硬。",
    },
    {
        "label": "面中與鼻唇溝峰值張力",
        "modality": "臉部微表情",
        "unit": "P90 |μ|",
        "issue": "面中部位缺乏表情張力峰值",
        "tip": "於重點字句加強咬字與面中表情張力，讓神情更生動。",
    },
    {
        "label": "面中與鼻唇溝平均動態",
        "modality": "臉部微表情",
        "unit": "平均 dT",
        "issue": "面中微表情動態過少",
        "tip": "增加微笑或生動講解時的面頰牽動，提升自然感。",
    },
    {
        "label": "面中與鼻唇溝峰值動態",
        "modality": "臉部微表情",
        "unit": "P90 dT",
        "issue": "面中瞬時表情變化偏弱",
        "tip": "在語氣轉折處搭配更鮮明的表情切換，維持視覺新鮮感。",
    },
    # 20..23: Mouth & Zygomaticus QC (4 dims)
    {
        "label": "口周與嘴角平均形變",
        "modality": "臉部微表情",
        "unit": "平均 |μ|",
        "issue": "口型開合與嘴角張力偏弱",
        "tip": "說話咬字再清晰飽滿一些，嘴角適度上揚以增強感染力。",
    },
    {
        "label": "口周與嘴角峰值張力",
        "modality": "臉部微表情",
        "unit": "P90 |μ|",
        "issue": "口周與嘴角缺乏重點表達幅度",
        "tip": "在關鍵動詞與結論字詞加大口型張合，強化節奏表現。",
    },
    {
        "label": "口周與嘴角平均動態",
        "modality": "臉部微表情",
        "unit": "平均 dT",
        "issue": "口部動作速率偏平緩",
        "tip": "提高口播語調與唇部動作清晰度，避免含糊平直的讀稿感。",
    },
    {
        "label": "口周與嘴角峰值動態",
        "modality": "臉部微表情",
        "unit": "P90 dT",
        "issue": "口部動態缺乏抑揚爆發點",
        "tip": "在語氣重音處明確做出唇部發力與停頓，增加視聽同步感。",
    },
    # 24..27: Global Face QC (4 dims)
    {
        "label": "全臉平均微表情強度",
        "modality": "臉部微表情",
        "unit": "平均 |μ|",
        "issue": "整體臉部微表情偏少（顯得略僵硬）",
        "tip": "放鬆臉部肌肉並適度加入自然表情與點頭，避免單調站樁口播。",
    },
    {
        "label": "全臉峰值微表情張力",
        "modality": "臉部微表情",
        "unit": "P90 |μ|",
        "issue": "全臉缺乏高張力的表情亮點",
        "tip": "在重要觀點處結合表情變化與手勢動作，或切入 B-Roll 輔助說明。",
    },
    {
        "label": "全臉平均動態幅度",
        "modality": "臉部微表情",
        "unit": "平均 dT",
        "issue": "整體臉部動態過靜（疑似長時間靜態畫面）",
        "tip": "增加自然頭部微幅擺動、手勢互動，或適時插入 B-Roll 打破單調感。",
    },
    {
        "label": "全臉峰值動態活力",
        "modality": "臉部微表情",
        "unit": "P90 dT",
        "issue": "全臉缺乏瞬時表情切換活力",
        "tip": "透過氣口剪輯（Jump Cut）或表情變化節奏提升畫面動態活力。",
    },
    # 28..32: Acoustic & Semantic (5 dims)
    {
        "label": "整體語音韻律能量",
        "modality": "聲學與語意",
        "unit": "韻律能量",
        "issue": "整體語音韻律能量偏低（中氣或響度不足）",
        "tip": "拉高說話音量與語氣精神度，或於後製適當提升人聲響度（LUFS）與清晰度。",
    },
    {
        "label": "語調重音與抑揚頓挫",
        "modality": "聲學與語意",
        "unit": "顯著性脈衝",
        "issue": "缺乏聲學重音與抑揚頓挫",
        "tip": "在關鍵詞加強語氣重音與音高起伏，必要時搭配重點提示音效（SFX）。",
    },
    {
        "label": "單位時間資訊密度（認知負荷）",
        "modality": "聲學與語意",
        "unit": "資訊密度",
        "issue": "單位時間資訊密度過高（易造成認知負荷）",
        "tip": "此段口播資訊過密且缺乏視覺輔助，建議插入 B-Roll 圖卡或放慢節奏幫助吸收。",
    },
    {
        "label": "前5秒開場資訊鉤子",
        "modality": "聲學與語意",
        "unit": "開場鉤子強度",
        "issue": "前 5 秒開場鉤子資訊強度不足",
        "tip": "強化前 5 秒的痛點提問、反直覺結論或明確價值主張，迅速抓住注意力。",
    },
    {
        "label": "語速與節奏穩定度",
        "modality": "聲學與語意",
        "unit": "節奏波動度",
        "issue": "全片語速節奏波動過大（過於跳躍或急促）",
        "tip": "整理氣口剪輯節奏，減少過長的空白停頓與突然搶拍，保持流暢推進感。",
    },
]


def get_feature_spec(idx: int) -> dict:
    """根據特徵索引取得繁體中文顯示名稱、模態、單位與修改建議（不顯示內部代號）。"""
    if 0 <= idx < len(FEATURE_SPECS):
        return FEATURE_SPECS[idx]
    return {
        "label": f"第 {idx + 1} 項綜合指標",
        "modality": "綜合特徵",
        "unit": "數值",
        "issue": "指標表現偏離優質影片基準",
        "tip": "建議參照優質口播基準調整此段畫面或語音表現。",
    }


DEFAULT_FEATURE_NAMES = [spec["label"] for spec in FEATURE_SPECS]

# Polarity alignment (+1 = higher is better, -1 = lower is better)
FEATURE_POLARITY = np.array([
    +1, +1, -1, +1, +1, +1, +1, +1,
    # Visual: lower harsh facial shadow contrast (-1), higher skin warmth/separation (+1)
    +1, +1, +1, +1,  # Brow QC
    +1, +1, +1, +1,  # Eye QC
    +1, +1, +1, +1,  # Nasolabial QC
    +1, +1, +1, +1,  # Mouth QC
    +1, +1, +1, +1,  # Global QC
    +1, +1, -1, +1, -1,
    # Audio/Sem: moderate semantic density (-1 penalty on overload), strong 5s hook (+1), lower erratic pacing (-1)
], dtype=np.float32)

# Modality weights summing to 1.0 (0.32 Visual + 0.36 Facial QC + 0.32 Audio/Semantic)
FEATURE_WEIGHTS = np.array(
    [0.32 / 8.0] * 8 + [0.36 / 20.0] * 20 + [0.32 / 5.0] * 5,
    dtype=np.float32,
)


# ==============================================================================
# 1. Transformer Architecture (Exact Match with train_transformer_all_features.py)
# ==============================================================================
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
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len]


class DiagnosticTransformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1):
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
        src = src + self.dropout1(attn_out)
        src = self.norm1(src)

        ff_out = self.linear2(self.dropout(F.gelu(self.linear1(src))))
        src = src + self.dropout2(ff_out)
        src = self.norm2(src)
        return src, attn_weights


class ReelsDiagnosticTransformer(nn.Module):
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
            dropout: float = 0.15,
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

        self.layers = nn.ModuleList([
            DiagnosticTransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])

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

        h_fused = self.fusion(torch.cat([h_vis, h_geom, h_aud], dim=-1))
        h_fused = self.norm_input(h_fused)
        h_tokens = self.pos_encoder(h_fused)

        last_attn_weights = None
        hidden = h_tokens
        for layer in self.layers:
            hidden, last_attn_weights = layer(hidden, src_key_padding_mask=mask)

        frame_risks = self.frame_diagnostic_head(hidden).squeeze(-1)

        if mask is not None:
            valid_mask = (~mask).unsqueeze(-1).float()
            pooled = (hidden * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1.0)
        else:
            pooled = hidden.mean(dim=1)

        logits = self.classifier(pooled)
        return logits, frame_risks, last_attn_weights


# ==============================================================================
# 2. Second-Level 33-Dim Multimodal Feature Extractor
# ==============================================================================
def ensure_face_model(model_path: Path):
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if not model_path.exists():
        print(f"[*] 正在下載 MediaPipe FaceLandmarker 模型至 {model_path} ...")
        urllib.request.urlretrieve(FACE_MODEL_URL, str(model_path))


def compute_beltrami_and_teichmuller(ref_pts_2d: np.ndarray, cur_pts_2d: np.ndarray, triangles: np.ndarray):
    """計算三角網格面片的 Beltrami 係數模長 |mu| 與 Teichmuller 畸變 d_T"""
    eps = 1e-8
    p1, p2, p3 = ref_pts_2d[triangles[:, 0]], ref_pts_2d[triangles[:, 1]], ref_pts_2d[triangles[:, 2]]
    q1, q2, q3 = cur_pts_2d[triangles[:, 0]], cur_pts_2d[triangles[:, 1]], cur_pts_2d[triangles[:, 2]]

    u1, v1 = p2[:, 0] - p1[:, 0], p2[:, 1] - p1[:, 1]
    u2, v2 = p3[:, 0] - p1[:, 0], p3[:, 1] - p1[:, 1]
    det = u1 * v2 - u2 * v1
    valid = np.abs(det) > eps

    du1, dv1 = q2[:, 0] - q1[:, 0], q2[:, 1] - q1[:, 1]
    du2, dv2 = q3[:, 0] - q1[:, 0], q3[:, 1] - q1[:, 1]

    inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)
    fx_x = (du1 * v2 - du2 * v1) * inv_det
    fx_y = (-du1 * u2 + du2 * u1) * inv_det
    fy_x = (dv1 * v2 - dv2 * v1) * inv_det
    fy_y = (-dv1 * u2 + dv2 * u1) * inv_det

    # Wirtinger derivatives: df/dz = 0.5*(fx_x + fy_y + i*(fy_x - fx_y))
    # df/dz_bar = 0.5*(fx_x - fy_y + i*(fy_x + fx_y))
    dz_re = 0.5 * (fx_x + fy_y)
    dz_im = 0.5 * (fy_x - fx_y)
    dzb_re = 0.5 * (fx_x - fy_y)
    dzb_im = 0.5 * (fy_x + fx_y)

    dz_mag = np.sqrt(dz_re ** 2 + dz_im ** 2) + eps
    dzb_mag = np.sqrt(dzb_re ** 2 + dzb_im ** 2)
    mu_mag = np.clip(dzb_mag / dz_mag, 0.0, 0.999)
    mu_mag = np.where(valid, mu_mag, 0.0)
    d_t = np.arctanh(mu_mag)
    return mu_mag, d_t


def align_landmarks_procrustes(pts: np.ndarray, ref_pts: np.ndarray, rigid_indices: np.ndarray) -> np.ndarray:
    """使用顱骨剛性錨點進行 Orthogonal Procrustes / SVD 對齊"""
    src = pts[rigid_indices]
    dst = ref_pts[rigid_indices]
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean

    norm_src = np.linalg.norm(src_c)
    norm_dst = np.linalg.norm(dst_c)
    if norm_src < 1e-8 or norm_dst < 1e-8:
        return pts

    H = (src_c / norm_src).T @ (dst_c / norm_dst)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    scale = norm_dst / norm_src
    aligned = scale * ((pts - src_mean) @ R.T) + dst_mean
    return aligned


def extract_visual_and_qc_features(
    video_path: Path,
    max_sec: int = 120,
    face_model_path: Path = FACE_MODEL_PATH,
):
    """提取每秒 8 維 Macroscopic Visual + 20 維 Quasi-Conformal Facial Kinematics"""
    face_model_path = Path(face_model_path)
    ensure_face_model(face_model_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟影片檔案: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_sec = min(max_sec, max(1, int(total_frames // fps)))

    base_options = mp_python.BaseOptions(model_asset_path=str(face_model_path))
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
    )

    vis_series = np.zeros((total_sec, 8), dtype=np.float32)
    qc_series = np.zeros((total_sec, 20), dtype=np.float32)
    face_valid_mask = np.zeros(total_sec, dtype=bool)

    # 剛性顱骨錨點 (鼻樑、眉骨上緣、太陽穴)
    rigid_indices = np.array([1, 4, 6, 168, 197, 195, 5, 33, 263, 133, 362, 127, 356], dtype=np.int32)

    ref_landmarks = None
    triangles = None
    roi_tri_masks = None

    with mp_vision.FaceLandmarker.create_from_options(options) as landmarker:
        for sec in range(total_sec):
            # 每秒取樣最多 6 幀兼顧精度與速度
            sample_offsets = np.linspace(0, max(0, int(fps) - 1), num=min(6, max(1, int(fps))), dtype=int)
            vis_frames = []
            mu_roi_frames = {r: [] for r in range(5)}
            dt_roi_frames = {r: [] for r in range(5)}

            for off in sample_offsets:
                f_idx = min(total_frames - 1, int(round(sec * fps)) + int(off))
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ret, frame = cap.read()
                if not ret:
                    continue

                h, w = frame.shape[:2]
                b, g, r = cv2.split(frame.astype(np.float32))
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
                ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb).astype(np.float32)

                rg = r - g
                yb = 0.5 * (r + g) - b
                c_color = float(np.sqrt(np.var(rg) + np.var(yb)) + 0.3 * np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2))
                l_lum = float(np.mean(gray))
                lap = cv2.Laplacian(gray, cv2.CV_32F)
                s_sharp = float(np.clip(np.var(lap) / 500.0, 0.0, 2.0))
                s_sat = float(np.mean(hsv[:, :, 1]) / 255.0)
                c_glob = float(np.std(gray) / 255.0)

                # 中央前景遮罩近似
                fg_mask = np.zeros((h, w), dtype=bool)
                fg_mask[int(h * 0.15):int(h * 0.85), int(w * 0.2):int(w * 0.8)] = True

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                det = landmarker.detect(mp_img)

                if det.face_landmarks:
                    face_valid_mask[sec] = True
                    lms = det.face_landmarks[0][:468]
                    pts_3d = np.array([[lm.x * w, lm.y * h, lm.z * w] for lm in lms], dtype=np.float32)
                    pts_2d = pts_3d[:, :2]

                    x1, y1 = max(0, int(pts_2d[:, 0].min())), max(0, int(pts_2d[:, 1].min()))
                    x2, y2 = min(w, int(pts_2d[:, 0].max())), min(h, int(pts_2d[:, 1].max()))
                    if x2 > x1 and y2 > y1:
                        face_gray = gray[y1:y2, x1:x2]
                        sigma_face = float(np.std(face_gray) / 255.0)
                        w_skin = float(np.mean(ycrcb[y1:y2, x1:x2, 1] - ycrcb[y1:y2, x1:x2, 2]))
                        fg_mask[y1:y2, x1:x2] = True
                    else:
                        sigma_face = c_glob
                        w_skin = float(np.mean(ycrcb[:, :, 1] - ycrcb[:, :, 2]))

                    if ref_landmarks is None:
                        ref_landmarks = pts_3d.copy()
                        # 使用 Delaunay 建立三角網格並按垂直相對高度劃分 5 個解剖區域
                        rect = (0, 0, w, h)
                        subdiv = cv2.Subdiv2D(rect)
                        pt_to_idx = {}
                        for idx_p, (px, py) in enumerate(pts_2d):
                            ix, iy = int(np.clip(px, 1, w - 2)), int(np.clip(py, 1, h - 2))
                            subdiv.insert((ix, iy))
                            pt_to_idx[(ix, iy)] = idx_p
                        tri_list = []
                        for t in subdiv.getTriangleList():
                            p_a = (int(round(t[0])), int(round(t[1])))
                            p_b = (int(round(t[2])), int(round(t[3])))
                            p_c = (int(round(t[4])), int(round(t[5])))
                            if p_a in pt_to_idx and p_b in pt_to_idx and p_c in pt_to_idx:
                                tri_list.append([pt_to_idx[p_a], pt_to_idx[p_b], pt_to_idx[p_c]])
                        triangles = np.array(tri_list, dtype=np.int32) if tri_list else np.zeros((0, 3), dtype=np.int32)

                        if len(triangles) > 0:
                            centroids = ref_landmarks[triangles].mean(axis=1)
                            y_min_r, y_max_r = ref_landmarks[:, 1].min(), ref_landmarks[:, 1].max()
                            y_norm = (centroids[:, 1] - y_min_r) / max(1e-5, y_max_r - y_min_r)
                            roi_tri_masks = [
                                y_norm < 0.30,  # 0: Brow / Forehead
                                (y_norm >= 0.30) & (y_norm < 0.48),  # 1: Periorbital Eyes
                                (y_norm >= 0.48) & (y_norm < 0.68),  # 2: Nasolabial Fold
                                y_norm >= 0.68,  # 3: Mouth / Zygomaticus
                                np.ones(len(triangles), dtype=bool),  # 4: Global Face
                            ]

                    if triangles is not None and len(triangles) > 0 and roi_tri_masks is not None:
                        aligned_3d = align_landmarks_procrustes(pts_3d, ref_landmarks, rigid_indices)
                        mu_mag, d_t = compute_beltrami_and_teichmuller(ref_landmarks[:, :2], aligned_3d[:, :2],
                                                                       triangles)
                        for r_idx in range(5):
                            m_mask = roi_tri_masks[r_idx]
                            if np.any(m_mask):
                                mu_roi_frames[r_idx].append(float(np.mean(mu_mag[m_mask])))
                                dt_roi_frames[r_idx].append(float(np.mean(d_t[m_mask])))
                else:
                    sigma_face = c_glob
                    w_skin = float(np.mean(ycrcb[:, :, 1] - ycrcb[:, :, 2]))

                y_fg = float(np.mean(gray[fg_mask]))
                y_bg = float(np.mean(gray[~fg_mask])) if np.any(~fg_mask) else y_fg
                c_fg = abs(y_fg - y_bg) / (y_fg + y_bg + 1e-5)

                vis_frames.append([c_color, l_lum, sigma_face, s_sharp, s_sat, w_skin, c_fg, c_glob])

            if vis_frames:
                vis_series[sec] = np.mean(vis_frames, axis=0)

            for r_idx in range(5):
                if mu_roi_frames[r_idx]:
                    mu_arr = np.array(mu_roi_frames[r_idx], dtype=np.float32)
                    dt_arr = np.array(dt_roi_frames[r_idx], dtype=np.float32)
                    qc_series[sec, r_idx * 4 + 0] = float(np.mean(mu_arr))
                    qc_series[sec, r_idx * 4 + 1] = float(np.percentile(mu_arr, 90))
                    qc_series[sec, r_idx * 4 + 2] = float(np.mean(dt_arr))
                    qc_series[sec, r_idx * 4 + 3] = float(np.percentile(dt_arr, 90))

    cap.release()
    return vis_series, qc_series, face_valid_mask


def extract_audio_and_semantic_features(video_path: Path, total_sec: int):
    """提取每秒 5 維 Acoustic & Spoken Content 特徵 (Channels 28..32)"""
    aud_series = np.zeros((total_sec, 5), dtype=np.float32)
    tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_wav_path = tmp_wav.name
    tmp_wav.close()

    try:
        cmd = [
            "ffmpeg", "-y", "-i", str(video_path),
            "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", tmp_wav_path,
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        sr, data = wavfile.read(tmp_wav_path)
        audio = data.astype(np.float32) / 32768.0
    except Exception:
        return aud_series
    finally:
        if os.path.exists(tmp_wav_path):
            os.remove(tmp_wav_path)

    need_samples = total_sec * sr
    if len(audio) < need_samples:
        audio = np.pad(audio, (0, need_samples - len(audio)))
    else:
        audio = audio[:need_samples]

    sos_vocal = butter(4, [300.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    vocal_audio = sosfilt(sos_vocal, audio)

    f_stft, t_stft, Zxx = stft(audio, fs=sr, window="hann", nperseg=400, noverlap=240, nfft=512)
    power_spec = np.abs(Zxx) ** 2
    pitch_mask = (f_stft >= 85.0) & (f_stft <= 500.0)
    f_band = f_stft[pitch_mask][:, None]
    p_band = power_spec[pitch_mask, :] + 1e-10
    pitch_centroid = np.sum(f_band * p_band, axis=0) / np.sum(p_band, axis=0)
    mean_f0 = float(np.mean(pitch_centroid)) + 1e-5

    # 頻譜變化率作為語義/資訊流節奏近似 (若無外部 ASR 字幕時保證端到端離線可用)
    log_spec = np.log1p(power_spec)
    spec_centroid = log_spec.mean(axis=1, keepdims=True)
    spec_norm = np.linalg.norm(log_spec, axis=0) * np.linalg.norm(spec_centroid) + 1e-8
    cos_dist = 1.0 - (log_spec.T @ spec_centroid).squeeze(-1) / spec_norm

    e_core = np.zeros(total_sec, dtype=np.float32)
    f0_exc = np.zeros(total_sec, dtype=np.float32)
    sem_int = np.zeros(total_sec, dtype=np.float32)

    for t in range(total_sec):
        seg = vocal_audio[t * sr:(t + 1) * sr]
        e_core[t] = float(np.sqrt(np.mean(seg ** 2)))
        f_mask = (t_stft >= t) & (t_stft < t + 1)
        if np.any(f_mask):
            f0_exc[t] = float(np.std(pitch_centroid[f_mask])) / mean_f0
            sem_int[t] = float(np.mean(cos_dist[f_mask]))

    e_tilde = (e_core - e_core.min()) / (e_core.max() - e_core.min() + 1e-8)
    mu_e = float(np.mean(e_core))
    sigma_e = float(np.std(e_core)) + 1e-8
    p_sal = np.maximum(0.0, (e_core - mu_e) / sigma_e) * (1.0 + f0_exc)

    # Active speech token density gating
    sem_int = sem_int * (e_tilde > 0.15).astype(np.float32)
    e_pros_mean = float(np.mean(e_tilde))
    sigma_pros = float(np.std(e_tilde))
    hook_5s = float(np.mean(sem_int[:min(5, total_sec)]))

    aud_series[:, 0] = e_pros_mean
    aud_series[:, 1] = p_sal
    aud_series[:, 2] = sem_int
    aud_series[:, 3] = hook_5s
    aud_series[:, 4] = sigma_pros
    return aud_series


def _has_valid_bge_weights(model_dir: Path) -> bool:
    if not model_dir.is_dir() or not (model_dir / "config.json").exists():
        return False
    cands = [model_dir / "pytorch_model.bin", model_dir / "model.safetensors"]
    cands.extend(model_dir.glob("*.safetensors"))
    cands.extend(model_dir.glob("pytorch_model-*.bin"))
    for wf in cands:
        try:
            resolved = wf.resolve(strict=True)
            if resolved.is_file() and resolved.stat().st_size > 1_048_576:
                return True
        except OSError:
            continue
    return False


def _discover_bge_m3_for_diagnose(allow_hf_download: bool = False) -> str:
    search_dirs = []
    hf_dir = Path(HF_MODELS_DIR)
    if hf_dir.exists():
        search_dirs.extend([hf_dir / "bge-m3", hf_dir / "BGE-M3"])
    hf_home_env = os.environ.get("HF_HOME", "").strip()
    if hf_home_env:
        hh = Path(hf_home_env)
        if hh.exists():
            search_dirs.append(hh / "bge-m3")
            snaps = hh / "hub" / "models--BAAI--bge-m3" / "snapshots"
            if snaps.exists():
                search_dirs.extend(sorted((s for s in snaps.iterdir() if s.is_dir()), reverse=True))
    cache_snaps = Path.home() / ".cache" / "huggingface" / "hub" / "models--BAAI--bge-m3" / "snapshots"
    if cache_snaps.exists():
        search_dirs.extend(sorted((s for s in cache_snaps.iterdir() if s.is_dir()), reverse=True))

    for cand in search_dirs:
        if any(part.lower() == "onnx" for part in cand.parts):
            continue
        if _has_valid_bge_weights(cand):
            return str(cand.resolve())

    if allow_hf_download:
        return "BAAI/bge-m3"
    raise FileNotFoundError(
        f"找不到本機 BGE-M3 完整權重（已檢查 {HF_MODELS_DIR}、$HF_HOME 與 ~/.cache/huggingface）。"
    )


def _get_semantic_v2_runtime(device: torch.device, allow_hf_download: bool = False):
    key = (str(device), bool(allow_hf_download))
    if key in _SEMANTIC_V2_RUNTIME:
        return _SEMANTIC_V2_RUNTIME[key]

    from audioProcessing.compute_semantics import MultilingualSemanticEncoder
    from audioProcessing.compute_dual_stream_audio_saliency import (
        LocalTranscriptTimestampAligner,
        TranscriptAcousticDualStreamModel,
    )

    dev_str = "cuda" if device.type == "cuda" else "cpu"
    bge_src = _discover_bge_m3_for_diagnose(allow_hf_download=allow_hf_download)
    bge_encoder = MultilingualSemanticEncoder(model_candidates=[bge_src], device=dev_str)
    if getattr(bge_encoder, "_use_fallback", True):
        raise RuntimeError("BGE-M3 載入失敗（退回備援向量），中止 Semantic v2 推論。")

    centroid_path = Path(AUDIO_PROC_DIR) / "semantic_corpus_centroid.npy"
    if not centroid_path.is_file():
        raise FileNotFoundError(f"找不到語意中心檔: {centroid_path}")
    centroid = np.load(centroid_path).astype(np.float32).reshape(-1)
    if centroid.shape != (1024,):
        raise RuntimeError(f"預期 1024D 語意中心，實際為 {centroid.shape}")

    dual_model = TranscriptAcousticDualStreamModel().to(device)
    dual_model.eval()
    aligner = LocalTranscriptTimestampAligner(device=dev_str)
    runtime = (bge_encoder, centroid, dual_model, aligner)
    _SEMANTIC_V2_RUNTIME[key] = runtime
    return runtime


def extract_audio_semantic_v2_bundle(
    video_path: Path,
    total_sec: int,
    device: torch.device,
    transcript_text: str = None,
    allow_hf_download: bool = False,
    verbose: bool = True,
) -> dict:
    """
    提取與訓練資料集一致的 Semantic v2 + ResNet-18 雙流音訊特徵包：
      - aud_5_zero_based (T, 5): 0-based (second - 1)，對齊 good_tier_baseline.json 供 Z-score 診斷與圖表使用
      - aud_13_model (T, 13): 對齊 prepare_transformer_dataset_semantic_v2.py 的索引慣例供 best_enhanced_3class.pth 使用
      - sem_29 (29,), sem_29_dict, num_clauses, transcript_used, semantic_v2_ok
    若缺少 ASR / BGE-M3 / centroid 環境，優雅降級至離線頻譜近似特徵並明確警示。
    """
    from crossModalTransformer.prepare_transformer_dataset_semantic_v2 import (
        AUD_13_V2_KEYS,
        SEMANTIC_29D_KEYS,
        safe_float,
    )

    fallback_aud5 = extract_audio_and_semantic_features(video_path, total_sec=total_sec)
    aud_13_fallback = np.zeros((total_sec, len(AUD_13_V2_KEYS)), dtype=np.float32)
    aud_13_fallback[:, :5] = fallback_aud5

    def _make_fallback(reason: str):
        if verbose:
            print(f"[!] Semantic v2 特徵提取降級 ({reason})，暫以離線頻譜近似特徵取代。")
        return {
            "aud_5_zero_based": fallback_aud5,
            "aud_13_model": aud_13_fallback,
            "sem_29": np.zeros(len(SEMANTIC_29D_KEYS), dtype=np.float32),
            "sem_29_dict": {},
            "num_clauses": 0.0,
            "transcript_used": transcript_text or "",
            "semantic_v2_ok": False,
        }

    # 若傳入文字檔路徑，自動讀取文字內容
    resolved_tx = None
    if transcript_text is not None and str(transcript_text).strip():
        tx_cand = Path(str(transcript_text).strip())
        if tx_cand.is_file():
            resolved_tx = tx_cand.read_text(encoding="utf-8").strip()
        else:
            resolved_tx = str(transcript_text).strip()

    try:
        from audioProcessing.compute_transcript_with_timestamps import estimate_single_video
        from audioProcessing.compute_semantics import analyze_transcript_semantics
        from audioProcessing.compute_dual_stream_audio_saliency import (
            analyze_single_audio_with_local_transcript,
        )

        bge_encoder, centroid, dual_model, aligner = _get_semantic_v2_runtime(
            device=device, allow_hf_download=allow_hf_download
        )

        with tempfile.TemporaryDirectory(prefix="diag_semv2_") as stage_str:
            stage_dir = Path(stage_str)
            stem = "diag_input"
            stage_mp3 = stage_dir / f"{stem}.mp3"
            cmd = [
                "ffmpeg", "-y", "-i", str(video_path),
                "-vn", "-acodec", "libmp3lame", "-ar", "16000", "-ac", "1", "-b:a", "64k",
                str(stage_mp3),
            ]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            if not stage_mp3.exists() or stage_mp3.stat().st_size < 200:
                return _make_fallback("音軌擷取失敗或檔案過小")

            if resolved_tx is None:
                if verbose:
                    print("[*] 正在以 SenseVoice 進行中文語音轉錄...")
                from dataProcessing.sensevoice_engine import transcribe_chinese_with_sensevoice
                resolved_tx = str(transcribe_chinese_with_sensevoice(str(stage_mp3)) or "").strip()
            if len(resolved_tx) < 2:
                return _make_fallback("語音轉錄結果為空")

            tx_body = estimate_single_video(stage_mp3, resolved_tx, sr=16000)
            tx_doc = {
                "source_json": "diagnose_reel_video",
                "record_id": video_path.stem,
                "local_audio_file": str(stage_mp3),
                **tx_body,
            }
            (stage_dir / f"{stem}_transcript.json").write_text(
                json.dumps(tx_doc, ensure_ascii=False, indent=2), encoding="utf-8"
            )

            sem_body = analyze_transcript_semantics(tx_doc, encoder=bge_encoder, corpus_centroid=centroid)
            sem_doc = {
                "source_json": "diagnose_reel_video",
                "record_id": video_path.stem,
                "audio_file": f"{stem}.mp3",
                "duration_sec": tx_doc.get("duration_sec", float(total_sec)),
                **sem_body,
            }
            (stage_dir / f"{stem}_semantic.json").write_text(
                json.dumps(sem_doc, ensure_ascii=False, indent=2), encoding="utf-8"
            )

            aud_doc = analyze_single_audio_with_local_transcript(
                audio_path=str(stage_mp3),
                transcript_record={"transcript": resolved_tx, "caption": ""},
                class_info={},
                model=dual_model,
                aligner=aligner,
                device="cuda" if device.type == "cuda" else "cpu",
            )

            sbs = aud_doc.get("second_by_second_metrics") or []
            if not sbs:
                return _make_fallback("dual_stream_audio_saliency 無逐秒輸出")

            # 0-based (second - 1) for GOOD-tier Z-score baseline compatibility
            aud_5_zb = np.zeros((total_sec, 5), dtype=np.float32)
            for idx, row in enumerate(sbs):
                s = int(round(safe_float(row.get("second", idx + 1), float(idx + 1)))) - 1
                if 0 <= s < total_sec:
                    for k_i, k_name in enumerate(AUD_13_V2_KEYS[:5]):
                        aud_5_zb[s, k_i] = safe_float(row.get(k_name, 0.0), 0.0)
            if 0 < len(sbs) < total_sec:
                last_s = min(total_sec - 1, max(0, int(round(safe_float(sbs[-1].get("second", len(sbs))))) - 1))
                if last_s < total_sec - 1:
                    aud_5_zb[last_s + 1 : total_sec] = aud_5_zb[last_s]

            # Exact prepare_transformer_dataset_semantic_v2.py alignment for train-serve parity
            aud_13_model = np.zeros((total_sec, len(AUD_13_V2_KEYS)), dtype=np.float32)
            for idx, row in enumerate(sbs):
                sec = int(round(safe_float(row.get("second", idx), float(idx))))
                if 0 <= sec < total_sec:
                    for k_i, k_name in enumerate(AUD_13_V2_KEYS):
                        aud_13_model[sec, k_i] = safe_float(row.get(k_name, 0.0), 0.0)
            if 0 < len(sbs) < total_sec:
                last_sec = min(total_sec - 1, max(0, int(round(safe_float(sbs[-1].get("second", len(sbs) - 1))))))
                if last_sec < total_sec - 1:
                    aud_13_model[last_sec + 1 : total_sec] = aud_13_model[last_sec]

            sm = aud_doc.get("summary_metrics") or {}
            sem_29_dict = sm.get("semantic_summary_features") or sem_doc.get("summary_features") or {}
            sem_29 = np.array(
                [safe_float(sem_29_dict.get(k, 0.0), 0.0) for k in SEMANTIC_29D_KEYS],
                dtype=np.float32,
            )
            num_clauses = safe_float(sem_doc.get("num_clauses", 0.0), 0.0)

            aud_5_zb = np.nan_to_num(aud_5_zb, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            aud_13_model = np.nan_to_num(aud_13_model, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            sem_29 = np.nan_to_num(sem_29, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

            if verbose:
                print(
                    f"[+] Semantic v2 + ResNet-18 提取完成 "
                    f"(句數={int(num_clauses)}, 語意密度={float(sem_29_dict.get('mean_abs_semantic_density', 0.0)):.4f}, "
                    f"聲學={float(sm.get('mean_acoustic_score', 0.0)):.4f})"
                )

            return {
                "aud_5_zero_based": aud_5_zb,
                "aud_13_model": aud_13_model,
                "sem_29": sem_29,
                "sem_29_dict": sem_29_dict,
                "num_clauses": num_clauses,
                "transcript_used": resolved_tx,
                "semantic_v2_ok": True,
            }
    except Exception as exc:
        return _make_fallback(str(exc))


# ==============================================================================
# 3. GOOD-Tier Baseline Calibration & Constrained B-Roll DP Scheduler
# ==============================================================================
def load_good_tier_baseline(
    norm_mean: np.ndarray,
    norm_std: np.ndarray,
    baseline_path: Path = GOOD_BASELINE_PATH,
    dataset_path: Path = DATASET_PATH,
):
    """載入 GOOD 級別影片的特徵基準均值與標準差；優先讀取輕量 JSON 快取，若無則回退資料集或正規化基準"""
    baseline_path = Path(baseline_path) if baseline_path is not None else None
    if baseline_path is not None and baseline_path.exists():
        try:
            with open(baseline_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            g_mean = cached.get("good_mean")
            g_std = cached.get("good_std")
            if (
                isinstance(g_mean, list)
                and isinstance(g_std, list)
                and len(g_mean) == len(norm_mean)
                and len(g_std) == len(norm_mean)
            ):
                return (
                    np.array(g_mean, dtype=np.float32),
                    np.clip(np.array(g_std, dtype=np.float32), 1e-5, None),
                )
        except Exception:
            pass

    dataset_path = Path(dataset_path) if dataset_path is not None else None
    if dataset_path is not None and dataset_path.exists():
        try:
            raw_data = torch.load(dataset_path, weights_only=False)
            good_frames = [
                r["time_series"][:120].numpy()
                for r in raw_data
                if int(r.get("tier_label", -1)) == 2 and r["time_series"].size(1) == len(norm_mean)
            ]
            if good_frames:
                stacked = np.concatenate(good_frames, axis=0)
                good_mean = stacked.mean(axis=0)
                good_std = np.clip(stacked.std(axis=0), 1e-5, None)
                return good_mean, good_std
        except Exception:
            pass
    return norm_mean.copy(), norm_std.copy()


def schedule_broll_cutaways_dp(
        gains: np.ndarray,
        rho_a: float = 0.70,
        min_len: int = 2,
        max_len: int = 5,
        min_gap: int = 3,
        hook_protect_sec: int = 2,
):
    """
    動態規劃求解受約束的最佳 B-Roll 切鏡排程：
      - 總 B-roll 時長 <= floor((1 - rho_A) * T)
      - 單段 B-roll 長度 L in [2s, 5s]
      - 相鄰 B-roll 間隔 >= 3s (確保 A-roll 重新建立連結)
      - 開場前 2 秒保護不切鏡 (s_1 > 2s)
    """
    T = len(gains)
    budget = int(math.floor((1.0 - rho_a) * T))
    if budget < min_len or T <= hook_protect_sec + min_len:
        return []

    # dp[t][b]: 考慮到時間點 t (0..T)，已使用總 B-roll 秒數 b (0..budget) 時的最大累積增益
    dp = np.full((T + 1, budget + 1), -1e9, dtype=np.float64)
    parent = {}
    dp[0, 0] = 0.0

    for t in range(T):
        for b in range(budget + 1):
            if dp[t, b] <= -1e8:
                continue
            # 選項 1: t 秒保持 A-roll
            if dp[t, b] > dp[t + 1, b]:
                dp[t + 1, b] = dp[t, b]
                parent[(t + 1, b)] = (t, b, None)

            # 選項 2: 在 t 秒插入長度為 L 的 B-roll [t, t + L)
            if t > hook_protect_sec:
                for L in range(min_len, max_len + 1):
                    end_t = t + L
                    if end_t <= T and b + L <= budget:
                        seg_gain = float(np.sum(gains[t:end_t]))
                        if seg_gain <= 0.0:
                            continue
                        next_t = min(T, end_t + min_gap) if end_t < T else T
                        cand_val = dp[t, b] + seg_gain
                        if cand_val > dp[next_t, b + L]:
                            dp[next_t, b + L] = cand_val
                            parent[(next_t, b + L)] = (t, b, (t, end_t, seg_gain))

    best_b = int(np.argmax(dp[T]))
    if dp[T, best_b] <= 0.0:
        return []

    schedule = []
    cur_t, cur_b = T, best_b
    while (cur_t, cur_b) in parent:
        prev_t, prev_b, interval = parent[(cur_t, cur_b)]
        if interval is not None:
            schedule.append(interval)
        cur_t, cur_b = prev_t, prev_b

    schedule.reverse()
    return schedule


# ==============================================================================
# 4. Multi-Feature Diagnostics, Terminal/JSON Reporting & Static Plot
# ==============================================================================
def _build_issue_dict(idx: int, z_val: float, feat_threshold: float, is_global: bool = False) -> dict:
    spec = get_feature_spec(idx)
    weight = float(FEATURE_WEIGHTS[idx]) if idx < len(FEATURE_WEIGHTS) else 1.0 / 33.0
    deficit = max(0.0, float(feat_threshold - z_val))
    return {
        "index": int(idx),
        "feature_label": spec["label"],
        "modality": spec["modality"],
        "z_score": round(float(z_val), 2),
        "priority": round(weight * max(0.01, deficit), 5),
        "issue": spec["issue"],
        "suggestion": spec["tip"],
        "is_global": bool(is_global),
    }


def build_multifeature_diagnostics(
    z_mat: np.ndarray,
    sec_scores: np.ndarray,
    schedule: list,
    threshold: float,
    feat_threshold: float = -1.0,
) -> dict:
    """
    針對每一秒與每個分段執行全維度診斷：
    - 抽出全片普遍失分（>= 85% 秒數低於門檻）的指標作為全片通用建議
    - 找出每一秒與每一分段所有低於門檻的局部（及必要時全片）特徵，不截斷只留單一瓶頸
    - 當綜合評分 S(t) < threshold 時明確標記觸發 B-Roll 切鏡建議
    """
    T, D = z_mat.shape
    fail_mask = z_mat < feat_threshold
    affected_ratios = fail_mask.mean(axis=0) if T > 0 else np.zeros(D, dtype=np.float32)

    global_issues = []
    for j in range(D):
        if affected_ratios[j] >= 0.85:
            avg_z = float(z_mat[:, j].mean())
            item = _build_issue_dict(j, avg_z, feat_threshold, is_global=True)
            item["affected_ratio"] = round(float(affected_ratios[j]), 3)
            global_issues.append(item)
    global_issues.sort(key=lambda x: x["priority"], reverse=True)
    global_indices = {item["index"] for item in global_issues}

    # 逐秒列出所有不合格特徵（含局部與全片）
    per_second_issues = []
    for t in range(T):
        sec_list = []
        for j in range(D):
            if fail_mask[t, j]:
                sec_list.append(
                    _build_issue_dict(j, float(z_mat[t, j]), feat_threshold, is_global=(j in global_indices))
                )
        sec_list.sort(key=lambda x: (x["is_global"], -x["priority"]))
        per_second_issues.append(sec_list)

    # 標記每秒所屬狀態與 DP 切鏡歸屬
    sched_map = {}
    for k, (s_k, e_k, g_k) in enumerate(schedule):
        for t in range(s_k, min(T, e_k)):
            sched_map[t] = (k, float(g_k))

    sec_states = []
    for t in range(T):
        if t in sched_map:
            k, _ = sched_map[t]
            sec_states.append(("scheduled_broll", k))
        elif sec_scores[t] < threshold:
            sec_states.append(("low_composite", -1))
        elif any(not it["is_global"] for it in per_second_issues[t]):
            sec_states.append(("feature_issue", -1))
        else:
            sec_states.append(("ok", -1))

    # 合併連續相同狀態（DP 排程區間各自保持獨立）
    raw_groups = []
    t = 0
    while t < T:
        state_key = sec_states[t]
        end_t = t + 1
        while end_t < T and sec_states[end_t] == state_key:
            end_t += 1
        if state_key[0] != "ok":
            raw_groups.append((t, end_t, state_key[0], state_key[1]))
        t = end_t

    guidance_map = {
        "scheduled_broll": "綜合評分過低 → 強烈建議插入 B-Roll 切鏡覆蓋（已納入最佳排程）",
        "low_composite": "綜合評分過低（受 A-Roll 保留比例或開場保護限制未自動切鏡）→ 建議優先修正上述項目，或視情況穿插 B-Roll",
        "feature_issue": "綜合評分尚可，暫無需強制切 B-Roll → 建議針對上述項目進行調整",
    }

    segments = []
    for s_t, e_t, state_name, sched_idx in raw_groups:
        seg_z = z_mat[s_t:e_t].mean(axis=0)
        seg_fail_ratio = fail_mask[s_t:e_t].mean(axis=0)
        seg_scores = sec_scores[s_t:e_t]

        # 收集此區段內「所有」需要修改的局部特徵（平均低於門檻，或 >= 50% 秒數失分且區段均值仍低於 -0.5）
        issues = []
        for j in range(D):
            if j in global_indices:
                continue
            if seg_z[j] < feat_threshold or (seg_fail_ratio[j] >= 0.50 and seg_z[j] < -0.5):
                issues.append(_build_issue_dict(j, float(seg_z[j]), feat_threshold, is_global=False))

        # 若綜合評分過低但個別局部特徵未達 feat_threshold，補充偏弱特徵與相關全片指標確保具體可執行
        if not issues and state_name in ("scheduled_broll", "low_composite"):
            for j in range(D):
                if j not in global_indices and seg_z[j] < -0.5:
                    issues.append(_build_issue_dict(j, float(seg_z[j]), -0.5, is_global=False))
            if not issues:
                for g_item in global_issues:
                    issues.append(dict(g_item))

        issues.sort(key=lambda x: x["priority"], reverse=True)

        avg_comp = float(np.mean(seg_scores))
        min_comp = float(np.min(seg_scores))
        broll_gain = sched_map[s_t][1] if sched_idx >= 0 and s_t in sched_map else 0.0

        segments.append({
            "start_sec": int(s_t),
            "end_sec": int(e_t),
            "duration_sec": int(e_t - s_t),
            "state": state_name,
            "avg_composite_score": round(avg_comp, 4),
            "min_composite_score": round(min_comp, 4),
            "composite_below_threshold": bool(min_comp < threshold),
            "recommend_broll": bool(state_name in ("scheduled_broll", "low_composite")),
            "in_broll_schedule": bool(state_name == "scheduled_broll"),
            "broll_gain": round(float(broll_gain), 4),
            "broll_guidance": guidance_map[state_name],
            "issues": issues,
        })

    return {
        "global_issues": global_issues,
        "segments": segments,
        "per_second_issues": per_second_issues,
    }


def print_diagnostic_summary(
    pred_label: str,
    probs: np.ndarray,
    face_valid_mask: np.ndarray,
    T: int,
    rho_a: float,
    threshold: float,
    schedule: list,
    diag_result: dict,
    model_tag: str = "",
    predicted_quality_score: float = None,
):
    print("\n" + "-" * 88)
    if model_tag:
        print(f"[判斷模型] {model_tag}")
    print(f"[預測結果] 整體品質分級: {pred_label}")
    q_str = f" | 預測綜合品質分: {predicted_quality_score:.1f}/100" if predicted_quality_score is not None else ""
    print(
        f"           分佈機率 -> Bad: {probs[0] * 100:.2f}% | Neutral: {probs[1] * 100:.2f}% | Good: {probs[2] * 100:.2f}%{q_str}"
    )
    print(f"[臉部追蹤] 有效人臉覆蓋率: {face_valid_mask.mean() * 100:.1f}% ({int(face_valid_mask.sum())}/{T} 秒)")
    print("-" * 88)

    global_issues = diag_result["global_issues"]
    if global_issues:
        print(f"【全片通用需改進項目】（共 {len(global_issues)} 項）:")
        for idx_g, g in enumerate(global_issues, 1):
            print(
                f"  {idx_g}. [{g['modality']}] {g['feature_label']} "
                f"(全片平均 Z={g['z_score']:+.2f}, 影響 {g['affected_ratio'] * 100:.0f}% 時長)"
            )
            print(f"     問題: {g['issue']}｜建議: {g['suggestion']}")
    else:
        print("【全片通用需改進項目】無全片性常駐偏低指標。")

    print("-" * 88)
    segments = diag_result["segments"]
    if segments:
        print(f"【分段多維度診斷與 B-Roll 切鏡指引】（共 {len(segments)} 個需關注區段，綜合門檻 S(t) < {threshold:.2f}）:")
        for k, seg in enumerate(segments, 1):
            tag = "★ B-Roll 排程切鏡" if seg["in_broll_schedule"] else (
                "▲ 綜合評分過低" if seg["composite_below_threshold"] else "• 局部指標待加強"
            )
            print(
                f"\n  區段 #{k} [{seg['start_sec']:02d}s - {seg['end_sec']:02d}s] "
                f"(時長 {seg['duration_sec']}s | {tag} | 綜合評分 平均={seg['avg_composite_score']:+.3f} / 最低={seg['min_composite_score']:+.3f})"
            )
            print(f"    -> 切鏡指引: {seg['broll_guidance']}")
            if seg["issues"]:
                print(f"    -> 需修改項目（共 {len(seg['issues'])} 項）:")
                for i_idx, it in enumerate(seg["issues"], 1):
                    print(
                        f"       ({i_idx}) [{it['modality']}] {it['feature_label']} (Z={it['z_score']:+.2f})："
                        f"{it['issue']} → {it['suggestion']}"
                    )
            else:
                print("    -> 此區段綜合評分偏低，建議透過 B-Roll 補充視覺資訊。")
    else:
        print("【分段多維度診斷】各秒段各項指標與綜合評分皆達優質基準！")

    print("-" * 88)
    if schedule:
        total_broll = sum(e - s for s, e, _ in schedule)
        actual_aroll = (T - total_broll) / max(1, T)
        print(
            f"[AI B-Roll 最佳排程摘要] 目標保留 A-Roll >= {rho_a * 100:.0f}% | "
            f"建議切入 {len(schedule)} 段 B-Roll（共 {total_broll}s / {T}s，實際 A-Roll {actual_aroll * 100:.1f}%）"
        )
    else:
        print(f"[AI B-Roll 最佳排程摘要] 目前無須強制排入 B-Roll 切鏡（綜合門檻 S(t) >= {threshold:.2f}）。")


def save_diagnostic_plot(
    sec_scores: np.ndarray,
    frame_risks: np.ndarray,
    schedule: list,
    pred_label: str,
    probs: np.ndarray,
    rho_a: float,
    out_png: Path,
    threshold: float,
):
    T = len(sec_scores)
    t_grid = np.arange(T)

    configure_cjk_matplotlib_font()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7.6), dpi=200, sharex=True)
    fig.patch.set_facecolor("#0f172a")

    for ax in (ax1, ax2):
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1", labelsize=9.5)
        for spine in ax.spines.values():
            spine.set_edgecolor("#334155")
        ax.grid(True, linestyle="--", alpha=0.22, color="#94a3b8")

    # Panel 1: Composite Quality Trajectory S(t) & Scheduled B-Roll Cutaways
    ax1.plot(t_grid + 0.5, sec_scores, color="#38bdf8", linewidth=2.2, label="綜合表現評分 S(t)")
    ax1.axhline(
        threshold, color="#f43f5e", linestyle="--", linewidth=1.3,
        label=f"B-Roll 觸發門檻 (S(t) = {threshold:.2f})",
    )
    ax1.fill_between(t_grid + 0.5, sec_scores, threshold, where=(sec_scores < threshold), color="#f43f5e", alpha=0.22)

    y_top = float(np.max(sec_scores)) if len(sec_scores) else 0.5
    for idx_k, (s_k, e_k, g_k) in enumerate(schedule):
        ax1.axvspan(s_k, e_k, color="#f59e0b", alpha=0.32, label="建議切入 B-Roll 區間" if idx_k == 0 else "")
        ax1.text(
            (s_k + e_k) / 2.0, y_top * 0.85, f"B-Roll\n{s_k}-{e_k}s",
            color="#fde68a", fontsize=8.5, ha="center", fontweight="bold",
        )

    ax1.set_ylabel("綜合評分 S(t)", color="#f8fafc", fontsize=10, fontweight="bold")
    ax1.set_title(
        f"影片診斷總覽：預測分級 = {pred_label}  "
        f"(Bad: {probs[0] * 100:.1f}%, Neutral: {probs[1] * 100:.1f}%, Good: {probs[2] * 100:.1f}%)  |  最低 A-Roll 保留率 = {rho_a:.2f}",
        color="#f8fafc", fontsize=11, fontweight="bold", loc="left", pad=8,
    )
    ax1.legend(loc="lower right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=9)

    # Panel 2: Transformer Frame-Level Attrition Risk Head
    ax2.bar(t_grid + 0.5, frame_risks, width=0.72, color="#10b981", alpha=0.88, label="Transformer 逐秒風險分數")
    for s_k, e_k, _ in schedule:
        ax2.axvspan(s_k, e_k, color="#f59e0b", alpha=0.20)
    ax2.set_ylabel("逐秒風險機率", color="#f8fafc", fontsize=10, fontweight="bold")
    ax2.set_xlabel("影片時間軸（秒）", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax2.set_title("多模態 Transformer 自注意力逐秒診斷風險軌跡", color="#f8fafc", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax2.set_xlim(0, T)

    plt.tight_layout(h_pad=1.6)
    plt.savefig(out_png, facecolor=fig.get_facecolor(), dpi=200)
    plt.close(fig)


# ==============================================================================
# 5. Interactive Desktop Playback & Synchronized Feature Magnitude Viewer
# ==============================================================================
class ReelsDiagnosticViewer:
    """
    互動式雙欄診斷視窗：
    - 左欄：原影片即時預覽 + 播放/暫停/重播/時間軸拉桿 + 當前秒數多維度修改提示
    - 右欄：5 大分頁（總覽、8 項視覺光影、5 區臉部微表情、5 項聲學語意、完整診斷清單），
            所有 Magnitude vs Time 圖表皆同步顯示黃色時間指針，並支援點擊圖表跳轉時間。
    """

    def __init__(
        self,
        root,
        video_path: Path,
        raw_series: np.ndarray,
        z_mat: np.ndarray,
        good_mean: np.ndarray,
        sec_scores: np.ndarray,
        frame_risks: np.ndarray,
        schedule: list,
        diag_result: dict,
        pred_label: str,
        probs: np.ndarray,
        rho_a: float,
        threshold: float,
    ):
        import tkinter as tk
        from tkinter import ttk
        from PIL import Image, ImageTk
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

        self.tk = tk
        self.ttk = ttk
        self.Image = Image
        self.ImageTk = ImageTk
        self.Figure = Figure
        self.FigureCanvasTkAgg = FigureCanvasTkAgg

        self.root = root
        self.video_path = Path(video_path)
        self.raw_series = raw_series
        self.z_mat = z_mat
        self.good_mean = good_mean
        self.sec_scores = sec_scores
        self.frame_risks = frame_risks
        self.schedule = schedule
        self.diag_result = diag_result
        self.pred_label = pred_label
        self.probs = probs
        self.rho_a = rho_a
        self.threshold = threshold

        self.T = int(raw_series.shape[0])
        self.cap = cv2.VideoCapture(str(self.video_path))
        if not self.cap.isOpened():
            raise RuntimeError(f"無法於預覽視窗開啟影片：{self.video_path}")

        fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self.fps = fps if fps > 0 and not np.isnan(fps) else 30.0
        self.total_frames = max(1, int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or int(self.T * self.fps)))
        cap_dur = self.total_frames / self.fps
        self.duration_sec = float(min(float(self.T), cap_dur)) if cap_dur > 0 else float(self.T)
        if self.duration_sec <= 0:
            self.duration_sec = float(max(1, self.T))

        self.is_playing = False
        self.current_time = 0.0
        self.last_read_frame = -1
        self.last_advice_sec = -1
        self.play_start_wall = 0.0
        self.play_start_time = 0.0
        self._after_id = None
        self._user_scrubbing = False
        self._photo_ref = None
        self._closed = False
        self.chart_tabs = {}  # tab_widget -> {canvas, fig, axes, cursors, bg}

        configure_cjk_matplotlib_font()

        self._setup_window()
        self._build_layout()
        self.seek_to(0.0, force_frame=True)

    def _setup_window(self):
        self.root.title(f"Reels 多模態診斷與特徵同步檢視器 — {self.video_path.name}")
        self.root.geometry("1320x780")
        self.root.minsize(1040, 640)
        self.root.configure(bg="#0f172a")
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        style = self.ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("Dark.TNotebook", background="#0f172a", borderwidth=0)
        style.configure(
            "Dark.TNotebook.Tab",
            background="#1e293b",
            foreground="#cbd5e1",
            padding=(12, 6),
            font=("Microsoft JhengHei", 10, "bold"),
        )
        style.map(
            "Dark.TNotebook.Tab",
            background=[("selected", "#0284c7")],
            foreground=[("selected", "#ffffff")],
        )

        self.root.bind("<space>", self._on_space_key)
        self.root.bind("<Left>", lambda _e: self._step_seconds(-1.0))
        self.root.bind("<Right>", lambda _e: self._step_seconds(1.0))
        self.root.bind("<r>", lambda _e: self.restart())
        self.root.bind("<R>", lambda _e: self.restart())
        self.root.bind("<q>", lambda _e: self.close())
        self.root.bind("<Q>", lambda _e: self.close())
        self.root.bind("<Escape>", lambda _e: self.close())

    def _build_layout(self):
        tk = self.tk
        ttk = self.ttk

        # 頂部摘要資訊列
        header = tk.Frame(self.root, bg="#1e293b", height=48, padx=14, pady=8)
        header.pack(side=tk.TOP, fill=tk.X)

        total_broll = sum(e - s for s, e, _ in self.schedule)
        broll_text = (
            f"建議切入 {len(self.schedule)} 段 B-Roll (共 {total_broll}s)"
            if self.schedule
            else "無須強制切 B-Roll"
        )
        summary_str = (
            f"影片：{self.video_path.name}   |   "
            f"分級預測：{self.pred_label}  (Good {self.probs[2] * 100:.1f}% / Neutral {self.probs[1] * 100:.1f}% / Bad {self.probs[0] * 100:.1f}%)   |   "
            f"最低 A-Roll：{self.rho_a * 100:.0f}%   |   {broll_text}"
        )
        tk.Label(
            header, text=summary_str, bg="#1e293b", fg="#f8fafc",
            font=("Microsoft JhengHei", 10, "bold"), anchor="w",
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        # 主體左右分欄
        body = tk.Frame(self.root, bg="#0f172a")
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=8)

        # 左欄：原影片播放與當前秒數診斷
        left_panel = tk.Frame(body, bg="#1e293b", width=430, padx=10, pady=10)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        left_panel.pack_propagate(False)

        self.video_box = tk.Label(left_panel, bg="#020617", width=390, height=430)
        self.video_box.pack(side=tk.TOP, fill=tk.X, pady=(0, 8))

        self.status_badge = tk.Label(
            left_panel,
            text="第 0 秒 | 綜合評分 S(0) = --",
            bg="#0f172a",
            fg="#38bdf8",
            font=("Microsoft JhengHei", 10, "bold"),
            pady=5,
            padx=8,
            anchor="w",
        )
        self.status_badge.pack(side=tk.TOP, fill=tk.X, pady=(0, 6))

        # 播放控制列
        ctrl_row = tk.Frame(left_panel, bg="#1e293b")
        ctrl_row.pack(side=tk.TOP, fill=tk.X, pady=(0, 4))

        self.play_btn = tk.Button(
            ctrl_row,
            text="▶ 播放",
            command=self.toggle_play,
            bg="#0284c7",
            fg="#ffffff",
            activebackground="#0369a1",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            font=("Microsoft JhengHei", 10, "bold"),
            width=10,
            cursor="hand2",
        )
        self.play_btn.pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(
            ctrl_row,
            text="⏮ 重播",
            command=self.restart,
            bg="#334155",
            fg="#f8fafc",
            activebackground="#475569",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            font=("Microsoft JhengHei", 10),
            width=8,
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 8))

        self.time_label = tk.Label(
            ctrl_row,
            text=f"00:00.0 / 00:{self.duration_sec:04.1f}",
            bg="#1e293b",
            fg="#cbd5e1",
            font=("Consolas", 10, "bold"),
        )
        self.time_label.pack(side=tk.RIGHT)

        self.scrubber = tk.Scale(
            left_panel,
            from_=0.0,
            to=self.duration_sec,
            resolution=0.05,
            orient=tk.HORIZONTAL,
            showvalue=False,
            takefocus=0,
            bg="#1e293b",
            fg="#f8fafc",
            troughcolor="#0f172a",
            highlightthickness=0,
            activebackground="#38bdf8",
            command=self._on_scrubber_move,
        )
        self.scrubber.pack(side=tk.TOP, fill=tk.X, pady=(0, 8))
        self.scrubber.bind("<ButtonPress-1>", self._on_scrubber_press)
        self.scrubber.bind("<ButtonRelease-1>", self._on_scrubber_release)

        # 當前秒數即時診斷建議框
        tk.Label(
            left_panel,
            text="當前秒數多維度修改提示（空白鍵播放/暫停，點擊右側圖表可跳轉）",
            bg="#1e293b",
            fg="#94a3b8",
            font=("Microsoft JhengHei", 9, "bold"),
            anchor="w",
        ).pack(side=tk.TOP, fill=tk.X, pady=(0, 4))

        advice_wrap = tk.Frame(left_panel, bg="#0f172a")
        advice_wrap.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        adv_scroll = tk.Scrollbar(advice_wrap)
        adv_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.advice_text = tk.Text(
            advice_wrap,
            wrap=tk.WORD,
            bg="#0f172a",
            fg="#e2e8f0",
            font=("Microsoft JhengHei", 10),
            relief=tk.FLAT,
            padx=8,
            pady=6,
            yscrollcommand=adv_scroll.set,
            state=tk.DISABLED,
        )
        self.advice_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        adv_scroll.config(command=self.advice_text.yview)

        # 右欄：分頁式特徵圖表與完整診斷清單
        right_panel = tk.Frame(body, bg="#0f172a")
        right_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.notebook = ttk.Notebook(right_panel, style="Dark.TNotebook")
        self.notebook.pack(fill=tk.BOTH, expand=True)
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        self._build_overview_tab()
        self._build_visual_tab()
        self._build_qc_tab()
        self._build_audio_tab()
        self._build_report_tab()

    def _style_axis(self, ax):
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#334155")
        ax.grid(True, linestyle="--", alpha=0.22, color="#94a3b8")

    def _add_broll_spans(self, ax):
        for s_k, e_k, _ in self.schedule:
            ax.axvspan(s_k, e_k, color="#f59e0b", alpha=0.20)

    def _register_chart_tab(self, tab_frame, fig, axes_list):
        canvas = self.FigureCanvasTkAgg(fig, master=tab_frame)
        widget = canvas.get_tk_widget()
        widget.pack(fill=self.tk.BOTH, expand=True)

        cursors = []
        for ax in axes_list:
            line = ax.axvline(self.current_time, color="#facc15", linewidth=1.8, animated=True, zorder=10)
            cursors.append((ax, line))

        tab_info = {
            "canvas": canvas,
            "fig": fig,
            "axes": axes_list,
            "cursors": cursors,
            "bg": None,
        }
        self.chart_tabs[str(tab_frame)] = tab_info

        def _on_draw(_event):
            try:
                tab_info["bg"] = canvas.copy_from_bbox(fig.bbox)
                for ax, line in cursors:
                    line.set_xdata([self.current_time, self.current_time])
                    ax.draw_artist(line)
                canvas.blit(fig.bbox)
            except Exception:
                tab_info["bg"] = None

        def _on_click(event):
            if event.inaxes is not None and event.xdata is not None:
                target_t = float(np.clip(event.xdata, 0.0, self.duration_sec))
                self.seek_to(target_t, force_frame=True)

        canvas.mpl_connect("draw_event", _on_draw)
        canvas.mpl_connect("button_press_event", _on_click)
        canvas.draw()

    def _build_overview_tab(self):
        tab = self.tk.Frame(self.notebook, bg="#0f172a")
        self.notebook.add(tab, text="總覽圖表")

        t_x = np.arange(self.T) + 0.5
        fig = self.Figure(figsize=(8.6, 6.8), dpi=100, facecolor="#0f172a")
        axes = fig.subplots(4, 1, sharex=True)

        # 1. 綜合評分 S(t)
        ax0 = axes[0]
        self._style_axis(ax0)
        ax0.plot(t_x, self.sec_scores, color="#38bdf8", linewidth=2.0, label="綜合評分 S(t)")
        ax0.axhline(self.threshold, color="#f43f5e", linestyle="--", linewidth=1.2, label=f"切鏡門檻 ({self.threshold:.2f})")
        ax0.fill_between(t_x, self.sec_scores, self.threshold, where=(self.sec_scores < self.threshold), color="#f43f5e", alpha=0.22)
        self._add_broll_spans(ax0)
        ax0.set_title("1. 綜合表現評分 S(t) 與 B-Roll 切鏡建議區間", color="#f8fafc", fontsize=9.5, fontweight="bold", loc="left")
        ax0.set_ylabel("評分", color="#cbd5e1", fontsize=8.5)
        ax0.legend(loc="lower right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7.5)

        # 2. 視覺光影代表指標 (Z-score 趨勢)
        ax1 = axes[1]
        self._style_axis(ax1)
        vis_picks = [(1, "#fbbf24"), (0, "#f472b6"), (5, "#fb923c"), (6, "#34d399")]
        for idx_v, col in vis_picks:
            ax1.plot(t_x, self.z_mat[:, idx_v], color=col, linewidth=1.4, label=get_feature_spec(idx_v)["label"])
        ax1.axhline(-1.0, color="#64748b", linestyle=":", linewidth=1.0)
        self._add_broll_spans(ax1)
        ax1.set_title("2. 視覺光影核心指標（相對於優質基準 Z-score）", color="#f8fafc", fontsize=9.5, fontweight="bold", loc="left")
        ax1.set_ylabel("Z-score", color="#cbd5e1", fontsize=8.5)
        ax1.legend(loc="lower right", ncol=2, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7.2)

        # 3. 臉部微表情 5 大區域平均動態 (dT)
        ax2 = axes[2]
        self._style_axis(ax2)
        qc_dt_picks = [
            (10, "眉額區", "#60a5fa"),
            (14, "眼周區", "#34d399"),
            (18, "鼻唇溝區", "#f472b6"),
            (22, "口周區", "#fbbf24"),
            (26, "全臉整體", "#f87171"),
        ]
        for idx_q, q_name, col in qc_dt_picks:
            ax2.plot(t_x, self.raw_series[:, idx_q], color=col, linewidth=1.5, label=q_name)
        self._add_broll_spans(ax2)
        ax2.set_title("3. 臉部 5 大解剖區域微表情動態強度（平均 dT）", color="#f8fafc", fontsize=9.5, fontweight="bold", loc="left")
        ax2.set_ylabel("動態 dT", color="#cbd5e1", fontsize=8.5)
        ax2.legend(loc="upper right", ncol=3, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7.2)

        # 4. 聲學與語意變動指標
        ax3 = axes[3]
        self._style_axis(ax3)
        ax3.plot(t_x, self.raw_series[:, 29], color="#22d3ee", linewidth=1.6, label=get_feature_spec(29)["label"])
        ax3.plot(t_x, self.raw_series[:, 30], color="#c084fc", linewidth=1.6, label=get_feature_spec(30)["label"])
        self._add_broll_spans(ax3)
        ax3.set_title("4. 聲學重音與單位時間資訊密度軌跡", color="#f8fafc", fontsize=9.5, fontweight="bold", loc="left")
        ax3.set_ylabel("數值", color="#cbd5e1", fontsize=8.5)
        ax3.set_xlabel("影片時間（秒）", color="#f8fafc", fontsize=9, fontweight="bold")
        ax3.set_xlim(0, self.T)
        ax3.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7.5)

        fig.tight_layout(h_pad=1.1)
        self._register_chart_tab(tab, fig, list(axes))

    def _build_visual_tab(self):
        tab = self.tk.Frame(self.notebook, bg="#0f172a")
        self.notebook.add(tab, text="視覺光影 (8 項)")

        t_x = np.arange(self.T) + 0.5
        fig = self.Figure(figsize=(8.6, 6.8), dpi=100, facecolor="#0f172a")
        axes = fig.subplots(4, 2, sharex=True).flatten()

        for j in range(8):
            ax = axes[j]
            self._style_axis(ax)
            spec = get_feature_spec(j)
            ax.plot(t_x, self.raw_series[:, j], color="#38bdf8", linewidth=1.6, label="本片數值")
            ax.axhline(float(self.good_mean[j]), color="#10b981", linestyle="--", linewidth=1.1, label="優質基準")
            self._add_broll_spans(ax)
            ax.set_title(spec["label"], color="#f8fafc", fontsize=9, fontweight="bold", loc="left", pad=3)
            ax.set_ylabel(spec["unit"], color="#cbd5e1", fontsize=7.5)
            ax.set_xlim(0, self.T)
            if j == 0:
                ax.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7)
        axes[6].set_xlabel("時間（秒）", color="#cbd5e1", fontsize=8.5)
        axes[7].set_xlabel("時間（秒）", color="#cbd5e1", fontsize=8.5)

        fig.tight_layout(h_pad=0.9, w_pad=0.9)
        self._register_chart_tab(tab, fig, list(axes))

    def _build_qc_tab(self):
        tab = self.tk.Frame(self.notebook, bg="#0f172a")
        self.notebook.add(tab, text="臉部微表情 (5 區)")

        t_x = np.arange(self.T) + 0.5
        fig = self.Figure(figsize=(8.6, 6.8), dpi=100, facecolor="#0f172a")
        axes = fig.subplots(5, 1, sharex=True)

        roi_groups = [
            ("眉額區微表情", 8),
            ("眼周微笑區微表情", 12),
            ("面中與鼻唇溝微表情", 16),
            ("口周與嘴角微表情", 20),
            ("全臉整體微表情", 24),
        ]
        curve_defs = [
            (0, "平均形變 |μ|", "#38bdf8", "-"),
            (1, "峰值形變 P90", "#818cf8", "--"),
            (2, "平均動態 dT", "#34d399", "-"),
            (3, "峰值動態 P90", "#fbbf24", "--"),
        ]

        for r_idx, (roi_title, base_idx) in enumerate(roi_groups):
            ax = axes[r_idx]
            self._style_axis(ax)
            for offset, c_label, col, ls in curve_defs:
                ax.plot(t_x, self.raw_series[:, base_idx + offset], color=col, linestyle=ls, linewidth=1.4, label=c_label)
            self._add_broll_spans(ax)
            ax.set_title(roi_title, color="#f8fafc", fontsize=9, fontweight="bold", loc="left", pad=3)
            ax.set_ylabel("形變/動態", color="#cbd5e1", fontsize=7.5)
            ax.set_xlim(0, self.T)
            if r_idx == 0:
                ax.legend(loc="upper right", ncol=4, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7)
        axes[-1].set_xlabel("影片時間（秒）", color="#f8fafc", fontsize=9, fontweight="bold")

        fig.tight_layout(h_pad=0.8)
        self._register_chart_tab(tab, fig, list(axes))

    def _build_audio_tab(self):
        tab = self.tk.Frame(self.notebook, bg="#0f172a")
        self.notebook.add(tab, text="聲學與語意 (5 項)")

        t_x = np.arange(self.T) + 0.5
        fig = self.Figure(figsize=(8.6, 6.8), dpi=100, facecolor="#0f172a")
        axes = fig.subplots(5, 1, sharex=True)

        for idx_offset in range(5):
            j = 28 + idx_offset
            ax = axes[idx_offset]
            self._style_axis(ax)
            spec = get_feature_spec(j)
            ax.plot(t_x, self.raw_series[:, j], color="#22d3ee", linewidth=1.7, label="本片數值")
            ax.axhline(float(self.good_mean[j]), color="#10b981", linestyle="--", linewidth=1.1, label="優質基準")
            self._add_broll_spans(ax)
            ax.set_title(spec["label"], color="#f8fafc", fontsize=9, fontweight="bold", loc="left", pad=3)
            ax.set_ylabel(spec["unit"], color="#cbd5e1", fontsize=7.5)
            ax.set_xlim(0, self.T)
            if idx_offset == 0:
                ax.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7.2)
        axes[-1].set_xlabel("影片時間（秒）", color="#f8fafc", fontsize=9, fontweight="bold")

        fig.tight_layout(h_pad=0.85)
        self._register_chart_tab(tab, fig, list(axes))

    def _build_report_tab(self):
        tk = self.tk
        tab = tk.Frame(self.notebook, bg="#0f172a")
        self.notebook.add(tab, text="診斷處方清單")

        canvas = tk.Canvas(tab, bg="#0f172a", highlightthickness=0)
        scrollbar = tk.Scrollbar(tab, orient=tk.VERTICAL, command=canvas.yview)
        inner = tk.Frame(canvas, bg="#0f172a", padx=12, pady=10)

        inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        win_id = canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(win_id, width=e.width - 6))
        canvas.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # 1. 全片通用問題
        tk.Label(
            inner, text="一、全片通用需改進項目", bg="#0f172a", fg="#38bdf8",
            font=("Microsoft JhengHei", 11, "bold"), anchor="w",
        ).pack(fill=tk.X, pady=(0, 6))

        global_issues = self.diag_result["global_issues"]
        if global_issues:
            g_box = tk.Frame(inner, bg="#1e293b", padx=10, pady=8)
            g_box.pack(fill=tk.X, pady=(0, 12))
            for idx_g, g in enumerate(global_issues, 1):
                txt = (
                    f"{idx_g}. [{g['modality']}] {g['feature_label']} (平均 Z={g['z_score']:+.2f}，"
                    f"影響 {g['affected_ratio'] * 100:.0f}% 時長)\n"
                    f"    • 問題：{g['issue']}\n"
                    f"    • 建議：{g['suggestion']}"
                )
                tk.Label(
                    g_box, text=txt, bg="#1e293b", fg="#e2e8f0",
                    font=("Microsoft JhengHei", 10), justify=tk.LEFT, anchor="w", wraplength=760,
                ).pack(fill=tk.X, pady=3)
        else:
            tk.Label(
                inner, text="無全片普遍偏低的項目。", bg="#0f172a", fg="#94a3b8",
                font=("Microsoft JhengHei", 10), anchor="w",
            ).pack(fill=tk.X, pady=(0, 12))

        # 2. 分段多維度診斷
        tk.Label(
            inner, text="二、分段多維度診斷與 B-Roll 切鏡指引（點擊跳轉可即時預覽）",
            bg="#0f172a", fg="#38bdf8", font=("Microsoft JhengHei", 11, "bold"), anchor="w",
        ).pack(fill=tk.X, pady=(0, 6))

        segments = self.diag_result["segments"]
        if not segments:
            tk.Label(
                inner, text="全片各秒段皆達到優質基準！", bg="#0f172a", fg="#10b981",
                font=("Microsoft JhengHei", 10, "bold"), anchor="w",
            ).pack(fill=tk.X)
            return

        for k, seg in enumerate(segments, 1):
            border_col = "#f59e0b" if seg["in_broll_schedule"] else (
                "#f43f5e" if seg["composite_below_threshold"] else "#334155"
            )
            card = tk.Frame(inner, bg="#1e293b", highlightbackground=border_col, highlightthickness=1, padx=10, pady=8)
            card.pack(fill=tk.X, pady=5)

            top_row = tk.Frame(card, bg="#1e293b")
            top_row.pack(fill=tk.X)
            title_txt = (
                f"區段 #{k}  [{seg['start_sec']:02d}s - {seg['end_sec']:02d}s] "
                f"(綜合評分 平均 {seg['avg_composite_score']:+.3f} / 最低 {seg['min_composite_score']:+.3f})"
            )
            tk.Label(
                top_row, text=title_txt, bg="#1e293b", fg="#f8fafc",
                font=("Microsoft JhengHei", 10, "bold"), anchor="w",
            ).pack(side=tk.LEFT, fill=tk.X, expand=True)

            tk.Button(
                top_row,
                text=f"跳轉 {seg['start_sec']}s",
                command=lambda t_jump=float(seg["start_sec"]): self.seek_to(t_jump, force_frame=True),
                bg="#0284c7",
                fg="#ffffff",
                relief=tk.FLAT,
                font=("Microsoft JhengHei", 9, "bold"),
                padx=8,
                cursor="hand2",
            ).pack(side=tk.RIGHT)

            guide_fg = "#fbbf24" if seg["recommend_broll"] else "#cbd5e1"
            tk.Label(
                card, text=f"▸ {seg['broll_guidance']}", bg="#1e293b", fg=guide_fg,
                font=("Microsoft JhengHei", 10, "bold"), anchor="w", justify=tk.LEFT, wraplength=760,
            ).pack(fill=tk.X, pady=(4, 4))

            for i_idx, it in enumerate(seg["issues"], 1):
                line_txt = (
                    f"  ({i_idx}) [{it['modality']}] {it['feature_label']} (Z={it['z_score']:+.2f})："
                    f"{it['issue']} → {it['suggestion']}"
                )
                tk.Label(
                    card, text=line_txt, bg="#1e293b", fg="#e2e8f0",
                    font=("Microsoft JhengHei", 9), anchor="w", justify=tk.LEFT, wraplength=760,
                ).pack(fill=tk.X, pady=1)

    def _on_space_key(self, _event):
        self.toggle_play()
        return "break"

    def _step_seconds(self, delta: float):
        self.pause()
        self.seek_to(float(np.clip(self.current_time + delta, 0.0, self.duration_sec)), force_frame=True)

    def _on_scrubber_press(self, _event=None):
        self._user_scrubbing = True
        self.pause()

    def _on_scrubber_release(self, _event=None):
        try:
            target = float(self.scrubber.get())
        except (ValueError, TypeError):
            target = self.current_time
        self.seek_to(target, force_frame=True, update_scrubber=False)
        self.root.after_idle(self._end_user_scrub)

    def _end_user_scrub(self):
        self._user_scrubbing = False

    def _on_scrubber_move(self, val_str: str):
        # tk.Scale.set() fires `command` asynchronously via Tcl after_idle;
        # ignore callbacks unless the user is actively dragging/clicking the scrubber.
        if not self._user_scrubbing:
            return
        try:
            target = float(val_str)
        except ValueError:
            return
        self.pause()
        self.seek_to(target, force_frame=True, update_scrubber=False)

    def _on_tab_changed(self, _event):
        self._update_active_tab_cursors(self.current_time)

    def toggle_play(self):
        if self.is_playing:
            self.pause()
        else:
            self.play()

    def play(self):
        if self._closed:
            return
        if self.current_time >= self.duration_sec - 0.04:
            self.current_time = 0.0
            self.last_read_frame = -1
        self.is_playing = True
        self.play_btn.config(text="⏸ 暫停", bg="#d97706")
        self.play_start_wall = time.perf_counter()
        self.play_start_time = self.current_time
        self._schedule_next_tick()

    def pause(self):
        self.is_playing = False
        if not self._closed:
            self.play_btn.config(text="▶ 播放", bg="#0284c7")
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None

    def restart(self):
        self.pause()
        self.seek_to(0.0, force_frame=True)
        self.play()

    def _schedule_next_tick(self):
        if self.is_playing and not self._closed:
            self._after_id = self.root.after(20, self._playback_tick)

    def _playback_tick(self):
        self._after_id = None
        if not self.is_playing or self._closed:
            return
        elapsed = time.perf_counter() - self.play_start_wall
        new_t = self.play_start_time + elapsed
        if new_t >= self.duration_sec:
            self.seek_to(self.duration_sec, force_frame=True)
            self.pause()
            return
        self.seek_to(new_t, force_frame=False)
        self._schedule_next_tick()

    def seek_to(self, target_sec: float, force_frame: bool = False, update_scrubber: bool = True):
        target_sec = float(np.clip(target_sec, 0.0, self.duration_sec))
        self.current_time = target_sec

        if update_scrubber and not self._user_scrubbing:
            self.scrubber.set(target_sec)

        self.time_label.config(text=f"{target_sec:05.1f}s / {self.duration_sec:05.1f}s")
        self._render_video_frame(target_sec, force_seek=force_frame)
        self._update_active_tab_cursors(target_sec)
        self._update_current_second_advice(int(min(self.T - 1, max(0, int(target_sec)))))

    def _render_video_frame(self, target_sec: float, force_seek: bool = False):
        target_idx = int(min(self.total_frames - 1, max(0, round(target_sec * self.fps))))
        if not force_seek and target_idx == self.last_read_frame:
            return

        delta = target_idx - self.last_read_frame
        if not force_seek and self.last_read_frame >= 0 and 1 <= delta <= 10:
            for _ in range(delta - 1):
                if not self.cap.grab():
                    break
        elif force_seek or target_idx != self.last_read_frame + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)

        ret, frame = self.cap.read()
        if not ret and target_idx > 0:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, target_idx - 1))
            ret, frame = self.cap.read()
        if not ret:
            return

        self.last_read_frame = target_idx
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        box_w, box_h = 390, 430
        scale = min(box_w / max(1, w), box_h / max(1, h))
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        img = self.Image.fromarray(resized)
        photo = self.ImageTk.PhotoImage(image=img)
        self._photo_ref = photo
        self.video_box.config(image=photo)

    def _update_active_tab_cursors(self, target_sec: float):
        try:
            selected_tab = self.notebook.select()
        except Exception:
            return
        tab_info = self.chart_tabs.get(str(selected_tab))
        if not tab_info:
            return

        canvas = tab_info["canvas"]
        fig = tab_info["fig"]
        cursors = tab_info["cursors"]
        bg = tab_info["bg"]

        for _, line in cursors:
            line.set_xdata([target_sec, target_sec])

        if bg is not None:
            try:
                canvas.restore_region(bg)
                for ax, line in cursors:
                    ax.draw_artist(line)
                canvas.blit(fig.bbox)
                return
            except Exception:
                pass
        canvas.draw_idle()

    def _update_current_second_advice(self, sec_idx: int):
        if sec_idx == self.last_advice_sec:
            return
        self.last_advice_sec = sec_idx

        s_val = float(self.sec_scores[sec_idx])
        in_broll = any(s_k <= sec_idx < e_k for s_k, e_k, _ in self.schedule)
        low_comp = s_val < self.threshold

        if in_broll:
            badge_txt = f"第 {sec_idx} 秒 | 綜合評分 {s_val:+.3f} | ★ 建議切入 B-Roll"
            badge_bg, badge_fg = "#78350f", "#fde68a"
        elif low_comp:
            badge_txt = f"第 {sec_idx} 秒 | 綜合評分 {s_val:+.3f} (< {self.threshold:.2f}) | ▲ 綜合評分過低"
            badge_bg, badge_fg = "#7f1d1d", "#fecaca"
        else:
            badge_txt = f"第 {sec_idx} 秒 | 綜合評分 {s_val:+.3f} | 表現正常"
            badge_bg, badge_fg = "#0f172a", "#38bdf8"

        self.status_badge.config(text=badge_txt, bg=badge_bg, fg=badge_fg)

        sec_issues = self.diag_result["per_second_issues"][sec_idx]
        local_issues = [it for it in sec_issues if not it["is_global"]]
        global_issues = [it for it in sec_issues if it["is_global"]]

        lines = []
        if in_broll:
            lines.append("【切鏡指引】此秒綜合評分過低，已排入建議 B-Roll 切鏡覆蓋區間。")
        elif low_comp:
            lines.append("【切鏡指引】此秒綜合評分過低，建議穿插 B-Roll 或針對下方項目優先調整。")

        if local_issues:
            lines.append(f"【此秒需調整項目（共 {len(local_issues)} 項）】")
            for idx_i, it in enumerate(local_issues, 1):
                lines.append(
                    f" {idx_i}. [{it['modality']}] {it['feature_label']} (Z={it['z_score']:+.2f})\n"
                    f"    問題：{it['issue']}\n    建議：{it['suggestion']}"
                )
        elif not in_broll and not low_comp:
            lines.append("【此秒表現】局部畫面與表情指標皆高於門檻。")

        if global_issues:
            lines.append("\n【全片通用提醒】")
            for it in global_issues:
                lines.append(f" • {it['feature_label']} (Z={it['z_score']:+.2f})：{it['suggestion']}")

        self.advice_text.config(state=self.tk.NORMAL)
        self.advice_text.delete("1.0", self.tk.END)
        self.advice_text.insert("1.0", "\n".join(lines))
        self.advice_text.config(state=self.tk.DISABLED)

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.pause()
        try:
            if self.cap is not None and self.cap.isOpened():
                self.cap.release()
        except Exception:
            pass
        try:
            self.root.destroy()
        except Exception:
            pass


def launch_diagnostic_viewer(
    video_path: Path,
    raw_series: np.ndarray,
    z_mat: np.ndarray,
    good_mean: np.ndarray,
    sec_scores: np.ndarray,
    frame_risks: np.ndarray,
    schedule: list,
    diag_result: dict,
    pred_label: str,
    probs: np.ndarray,
    rho_a: float,
    threshold: float,
):
    import tkinter as tk

    root = tk.Tk()
    ReelsDiagnosticViewer(
        root=root,
        video_path=video_path,
        raw_series=raw_series,
        z_mat=z_mat,
        good_mean=good_mean,
        sec_scores=sec_scores,
        frame_risks=frame_risks,
        schedule=schedule,
        diag_result=diag_result,
        pred_label=pred_label,
        probs=probs,
        rho_a=rho_a,
        threshold=threshold,
    )
    root.mainloop()


def diagnose_video(
    video_path,
    threshold: float = -0.35,
    feat_threshold: float = -1.0,
    rho_a: float = 0.70,
    max_sec: int = 120,
    out_dir=None,
    concat_out=None,
    export_concat_guide: bool = True,
    pip_mode: str = "auto",
    model_type: str = "enhanced",
    transcript_text: str = None,
    allow_hf_download: bool = False,
    model_path=None,
    stats_path=None,
    baseline_path=None,
    dataset_path=None,
    face_model_path=None,
    verbose: bool = True,
) -> dict:
    """執行單支短影音之多模態特徵提取、Transformer 品質推論（預設新版 best_enhanced_3class）、GOOD 基準診斷、DP B-Roll 排程與檔案匯出。"""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"找不到輸入影片: {video_path}")

    use_enhanced = str(model_type).lower().strip() == "enhanced"
    if use_enhanced:
        default_m_path, default_s_path = ENHANCED_MODEL_PATH, ENHANCED_STATS_PATH
    else:
        default_m_path, default_s_path = MODEL_PATH, STATS_PATH

    resolved_model_path = Path(model_path) if model_path is not None else default_m_path
    resolved_stats_path = Path(stats_path) if stats_path is not None else default_s_path
    resolved_baseline_path = Path(baseline_path) if baseline_path is not None else GOOD_BASELINE_PATH
    resolved_dataset_path = Path(dataset_path) if dataset_path is not None else DATASET_PATH
    resolved_face_model_path = Path(face_model_path) if face_model_path is not None else FACE_MODEL_PATH
    resolved_out_dir = Path(out_dir) if out_dir is not None else (Path(TRANSFORMER_DIR) / "diagnostic_outputs")

    if not resolved_model_path.exists() or not resolved_stats_path.exists():
        if use_enhanced and MODEL_PATH.exists() and STATS_PATH.exists():
            if verbose:
                print(f"[!] 找不到新版 Enhanced 模型 ({resolved_model_path})，自動退回舊版 33D 模型。")
            use_enhanced = False
            resolved_model_path = MODEL_PATH
            resolved_stats_path = STATS_PATH
        else:
            raise FileNotFoundError(
                f"找不到已訓練模型或正規化參數檔 ({resolved_model_path}, {resolved_stats_path})。"
            )

    # Legacy 33D norm stats are also used as fallback for GOOD-tier baseline calibration
    legacy_stats = None
    if STATS_PATH.exists():
        with open(STATS_PATH, "r", encoding="utf-8") as f:
            legacy_stats = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(resolved_stats_path, "r", encoding="utf-8") as f:
        stats = json.load(f)

    if use_enhanced:
        from crossModalTransformer.train_enhanced_transformer_v2 import (
            EnhancedReelsTransformer,
            blend_ordinal_probs,
        )
        from crossModalTransformer.prepare_transformer_dataset_semantic_v2 import (
            compute_derived_global_features,
        )

        cfg = stats.get("config") or {}
        model_tag = str(cfg.get("tag", "EnhancedReelsTransformer"))
        sel_idx = [int(i) for i in stats["selected_indices"]]
        vis_dim = int(stats["vis_dim"])
        geom_dim = int(stats["geom_dim"])
        aud_dim = int(stats["aud_dim"])
        global_mode = str(stats.get("global_mode", "sem29_plus_derived"))
        global_dim = int(stats.get("global_dim", 0))
        use_multitask = bool(cfg.get("multitask", True))

        seq_mean = np.array(stats["seq_mean"], dtype=np.float32)
        seq_std = np.clip(np.array(stats["seq_std"], dtype=np.float32), 1e-4, None)
        glob_mean = np.array(stats.get("glob_mean", []), dtype=np.float32)
        glob_std = np.clip(np.array(stats.get("glob_std", []), dtype=np.float32), 1e-4, None)

        if verbose:
            print("=" * 88)
            print(f"【Reels 多模態秒級診斷與 B-Roll 排程工具 (Enhanced Hybrid: {model_tag})】")
            print(f"[*] 目標影片: {video_path}")
            print(f"[*] 模型權重: {resolved_model_path}")
            print("=" * 88)

        model = EnhancedReelsTransformer(
            vis_dim=vis_dim,
            geom_dim=geom_dim,
            aud_dim=aud_dim,
            num_classes=3,
            global_dim=global_dim,
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.25,
        ).to(device)
        model.load_state_dict(torch.load(resolved_model_path, map_location=device, weights_only=True))
        model.eval()
        if verbose:
            print(f"[+] 成功載入 EnhancedReelsTransformer ({model_tag}) 權重！(裝置: {device})")
            print("[*] 正在提取逐秒視覺光影與準共形臉部特徵...")

        vis_series, qc_series, face_valid_mask = extract_visual_and_qc_features(
            video_path, max_sec=max_sec, face_model_path=resolved_face_model_path
        )
        T = vis_series.shape[0]
        if verbose:
            print("[*] 正在提取 Semantic v2 + ResNet-18 雙流音訊特徵...")
        aud_bundle = extract_audio_semantic_v2_bundle(
            video_path=video_path,
            total_sec=T,
            device=device,
            transcript_text=transcript_text,
            allow_hf_download=allow_hf_download,
            verbose=verbose,
        )
        aud_5_zb = aud_bundle["aud_5_zero_based"]
        aud_13_model = aud_bundle["aud_13_model"]
        sem_29 = aud_bundle["sem_29"]
        sem_29_dict = aud_bundle["sem_29_dict"]
        num_clauses = aud_bundle["num_clauses"]
        semantic_v2_ok = bool(aud_bundle["semantic_v2_ok"])

        # 保留 33D 序列供 GOOD-tier Z-score 逐秒診斷、DP B-Roll 與 GUI 圖表使用
        raw_series = np.concatenate([vis_series, qc_series, aud_5_zb], axis=1).astype(np.float32)

        # 組裝 Enhanced Hybrid 模型輸入（22D 時序 + 172D 全片摘要）
        ts_41 = np.hstack([vis_series, qc_series, aud_13_model]).astype(np.float32)
        ts_sel = ts_41[:, sel_idx]
        ts_norm = np.clip((ts_sel - seq_mean[None, :]) / seq_std[None, :], -5.0, 5.0).astype(np.float32)

        if global_mode == "sem29":
            glob_raw = sem_29
        elif global_mode == "sem29_plus_derived":
            derived_arr, _ = compute_derived_global_features(
                vis_8=vis_series,
                qc_20=qc_series,
                aud_13=aud_13_model,
                face_mask=face_valid_mask.astype(np.float32),
                duration=T,
                num_clauses=num_clauses,
            )
            glob_raw = np.concatenate([sem_29, derived_arr], axis=0).astype(np.float32)
        else:
            glob_raw = np.zeros(0, dtype=np.float32)

        x_seq = torch.tensor(ts_norm, dtype=torch.float32, device=device).unsqueeze(0)
        x_fv = torch.tensor(face_valid_mask.astype(np.float32), dtype=torch.float32, device=device).unsqueeze(0)
        pad_mask = torch.zeros((1, T), dtype=torch.bool, device=device)
        if global_dim > 0 and len(glob_raw) == global_dim:
            glob_norm = np.clip((glob_raw - glob_mean) / glob_std, -5.0, 5.0).astype(np.float32)
            x_glob = torch.tensor(glob_norm, dtype=torch.float32, device=device).unsqueeze(0)
        else:
            x_glob = None

        with torch.no_grad():
            logits, ord_logits, aux_q, attn_ds = model(x_seq, x_fv, pad_mask, x_glob, return_attn=True)
            if use_multitask and ord_logits is not None:
                probs = blend_ordinal_probs(logits, ord_logits).squeeze(0).detach().cpu().numpy()
            else:
                probs = torch.softmax(logits, dim=-1).squeeze(0).detach().cpu().numpy()
            predicted_quality_score = round(float(aux_q.item()) * 100.0, 2)
            attn_ds_np = attn_ds.squeeze(0).detach().cpu().numpy()

        # 2. GOOD 基準標準化與逐秒多維度診斷
        fb_mean = np.array(legacy_stats["mean"], dtype=np.float32) if legacy_stats else np.zeros(33, dtype=np.float32)
        fb_std = np.clip(np.array(legacy_stats["std"], dtype=np.float32), 1e-5, None) if legacy_stats else np.ones(33, dtype=np.float32)
        good_mean, good_std = load_good_tier_baseline(
            fb_mean,
            fb_std,
            baseline_path=resolved_baseline_path,
            dataset_path=resolved_dataset_path,
        )
        z_mat = FEATURE_POLARITY[None, :] * ((raw_series - good_mean[None, :]) / good_std[None, :])
        z_clipped = np.clip(z_mat, -3.0, 3.0)
        sec_scores = z_clipped @ FEATURE_WEIGHTS

        # 將 stride-2 注意力權重內插至逐秒，結合反向綜合評分生成 [0, 1] 逐秒風險軌跡
        if len(attn_ds_np) >= 2:
            src_x = np.linspace(0.0, 1.0, len(attn_ds_np))
            dst_x = np.linspace(0.0, 1.0, T)
            attn_1hz = np.interp(dst_x, src_x, attn_ds_np)
        elif len(attn_ds_np) == 1:
            attn_1hz = np.full(T, float(attn_ds_np[0]), dtype=np.float32)
        else:
            attn_1hz = np.full(T, 1.0 / max(1, T), dtype=np.float32)
        attn_norm = (attn_1hz - attn_1hz.min()) / (attn_1hz.max() - attn_1hz.min() + 1e-8)
        inv_score = 1.0 / (1.0 + np.exp(np.clip(sec_scores * 2.0, -20.0, 20.0)))
        frame_risks = np.clip(0.45 * attn_norm + 0.55 * inv_score, 0.0, 1.0).astype(np.float32)
        used_model_type = "enhanced"
    else:
        model_tag = "ReelsDiagnosticTransformer (legacy 33D)"
        norm_mean = np.array(stats["mean"], dtype=np.float32)
        norm_std = np.clip(np.array(stats["std"], dtype=np.float32), 1e-5, None)
        vis_dim = int(stats.get("vis_dim", 8))
        geom_dim = int(stats.get("geom_dim", 20))
        aud_dim = int(stats.get("aud_dim", 5))

        if verbose:
            print("=" * 88)
            print("【Reels 33 維多模態秒級診斷與 B-Roll 排程工具 (ReelsDiagnosticTransformer)】")
            print(f"[*] 目標影片: {video_path}")
            print(f"[*] 模型權重: {resolved_model_path}")
            print("=" * 88)

        model = ReelsDiagnosticTransformer(
            vis_dim=vis_dim,
            geom_dim=geom_dim,
            aud_dim=aud_dim,
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
            num_classes=3,
            dropout=0.15,
        ).to(device)
        model.load_state_dict(torch.load(resolved_model_path, map_location=device, weights_only=True))
        model.eval()
        if verbose:
            print(f"[+] 成功載入 ReelsDiagnosticTransformer 權重！(裝置: {device})")
            print("[*] 正在提取逐秒 33 維多模態特徵 (Visual + Quasi-Conformal Face Mesh + Audio)...")

        vis_series, qc_series, face_valid_mask = extract_visual_and_qc_features(
            video_path, max_sec=max_sec, face_model_path=resolved_face_model_path
        )
        T = vis_series.shape[0]
        aud_series = extract_audio_and_semantic_features(video_path, total_sec=T)
        raw_series = np.concatenate([vis_series, qc_series, aud_series], axis=1)  # (T, 33)

        norm_series = (raw_series - norm_mean) / norm_std
        input_tensor = torch.tensor(norm_series, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            logits, frame_risks_t, _ = model(input_tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            frame_risks = frame_risks_t.squeeze(0).cpu().numpy()

        good_mean, good_std = load_good_tier_baseline(
            norm_mean,
            norm_std,
            baseline_path=resolved_baseline_path,
            dataset_path=resolved_dataset_path,
        )
        z_mat = FEATURE_POLARITY[None, :] * ((raw_series - good_mean[None, :]) / good_std[None, :])
        z_clipped = np.clip(z_mat, -3.0, 3.0)
        sec_scores = z_clipped @ FEATURE_WEIGHTS
        predicted_quality_score = None
        sem_29_dict = {}
        semantic_v2_ok = False
        used_model_type = "legacy"

    pred_idx = int(np.argmax(probs))
    pred_label = TIER_NAMES[pred_idx]
    gains = np.maximum(0.0, threshold - sec_scores)

    # 3. 動態規劃排程最佳 B-Roll 切鏡區間
    schedule = schedule_broll_cutaways_dp(gains, rho_a=rho_a)
    diag_result = build_multifeature_diagnostics(
        z_mat=z_mat,
        sec_scores=sec_scores,
        schedule=schedule,
        threshold=threshold,
        feat_threshold=feat_threshold,
    )

    if verbose:
        print_diagnostic_summary(
            pred_label=pred_label,
            probs=probs,
            face_valid_mask=face_valid_mask,
            T=T,
            rho_a=rho_a,
            threshold=threshold,
            schedule=schedule,
            diag_result=diag_result,
            model_tag=model_tag,
            predicted_quality_score=predicted_quality_score,
        )

    resolved_out_dir.mkdir(parents=True, exist_ok=True)
    stem = video_path.stem
    out_json = resolved_out_dir / f"{stem}_diagnostic.json"
    out_png = resolved_out_dir / f"{stem}_diagnostic.png"

    broll_schedule_enriched = []
    for seg in diag_result["segments"]:
        if seg["in_broll_schedule"]:
            broll_schedule_enriched.append({
                "start_sec": seg["start_sec"],
                "end_sec": seg["end_sec"],
                "gain": seg["broll_gain"],
                "broll_guidance": seg["broll_guidance"],
                "issues": seg["issues"],
            })

    report = {
        "video_path": str(video_path),
        "duration_sec": T,
        "model_type": used_model_type,
        "model_tag": model_tag,
        "semantic_v2_used": semantic_v2_ok,
        "predicted_tier": pred_label,
        "predicted_quality_score": predicted_quality_score,
        "tier_probabilities": {
            "bad": round(float(probs[0]), 4),
            "neutral": round(float(probs[1]), 4),
            "good": round(float(probs[2]), 4),
        },
        "rho_a": rho_a,
        "threshold": threshold,
        "feat_threshold": feat_threshold,
        "global_issues": diag_result["global_issues"],
        "diagnostic_segments": diag_result["segments"],
        "broll_schedule": broll_schedule_enriched,
        "second_level_scores": [round(float(v), 4) for v in sec_scores],
        "frame_risk_scores": [round(float(v), 4) for v in frame_risks],
    }
    if used_model_type == "enhanced" and sem_29_dict:
        report["semantic_v2_summary"] = {
            k: round(float(v), 6) for k, v in sem_29_dict.items() if isinstance(v, (int, float))
        }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    save_diagnostic_plot(sec_scores, frame_risks, schedule, pred_label, probs, rho_a, out_png, threshold)
    if verbose:
        print("-" * 88)
        print(f"[+] 診斷 JSON 報告已儲存: {out_json}")
        print(f"[+] 視覺化診斷圖表已儲存: {out_png}")

    concat_guide = None
    out_concat_json = None
    if export_concat_guide and build_concat_edit_guide is not None and probe_video_metadata is not None:
        out_concat_json = Path(concat_out) if concat_out else (resolved_out_dir / f"{stem}_concat_guide.json")
        out_concat_json.parent.mkdir(parents=True, exist_ok=True)
        concat_guide = build_concat_edit_guide(
            diagnostic_report=report,
            video_metadata=probe_video_metadata(video_path),
            face_valid_mask=face_valid_mask,
            z_mat=z_mat,
            pip_mode=pip_mode,
        )
        with open(out_concat_json, "w", encoding="utf-8") as f:
            json.dump(concat_guide, f, indent=2, ensure_ascii=False)
        if verbose:
            ga = concat_guide["global_adjustments"]
            print(f"[+] Concat AI 剪輯指引 JSON 已儲存: {out_concat_json}")
            print(
                f"    -> PiP 模式: {pip_mode} | "
                f"全片調色: {'建議' if ga['video_grade']['recommended'] else '略過'} | "
                f"全片音訊: {'建議' if ga['audio_mastering']['recommended'] else '略過'} | "
                f"時間軸動作: {len(concat_guide['timeline_actions'])} 項 | "
                f"保留 A-Roll 亮點段: {len(concat_guide['keep_aroll_anchors'])} 段"
            )

    if verbose:
        print("=" * 88)

    return {
        "video_path": video_path,
        "duration_sec": int(T),
        "model_type": used_model_type,
        "model_tag": model_tag,
        "semantic_v2_used": semantic_v2_ok,
        "predicted_quality_score": predicted_quality_score,
        "semantic_v2_summary": sem_29_dict,
        "pred_idx": pred_idx,
        "pred_label": pred_label,
        "probs": probs,
        "raw_series": raw_series,
        "z_mat": z_mat,
        "good_mean": good_mean,
        "good_std": good_std,
        "sec_scores": sec_scores,
        "frame_risks": frame_risks,
        "face_valid_mask": face_valid_mask,
        "schedule": schedule,
        "diag_result": diag_result,
        "report": report,
        "concat_guide": concat_guide,
        "out_json": out_json,
        "out_png": out_png,
        "out_concat_json": out_concat_json,
        "threshold": float(threshold),
        "feat_threshold": float(feat_threshold),
        "rho_a": float(rho_a),
        "device": str(device),
    }


def main():
    parser = argparse.ArgumentParser(description="Reels 33 維多模態秒級診斷與 B-Roll 排程工具")
    parser.add_argument("video_path", type=str, help="輸入待診斷的短影音 MP4 路徑")
    parser.add_argument("--threshold", type=float, default=-0.35, help="綜合評分觸發 B-Roll 門檻 (預設 -0.35)")
    parser.add_argument("--feat-threshold", type=float, default=-1.0, help="單項特徵需改進 Z-score 門檻 (預設 -1.0)")
    parser.add_argument("--rho-a", type=float, default=0.70, help="最低 A-Roll 講者保留比例 (預設 0.70)")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(Path(TRANSFORMER_DIR) / "diagnostic_outputs"),
        help="診斷報告與圖表輸出目錄",
    )
    parser.add_argument(
        "--concat-out",
        type=str,
        default=None,
        help="自訂 Concat AI 剪輯指引 JSON 輸出路徑（預設為 <out-dir>/<stem>_concat_guide.json）",
    )
    parser.add_argument("--no-concat-guide", action="store_true", help="不輸出 Concat AI 剪輯指引 JSON")
    parser.add_argument(
        "--pip-mode",
        type=str,
        choices=["auto", "overlay_front", "sandwich_behind_person", "corner_person_over_bg"],
        default="auto",
        help="指定 Concat 畫中畫與人像前後景分離模式 (預設 auto)",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["enhanced", "legacy"],
        default="enhanced",
        help="判斷模型：enhanced=新版 Semantic v2 best_enhanced_3class.pth (預設) / legacy=舊版 33D",
    )
    parser.add_argument(
        "--transcript",
        type=str,
        default=None,
        help="可選：直接傳入講稿文字或 .txt 路徑（未提供則自動呼叫 SenseVoice 轉錄）",
    )
    parser.add_argument(
        "--allow-hf-download",
        action="store_true",
        help="本機無快取時允許自動從 HuggingFace 下載 BAAI/bge-m3",
    )
    parser.add_argument("--no-gui", action="store_true", help="僅輸出終端機與檔案報告，不開啟互動視窗")
    args = parser.parse_args()

    try:
        result = diagnose_video(
            video_path=args.video_path,
            threshold=args.threshold,
            feat_threshold=args.feat_threshold,
            rho_a=args.rho_a,
            out_dir=args.out_dir,
            concat_out=args.concat_out,
            export_concat_guide=not args.no_concat_guide,
            pip_mode=args.pip_mode,
            model_type=args.model,
            transcript_text=args.transcript,
            allow_hf_download=args.allow_hf_download,
            verbose=True,
        )
    except FileNotFoundError as exc:
        print(f"[-] {exc}")
        sys.exit(1)

    if not args.no_gui:
        print("[*] 正在開啟互動式診斷播放視窗...")
        launch_diagnostic_viewer(
            video_path=result["video_path"],
            raw_series=result["raw_series"],
            z_mat=result["z_mat"],
            good_mean=result["good_mean"],
            sec_scores=result["sec_scores"],
            frame_risks=result["frame_risks"],
            schedule=result["schedule"],
            diag_result=result["diag_result"],
            pred_label=result["pred_label"],
            probs=result["probs"],
            rho_a=result["rho_a"],
            threshold=result["threshold"],
        )


if __name__ == "__main__":
    main()
