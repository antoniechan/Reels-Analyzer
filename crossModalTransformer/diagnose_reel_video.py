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
    from config import TRANSFORMER_DIR, VIDEO_PROC_DIR, MODEL_FILE_NAME
except ImportError:
    TRANSFORMER_DIR = CURRENT_DIR
    VIDEO_PROC_DIR = PROJECT_ROOT / "videoProcessing"
    MODEL_FILE_NAME = VIDEO_PROC_DIR / "face_landmarker.task"

ENGINE_DIR = Path(TRANSFORMER_DIR) / "transformer_engine_all_features"
if not ENGINE_DIR.exists() and (CURRENT_DIR / "transformer_engine_all_features").exists():
    ENGINE_DIR = CURRENT_DIR / "transformer_engine_all_features"

MODEL_PATH = ENGINE_DIR / "best_reels_transformer.pth"
STATS_PATH = ENGINE_DIR / "transformer_norm_stats.json"
DATASET_PATH = ENGINE_DIR / "transformer_multimodal_dataset_all_features.pt"

FACE_MODEL_PATH = Path(MODEL_FILE_NAME)
FACE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

TIER_NAMES = ["BAD (Bottom 25%)", "NEUTRAL (Middle 50%)", "GOOD (Top 25%)"]

DEFAULT_FEATURE_NAMES = [
    # 0..7: Macroscopic Visual (8 dims)
    "vis_colorfulness",
    "vis_luminance",
    "vis_face_rms_contrast",
    "vis_sharpness",
    "vis_saturation",
    "vis_skin_warmth",
    "vis_fg_bg_contrast",
    "vis_global_contrast",
    # 8..27: Microscopic Quasi-Conformal Facial Kinematics (5 ROIs x 4 stats = 20 dims)
    "qc_brow_mu_mean", "qc_brow_mu_p90", "qc_brow_dT_mean", "qc_brow_dT_p90",
    "qc_eye_mu_mean", "qc_eye_mu_p90", "qc_eye_dT_mean", "qc_eye_dT_p90",
    "qc_naso_mu_mean", "qc_naso_mu_p90", "qc_naso_dT_mean", "qc_naso_dT_p90",
    "qc_mouth_mu_mean", "qc_mouth_mu_p90", "qc_mouth_dT_mean", "qc_mouth_dT_p90",
    "qc_global_mu_mean", "qc_global_mu_p90", "qc_global_dT_mean", "qc_global_dT_p90",
    # 28..32: Acoustic & Spoken Content (5 dims)
    "aud_prosodic_energy",
    "aud_saliency_pulse",
    "sem_intensity",
    "sem_hook_5s",
    "aud_pacing_dispersion",
]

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

ACTIONABLE_TIPS = {
    "vis_colorfulness": "Increase scene color vibrancy or add warm accent props.",
    "vis_luminance": "Brighten key lighting; current frame is underexposed.",
    "vis_face_rms_contrast": "Soften harsh directional shadows on face with diffused key light.",
    "vis_sharpness": "Improve focus/resolution; visual sharpness drops below GOOD baseline.",
    "vis_saturation": "Boost color saturation slightly to avoid washed-out tones.",
    "vis_skin_warmth": "Warm up white balance (3200K–4500K) for healthier skin complexion.",
    "vis_fg_bg_contrast": "Separate speaker from background using rim light or depth-of-field.",
    "vis_global_contrast": "Enhance overall tonal contrast for stronger visual pop.",
    "qc_brow_mu_mean": "Add expressive brow emphasis on key takeaways.",
    "qc_eye_dT_mean": "Increase eye engagement / Duchenne smile warmth.",
    "qc_naso_dT_mean": "Use more animated mid-face articulation.",
    "qc_mouth_dT_mean": "Enunciate clearly with expressive facial movement.",
    "qc_global_dT_mean": "Avoid static 'talking-head freeze'; add dynamic facial expression.",
    "aud_prosodic_energy": "Project voice with stronger vocal energy and clarity.",
    "aud_saliency_pulse": "Add vocal pitch/volume emphasis on key words.",
    "sem_intensity": "High unmediated information density detected—insert B-roll cutaway to prevent cognitive overload.",
    "sem_hook_5s": "Strengthen opening 5-second hook value proposition.",
    "aud_pacing_dispersion": "Stabilize vocal pacing; avoid erratic pauses or rushed bursts.",
}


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


def extract_visual_and_qc_features(video_path: Path, max_sec: int = 120):
    """提取每秒 8 維 Macroscopic Visual + 20 維 Quasi-Conformal Facial Kinematics"""
    ensure_face_model(FACE_MODEL_PATH)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟影片檔案: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_sec = min(max_sec, max(1, int(total_frames // fps)))

    base_options = mp_python.BaseOptions(model_asset_path=str(FACE_MODEL_PATH))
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


# ==============================================================================
# 3. GOOD-Tier Baseline Calibration & Constrained B-Roll DP Scheduler
# ==============================================================================
def load_good_tier_baseline(norm_mean: np.ndarray, norm_std: np.ndarray):
    """載入 GOOD 級別影片的特徵基準均值與標準差；若無資料集則回退至全體正規化基準"""
    if DATASET_PATH.exists():
        try:
            raw_data = torch.load(DATASET_PATH, weights_only=False)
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
# 4. Visualization & Main Entrypoint
# ==============================================================================
def save_diagnostic_plot(
        sec_scores: np.ndarray,
        frame_risks: np.ndarray,
        schedule: list,
        pred_label: str,
        probs: np.ndarray,
        rho_a: float,
        out_png: Path,
):
    T = len(sec_scores)
    t_grid = np.arange(T)

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7.6), dpi=200, sharex=True)
    fig.patch.set_facecolor("#0f172a")

    for ax in (ax1, ax2):
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1", labelsize=9.5)
        for spine in ax.spines.values():
            spine.set_edgecolor("#334155")
        ax.grid(True, linestyle="--", alpha=0.22, color="#94a3b8")

    # Panel 1: Composite Quality Trajectory S(t) & Scheduled B-Roll Cutaways
    ax1.plot(t_grid + 0.5, sec_scores, color="#38bdf8", linewidth=2.2, label="Composite Delivery Score $S(t)$")
    ax1.axhline(-0.35, color="#f43f5e", linestyle="--", linewidth=1.3,
                label="Cutaway Trigger Threshold ($S(t) = -0.35$)")
    ax1.fill_between(t_grid + 0.5, sec_scores, -0.35, where=(sec_scores < -0.35), color="#f43f5e", alpha=0.22)

    for idx_k, (s_k, e_k, g_k) in enumerate(schedule):
        ax1.axvspan(s_k, e_k, color="#f59e0b", alpha=0.32, label="Scheduled B-Roll Cutaway" if idx_k == 0 else "")
        ax1.text((s_k + e_k) / 2.0, np.max(sec_scores) * 0.85, f"B-Roll\n{s_k}-{e_k}s", color="#fde68a", fontsize=8.5,
                 ha="center", fontweight="bold")

    ax1.set_ylabel("Standardized Score $S(t)$", color="#f8fafc", fontsize=10, fontweight="bold")
    ax1.set_title(
        f"Pre-Release Diagnostic: Predicted Tier = {pred_label}  "
        f"(Bad: {probs[0] * 100:.1f}%, Neutral: {probs[1] * 100:.1f}%, Good: {probs[2] * 100:.1f}%)  |  Min A-Roll Retention $\\rho_A = {rho_a:.2f}$",
        color="#f8fafc", fontsize=11, fontweight="bold", loc="left", pad=8
    )
    ax1.legend(loc="lower right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=9)

    # Panel 2: Transformer Frame-Level Attrition Risk Head
    ax2.bar(t_grid + 0.5, frame_risks, width=0.72, color="#10b981", alpha=0.88, label="Transformer Frame Risk Score")
    for s_k, e_k, _ in schedule:
        ax2.axvspan(s_k, e_k, color="#f59e0b", alpha=0.20)
    ax2.set_ylabel("Frame Risk Probability", color="#f8fafc", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Video Timeline (Seconds)", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax2.set_title("Multimodal Self-Attention Frame-Level Diagnostic Risk Trajectory", color="#f8fafc", fontsize=11,
                  fontweight="bold", loc="left", pad=8)
    ax2.set_xlim(0, T)

    plt.tight_layout(h_pad=1.6)
    plt.savefig(out_png, facecolor=fig.get_facecolor(), dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Reels 33 維多模態秒級診斷與 B-Roll 排程工具")
    parser.add_argument("video_path", type=str, help="輸入待診斷的短影音 MP4 路徑")
    parser.add_argument("--rho-a", type=float, default=0.70, help="最低 A-Roll 講者保留比例 (預設 0.70)")
    parser.add_argument("--out-dir", type=str, default=str(CURRENT_DIR / "diagnostic_outputs"),
                        help="診斷報告與圖表輸出目錄")
    args = parser.parse_args()

    video_path = Path(args.video_path)
    if not video_path.exists():
        print(f"[-] 找不到輸入影片: {video_path}")
        sys.exit(1)

    print("=" * 88)
    print("【Reels 33 維多模態秒級診斷與 B-Roll 排程工具 (ReelsDiagnosticTransformer)】")
    print(f"[*] 目標影片: {video_path}")
    print(f"[*] 模型權重: {MODEL_PATH}")
    print("=" * 88)

    if not MODEL_PATH.exists() or not STATS_PATH.exists():
        print(f"[-] 找不到已訓練模型或正規化參數檔，請先執行 train_transformer_all_features.py。")
        sys.exit(1)

    with open(STATS_PATH, "r", encoding="utf-8") as f:
        stats = json.load(f)

    norm_mean = np.array(stats["mean"], dtype=np.float32)
    norm_std = np.clip(np.array(stats["std"], dtype=np.float32), 1e-5, None)
    vis_dim = int(stats.get("vis_dim", 8))
    geom_dim = int(stats.get("geom_dim", 20))
    aud_dim = int(stats.get("aud_dim", 5))
    feature_names = stats.get("feature_names") or DEFAULT_FEATURE_NAMES

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()
    print("[+] 成功載入 ReelsDiagnosticTransformer 權重！")

    print("[*] 正在提取逐秒 33 維多模態特徵 (Visual + Quasi-Conformal Face Mesh + Audio)...")
    vis_series, qc_series, face_valid_mask = extract_visual_and_qc_features(video_path, max_sec=120)
    T = vis_series.shape[0]
    aud_series = extract_audio_and_semantic_features(video_path, total_sec=T)
    raw_series = np.concatenate([vis_series, qc_series, aud_series], axis=1)  # (T, 33)

    # 1. Transformer 整體品質分級推論
    norm_series = (raw_series - norm_mean) / norm_std
    input_tensor = torch.tensor(norm_series, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        logits, frame_risks_t, attn_weights = model(input_tensor)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        frame_risks = frame_risks_t.squeeze(0).cpu().numpy()

    pred_idx = int(np.argmax(probs))
    pred_label = TIER_NAMES[pred_idx]

    # 2. GOOD 基準標準化與逐秒缺陷診斷
    good_mean, good_std = load_good_tier_baseline(norm_mean, norm_std)
    z_mat = FEATURE_POLARITY[None, :] * ((raw_series - good_mean[None, :]) / good_std[None, :])
    z_clipped = np.clip(z_mat, -3.0, 3.0)
    sec_scores = z_clipped @ FEATURE_WEIGHTS
    gains = np.maximum(0.0, -0.35 - sec_scores)

    # 3. 動態規劃排程最佳 B-Roll 切鏡區間
    schedule = schedule_broll_cutaways_dp(gains, rho_a=args.rho_a)

    # 輸出終端機診斷摘要
    print("\n" + "-" * 88)
    print(f"[預測結果] 整體品質分級: {pred_label}")
    print(
        f"           分佈機率 -> Bad: {probs[0] * 100:.2f}% | Neutral: {probs[1] * 100:.2f}% | Good: {probs[2] * 100:.2f}%")
    print(f"[臉部追蹤] 有效人臉覆蓋率: {face_valid_mask.mean() * 100:.1f}% ({face_valid_mask.sum()}/{T} 秒)")
    print("-" * 88)

    if schedule:
        total_broll = sum(e - s for s, e, _ in schedule)
        print(f"[AI B-Roll 助推排程] (最低 A-Roll 保留率 rho_A = {args.rho_a:.2f}, 總切鏡 {total_broll}s / {T}s):")
        for k, (s_k, e_k, g_k) in enumerate(schedule, 1):
            seg_z = z_mat[s_k:e_k].mean(axis=0)
            deficiency_scores = FEATURE_WEIGHTS * np.maximum(0.0, -1.0 - seg_z)
            top_idx = int(np.argmax(deficiency_scores))
            top_feat = feature_names[top_idx] if top_idx < len(feature_names) else f"dim_{top_idx}"
            tip = ACTIONABLE_TIPS.get(top_feat, f"Improve {top_feat} (z = {seg_z[top_idx]:.2f}).")
            print(
                f"  #{k} [{s_k:02d}s - {e_k:02d}s] (時長 {e_k - s_k}s, Gain={g_k:.3f}) -> 主要瓶頸: {top_feat} (z={seg_z[top_idx]:.2f})")
            print(f"      建議處方: {tip}")
    else:
        print("[AI B-Roll 助推排程] 目前各秒段表現均高於觸發門檻 (S(t) >= -0.35)，無需強制插入 B-Roll 切鏡。")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = video_path.stem
    out_json = out_dir / f"{stem}_diagnostic.json"
    out_png = out_dir / f"{stem}_diagnostic.png"

    report = {
        "video_path": str(video_path),
        "duration_sec": T,
        "predicted_tier": pred_label,
        "tier_probabilities": {
            "bad": round(float(probs[0]), 4),
            "neutral": round(float(probs[1]), 4),
            "good": round(float(probs[2]), 4),
        },
        "rho_a": args.rho_a,
        "broll_schedule": [
            {"start_sec": int(s), "end_sec": int(e), "gain": round(float(g), 4)}
            for s, e, g in schedule
        ],
        "second_level_scores": [round(float(v), 4) for v in sec_scores],
        "frame_risk_scores": [round(float(v), 4) for v in frame_risks],
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    save_diagnostic_plot(sec_scores, frame_risks, schedule, pred_label, probs, args.rho_a, out_png)
    print("-" * 88)
    print(f"[+] 診斷 JSON 報告已儲存: {out_json}")
    print(f"[+] 視覺化診斷圖表已儲存: {out_png}")
    print("=" * 88)


if __name__ == "__main__":
    main()
