#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Enhanced Hybrid Multimodal Transformer & Cross-Validation Suite (Semantic v2)
-----------------------------------------------------------------------------
Improves 3-class and binary Transformer accuracy WITHOUT modifying the original
video/audio database (`D:\\NewReels` / `D:\\reelsData`), via:
  1. Upgraded Semantic v2 per-second trajectories (41D = V8+Q20+A13_v2) + 29D Semantic v2
     video-level summary + leak-free per-video derived temporal & cross-modal summary stats.
  2. Explicit `face_valid_mask` channel concatenated to QC branch so B-roll/no-face frames
     are cleanly separated from zero facial motion.
  3. Gated Multi-Modality Projection + Residual Multi-Scale Depthwise Conv1d Stem (k=3,5)
     with full 1-Hz Hook-5s & Tail-5s extraction BEFORE stride-2 temporal downsampling.
  4. Pre-LN Transformer Encoder + Segment-Aware Attentive Statistics Pooling
     (attention-weighted mean, attention-weighted std, 1-Hz hook-5s mean, 1-Hz tail-5s mean).
  5. Regularized Dual-Path Global Context Branch with Gated Fusion.
  6. Multi-Task Train-Only Supervision (Ordinal BCE + inference probability blending for
     3-class + Aux quality_score SmoothL1), Temporal Augmentation, Weight Decay + EMA.
  7. Apples-to-apples 80/20 ablations + 3-seed ensemble + 5-Fold Stratified Video-CV
     and 5-Fold Account-Group CV (unseen creators), parallelized via 4 workers.
"""

from concurrent.futures import ProcessPoolExecutor
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from config import TRANSFORMER_DIR
from benchmark_semantic_v2 import (
    PRUNED_V7Q2_IDX,
    VanillaMultimodalTransformer,
    compute_binary_metrics,
    compute_macro_f1,
    make_bucketed_batches as vanilla_make_bucketed_batches,
    prepare_normalized_samples as vanilla_prepare_samples,
)

EXP_DIR = Path(TRANSFORMER_DIR) / "semantic_v2_experiments"
EXP_DIR.mkdir(parents=True, exist_ok=True)
V1_DATASET_PATH = Path(TRANSFORMER_DIR) / "transformer_engine_all_features" / "transformer_multimodal_dataset_all_features.pt"
V2_DATASET_PATH = EXP_DIR / "transformer_multimodal_dataset_semantic_v2.pt"
VANILLA_V2_JSON = EXP_DIR / "vanilla_v2_comparison.json"

IDX_22D = PRUNED_V7Q2_IDX + list(range(28, 41))
IDX_14D = PRUNED_V7Q2_IDX + [28, 29, 30, 31, 32]

_W_V1 = None
_W_V2 = None


def _init_worker(v1_path_str: str, v2_path_str: str):
    global _W_V1, _W_V2
    torch.set_num_threads(2)
    _W_V2 = torch.load(v2_path_str, map_location="cpu", weights_only=False)
    _W_V1 = torch.load(v1_path_str, map_location="cpu", weights_only=False)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Fast Pre-Normalized & Bucketed Batching Helpers
# ---------------------------------------------------------------------------
def build_global_vector(rec: dict, global_mode: str) -> torch.Tensor:
    if global_mode == "none":
        return torch.zeros(0, dtype=torch.float32)
    if global_mode == "sem29":
        return rec["global_semantic_29d"].float()
    if global_mode == "sem29_plus_derived":
        return torch.cat([rec["global_semantic_29d"].float(), rec["global_derived_features"].float()], dim=0)
    raise ValueError(f"Unknown global_mode: {global_mode}")


def prepare_enhanced_samples(
    records: list,
    selected_indices: list,
    series_key: str,
    label_key: str,
    global_mode: str,
    seq_mean: torch.Tensor = None,
    seq_std: torch.Tensor = None,
    glob_mean: torch.Tensor = None,
    glob_std: torch.Tensor = None,
    max_len: int = 120,
):
    if seq_mean is None or seq_std is None:
        all_frames = torch.cat([r[series_key][:max_len][:, selected_indices] for r in records], dim=0)
        seq_mean = all_frames.mean(dim=0)
        seq_std = all_frames.std(dim=0).clamp(min=1e-4)

    if global_mode != "none":
        glob_mat = torch.stack([build_global_vector(r, global_mode) for r in records], dim=0)
        if glob_mean is None or glob_std is None:
            glob_mean = glob_mat.mean(dim=0)
            glob_std = glob_mat.std(dim=0).clamp(min=1e-4)
        glob_norm_mat = torch.clamp((glob_mat - glob_mean) / glob_std, -5.0, 5.0)
        global_dim = glob_mat.size(1)
    else:
        glob_mean = torch.zeros(0, dtype=torch.float32)
        glob_std = torch.ones(0, dtype=torch.float32)
        glob_norm_mat = torch.zeros(len(records), 0, dtype=torch.float32)
        global_dim = 0

    samples = []
    for i, rec in enumerate(records):
        raw_ts = rec[series_key][:max_len][:, selected_indices]
        ts_norm = torch.clamp((raw_ts - seq_mean) / seq_std, -5.0, 5.0)
        slen = ts_norm.size(0)
        fmask = rec.get("face_valid_mask")
        if fmask is not None and len(fmask) >= slen:
            fv = fmask[:slen].float()
        else:
            fv = torch.ones(slen, dtype=torch.float32)
        q_norm = float(np.clip(rec.get("quality_score", 50.0) / 100.0, 0.0, 1.0))
        samples.append((ts_norm, fv, glob_norm_mat[i], int(rec[label_key]), q_norm))

    return samples, seq_mean, seq_std, glob_mean, glob_std, global_dim


def make_enhanced_batches(
    samples: list,
    batch_size: int,
    shuffle: bool,
    rng: np.random.Generator = None,
    augment: bool = False,
):
    n = len(samples)
    lengths = np.array([s[0].size(0) for s in samples], dtype=np.float32)
    if shuffle and rng is not None:
        noisy = lengths + rng.uniform(-8.0, 8.0, size=n)
        order = np.argsort(noisy)
        chunks = [order[i : i + batch_size] for i in range(0, n, batch_size)]
        rng.shuffle(chunks)
    else:
        order = np.argsort(lengths)
        chunks = [order[i : i + batch_size] for i in range(0, n, batch_size)]

    fdim = samples[0][0].size(1)
    gdim = samples[0][2].size(0)
    batches = []

    for idxs in chunks:
        ml = max(samples[i][0].size(0) for i in idxs)
        bsz = len(idxs)
        padded_s = torch.zeros(bsz, ml, fdim, dtype=torch.float32)
        padded_fv = torch.zeros(bsz, ml, dtype=torch.float32)
        mask = torch.ones(bsz, ml, dtype=torch.bool)
        gfeats = torch.zeros(bsz, gdim, dtype=torch.float32)
        labels = torch.zeros(bsz, dtype=torch.long)
        q_tgts = torch.zeros(bsz, dtype=torch.float32)

        for bi, si in enumerate(idxs):
            ts, fv, gf, lbl, qn = samples[si]
            slen = ts.size(0)
            padded_s[bi, :slen] = ts
            padded_fv[bi, :slen] = fv
            mask[bi, :slen] = False
            if gdim > 0:
                gfeats[bi] = gf
            labels[bi] = lbl
            q_tgts[bi] = qn

        if augment:
            # 1) Contiguous temporal span masking per sequence
            for bi, si in enumerate(idxs):
                slen = samples[si][0].size(0)
                if slen >= 6:
                    n_spans = 2 if slen >= 16 else 1
                    for _ in range(n_spans):
                        if random.random() < 0.70:
                            span_len = max(1, int(slen * random.uniform(0.08, 0.15)))
                            st = random.randint(0, max(0, slen - span_len))
                            padded_s[bi, st : st + span_len] = 0.0
            # 2) Feature channel dropout (p=0.10) + Gaussian jitter (0.05) on valid frames
            valid_f = (~mask).unsqueeze(-1).float()
            ch_drop = (torch.rand(bsz, 1, fdim) > 0.10).float()
            padded_s = torch.clamp((padded_s * ch_drop + torch.randn_like(padded_s) * 0.05) * valid_f, -5.0, 5.0)
            if gdim > 0:
                g_drop = (torch.rand(bsz, gdim) > 0.10).float()
                gfeats = torch.clamp(gfeats * g_drop + torch.randn_like(gfeats) * 0.04, -5.0, 5.0)

        batches.append((padded_s, padded_fv, gfeats, mask, labels, q_tgts))

    return batches


# ---------------------------------------------------------------------------
# Enhanced Hybrid Transformer Architecture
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
        return x + self.pe[:, : x.size(1)]


class PreLNTransformerLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.25):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor, src_key_padding_mask: torch.Tensor = None):
        x1 = self.norm1(src)
        attn_out, attn_w = self.self_attn(
            x1, x1, x1, key_padding_mask=src_key_padding_mask, average_attn_weights=True
        )
        src = src + self.dropout1(attn_out)
        x2 = self.norm2(src)
        ff_out = self.linear2(self.dropout(F.gelu(self.linear1(x2))))
        src = src + self.dropout2(ff_out)
        return src, attn_w


class MultiScaleTemporalStem(nn.Module):
    """Residual depthwise-separable multi-scale Conv1d (k=3, 5) respecting padding mask."""

    def __init__(self, d_model: int, dropout: float = 0.2):
        super().__init__()
        self.conv3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.conv5 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.pw = nn.Linear(d_model * 2, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid_mask_f: torch.Tensor) -> torch.Tensor:
        xm = (x * valid_mask_f).transpose(1, 2)
        c3 = F.gelu(self.conv3(xm)).transpose(1, 2)
        c5 = F.gelu(self.conv5(xm)).transpose(1, 2)
        out = self.pw(torch.cat([c3, c5], dim=-1))
        return self.norm(x + self.drop(out)) * valid_mask_f


class EnhancedReelsTransformer(nn.Module):
    def __init__(
        self,
        vis_dim: int,
        geom_dim: int,
        aud_dim: int,
        num_classes: int,
        global_dim: int = 0,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.vis_dim = vis_dim
        self.geom_dim = geom_dim
        self.aud_dim = aud_dim
        self.global_dim = global_dim
        self.num_classes = num_classes

        self.vis_proj = nn.Sequential(nn.Linear(vis_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))
        self.geom_proj = nn.Sequential(
            nn.Linear(geom_dim + 1, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout)
        )
        self.aud_proj = nn.Sequential(nn.Linear(aud_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))

        self.mod_gate = nn.Linear(d_model * 3, 3)
        self.fusion = nn.Linear(d_model * 3, d_model)
        self.norm_in = nn.LayerNorm(d_model)
        self.conv_stem = MultiScaleTemporalStem(d_model, dropout=dropout * 0.8)

        # Stride-2 temporal downsampling conv after 1-Hz hook/tail extraction
        self.ds_conv = nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1, groups=d_model)
        self.ds_norm = nn.LayerNorm(d_model)

        self.pos_enc = PositionalEncoding(d_model, max_len=1000)
        self.in_drop = nn.Dropout(dropout * 0.6)

        self.layers = nn.ModuleList(
            [PreLNTransformerLayer(d_model, nhead, dim_feedforward, dropout=dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        self.attn_pool = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )
        self.pool_proj = nn.Sequential(
            nn.Linear(d_model * 4, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        if global_dim > 0:
            self.global_mlp = nn.Sequential(
                nn.Linear(global_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(min(0.45, dropout + 0.15)),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.gate_fuse = nn.Linear(d_model * 2, d_model)
            self.hybrid_proj = nn.Sequential(
                nn.Linear(d_model * 3, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        else:
            self.global_mlp = None

        self.cls_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes),
        )
        self.ord_head = nn.Linear(d_model, 2) if num_classes == 3 else None
        self.aux_reg_head = nn.Sequential(
            nn.Linear(d_model, 16),
            nn.GELU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        x_series: torch.Tensor,
        face_valid: torch.Tensor,
        mask: torch.Tensor,
        global_feats: torch.Tensor = None,
        return_attn: bool = False,
    ):
        x_vis = x_series[:, :, : self.vis_dim]
        x_geom = x_series[:, :, self.vis_dim : self.vis_dim + self.geom_dim]
        x_aud = x_series[:, :, self.vis_dim + self.geom_dim : self.vis_dim + self.geom_dim + self.aud_dim]

        x_geom_masked = torch.cat([x_geom, face_valid.unsqueeze(-1)], dim=-1)

        h_vis = self.vis_proj(x_vis)
        h_geom = self.geom_proj(x_geom_masked)
        h_aud = self.aud_proj(x_aud)

        cat_h = torch.cat([h_vis, h_geom, h_aud], dim=-1)
        gates = F.softmax(self.mod_gate(cat_h), dim=-1)
        h_gated = torch.cat(
            [
                h_vis * gates[:, :, 0:1],
                h_geom * gates[:, :, 1:2],
                h_aud * gates[:, :, 2:3],
            ],
            dim=-1,
        )

        valid_mask_f = (~mask).unsqueeze(-1).float()
        h_stem = self.conv_stem(self.norm_in(self.fusion(h_gated)), valid_mask_f)

        # Full 1-Hz Hook-5s and Tail-5s pooling BEFORE stride-2 downsampling
        hook_len = min(5, h_stem.size(1))
        hook_valid = valid_mask_f[:, :hook_len, :]
        hook_mean = (h_stem[:, :hook_len, :] * hook_valid).sum(dim=1) / hook_valid.sum(dim=1).clamp(min=1.0)

        lengths = valid_mask_f.squeeze(-1).sum(dim=1).long()
        t_idx = torch.arange(h_stem.size(1), device=h_stem.device).unsqueeze(0)
        tail_start = (lengths - 5).clamp(min=0).unsqueeze(1)
        tail_mask = ((t_idx >= tail_start) & (~mask)).unsqueeze(-1).float()
        tail_mean = (h_stem * tail_mask).sum(dim=1) / tail_mask.sum(dim=1).clamp(min=1.0)

        # Stride-2 temporal downsampling into Pre-LN Transformer Encoder
        h_ds = F.gelu(self.ds_conv(h_stem.transpose(1, 2))).transpose(1, 2)
        h_ds = self.ds_norm(h_ds)
        mask_ds = mask[:, ::2]
        if mask_ds.size(1) > h_ds.size(1):
            mask_ds = mask_ds[:, : h_ds.size(1)]
        elif mask_ds.size(1) < h_ds.size(1):
            h_ds = h_ds[:, : mask_ds.size(1), :]

        hidden = self.in_drop(self.pos_enc(h_ds))
        for layer in self.layers:
            hidden, _ = layer(hidden, src_key_padding_mask=mask_ds)
        hidden = self.final_norm(hidden)

        # Attentive statistics pooling over downsampled Transformer tokens
        attn_logits = self.attn_pool(hidden).squeeze(-1)
        attn_logits = attn_logits.masked_fill(mask_ds, -1e9)
        attn_w = F.softmax(attn_logits, dim=1).unsqueeze(-1)

        attn_mean = (hidden * attn_w).sum(dim=1)
        attn_var = ((hidden - attn_mean.unsqueeze(1)) ** 2 * attn_w).sum(dim=1)
        attn_std = torch.sqrt(attn_var.clamp(min=1e-5))

        h_pooled = self.pool_proj(torch.cat([attn_mean, attn_std, hook_mean, tail_mean], dim=-1))

        if self.global_mlp is not None and global_feats is not None and global_feats.size(1) > 0:
            h_glob = self.global_mlp(global_feats)
            g = torch.sigmoid(self.gate_fuse(torch.cat([h_pooled, h_glob], dim=-1)))
            h_mixed = g * h_pooled + (1.0 - g) * h_glob
            h_final = self.hybrid_proj(torch.cat([h_pooled, h_glob, h_mixed], dim=-1))
        else:
            h_final = h_pooled

        logits = self.cls_head(h_final)
        ord_logits = self.ord_head(h_final) if self.ord_head is not None else None
        aux_q = self.aux_reg_head(h_final).squeeze(-1)
        if return_attn:
            return logits, ord_logits, aux_q, attn_w.squeeze(-1)
        return logits, ord_logits, aux_q


# ---------------------------------------------------------------------------
# EMA & Training Loop
# ---------------------------------------------------------------------------
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.985):
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.data.copy_(b.data)


def blend_ordinal_probs(cls_logits: torch.Tensor, ord_logits: torch.Tensor) -> torch.Tensor:
    p_cls = F.softmax(cls_logits, dim=-1)
    if ord_logits is None:
        return p_cls
    p_ge1 = torch.sigmoid(ord_logits[:, 0])
    p_ge2 = torch.sigmoid(ord_logits[:, 1])
    p0 = torch.clamp(1.0 - p_ge1, min=0.0)
    p1 = torch.clamp(p_ge1 - p_ge2, min=0.0)
    p2 = torch.clamp(p_ge2, min=0.0)
    p_ord = torch.stack([p0, p1, p2], dim=-1)
    p_ord = p_ord / p_ord.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    return 0.75 * p_cls + 0.25 * p_ord


def train_enhanced_on_split(
    tr_recs: list,
    va_recs: list,
    selected_indices: list,
    vis_dim: int,
    geom_dim: int,
    aud_dim: int,
    series_key: str,
    task: str,
    global_mode: str,
    multitask: bool,
    seed: int = 42,
    epochs: int = 35,
    patience: int = 10,
    dropout: float = 0.25,
    lr: float = 1e-3,
    weight_decay: float = 3e-2,
):
    set_seed(seed)
    label_key = "tier_label" if task == "3class" else "binary_label"
    num_classes = 3 if task == "3class" else 2

    tr_samples, seq_mean, seq_std, glob_mean, glob_std, global_dim = prepare_enhanced_samples(
        tr_recs, selected_indices, series_key, label_key, global_mode
    )
    va_samples, _, _, _, _, _ = prepare_enhanced_samples(
        va_recs, selected_indices, series_key, label_key, global_mode, seq_mean, seq_std, glob_mean, glob_std
    )
    val_batches = make_enhanced_batches(va_samples, batch_size=64, shuffle=False, augment=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EnhancedReelsTransformer(
        vis_dim=vis_dim,
        geom_dim=geom_dim,
        aud_dim=aud_dim,
        num_classes=num_classes,
        global_dim=global_dim,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=dropout,
    ).to(device)
    ema_model = copy.deepcopy(model).to(device)

    ce_loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    bce_loss_fn = nn.BCEWithLogitsLoss()
    reg_loss_fn = nn.SmoothL1Loss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    warmup_epochs = 4

    def lr_lambda(ep):
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        progress = float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    rng = np.random.default_rng(seed)

    best_score = -1.0
    best_metrics = {}
    best_probs = None
    best_labels = None
    best_state = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for padded_s, padded_fv, gfeats, mask, labels, q_tgts in make_enhanced_batches(
            tr_samples, batch_size=64, shuffle=True, rng=rng, augment=True
        ):
            padded_s = padded_s.to(device)
            padded_fv = padded_fv.to(device)
            gfeats = gfeats.to(device)
            mask = mask.to(device)
            labels = labels.to(device)
            q_tgts = q_tgts.to(device)
            optimizer.zero_grad()
            logits, ord_logits, aux_q = model(padded_s, padded_fv, mask, gfeats)
            loss = ce_loss_fn(logits, labels)
            if multitask:
                loss = loss + (0.40 if task == "binary" else 0.50) * reg_loss_fn(aux_q, q_tgts)
                if task == "3class" and ord_logits is not None:
                    ord_tgt = torch.stack([(labels >= 1).float(), (labels >= 2).float()], dim=-1)
                    loss = loss + 0.35 * bce_loss_fn(ord_logits, ord_tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
            optimizer.step()
            update_ema(ema_model, model, decay=0.985)

        scheduler.step()

        ema_model.eval()
        v_loss, v_total = 0.0, 0
        probs_list, labels_list = [], []
        with torch.no_grad():
            for padded_s, padded_fv, gfeats, mask, labels, _ in val_batches:
                padded_s = padded_s.to(device)
                padded_fv = padded_fv.to(device)
                gfeats = gfeats.to(device)
                mask = mask.to(device)
                labels = labels.to(device)
                logits, ord_logits, _ = ema_model(padded_s, padded_fv, mask, gfeats)
                v_loss += ce_loss_fn(logits, labels).item() * len(labels)
                v_total += len(labels)
                if task == "3class" and multitask and ord_logits is not None:
                    probs = blend_ordinal_probs(logits, ord_logits).detach().cpu().numpy()
                else:
                    probs = F.softmax(logits, dim=-1).detach().cpu().numpy()
                probs_list.append(probs)
                labels_list.append(labels.detach().cpu().numpy())

        va_loss = v_loss / max(1, v_total)
        va_probs = np.concatenate(probs_list, axis=0)
        va_labels = np.concatenate(labels_list, axis=0)

        if task == "3class":
            va_preds = va_probs.argmax(axis=-1)
            va_acc = float((va_preds == va_labels).mean())
            va_f1 = compute_macro_f1(va_labels, va_preds, num_classes=3)
            sel_score = va_acc + 0.25 * va_f1
            cur_metrics = {
                "best_epoch": epoch,
                "val_acc_pct": round(va_acc * 100, 2),
                "macro_f1": round(va_f1, 4),
                "val_loss": round(va_loss, 4),
            }
        else:
            bm = compute_binary_metrics(va_labels, va_probs[:, 1])
            sel_score = bm["auc"] + 0.15 * bm["acc"]
            cur_metrics = {
                "best_epoch": epoch,
                "val_acc_pct": round(bm["acc"] * 100, 2),
                "val_auc": round(bm["auc"], 4),
                "val_f1": round(bm["f1"], 4),
                "val_precision": round(bm["precision"], 4),
                "val_recall": round(bm["recall"], 4),
                "val_loss": round(va_loss, 4),
            }

        if sel_score > best_score:
            best_score = sel_score
            best_metrics = cur_metrics
            best_probs = va_probs
            best_labels = va_labels
            best_state = {k: v.cpu().clone() for k, v in ema_model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if epoch >= 14 and no_improve >= patience:
                break

    norm_stats = {
        "selected_indices": selected_indices,
        "vis_dim": vis_dim,
        "geom_dim": geom_dim,
        "aud_dim": aud_dim,
        "global_mode": global_mode,
        "global_dim": global_dim,
        "seq_mean": seq_mean.tolist(),
        "seq_std": seq_std.tolist(),
        "glob_mean": glob_mean.tolist(),
        "glob_std": glob_std.tolist(),
    }
    return best_metrics, best_probs, best_labels, best_state, norm_stats


# ---------------------------------------------------------------------------
# Worker Entrypoints (Picklable Top-Level Functions)
# ---------------------------------------------------------------------------
def _get_split_records(records: list, task: str, split_seed: int = 42):
    if task == "3class":
        pool = list(records)
    else:
        pool = [dict(r, binary_label=(1 if int(r["tier_label"]) == 2 else 0)) for r in records if int(r["tier_label"]) in (0, 2)]
    set_seed(split_seed)
    random.shuffle(pool)
    sp = int(len(pool) * 0.8)
    return pool[:sp], pool[sp:]


def worker_holdout_ablation(args: tuple) -> dict:
    cfg, task, seed, return_artifacts = args
    tr_recs, va_recs = _get_split_records(_W_V2, task, split_seed=42)
    m, probs, labels, state, nstats = train_enhanced_on_split(
        tr_recs,
        va_recs,
        selected_indices=cfg["indices"],
        vis_dim=cfg["vis_dim"],
        geom_dim=cfg["geom_dim"],
        aud_dim=cfg["aud_dim"],
        series_key=cfg["series_key"],
        task=task,
        global_mode=cfg["global_mode"],
        multitask=cfg["multitask"],
        seed=seed,
    )
    out = {"tag": cfg["tag"], "task": task, "seed": seed, "metrics": m, "probs": probs, "labels": labels}
    if return_artifacts:
        out["state"] = state
        out["norm_stats"] = nstats
    return out


def worker_cv_fold(args: tuple) -> dict:
    """Runs one CV fold for either vanilla (v1 or v2) or enhanced (v2)."""
    model_kind, version, task, cv_name, fold_idx, val_indices, cfg, seed = args
    src_records = _W_V1 if version == "v1" else _W_V2
    if task == "binary":
        pool = [dict(r, binary_label=(1 if int(r["tier_label"]) == 2 else 0)) for r in src_records if int(r["tier_label"]) in (0, 2)]
    else:
        pool = src_records

    va_set = set(val_indices)
    tr_recs = [pool[i] for i in range(len(pool)) if i not in va_set]
    va_recs = [pool[i] for i in range(len(pool)) if i in va_set]

    if model_kind == "vanilla":
        set_seed(seed)
        label_key = "tier_label" if task == "3class" else "binary_label"
        num_classes = 3 if task == "3class" else 2
        tr_s, mean, std = vanilla_prepare_samples(tr_recs, IDX_14D, "time_series", label_key)
        va_s, _, _ = vanilla_prepare_samples(va_recs, IDX_14D, "time_series", label_key, mean, std)
        val_batches = vanilla_make_bucketed_batches(va_s, batch_size=64, shuffle=False)

        dropout = 0.15 if task == "3class" else 0.20
        wd = 1e-3 if task == "3class" else 1e-2
        epochs = 30 if task == "3class" else 35
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = VanillaMultimodalTransformer(
            vis_dim=7, geom_dim=2, aud_dim=5, num_classes=num_classes, dropout=dropout, use_input_dropout=(task == "binary")
        ).to(device)
        criterion = nn.CrossEntropyLoss(label_smoothing=(0.05 if task == "binary" else 0.0))
        optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=wd)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        rng = np.random.default_rng(seed)

        best_score = -1.0
        best_m = {}
        for _ep in range(1, epochs + 1):
            model.train()
            for padded, mask, labels in vanilla_make_bucketed_batches(tr_s, batch_size=32, shuffle=True, rng=rng):
                padded, mask, labels = padded.to(device), mask.to(device), labels.to(device)
                optimizer.zero_grad()
                logits = model(padded, mask=mask)
                loss = criterion(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
            scheduler.step()

            model.eval()
            probs_l, labels_l = [], []
            with torch.no_grad():
                for padded, mask, labels in val_batches:
                    padded, mask, labels = padded.to(device), mask.to(device), labels.to(device)
                    logits = model(padded, mask=mask)
                    probs_l.append(F.softmax(logits, dim=-1).detach().cpu().numpy())
                    labels_l.append(labels.detach().cpu().numpy())
            va_probs = np.concatenate(probs_l, axis=0)
            va_labels = np.concatenate(labels_l, axis=0)
            if task == "3class":
                preds = va_probs.argmax(axis=-1)
                acc = float((preds == va_labels).mean())
                f1 = compute_macro_f1(va_labels, preds, 3)
                if acc > best_score:
                    best_score = acc
                    best_m = {"acc": acc * 100.0, "macro_f1": f1}
            else:
                bm = compute_binary_metrics(va_labels, va_probs[:, 1])
                if bm["auc"] > best_score:
                    best_score = bm["auc"]
                    best_m = {"acc": bm["acc"] * 100.0, "auc": bm["auc"], "f1": bm["f1"]}
    else:
        em, _, _, _, _ = train_enhanced_on_split(
            tr_recs,
            va_recs,
            selected_indices=cfg["indices"],
            vis_dim=cfg["vis_dim"],
            geom_dim=cfg["geom_dim"],
            aud_dim=cfg["aud_dim"],
            series_key=cfg["series_key"],
            task=task,
            global_mode=cfg["global_mode"],
            multitask=cfg["multitask"],
            seed=seed,
        )
        if task == "3class":
            best_m = {"acc": em["val_acc_pct"], "macro_f1": em["macro_f1"]}
        else:
            best_m = {"acc": em["val_acc_pct"], "auc": em["val_auc"], "f1": em["val_f1"]}

    return {
        "model_key": f"{version}_{model_kind}",
        "task": task,
        "cv_name": cv_name,
        "fold_idx": fold_idx,
        "metrics": best_m,
    }


# ---------------------------------------------------------------------------
# CV Fold Builders & Plotting
# ---------------------------------------------------------------------------
def make_stratified_folds(records: list, label_key: str, n_folds: int = 5, seed: int = 42):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(n_folds)]
    classes = sorted({int(r[label_key]) for r in records})
    for c in classes:
        idxs = [i for i, r in enumerate(records) if int(r[label_key]) == c]
        rng.shuffle(idxs)
        for k, idx in enumerate(idxs):
            folds[k % n_folds].append(idx)
    return folds


def make_account_group_folds(records: list, n_folds: int = 5, seed: int = 42):
    rng = np.random.default_rng(seed)
    acc_to_idxs = {}
    for i, r in enumerate(records):
        acc = str(r["account_id"]).lower().strip()
        acc_to_idxs.setdefault(acc, []).append(i)
    groups = list(acc_to_idxs.items())
    rng.shuffle(groups)
    groups.sort(key=lambda kv: len(kv[1]), reverse=True)

    folds = [[] for _ in range(n_folds)]
    fold_sizes = [0] * n_folds
    for _acc, idxs in groups:
        k = int(np.argmin(fold_sizes))
        folds[k].extend(idxs)
        fold_sizes[k] += len(idxs)
    return folds


def save_comparison_chart(report: dict, out_png: Path):
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=150)

    ax = axes[0]
    labels_3c = ["v1 33D\nVanilla", "v1 14D\nVanilla", "v2 33D\nVanilla", "v2 14D\nVanilla", "v2 Enhanced\n(Single)", "v2 Enhanced\n(3-Seed Ens.)"]
    vals_3c = [
        report["holdout_80_20"]["three_class"]["v1_full_33d"]["best_val_acc_pct"],
        report["holdout_80_20"]["three_class"]["v1_pruned_14d"]["best_val_acc_pct"],
        report["holdout_80_20"]["three_class"]["v2_vanilla_33d"]["best_val_acc_pct"],
        report["holdout_80_20"]["three_class"]["v2_vanilla_14d"]["best_val_acc_pct"],
        report["holdout_80_20"]["three_class"]["best_enhanced_single"]["val_acc_pct"],
        report["holdout_80_20"]["three_class"]["best_enhanced_3seed_ensemble"]["val_acc_pct"],
    ]
    colors_3c = ["#94a3b8", "#64748b", "#60a5fa", "#3b82f6", "#10b981", "#059669"]
    bars = ax.bar(labels_3c, vals_3c, color=colors_3c, width=0.6)
    ax.set_title("3-Class Accuracy (80/20 Holdout)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_ylim(45, max(vals_3c) + 7)
    ax.tick_params(axis="x", labelsize=8)
    for b, v in zip(bars, vals_3c):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.2f}%", ha="center", va="bottom", fontsize=8)

    ax = axes[1]
    labels_b = ["v1 14D\nVanilla", "v2 14D\nVanilla", "v2 Enhanced\n(Single)", "v2 Enhanced\n(3-Seed Ens.)"]
    acc_b = [
        report["holdout_80_20"]["binary"]["v1_pruned_14d"]["val_acc_pct"],
        report["holdout_80_20"]["binary"]["v2_vanilla_binary_14d"]["val_acc_pct"],
        report["holdout_80_20"]["binary"]["best_enhanced_single"]["val_acc_pct"],
        report["holdout_80_20"]["binary"]["best_enhanced_3seed_ensemble"]["val_acc_pct"],
    ]
    auc_b = [
        report["holdout_80_20"]["binary"]["v1_pruned_14d"]["val_auc"] * 100.0,
        report["holdout_80_20"]["binary"]["v2_vanilla_binary_14d"]["val_auc"] * 100.0,
        report["holdout_80_20"]["binary"]["best_enhanced_single"]["val_auc"] * 100.0,
        report["holdout_80_20"]["binary"]["best_enhanced_3seed_ensemble"]["val_auc"] * 100.0,
    ]
    x = np.arange(len(labels_b))
    w = 0.35
    b1 = ax.bar(x - w / 2, acc_b, w, label="Accuracy (%)", color="#3b82f6")
    b2 = ax.bar(x + w / 2, auc_b, w, label="ROC-AUC (x100)", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_b, fontsize=8)
    ax.set_title("Binary GOOD vs BAD (80/20 Holdout)", fontsize=11, fontweight="bold")
    ax.set_ylim(60, max(max(acc_b), max(auc_b)) + 7)
    ax.legend(fontsize=8, loc="lower right")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.4, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax = axes[2]
    cv_v = report["cross_validation"]["video_5fold"]
    cv_a = report["cross_validation"]["account_group_5fold"]
    enh_3c_key = [k for k in cv_v["three_class"] if k.startswith("v2_enhanced_")][0]
    enh_b_key = [k for k in cv_v["binary"] if k.startswith("v2_enhanced_")][0]
    groups = ["3-Class\nVideo-CV", "3-Class\nCreator-CV", "Binary\nVideo-CV", "Binary\nCreator-CV"]
    v1_cv = [
        cv_v["three_class"]["v1_vanilla_14d"]["acc"]["mean"],
        cv_a["three_class"]["v1_vanilla_14d"]["acc"]["mean"],
        cv_v["binary"]["v1_vanilla_14d"]["acc"]["mean"],
        cv_a["binary"]["v1_vanilla_14d"]["acc"]["mean"],
    ]
    v2_cv = [
        cv_v["three_class"]["v2_vanilla_14d"]["acc"]["mean"],
        cv_a["three_class"]["v2_vanilla_14d"]["acc"]["mean"],
        cv_v["binary"]["v2_vanilla_14d"]["acc"]["mean"],
        cv_a["binary"]["v2_vanilla_14d"]["acc"]["mean"],
    ]
    enh_cv = [
        cv_v["three_class"][enh_3c_key]["acc"]["mean"],
        cv_a["three_class"][enh_3c_key]["acc"]["mean"],
        cv_v["binary"][enh_b_key]["acc"]["mean"],
        cv_a["binary"][enh_b_key]["acc"]["mean"],
    ]
    xc = np.arange(len(groups))
    wc = 0.26
    r1 = ax.bar(xc - wc, v1_cv, wc, label="v1 Vanilla 14D", color="#94a3b8")
    r2 = ax.bar(xc, v2_cv, wc, label="v2 Vanilla 14D", color="#60a5fa")
    r3 = ax.bar(xc + wc, enh_cv, wc, label="v2 Enhanced", color="#059669")
    ax.set_xticks(xc)
    ax.set_xticklabels(groups, fontsize=8)
    ax.set_title("5-Fold CV Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_ylim(45, max(enh_cv) + 8)
    ax.legend(fontsize=7.5, loc="upper left")
    for b in list(r1) + list(r2) + list(r3):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.4, f"{h:.1f}", ha="center", va="bottom", fontsize=7)

    plt.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    t_start = time.time()
    print("=" * 96)
    print("【Enhanced Hybrid Transformer Ablation & Cross-Validation Suite (Parallel Semantic v2)】")
    print("=" * 96)

    v2_records = torch.load(V2_DATASET_PATH, map_location="cpu", weights_only=False)
    vanilla_v2 = json.loads(VANILLA_V2_JSON.read_text(encoding="utf-8"))

    ablation_configs = [
        {"tag": "E1_seq_only_41d", "indices": list(range(41)), "vis_dim": 8, "geom_dim": 20, "aud_dim": 13, "series_key": "time_series_41d", "global_mode": "none", "multitask": False},
        {"tag": "E2_seq_41d_multitask", "indices": list(range(41)), "vis_dim": 8, "geom_dim": 20, "aud_dim": 13, "series_key": "time_series_41d", "global_mode": "none", "multitask": True},
        {"tag": "E3_hybrid_41d_sem29", "indices": list(range(41)), "vis_dim": 8, "geom_dim": 20, "aud_dim": 13, "series_key": "time_series_41d", "global_mode": "sem29", "multitask": True},
        {"tag": "E4_hybrid_22d_sem29", "indices": IDX_22D, "vis_dim": 7, "geom_dim": 2, "aud_dim": 13, "series_key": "time_series_41d", "global_mode": "sem29", "multitask": True},
        {"tag": "E5_hybrid_22d_full_global", "indices": IDX_22D, "vis_dim": 7, "geom_dim": 2, "aud_dim": 13, "series_key": "time_series_41d", "global_mode": "sem29_plus_derived", "multitask": True},
        {"tag": "E6_hybrid_41d_full_global", "indices": list(range(41)), "vis_dim": 8, "geom_dim": 20, "aud_dim": 13, "series_key": "time_series_41d", "global_mode": "sem29_plus_derived", "multitask": True},
    ]

    global _W_V1, _W_V2
    use_cuda = torch.cuda.is_available()

    def _run_batch(fn, jobs, label=None):
        if use_cuda:
            out = []
            for j_idx, j in enumerate(jobs, 1):
                out.append(fn(j))
                if label and (j_idx % 10 == 0 or j_idx == len(jobs)):
                    print(f"    [{label}] {j_idx}/{len(jobs)} folds done ({time.time() - t_start:.1f}s)", flush=True)
            return out
        return list(pool.map(fn, jobs))

    if use_cuda:
        print(f"[GPU Mode] Running sequentially on CUDA ({torch.cuda.get_device_name(0)})", flush=True)
        _W_V2 = v2_records
        _W_V1 = torch.load(str(V1_DATASET_PATH), map_location="cpu", weights_only=False)
        pool = None
    else:
        n_workers = min(6, max(1, (os.cpu_count() or 2) // 2))
        print(f"[CPU Mode] Running with ProcessPoolExecutor (max_workers={n_workers})", flush=True)
        pool = ProcessPoolExecutor(
            max_workers=n_workers, initializer=_init_worker, initargs=(str(V1_DATASET_PATH), str(V2_DATASET_PATH))
        )

    try:
        # Part A1: 3-Class Ablations
        print("\n--- [Part A1] 3-Class Enhanced Transformer Ablations (80/20 Holdout) ---", flush=True)
        res_3c = _run_batch(worker_holdout_ablation, [(cfg, "3class", 42, True) for cfg in ablation_configs])
        abl_3c = []
        best_3c_score = -1.0
        best_3c_res = None
        for r in res_3c:
            m = r["metrics"]
            abl_3c.append({"tag": r["tag"], **m})
            print(f"  {r['tag']:<26} | Val Acc={m['val_acc_pct']:>5.2f}% | Macro-F1={m['macro_f1']:.4f} | Loss={m['val_loss']:.4f} | Ep={m['best_epoch']}", flush=True)
            sc = m["val_acc_pct"] + 25.0 * m["macro_f1"]
            if sc > best_3c_score:
                best_3c_score = sc
                best_3c_res = r

        best_3c_cfg = next(c for c in ablation_configs if c["tag"] == best_3c_res["tag"])
        torch.save(best_3c_res["state"], EXP_DIR / "best_enhanced_3class.pth")
        (EXP_DIR / "norm_stats_enhanced_3class.json").write_text(
            json.dumps({"config": best_3c_cfg, **best_3c_res["norm_stats"]}, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # Part A2: Binary Ablations
        print("\n--- [Part A2] Binary GOOD vs BAD Enhanced Transformer Ablations (80/20 Holdout) ---", flush=True)
        res_bin = _run_batch(worker_holdout_ablation, [(cfg, "binary", 42, True) for cfg in ablation_configs])
        abl_bin = []
        best_bin_score = -1.0
        best_bin_res = None
        for r in res_bin:
            m = r["metrics"]
            abl_bin.append({"tag": r["tag"], **m})
            print(f"  {r['tag']:<26} | Acc={m['val_acc_pct']:>5.2f}% | AUC={m['val_auc']:.4f} | F1={m['val_f1']:.4f} | Loss={m['val_loss']:.4f} | Ep={m['best_epoch']}", flush=True)
            sc = m["val_auc"] + 0.15 * (m["val_acc_pct"] / 100.0)
            if sc > best_bin_score:
                best_bin_score = sc
                best_bin_res = r

        best_bin_cfg = next(c for c in ablation_configs if c["tag"] == best_bin_res["tag"])
        torch.save(best_bin_res["state"], EXP_DIR / "best_enhanced_binary.pth")
        (EXP_DIR / "norm_stats_enhanced_binary.json").write_text(
            json.dumps({"config": best_bin_cfg, **best_bin_res["norm_stats"]}, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # 3-Seed Ensemble for best 3-Class & best Binary
        print("\n--- [Part A3] 3-Seed Ensembles (seeds=[42, 102, 202]) ---", flush=True)
        ens_jobs = [
            (best_3c_cfg, "3class", 102, False),
            (best_3c_cfg, "3class", 202, False),
            (best_bin_cfg, "binary", 102, False),
            (best_bin_cfg, "binary", 202, False),
        ]
        ens_out = _run_batch(worker_holdout_ablation, ens_jobs)

        p3_list = [best_3c_res["probs"], ens_out[0]["probs"], ens_out[1]["probs"]]
        lb3 = best_3c_res["labels"]
        avg_p3 = np.mean(p3_list, axis=0)
        pred3 = avg_p3.argmax(axis=-1)
        ens_3c_res = {
            "base_tag": best_3c_cfg["tag"],
            "seeds": [42, 102, 202],
            "val_acc_pct": round(float((pred3 == lb3).mean()) * 100, 2),
            "macro_f1": round(compute_macro_f1(lb3, pred3, 3), 4),
        }
        print(f"  3-Class Ensemble ({best_3c_cfg['tag']}): Val Acc={ens_3c_res['val_acc_pct']:.2f}% | Macro-F1={ens_3c_res['macro_f1']:.4f}", flush=True)

        pb_list = [best_bin_res["probs"][:, 1], ens_out[2]["probs"][:, 1], ens_out[3]["probs"][:, 1]]
        lbb = best_bin_res["labels"]
        avg_pb = np.mean(pb_list, axis=0)
        bm_ens = compute_binary_metrics(lbb, avg_pb)
        ens_bin_res = {
            "base_tag": best_bin_cfg["tag"],
            "seeds": [42, 102, 202],
            "val_acc_pct": round(bm_ens["acc"] * 100, 2),
            "val_auc": round(bm_ens["auc"], 4),
            "val_f1": round(bm_ens["f1"], 4),
            "val_precision": round(bm_ens["precision"], 4),
            "val_recall": round(bm_ens["recall"], 4),
        }
        print(f"  Binary Ensemble  ({best_bin_cfg['tag']}): Acc={ens_bin_res['val_acc_pct']:.2f}% | AUC={ens_bin_res['val_auc']:.4f} | F1={ens_bin_res['val_f1']:.4f}", flush=True)

        # Part B: 5-Fold Stratified Video-CV & 5-Fold Account-Group CV
        print("\n--- [Part B] 5-Fold Stratified Video-CV & 5-Fold Account-Group CV ---", flush=True)
        v2_bin = [dict(r, binary_label=(1 if int(r["tier_label"]) == 2 else 0)) for r in v2_records if int(r["tier_label"]) in (0, 2)]

        cv_specs = {
            "video_5fold": {
                "3class": make_stratified_folds(v2_records, "tier_label", 5, seed=42),
                "binary": make_stratified_folds(v2_bin, "binary_label", 5, seed=42),
            },
            "account_group_5fold": {
                "3class": make_account_group_folds(v2_records, 5, seed=42),
                "binary": make_account_group_folds(v2_bin, 5, seed=42),
            },
        }

        cv_jobs = []
        for cv_name, task_folds in cv_specs.items():
            for f_idx in range(5):
                # 3-class
                cv_jobs.append(("vanilla", "v1", "3class", cv_name, f_idx, task_folds["3class"][f_idx], None, 42 + f_idx))
                cv_jobs.append(("vanilla", "v2", "3class", cv_name, f_idx, task_folds["3class"][f_idx], None, 42 + f_idx))
                cv_jobs.append(("enhanced", "v2", "3class", cv_name, f_idx, task_folds["3class"][f_idx], best_3c_cfg, 42 + f_idx))
                # binary
                cv_jobs.append(("vanilla", "v1", "binary", cv_name, f_idx, task_folds["binary"][f_idx], None, 42 + f_idx))
                cv_jobs.append(("vanilla", "v2", "binary", cv_name, f_idx, task_folds["binary"][f_idx], None, 42 + f_idx))
                cv_jobs.append(("enhanced", "v2", "binary", cv_name, f_idx, task_folds["binary"][f_idx], best_bin_cfg, 42 + f_idx))

        cv_raw = _run_batch(worker_cv_fold, cv_jobs, label="5-Fold CV")
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    # Aggregate CV results
    def agg_list(lst):
        keys = lst[0].keys()
        return {
            k: {
                "mean": round(float(np.mean([x[k] for x in lst])), 4),
                "std": round(float(np.std([x[k] for x in lst])), 4),
            }
            for k in keys
        }

    cv_results = {}
    for cv_name in ("video_5fold", "account_group_5fold"):
        cv_results[cv_name] = {"three_class": {}, "binary": {}}
        for task, out_key, enh_tag in [
            ("3class", "three_class", f"v2_enhanced_{best_3c_cfg['tag']}"),
            ("binary", "binary", f"v2_enhanced_{best_bin_cfg['tag']}"),
        ]:
            for mk, label_name in [
                ("v1_vanilla", "v1_vanilla_14d"),
                ("v2_vanilla", "v2_vanilla_14d"),
                ("v2_enhanced", enh_tag),
            ]:
                items = [
                    r["metrics"]
                    for r in cv_raw
                    if r["cv_name"] == cv_name and r["task"] == task and r["model_key"] == mk
                ]
                cv_results[cv_name][out_key][label_name] = agg_list(items)

        c3 = cv_results[cv_name]["three_class"]
        cb = cv_results[cv_name]["binary"]
        e3k = f"v2_enhanced_{best_3c_cfg['tag']}"
        ebk = f"v2_enhanced_{best_bin_cfg['tag']}"
        print(
            f"  [{cv_name}] 3-Class | v1_14d={c3['v1_vanilla_14d']['acc']['mean']:.2f}% (F1={c3['v1_vanilla_14d']['macro_f1']['mean']:.4f}) | "
            f"v2_14d={c3['v2_vanilla_14d']['acc']['mean']:.2f}% (F1={c3['v2_vanilla_14d']['macro_f1']['mean']:.4f}) | "
            f"Enhanced={c3[e3k]['acc']['mean']:.2f}% (F1={c3[e3k]['macro_f1']['mean']:.4f})"
        )
        print(
            f"  [{cv_name}] Binary  | v1_14d={cb['v1_vanilla_14d']['acc']['mean']:.2f}% (AUC={cb['v1_vanilla_14d']['auc']['mean']:.4f}) | "
            f"v2_14d={cb['v2_vanilla_14d']['acc']['mean']:.2f}% (AUC={cb['v2_vanilla_14d']['auc']['mean']:.4f}) | "
            f"Enhanced={cb[ebk]['acc']['mean']:.2f}% (AUC={cb[ebk]['auc']['mean']:.4f})"
        )

    v1_3c_map = {x["exp_tag"]: x for x in vanilla_v2["legacy_v1_baselines"]["three_class"]}
    v2_3c_map = {x["exp_tag"]: x for x in vanilla_v2["semantic_v2_three_class"]}
    v1_bin_map = {x["exp_tag"]: x for x in vanilla_v2["legacy_v1_baselines"]["binary"]}
    v2_bin_map = {x["exp_tag"]: x for x in vanilla_v2["semantic_v2_binary"]}

    report = {
        "holdout_80_20": {
            "three_class": {
                "v1_full_33d": v1_3c_map["full_33d"],
                "v1_pruned_14d": v1_3c_map["prune_bottom19_top14d"],
                "v2_vanilla_33d": v2_3c_map["v2_vanilla_33d"],
                "v2_vanilla_14d": v2_3c_map["v2_vanilla_14d"],
                "v2_vanilla_41d": v2_3c_map["v2_vanilla_41d"],
                "v2_vanilla_22d": v2_3c_map["v2_vanilla_22d"],
                "enhanced_ablations": abl_3c,
                "best_enhanced_single": {"tag": best_3c_cfg["tag"], **best_3c_res["metrics"]},
                "best_enhanced_3seed_ensemble": ens_3c_res,
            },
            "binary": {
                "v1_pruned_14d": v1_bin_map["v1_pruned_binary_14d"],
                "v2_vanilla_binary_14d": v2_bin_map["v2_vanilla_binary_14d"],
                "v2_vanilla_binary_33d": v2_bin_map["v2_vanilla_binary_33d"],
                "v2_vanilla_binary_22d": v2_bin_map["v2_vanilla_binary_22d"],
                "v2_vanilla_binary_41d": v2_bin_map["v2_vanilla_binary_41d"],
                "enhanced_ablations": abl_bin,
                "best_enhanced_single": {"tag": best_bin_cfg["tag"], **best_bin_res["metrics"]},
                "best_enhanced_3seed_ensemble": ens_bin_res,
            },
        },
        "cross_validation": cv_results,
        "elapsed_sec": round(time.time() - t_start, 2),
    }

    report_path = EXP_DIR / "semantic_v2_benchmark_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    chart_path = EXP_DIR / "semantic_v2_comparison.png"
    save_comparison_chart(report, chart_path)

    print(f"\n[+] Saved complete benchmark report: {report_path}")
    print(f"[+] Saved comparison chart: {chart_path}")
    print(f"[+] Total elapsed: {report['elapsed_sec']:.1f}s")
    print("=" * 96)


if __name__ == "__main__":
    main()
