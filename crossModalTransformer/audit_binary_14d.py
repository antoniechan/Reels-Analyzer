#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Feature Inspection & Stability Audit for the Pruned 14-Feature Binary Model (GOOD vs. BAD)
------------------------------------------------------------------------------------------
針對目前已取得 `72.67%` 驗證準確率、`ROC-AUC = 0.7683` 的精簡 14 維二分類模型（`V7 + Q2 + A5`），
做一次完整、嚴謹的特徵檢查與健檢：
1. **資料分佈與異常值／常數欄檢查（Data Health & Degeneracy Check）**：
   - 檢查 14 個特徵在訓練集與驗證集中的 `NaN / Inf`、零變異／近常數欄、極端偏態與 `GOOD` vs. `BAD` 平均差（Cohen's d / 均值差）。
2. **精簡 14 維模型上的雙重貢獻度重算（Gradient x Input + Permutation Importance）**：
   - 載入 `best_pruned_binary_14d.pth`（若尚未產生則先訓練至最佳 AUC），計算這 14 個特徵各自在二分類任務上的梯度歸因佔比、置換準確率下降（`ΔAcc`）與置換 AUC 下降（`ΔAUC`），找出 14 維裡真正扛起 `72.67%` 準確率的核心維度，以及是否有仍偏弱或冗餘的欄位。
3. **逐一移除測試（Leave-One-Feature-Out / Drop-One Ablation）**：
   - 在驗證集上逐一遮蔽／替換這 14 個特徵中的每一個，直接觀測「拿掉哪一個特徵會讓 `Val Acc` 或 `ROC-AUC` 掉最多，拿掉哪一個反而沒影響甚至上升」，給出具體的保留／剔除建議。
"""

import sys
import json
import math
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import TRANSFORMER_DIR


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(42)

CANDIDATE_DATASET_PATHS = [
    Path(TRANSFORMER_DIR) / "transformer_engine_all_features" / "transformer_multimodal_dataset_all_features.pt",
    CURRENT_DIR / "transformer_engine_all_features" / "transformer_multimodal_dataset_all_features.pt",
]
DATASET_PATH = next((p for p in CANDIDATE_DATASET_PATHS if p.exists()), CANDIDATE_DATASET_PATHS[0])

SELECTED_14D_JSON = Path(TRANSFORMER_DIR) / "feature_pruning_33d" / "selected_features_prune_bottom19_top14d.json"
DEFAULT_14D_INDICES = [0, 1, 2, 4, 5, 6, 7, 13, 26, 28, 29, 30, 31, 32]

BINARY_14D_DIR = Path(TRANSFORMER_DIR) / "pruned_binary_14d"
BINARY_14D_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_DIR = BINARY_14D_DIR / "feature_audit_14d"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)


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
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.15):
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


class PrunedBinaryTransformer(nn.Module):
    def __init__(
        self,
        vis_dim: int = 7,
        geom_dim: int = 2,
        aud_dim: int = 5,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.vis_dim = vis_dim
        self.geom_dim = geom_dim
        self.aud_dim = aud_dim

        self.vis_proj = nn.Linear(vis_dim, d_model) if vis_dim > 0 else None
        self.geom_proj = nn.Linear(geom_dim, d_model) if geom_dim > 0 else None
        self.aud_proj = nn.Linear(aud_dim, d_model) if aud_dim > 0 else None

        active_branches = int(vis_dim > 0) + int(geom_dim > 0) + int(aud_dim > 0)
        self.fusion = nn.Linear(d_model * max(1, active_branches), d_model)
        self.pos_encoder = PositionalEncoding(d_model=d_model, max_len=1000)
        self.norm_input = nn.LayerNorm(d_model)
        self.input_dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            DiagnosticTransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout=dropout)
            for _ in range(num_layers)
        ])

        self.classifier = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 2),
        )

    def forward(self, x_series: torch.Tensor, mask: torch.Tensor = None):
        branches = []
        offset = 0
        if self.vis_dim > 0:
            branches.append(F.gelu(self.vis_proj(x_series[:, :, offset:offset + self.vis_dim])))
            offset += self.vis_dim
        if self.geom_dim > 0:
            branches.append(F.gelu(self.geom_proj(x_series[:, :, offset:offset + self.geom_dim])))
            offset += self.geom_dim
        if self.aud_dim > 0:
            branches.append(F.gelu(self.aud_proj(x_series[:, :, offset:offset + self.aud_dim])))
            offset += self.aud_dim

        h_fused = self.input_dropout(self.pos_encoder(self.norm_input(self.fusion(torch.cat(branches, dim=-1)))))
        hidden = h_fused
        last_attn = None
        for layer in self.layers:
            hidden, last_attn = layer(hidden, src_key_padding_mask=mask)

        if mask is not None:
            valid_mask = (~mask).unsqueeze(-1).float()
            pooled = (hidden * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1.0)
        else:
            pooled = hidden.mean(dim=1)

        logits = self.classifier(pooled)
        return logits, last_attn


class PrunedBinaryDataset(Dataset):
    def __init__(self, records, selected_indices, norm_mean=None, norm_std=None, max_len: int = 120):
        self.records = records
        self.selected_indices = selected_indices
        self.max_len = max_len

        if norm_mean is None or norm_std is None:
            all_frames = torch.cat([r["time_series"][:self.max_len][:, selected_indices] for r in records], dim=0)
            self.norm_mean = all_frames.mean(dim=0)
            self.norm_std = all_frames.std(dim=0).clamp(min=1e-5)
        else:
            self.norm_mean = norm_mean
            self.norm_std = norm_std

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        item = self.records[idx]
        raw_ts = item["time_series"][:self.max_len][:, self.selected_indices]
        ts_norm = (raw_ts - self.norm_mean) / self.norm_std
        return {
            "series": ts_norm,
            "raw_series": raw_ts,
            "binary_label": int(item["binary_label"]),
        }


def collate_fn(batch):
    max_len = max(b["series"].size(0) for b in batch)
    bsz = len(batch)
    fdim = batch[0]["series"].size(1)

    padded = torch.zeros(bsz, max_len, fdim, dtype=torch.float32)
    raw_padded = torch.zeros(bsz, max_len, fdim, dtype=torch.float32)
    mask = torch.ones(bsz, max_len, dtype=torch.bool)
    labels = torch.zeros(bsz, dtype=torch.long)

    for i, b in enumerate(batch):
        slen = b["series"].size(0)
        padded[i, :slen] = b["series"]
        raw_padded[i, :slen] = b["raw_series"]
        mask[i, :slen] = False
        labels[i] = b["binary_label"]

    return {"series": padded, "raw_series": raw_padded, "mask": mask, "labels": labels}


def filter_binary_records(records: list) -> list:
    out = []
    for rec in records:
        ts = rec.get("time_series")
        if ts is None or ts.size(0) < 1:
            continue
        tier_str = str(rec.get("tier_name") or rec.get("video_classification") or rec.get("tier") or "").strip().lower()
        raw_lbl = rec.get("tier_label", None)

        if tier_str in ("good", "bad"):
            bin_lbl = 1 if tier_str == "good" else 0
        elif raw_lbl is not None and int(raw_lbl) in (0, 2):
            bin_lbl = 1 if int(raw_lbl) == 2 else 0
        else:
            continue

        item = dict(rec)
        item["binary_label"] = bin_lbl
        out.append(item)
    return out


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    acc = float((y_pred == y_true).mean())
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-8, prec + rec)

    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        auc = 0.5
    else:
        order = np.argsort(y_prob)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(1, len(y_prob) + 1)
        sorted_p = y_prob[order]
        i = 0
        while i < len(sorted_p):
            j = i + 1
            while j < len(sorted_p) and sorted_p[j] == sorted_p[i]:
                j += 1
            if j - i > 1:
                ranks[order[i:j]] = 0.5 * (i + 1 + j)
            i = j
        auc = float((ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

    return {"acc": acc, "auc": auc, "f1": float(f1), "precision": float(prec), "recall": float(rec)}


def load_selected_14d(raw_record: dict, total_dim: int = 33, vis_dim: int = 8, geom_dim: int = 20, aud_dim: int = 5):
    all_names = raw_record.get("feature_names")
    if not (isinstance(all_names, (list, tuple)) and len(all_names) == total_dim):
        all_names = [f"vis_dim_{i}" for i in range(vis_dim)] + [f"qc_roi_{i}" for i in range(geom_dim)] + [f"aud_dim_{i}" for i in range(aud_dim)]
        while len(all_names) < total_dim:
            all_names.append(f"feat_{len(all_names)}")

    if SELECTED_14D_JSON.exists():
        with open(SELECTED_14D_JSON, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        indices = [int(i) for i in cfg.get("selected_indices", DEFAULT_14D_INDICES) if 0 <= int(i) < total_dim]
    else:
        indices = [i for i in DEFAULT_14D_INDICES if i < total_dim]

    vis_idx = sorted([i for i in indices if i < vis_dim])
    geom_idx = sorted([i for i in indices if vis_dim <= i < vis_dim + geom_dim])
    aud_idx = sorted([i for i in indices if vis_dim + geom_dim <= i < vis_dim + geom_dim + aud_dim])
    ordered = vis_idx + geom_idx + aud_idx
    ordered_names = [str(all_names[i]) for i in ordered]
    return ordered, ordered_names, len(vis_idx), len(geom_idx), len(aud_idx)


def inspect_data_health(records: list, sel_idx: list, sel_names: list, max_len: int = 120) -> pd.DataFrame:
    """檢查 14 個特徵的數值健康度、缺失/異常值、零變異與 GOOD vs. BAD 平均差（Cohen's d）。"""
    good_means, bad_means = [], []
    nan_counts, inf_counts, std_vals, zero_share = [], [], [], []

    per_video_means = []
    per_video_labels = []

    for r in records:
        sub = r["time_series"][:max_len][:, sel_idx].numpy().astype(np.float64)
        per_video_means.append(np.nanmean(sub, axis=0))
        per_video_labels.append(int(r["binary_label"]))

    M = np.vstack(per_video_means)  # (N, 14)
    y = np.array(per_video_labels, dtype=int)

    for j in range(len(sel_idx)):
        col = M[:, j]
        nan_c = int(np.isnan(col).sum())
        inf_c = int(np.isinf(col).sum())
        clean = col[np.isfinite(col)]
        g_vals = clean[y[np.isfinite(col)] == 1]
        b_vals = clean[y[np.isfinite(col)] == 0]

        g_m = float(np.mean(g_vals)) if len(g_vals) else 0.0
        b_m = float(np.mean(b_vals)) if len(b_vals) else 0.0
        sd = float(np.std(clean)) if len(clean) else 0.0
        z_pct = float(np.mean(np.abs(clean) < 1e-8) * 100.0) if len(clean) else 0.0

        pooled_sd = math.sqrt(0.5 * (float(np.var(g_vals)) + float(np.var(b_vals)))) if (len(g_vals) > 1 and len(b_vals) > 1) else 1.0
        cohens_d = (g_m - b_m) / max(1e-8, pooled_sd)

        nan_counts.append(nan_c)
        inf_counts.append(inf_c)
        std_vals.append(sd)
        zero_share.append(z_pct)
        good_means.append(g_m)
        bad_means.append(b_m)

        # 同時紀錄 d 供排序
        if j == 0:
            d_list = []
        d_list.append(cohens_d)

    df_health = pd.DataFrame({
        "orig_feat_index": sel_idx,
        "feature_name": sel_names,
        "nan_cnt": nan_counts,
        "inf_cnt": inf_counts,
        "zero_video_pct": [round(x, 2) for x in zero_share],
        "std_across_videos": [round(x, 5) for x in std_vals],
        "good_mean": [round(x, 5) for x in good_means],
        "bad_mean": [round(x, 5) for x in bad_means],
        "cohens_d_good_vs_bad": [round(x, 4) for x in d_list],
        "abs_cohens_d": [round(abs(x), 4) for x in d_list],
    })
    return df_health


def compute_grad_x_input_14d(model: nn.Module, val_loader: DataLoader, device: torch.device, fdim: int) -> np.ndarray:
    model.eval()
    attr_sum = np.zeros(fdim, dtype=np.float64)
    total_frames = 0
    for batch in val_loader:
        s = batch["series"].to(device).detach().requires_grad_(True)
        m = batch["mask"].to(device)
        y = batch["labels"].to(device)

        logits, _ = model(s, mask=m)
        target_score = logits.gather(1, y.unsqueeze(1)).squeeze(1).sum()
        model.zero_grad()
        target_score.backward()

        valid_frames = (~m).unsqueeze(-1).float()
        masked_attr = ((s.grad * s).detach().abs() * valid_frames).sum(dim=(0, 1)).cpu().numpy()
        attr_sum += masked_attr
        total_frames += int(valid_frames.sum().item())

    return attr_sum / max(1, total_frames)


def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    probs_all, labels_all = [], []
    with torch.no_grad():
        for batch in loader:
            s = batch["series"].to(device)
            m = batch["mask"].to(device)
            y = batch["labels"].to(device)
            logits, _ = model(s, mask=m)
            probs_all.append(F.softmax(logits, dim=-1)[:, 1].cpu().numpy())
            labels_all.append(y.cpu().numpy())
    return compute_binary_metrics(np.concatenate(labels_all), np.concatenate(probs_all))


def run_feature_ablation_14d(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    sel_names: list,
    n_repeats: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """
    對 14 個特徵逐一做：
    1) Permutation（跨樣本打亂該特徵）-> 觀察 ΔAcc、ΔAUC
    2) Zero-Out / Drop-One（將該特徵在有效時間步歸零）-> 觀察 Drop-One ΔAcc、Drop-One ΔAUC
    """
    rng = np.random.default_rng(seed)
    batches = list(val_loader)
    base_m = evaluate_loader(model, batches, device)
    fdim = len(sel_names)

    rows = []
    for f_idx in range(fdim):
        perm_accs, perm_aucs = [], []
        for _ in range(n_repeats):
            p_probs, p_labels = [], []
            with torch.no_grad():
                for batch in batches:
                    s = batch["series"].clone().to(device)
                    m = batch["mask"].to(device)
                    y = batch["labels"].to(device)
                    perm_order = torch.as_tensor(rng.permutation(s.size(0)), device=device)
                    s[:, :, f_idx] = s[perm_order, :, f_idx]
                    logits, _ = model(s, mask=m)
                    p_probs.append(F.softmax(logits, dim=-1)[:, 1].cpu().numpy())
                    p_labels.append(y.cpu().numpy())
            pm = compute_binary_metrics(np.concatenate(p_labels), np.concatenate(p_probs))
            perm_accs.append(base_m["acc"] - pm["acc"])
            perm_aucs.append(base_m["auc"] - pm["auc"])

        # Drop-one (zeroing standardized feature)
        z_probs, z_labels = [], []
        with torch.no_grad():
            for batch in batches:
                s = batch["series"].clone().to(device)
                m = batch["mask"].to(device)
                y = batch["labels"].to(device)
                s[:, :, f_idx] = 0.0
                logits, _ = model(s, mask=m)
                z_probs.append(F.softmax(logits, dim=-1)[:, 1].cpu().numpy())
                z_labels.append(y.cpu().numpy())
        zm = compute_binary_metrics(np.concatenate(z_labels), np.concatenate(z_probs))

        rows.append({
            "slot_14d": f_idx,
            "feature_name": sel_names[f_idx],
            "perm_acc_drop": round(float(np.mean(perm_accs)), 5),
            "perm_auc_drop": round(float(np.mean(perm_aucs)), 5),
            "drop1_acc_delta": round(float(zm["acc"] - base_m["acc"]), 5),
            "drop1_auc_delta": round(float(zm["auc"] - base_m["auc"]), 5),
        })

    return pd.DataFrame(rows), base_m


def main():
    set_seed(42)
    print("=" * 96)
    print("【精簡 14 維二分類模型（GOOD vs. BAD）深度特徵檢查與剔除測試】")
    print("=" * 96)

    if not DATASET_PATH.exists():
        print(f"[-] 找不到資料集：{DATASET_PATH}")
        return

    raw_data = torch.load(DATASET_PATH, weights_only=False)
    binary_records = filter_binary_records(raw_data)
    if len(binary_records) < 10:
        print("[-] 可用於二分類的樣本數不足。")
        return

    total_dim = int(binary_records[0]["time_series"].size(1))
    mod_dims = binary_records[0].get("modality_dims")
    if isinstance(mod_dims, dict) and sum(int(v) for v in mod_dims.values()) == total_dim:
        vis_dim, geom_dim, aud_dim = int(mod_dims["vis_dim"]), int(mod_dims["geom_dim"]), int(mod_dims["aud_dim"])
    else:
        vis_dim, geom_dim, aud_dim = 8, 20, 5

    sel_idx, sel_names, new_vis, new_geom, new_aud = load_selected_14d(
        binary_records[0], total_dim, vis_dim, geom_dim, aud_dim
    )

    random.shuffle(binary_records)
    split_idx = int(len(binary_records) * 0.8)
    train_recs = binary_records[:split_idx]
    val_recs = binary_records[split_idx:]

    df_health = inspect_data_health(binary_records, sel_idx, sel_names)
    print("\n【1. 14 個特徵資料健康度與 GOOD vs. BAD 效應量（Cohen's d）排序】")
    print(
        df_health.sort_values(by="abs_cohens_d", ascending=False)[
            ["orig_feat_index", "feature_name", "nan_cnt", "inf_cnt", "zero_video_pct", "std_across_videos", "good_mean", "bad_mean", "cohens_d_good_vs_bad"]
        ].to_string(index=False)
    )

    train_ds = PrunedBinaryDataset(train_recs, sel_idx)
    val_ds = PrunedBinaryDataset(val_recs, sel_idx, norm_mean=train_ds.norm_mean, norm_std=train_ds.norm_std)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PrunedBinaryTransformer(
        vis_dim=new_vis,
        geom_dim=new_geom,
        aud_dim=new_aud,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.20,
    ).to(device)

    ckpt_path = BINARY_14D_DIR / "best_pruned_binary_14d.pth"
    if ckpt_path.exists():
        print(f"\n[*] 載入既有精簡 14 維二分類權重：{ckpt_path}")
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
    else:
        print("\n[*] 未找到既有最佳權重，先訓練 35 輪再進行特徵檢查...")
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, collate_fn=collate_fn)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=35)
        best_auc = -1.0
        for _ in range(35):
            model.train()
            for batch in train_loader:
                s = batch["series"].to(device)
                m = batch["mask"].to(device)
                y = batch["labels"].to(device)
                optimizer.zero_grad()
                logits, _ = model(s, mask=m)
                loss = criterion(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
            scheduler.step()
            cur_m = evaluate_loader(model, val_loader, device)
            if cur_m["auc"] > best_auc:
                best_auc = cur_m["auc"]
                torch.save(model.state_dict(), ckpt_path)

    grad_attr = compute_grad_x_input_14d(model, val_loader, device, len(sel_idx))
    grad_share = grad_attr / max(1e-12, grad_attr.sum())
    df_ablation, base_m = run_feature_ablation_14d(model, val_loader, device, sel_names, n_repeats=5, seed=42)

    df_merged = df_health.merge(df_ablation, on="feature_name").sort_values(by="slot_14d")
    df_merged["grad_x_input"] = [round(float(x), 6) for x in grad_attr]
    df_merged["grad_share_pct"] = [round(float(x * 100), 2) for x in grad_share]
    df_merged = df_merged.sort_values(by="perm_auc_drop", ascending=False).reset_index(drop=True)

    print(f"\n[*] 基準模型驗證表現：Acc = {base_m['acc']*100:.2f}% | ROC-AUC = {base_m['auc']:.4f} | F1 = {base_m['f1']:.4f}")
    print("\n【2. 14 維模型各特徵貢獻度與 Drop-One（歸零單一特徵）影響排序】")
    print(
        df_merged[
            ["orig_feat_index", "feature_name", "grad_share_pct", "perm_acc_drop", "perm_auc_drop", "drop1_acc_delta", "drop1_auc_delta", "cohens_d_good_vs_bad"]
        ].to_string(index=False)
    )

    weak_candidates = df_merged[
        (df_merged["perm_auc_drop"] <= 0.0) & (df_merged["drop1_auc_delta"] >= 0.0)
    ]["feature_name"].tolist()

    print("\n【3. 初步健檢結論】")
    if weak_candidates:
        print(f"  - 置換與 Drop-One 皆未顯示正面貢獻（甚至移除後 AUC 持平或微升）的候選維度：{weak_candidates}")
    else:
        print("  - 這 14 個特徵多數皆有不同程度貢獻，建議先剔除 perm_auc_drop 最低且 drop1_auc_delta >= 0 的 1–3 個尾端欄位做二輪精簡對照。")

    csv_out = AUDIT_DIR / "audit_14d_binary_features.csv"
    json_out = AUDIT_DIR / "audit_14d_binary_features.json"
    df_merged.to_csv(csv_out, index=False, encoding="utf-8-sig")
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_features_audited": len(sel_idx),
                "baseline_val_metrics": {k: round(float(v), 5) for k, v in base_m.items()},
                "weak_or_redundant_candidates": weak_candidates,
                "features": df_merged.to_dict(orient="records"),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\n[+] 14 維特徵檢查報表已儲存至：{csv_out}")
    print(f"[+] JSON 報表已儲存至：{json_out}")
    print("=" * 96)


if __name__ == "__main__":
    main()