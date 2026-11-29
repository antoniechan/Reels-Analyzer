#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Feature Contribution Analysis for v4 Full 33-Dim ReelsDiagnosticTransformer
----------------------------------------------------------------------------
基於 `train_transformer_all_features.py`（33 維：Visual 8 + QC ROI 20 + Audio 5），
在訓練／載入 `ReelsDiagnosticTransformer` 後，使用 **Gradient x Input（梯度乘輸入歸因）** 與
**Validation Permutation Importance（驗證集特徵置換重要性）** 計算全部 33 個特徵的貢獻度，
並按模態（Visual / ROI QC / Audio）彙整輸出 CSV 與 JSON 報告。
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
PROJECT_ROOT = CURRENT_DIR.parent if (CURRENT_DIR.parent / "config.py").exists() else CURRENT_DIR
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from config import TRANSFORMER_DIR
    TR_BASE = Path(TRANSFORMER_DIR)
except ImportError:
    TR_BASE = CURRENT_DIR

CANDIDATE_DATASET_PATHS = [
    TR_BASE / "transformer_engine_all_features" / "transformer_multimodal_dataset_all_features.pt",
    CURRENT_DIR / "transformer_engine_all_features" / "transformer_multimodal_dataset_all_features.pt",
    TR_BASE / "transformer_engine" / "transformer_multimodal_dataset.pt",
    CURRENT_DIR / "transformer_engine" / "transformer_multimodal_dataset.pt",
]
DATASET_PATH = next((p for p in CANDIDATE_DATASET_PATHS if p.exists()), CANDIDATE_DATASET_PATHS[0])
OUTPUT_DIR = TR_BASE / "transformer_engine_all_features"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
        src = self.norm1(src + self.dropout1(attn_out))
        ff_out = self.linear2(self.dropout(F.gelu(self.linear1(src))))
        src = self.norm2(src + self.dropout2(ff_out))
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


class ReelsPaddedDataset(Dataset):
    def __init__(self, records, norm_mean=None, norm_std=None, max_len: int = 120):
        self.records = records
        self.max_len = max_len

        if norm_mean is None or norm_std is None:
            all_frames = torch.cat([r["time_series"][:self.max_len] for r in records], dim=0)
            self.norm_mean = all_frames.mean(dim=0)
            self.norm_std = all_frames.std(dim=0).clamp(min=1e-5)
        else:
            self.norm_mean = norm_mean
            self.norm_std = norm_std

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        item = self.records[idx]
        raw_ts = item["time_series"][:self.max_len]
        ts_normalized = (raw_ts - self.norm_mean) / self.norm_std
        seq_len = ts_normalized.size(0)

        f_mask = item.get("face_valid_mask")
        if f_mask is not None and len(f_mask) >= seq_len:
            face_valid = f_mask[:seq_len].to(torch.bool)
        else:
            face_valid = torch.ones(seq_len, dtype=torch.bool)

        return {
            "series": ts_normalized,
            "face_valid": face_valid,
            "tier_label": int(item["tier_label"]),
        }


def collate_fn(batch):
    max_len = max(b["series"].size(0) for b in batch)
    batch_size = len(batch)
    feat_dim = batch[0]["series"].size(1)

    padded_series = torch.zeros(batch_size, max_len, feat_dim, dtype=torch.float32)
    padded_face_valid = torch.zeros(batch_size, max_len, dtype=torch.bool)
    mask = torch.ones(batch_size, max_len, dtype=torch.bool)
    labels = torch.zeros(batch_size, dtype=torch.long)

    for i, b in enumerate(batch):
        seq_len = b["series"].size(0)
        padded_series[i, :seq_len] = b["series"]
        padded_face_valid[i, :seq_len] = b["face_valid"]
        mask[i, :seq_len] = False
        labels[i] = b["tier_label"]

    return {
        "series": padded_series,
        "face_valid": padded_face_valid,
        "mask": mask,
        "labels": labels,
    }


def resolve_feature_names(raw_record: dict, total_dim: int, vis_dim: int, geom_dim: int, aud_dim: int) -> list:
    names = raw_record.get("feature_names")
    if isinstance(names, (list, tuple)) and len(names) == total_dim:
        return [str(n) for n in names]
    out = []
    for i in range(vis_dim):
        out.append(f"vis_{i}")
    for i in range(geom_dim):
        out.append(f"qc_roi_{i}")
    for i in range(aud_dim):
        out.append(f"aud_{i}")
    while len(out) < total_dim:
        out.append(f"feat_{len(out)}")
    return out[:total_dim]


def compute_grad_x_input(model: nn.Module, val_loader: DataLoader, device: torch.device, feat_dim: int) -> np.ndarray:
    """對驗證集樣本計算目標類別 logit 相對於輸入時序的 |grad * input| 平均歸因分數。"""
    model.eval()
    attr_sum = np.zeros(feat_dim, dtype=np.float64)
    total_valid_frames = 0

    for batch in val_loader:
        series = batch["series"].to(device).detach().requires_grad_(True)
        mask = batch["mask"].to(device)
        labels = batch["labels"].to(device)

        logits, _, _ = model(series, mask=mask)
        target_scores = logits.gather(1, labels.unsqueeze(1)).squeeze(1).sum()

        model.zero_grad()
        target_scores.backward()

        grad_x_in = (series.grad * series).detach().abs()  # (B, T, F)
        valid_frames = (~mask).unsqueeze(-1).float()
        masked_attr = (grad_x_in * valid_frames).sum(dim=(0, 1)).cpu().numpy()
        attr_sum += masked_attr
        total_valid_frames += int(valid_frames.sum().item())

    return attr_sum / max(1, total_valid_frames)


def compute_permutation_importance(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    feat_dim: int,
    n_repeats: int = 3,
    seed: int = 42,
):
    """計算驗證集上對各特徵維度做時序置換後，準確率下降幅度（ΔAcc）與 Loss 上升幅度（ΔLoss）。"""
    rng = np.random.default_rng(seed)
    model.eval()
    criterion = nn.CrossEntropyLoss()

    base_correct, base_loss_sum, base_total = 0, 0.0, 0
    batches = list(val_loader)
    with torch.no_grad():
        for batch in batches:
            s = batch["series"].to(device)
            m = batch["mask"].to(device)
            y = batch["labels"].to(device)
            logits, _, _ = model(s, mask=m)
            base_loss_sum += criterion(logits, y).item() * len(y)
            base_correct += (logits.argmax(dim=-1) == y).sum().item()
            base_total += len(y)

    base_acc = base_correct / max(1, base_total)
    base_loss = base_loss_sum / max(1, base_total)

    acc_drops = np.zeros(feat_dim, dtype=np.float64)
    loss_increases = np.zeros(feat_dim, dtype=np.float64)

    for f_idx in range(feat_dim):
        drops_f = []
        inc_f = []
        for _ in range(n_repeats):
            p_correct, p_loss_sum, p_total = 0, 0.0, 0
            with torch.no_grad():
                for batch in batches:
                    s = batch["series"].clone().to(device)
                    m = batch["mask"].to(device)
                    y = batch["labels"].to(device)

                    # 在有效時間步內跨樣本打亂單一特徵維度
                    perm_samples = torch.as_tensor(rng.permutation(s.size(0)), device=device)
                    s[:, :, f_idx] = s[perm_samples, :, f_idx]

                    logits, _, _ = model(s, mask=m)
                    p_loss_sum += criterion(logits, y).item() * len(y)
                    p_correct += (logits.argmax(dim=-1) == y).sum().item()
                    p_total += len(y)

            p_acc = p_correct / max(1, p_total)
            p_loss = p_loss_sum / max(1, p_total)
            drops_f.append(base_acc - p_acc)
            inc_f.append(p_loss - base_loss)

        acc_drops[f_idx] = float(np.mean(drops_f))
        loss_increases[f_idx] = float(np.mean(inc_f))

    return base_acc, base_loss, acc_drops, loss_increases


def main():
    set_seed(42)
    print("=" * 92)
    print("【計算 v4 全量 33 維 Transformer 各 Feature 貢獻度（Gradient x Input + Permutation）】")
    print("=" * 92)

    if not DATASET_PATH.exists():
        print(f"[-] 找不到素材檔: {DATASET_PATH}")
        return

    raw_data = torch.load(DATASET_PATH, weights_only=False)
    if not raw_data:
        print("[-] 素材庫為空。")
        return

    total_dim = int(raw_data[0]["time_series"].size(1))
    mod_dims = raw_data[0].get("modality_dims")
    if isinstance(mod_dims, dict) and sum(int(v) for v in mod_dims.values()) == total_dim:
        vis_dim = int(mod_dims["vis_dim"])
        geom_dim = int(mod_dims["geom_dim"])
        aud_dim = int(mod_dims["aud_dim"])
    elif total_dim == 33:
        vis_dim, geom_dim, aud_dim = 8, 20, 5
    else:
        vis_dim = min(8, total_dim)
        aud_dim = min(5, max(0, total_dim - vis_dim))
        geom_dim = max(1, total_dim - vis_dim - aud_dim)

    feat_names = resolve_feature_names(raw_data[0], total_dim, vis_dim, geom_dim, aud_dim)

    # 與 v4 腳本一致的隨機種子 42 與 80/20 切分
    shuffled = list(raw_data)
    random.shuffle(shuffled)
    split_idx = int(len(shuffled) * 0.8)
    train_records = shuffled[:split_idx]
    val_records = shuffled[split_idx:]

    train_ds = ReelsPaddedDataset(train_records)
    val_ds = ReelsPaddedDataset(val_records, norm_mean=train_ds.norm_mean, norm_std=train_ds.norm_std)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collate_fn)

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

    ckpt_path = OUTPUT_DIR / "best_reels_transformer.pth"
    if ckpt_path.exists():
        print(f"[*] 載入既有最佳權重計算貢獻度：{ckpt_path}")
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
    else:
        print("[*] 尚未找到既有 best_reels_transformer.pth，先訓練 30 輪再計算貢獻度...")
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
        best_acc = 0.0
        for epoch in range(1, 31):
            model.train()
            for batch in train_loader:
                s = batch["series"].to(device)
                m = batch["mask"].to(device)
                y = batch["labels"].to(device)
                optimizer.zero_grad()
                logits, _, _ = model(s, mask=m)
                loss = criterion(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
            scheduler.step()

            model.eval()
            vc, vt = 0, 0
            with torch.no_grad():
                for batch in val_loader:
                    s = batch["series"].to(device)
                    m = batch["mask"].to(device)
                    y = batch["labels"].to(device)
                    logits, _, _ = model(s, mask=m)
                    vc += (logits.argmax(dim=-1) == y).sum().item()
                    vt += len(y)
            vacc = vc / max(1, vt)
            if vacc > best_acc:
                best_acc = vacc
                torch.save(model.state_dict(), ckpt_path)

    grad_attr = compute_grad_x_input(model, val_loader, device, total_dim)
    grad_share = grad_attr / max(1e-12, grad_attr.sum())
    base_acc, base_loss, perm_acc_drop, perm_loss_inc = compute_permutation_importance(
        model, val_loader, device, total_dim, n_repeats=3, seed=42
    )

    rows = []
    for idx in range(total_dim):
        if idx < vis_dim:
            modality = "Visual"
        elif idx < vis_dim + geom_dim:
            modality = "ROI_QC"
        else:
            modality = "Audio"

        rows.append({
            "feat_index": idx,
            "feature_name": feat_names[idx],
            "modality": modality,
            "grad_x_input": round(float(grad_attr[idx]), 6),
            "grad_share_pct": round(float(grad_share[idx] * 100), 2),
            "perm_acc_drop": round(float(perm_acc_drop[idx]), 5),
            "perm_loss_inc": round(float(perm_loss_inc[idx]), 5),
        })

    df_contrib = pd.DataFrame(rows).sort_values(by="grad_x_input", ascending=False).reset_index(drop=True)
    df_contrib["rank_by_grad"] = df_contrib.index + 1

    print(f"\n[*] 驗證集基準表現：Val Acc = {base_acc*100:.2f}% | Val Loss = {base_loss:.4f}")
    print("\n【各模態整體貢獻佔比（依 Gradient x Input 總和）】")
    mod_df = df_contrib.groupby("modality", as_index=False).agg(
        num_features=("feat_index", "count"),
        total_grad_share_pct=("grad_share_pct", "sum"),
        mean_perm_acc_drop=("perm_acc_drop", "mean"),
        total_perm_loss_inc=("perm_loss_inc", "sum"),
    ).sort_values(by="total_grad_share_pct", ascending=False)
    print(mod_df.to_string(index=False))

    print("\n【Top-15 貢獻度最高特徵（依 Gradient x Input 排序）】")
    print(
        df_contrib[["rank_by_grad", "feature_name", "modality", "grad_share_pct", "perm_acc_drop", "perm_loss_inc"]]
        .head(15)
        .to_string(index=False)
    )

    print("\n【貢獻度最低 8 個特徵（依 Gradient x Input 排序）】")
    print(
        df_contrib[["rank_by_grad", "feature_name", "modality", "grad_share_pct", "perm_acc_drop", "perm_loss_inc"]]
        .tail(8)
        .to_string(index=False)
    )

    csv_path = OUTPUT_DIR / "feature_contributions_33d.csv"
    json_path = OUTPUT_DIR / "feature_contributions_33d.json"
    df_contrib.to_csv(csv_path, index=False, encoding="utf-8-sig")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_features": total_dim,
                "modality_dims": {"vis_dim": vis_dim, "geom_dim": geom_dim, "aud_dim": aud_dim},
                "val_baseline_acc": round(base_acc, 6),
                "val_baseline_loss": round(base_loss, 6),
                "modality_summary": mod_df.to_dict(orient="records"),
                "features_ranked": df_contrib.to_dict(orient="records"),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\n[+] 完整 33 維特徵貢獻度 CSV 已儲存至：{csv_path}")
    print(f"[+] 完整 33 維特徵貢獻度 JSON 已儲存至：{json_path}")
    print("=" * 92)


if __name__ == "__main__":
    main()