#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Feature Pruning Experiment on 33-Dim ReelsDiagnosticTransformer (v4)
--------------------------------------------------------------------
基於 `train_transformer_all_features.py` 與 `feature_contributions_33d.json` 的貢獻度分析結果：
1. **根據貢獻度排序自動建立多組特徵精簡子集（Feature Pruning）**：
   - 優先剔除貢獻度最低、甚至造成置換準確率負向／微幅波動的冗餘維度（特別是 20 維 ROI_QC 中低貢獻的形變/差分欄位，如 `global_face_mu_mean`、`nasolabial_shear_*`、`brow_forehead_*` 等）。
   - 提供可設定的 `PRUNE_CONFIGS`（預設跑 `Top-24`、`Top-18`、`Top-14` 與 `Full-33D` 基準對照），並支援直接指定欲剔除或保留的特徵清單。
2. **精簡維度時動態適配模態切分（`vis_dim`、`geom_dim`、`aud_dim`）**：
   - 依據各保留特徵所屬模態重新計算維度數量，確保 `ReelsDiagnosticTransformer` 投影層與資料集張量切片維度完全一致。
3. **在同一份資料切分下執行訓練與早停對照**：
   - 輸出各組精簡實驗的 `Best Val Acc`、`Peak Val Acc`、`Val Loss` 與 `Macro-F1` 比較表，並儲存最佳精簡模型權重與特徵清單至 `feature_pruning_33d/`。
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

BASE_ALL_DIR = Path(TRANSFORMER_DIR) / "transformer_engine_all_features"
CONTRIB_JSON_PATH = BASE_ALL_DIR / "feature_contributions_33d.json"
CONTRIB_CSV_PATH = BASE_ALL_DIR / "feature_contributions_33d.csv"

OUTPUT_DIR = Path(TRANSFORMER_DIR) / "feature_pruning_33d"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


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
        src = self.norm2(src + self.dropout2(ff_out))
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

        self.vis_proj = nn.Linear(vis_dim, d_model) if vis_dim > 0 else None
        self.geom_proj = nn.Linear(geom_dim, d_model) if geom_dim > 0 else None
        self.aud_proj = nn.Linear(aud_dim, d_model) if aud_dim > 0 else None

        active_branches = int(vis_dim > 0) + int(geom_dim > 0) + int(aud_dim > 0)
        self.fusion = nn.Linear(d_model * max(1, active_branches), d_model)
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
        branches = []
        offset = 0
        if self.vis_dim > 0:
            x_vis = x_series[:, :, offset:offset + self.vis_dim]
            branches.append(F.gelu(self.vis_proj(x_vis)))
            offset += self.vis_dim
        if self.geom_dim > 0:
            x_geom = x_series[:, :, offset:offset + self.geom_dim]
            branches.append(F.gelu(self.geom_proj(x_geom)))
            offset += self.geom_dim
        if self.aud_dim > 0:
            x_aud = x_series[:, :, offset:offset + self.aud_dim]
            branches.append(F.gelu(self.aud_proj(x_aud)))
            offset += self.aud_dim

        h_fused = self.fusion(torch.cat(branches, dim=-1))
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


class ReelsPrunedDataset(Dataset):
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


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 3) -> float:
    f1s = []
    for c in range(num_classes):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1s.append(2 * prec * rec / max(1e-8, prec + rec))
    return float(np.mean(f1s))


def get_ranked_feature_indices(raw_record: dict, total_dim: int, vis_dim: int, geom_dim: int, aud_dim: int) -> list:
    """讀取 feature_contributions_33d.json / .csv 取得綜合貢獻度排序的特徵索引；若尚未存在則以綜合分數排序。"""
    names = raw_record.get("feature_names")
    default_names = []
    for i in range(vis_dim):
        default_names.append(f"vis_dim_{i}")
    for i in range(geom_dim):
        default_names.append(f"qc_roi_{i}")
    for i in range(aud_dim):
        default_names.append(f"aud_dim_{i}")
    while len(default_names) < total_dim:
        default_names.append(f"feat_{len(default_names)}")
    feat_names = list(names) if isinstance(names, (list, tuple)) and len(names) == total_dim else default_names

    if CONTRIB_JSON_PATH.exists():
        with open(CONTRIB_JSON_PATH, "r", encoding="utf-8") as f:
            c_data = json.load(f)
        ranked_items = c_data.get("features_ranked") or []
        if ranked_items:
            df_c = pd.DataFrame(ranked_items)
            max_g = max(1e-9, float(df_c["grad_x_input"].max()))
            pos_p = df_c["perm_acc_drop"].clip(lower=0.0)
            max_p = max(1e-9, float(pos_p.max()))
            df_c["score"] = 0.5 * (df_c["grad_x_input"] / max_g) + 0.5 * (pos_p / max_p)
            df_c = df_c.sort_values(by="score", ascending=False)
            indices = [int(x) for x in df_c["feat_index"].tolist() if 0 <= int(x) < total_dim]
            for idx in range(total_dim):
                if idx not in indices:
                    indices.append(idx)
            return indices, feat_names

    if CONTRIB_CSV_PATH.exists():
        df_c = pd.read_csv(CONTRIB_CSV_PATH)
        indices = [int(x) for x in df_c["feat_index"].tolist() if 0 <= int(x) < total_dim]
        for idx in range(total_dim):
            if idx not in indices:
                indices.append(idx)
        return indices, feat_names

    return list(range(total_dim)), feat_names


def reorder_by_modality(selected_indices: list, vis_dim: int, geom_dim: int, aud_dim: int):
    """將篩選出的特徵索引按 Visual -> ROI_QC -> Audio 順序排列，並回傳各模態新維度。"""
    vis_idx = sorted([i for i in selected_indices if i < vis_dim])
    geom_idx = sorted([i for i in selected_indices if vis_dim <= i < vis_dim + geom_dim])
    aud_idx = sorted([i for i in selected_indices if vis_dim + geom_dim <= i < vis_dim + geom_dim + aud_dim])
    ordered = vis_idx + geom_idx + aud_idx
    return ordered, len(vis_idx), len(geom_idx), len(aud_idx)


def train_and_eval_subset(
    exp_tag: str,
    selected_indices: list,
    feat_names: list,
    train_records: list,
    val_records: list,
    vis_dim: int,
    geom_dim: int,
    aud_dim: int,
    device: torch.device,
    epochs: int = 30,
) -> dict:
    set_seed(42)
    ordered_idx, new_vis, new_geom, new_aud = reorder_by_modality(selected_indices, vis_dim, geom_dim, aud_dim)
    kept_names = [feat_names[i] for i in ordered_idx]

    train_ds = ReelsPrunedDataset(train_records, ordered_idx)
    val_ds = ReelsPrunedDataset(val_records, ordered_idx, norm_mean=train_ds.norm_mean, norm_std=train_ds.norm_std)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collate_fn)

    model = ReelsDiagnosticTransformer(
        vis_dim=new_vis,
        geom_dim=new_geom,
        aud_dim=new_aud,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        num_classes=3,
        dropout=0.15,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0.0
    best_val_loss_at_best_acc = float("inf")
    best_macro_f1_at_best_acc = 0.0
    min_val_loss = float("inf")
    best_ckpt = OUTPUT_DIR / f"best_model_{exp_tag}.pth"

    for epoch in range(1, epochs + 1):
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
        v_loss_sum, v_total = 0.0, 0
        preds_all, labels_all = [], []
        with torch.no_grad():
            for batch in val_loader:
                s = batch["series"].to(device)
                m = batch["mask"].to(device)
                y = batch["labels"].to(device)
                logits, _, _ = model(s, mask=m)
                v_loss_sum += criterion(logits, y).item() * len(y)
                v_total += len(y)
                preds_all.append(logits.argmax(dim=-1).cpu().numpy())
                labels_all.append(y.cpu().numpy())

        va_loss = v_loss_sum / max(1, v_total)
        y_pred = np.concatenate(preds_all)
        y_true = np.concatenate(labels_all)
        va_acc = float((y_pred == y_true).mean())
        macro_f1 = compute_macro_f1(y_true, y_pred, num_classes=3)

        if va_loss < min_val_loss:
            min_val_loss = va_loss

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_val_loss_at_best_acc = va_loss
            best_macro_f1_at_best_acc = macro_f1
            torch.save(model.state_dict(), best_ckpt)

    with open(OUTPUT_DIR / f"selected_features_{exp_tag}.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "exp_tag": exp_tag,
                "num_features": len(ordered_idx),
                "modality_dims": {"vis_dim": new_vis, "geom_dim": new_geom, "aud_dim": new_aud},
                "selected_indices": ordered_idx,
                "selected_feature_names": kept_names,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    return {
        "exp_tag": exp_tag,
        "num_dims": len(ordered_idx),
        "dims_detail": f"V{new_vis}+Q{new_geom}+A{new_aud}",
        "best_val_acc_pct": round(best_val_acc * 100, 2),
        "macro_f1_at_best_acc": round(best_macro_f1_at_best_acc, 4),
        "val_loss_at_best_acc": round(best_val_loss_at_best_acc, 4),
        "min_val_loss": round(min_val_loss, 4),
    }


def main():
    set_seed(42)
    print("=" * 96)
    print("【執行 v4 全量 33 維 Transformer 特徵精簡實驗（Feature Pruning）】")
    print("=" * 96)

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

    ranked_indices, feat_names = get_ranked_feature_indices(raw_data[0], total_dim, vis_dim, geom_dim, aud_dim)
    print(f"[*] 貢獻度排序前 10 特徵：{[feat_names[i] for i in ranked_indices[:10]]}")
    print(f"[*] 貢獻度最低 6 特徵（優先剔除候選）：{[feat_names[i] for i in ranked_indices[-6:]]}")

    shuffled = list(raw_data)
    random.shuffle(shuffled)
    split_idx = int(len(shuffled) * 0.8)
    train_records = shuffled[:split_idx]
    val_records = shuffled[split_idx:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] 運算裝置：{device} | 輸出目錄：{OUTPUT_DIR}")

    pruning_plans = [
        ("full_33d", ranked_indices[:33]),
        ("prune_bottom8_top25d", ranked_indices[:25]),
        ("prune_bottom15_top18d", ranked_indices[:18]),
        ("prune_bottom19_top14d", ranked_indices[:14]),
    ]

    summary = []
    for tag, sel_idx in pruning_plans:
        print(f"\n[*] 訓練子集 [{tag}]（保留 {len(sel_idx)} 維）...")
        res = train_and_eval_subset(
            exp_tag=tag,
            selected_indices=sel_idx,
            feat_names=feat_names,
            train_records=train_records,
            val_records=val_records,
            vis_dim=vis_dim,
            geom_dim=geom_dim,
            aud_dim=aud_dim,
            device=device,
            epochs=30,
        )
        summary.append(res)
        print(
            f"    -> {tag:<24} ({res['dims_detail']:<12}) | "
            f"Best Val Acc: {res['best_val_acc_pct']:>6.2f}% | Macro-F1: {res['macro_f1_at_best_acc']:.4f} | Min Val Loss: {res['min_val_loss']:.4f}"
        )

    report_path = OUTPUT_DIR / "feature_pruning_comparison.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 96)
    print("【Feature Pruning 實驗對照總結】")
    print("=" * 96)
    print(f"{'實驗組別':<24} | {'維度組成':<12} | {'Best Val Acc':>12} | {'Macro-F1':>8} | {'Min Val Loss':>12}")
    print("-" * 96)
    for r in summary:
        print(
            f"{r['exp_tag']:<24} | {r['dims_detail']:<12} | {r['best_val_acc_pct']:>11.2f}% | "
            f"{r['macro_f1_at_best_acc']:>8.4f} | {r['val_loss_at_best_acc']:>12.4f}"
        )
    print(f"[+] 對照報告已儲存至：{report_path}")
    print("=" * 96)


if __name__ == "__main__":
    main()