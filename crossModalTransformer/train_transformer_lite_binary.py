#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Binary Classification (GOOD vs. BAD) Using Pruned Compact 14-Feature Model (V7+Q2+A5)
-------------------------------------------------------------------------------------
基於先前 Feature Pruning 實驗中表現最佳的 14 維高訊號特徵子集（`prune_bottom19_top14d`：
7 Visual + 2 ROI_QC + 5 Audio，剔除 19 個低貢獻冗餘維度與語意噪聲）：
1. **自動載入精簡特徵索引**：
   - 優先讀取 `feature_pruning_33d/selected_features_prune_bottom19_top14d.json` 的 `selected_indices`；
     若尚未存在，則自動退回對應的 14 維索引 `[0, 1, 2, 4, 5, 6, 7, 13, 26, 28, 29, 30, 31, 32]`。
2. **二分類標籤篩選與訓練**：
   - 過濾保留 `GOOD`（`tier_label == 2` 或 `tier_name == "good"` -> 映射到 `1`）與 `BAD`（`tier_label == 0` 或 `tier_name == "bad"` -> 映射到 `0`），
     排除中間過渡的 `NEUTRAL` 樣本。
   - 採用 `ReelsDiagnosticTransformer` 精簡模態維度配置（`vis_dim=7, geom_dim=2, aud_dim=5`），搭配二分類交叉熵損失、
     `ROC-AUC`、`F1`、`Precision`、`Recall` 與 `Accuracy` 評估，並儲存最佳權重、正規化參數與訓練歷程至 `pruned_binary_14d/`。
"""

import sys
import json
import math
import random
from pathlib import Path
import numpy as np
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

OUTPUT_DIR = Path(TRANSFORMER_DIR) / "pruned_binary_14d"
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
            "binary_label": int(item["binary_label"]),
        }


def collate_fn(batch):
    max_len = max(b["series"].size(0) for b in batch)
    bsz = len(batch)
    fdim = batch[0]["series"].size(1)

    padded = torch.zeros(bsz, max_len, fdim, dtype=torch.float32)
    mask = torch.ones(bsz, max_len, dtype=torch.bool)
    labels = torch.zeros(bsz, dtype=torch.long)

    for i, b in enumerate(batch):
        slen = b["series"].size(0)
        padded[i, :slen] = b["series"]
        mask[i, :slen] = False
        labels[i] = b["binary_label"]

    return {"series": padded, "mask": mask, "labels": labels}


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


def load_selected_14d(total_dim: int = 33, vis_dim: int = 8, geom_dim: int = 20, aud_dim: int = 5):
    if SELECTED_14D_JSON.exists():
        with open(SELECTED_14D_JSON, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        indices = [int(i) for i in cfg.get("selected_indices", DEFAULT_14D_INDICES) if 0 <= int(i) < total_dim]
        names = cfg.get("selected_feature_names", [f"feat_{i}" for i in indices])
    else:
        indices = [i for i in DEFAULT_14D_INDICES if i < total_dim]
        names = [f"feat_{i}" for i in indices]

    vis_idx = sorted([i for i in indices if i < vis_dim])
    geom_idx = sorted([i for i in indices if vis_dim <= i < vis_dim + geom_dim])
    aud_idx = sorted([i for i in indices if vis_dim + geom_dim <= i < vis_dim + geom_dim + aud_dim])
    ordered = vis_idx + geom_idx + aud_idx
    return ordered, names, len(vis_idx), len(geom_idx), len(aud_idx)


def main():
    set_seed(42)
    print("=" * 92)
    print("【啟動精簡版 14-Feature Model 二分類訓練（GOOD vs. BAD）】")
    print("=" * 92)

    if not DATASET_PATH.exists():
        print(f"[-] 找不到資料集：{DATASET_PATH}")
        return

    raw_data = torch.load(DATASET_PATH, weights_only=False)
    binary_records = filter_binary_records(raw_data)
    if len(binary_records) < 10:
        print("[-] 可用於二分類（GOOD vs. BAD）的有效樣本不足。")
        return

    n_good = sum(1 for r in binary_records if r["binary_label"] == 1)
    n_bad = len(binary_records) - n_good
    print(f"[*] 二分類樣本數：{len(binary_records)} 支（GOOD=1: {n_good}, BAD=0: {n_bad}）")

    total_dim = int(binary_records[0]["time_series"].size(1))
    mod_dims = binary_records[0].get("modality_dims")
    if isinstance(mod_dims, dict) and sum(int(v) for v in mod_dims.values()) == total_dim:
        vis_dim, geom_dim, aud_dim = int(mod_dims["vis_dim"]), int(mod_dims["geom_dim"]), int(mod_dims["aud_dim"])
    else:
        vis_dim, geom_dim, aud_dim = 8, 20, 5

    sel_idx, sel_names, new_vis, new_geom, new_aud = load_selected_14d(total_dim, vis_dim, geom_dim, aud_dim)
    print(f"[*] 精簡特徵維度：{len(sel_idx)} 維（Visual={new_vis}, ROI_QC={new_geom}, Audio={new_aud}）")
    print(f"[*] 保留特徵清單：{sel_names}")

    random.shuffle(binary_records)
    split_idx = int(len(binary_records) * 0.8)
    train_recs = binary_records[:split_idx]
    val_recs = binary_records[split_idx:]

    train_ds = PrunedBinaryDataset(train_recs, sel_idx)
    val_ds = PrunedBinaryDataset(val_recs, sel_idx, norm_mean=train_ds.norm_mean, norm_std=train_ds.norm_std)

    with open(OUTPUT_DIR / "norm_stats_pruned_binary_14d.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "selected_indices": sel_idx,
                "selected_feature_names": sel_names,
                "modality_dims": {"vis_dim": new_vis, "geom_dim": new_geom, "aud_dim": new_aud},
                "mean": train_ds.norm_mean.tolist(),
                "std": train_ds.norm_std.tolist(),
                "num_train": len(train_recs),
                "num_val": len(val_recs),
            },
            f,
            indent=2,
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collate_fn)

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

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=35)

    epochs = 35
    best_auc = 0.0
    best_summary = {}
    best_ckpt = OUTPUT_DIR / "best_pruned_binary_14d.pth"
    history = []

    print("\n[*] 開始訓練精簡版 14-Feature 二分類模型...")
    print("-" * 92)

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0
        for batch in train_loader:
            s = batch["series"].to(device)
            m = batch["mask"].to(device)
            y = batch["binary_label"].to(device) if "binary_label" in batch else batch["labels"].to(device)

            optimizer.zero_grad()
            logits, _ = model(s, mask=m)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            tr_loss_sum += loss.item() * len(y)
            tr_correct += (logits.argmax(dim=-1) == y).sum().item()
            tr_total += len(y)

        scheduler.step()
        tr_loss = tr_loss_sum / max(1, tr_total)
        tr_acc = tr_correct / max(1, tr_total)

        model.eval()
        va_loss_sum, va_total = 0.0, 0
        probs_all, labels_all = [], []
        with torch.no_grad():
            for batch in val_loader:
                s = batch["series"].to(device)
                m = batch["mask"].to(device)
                y = batch["labels"].to(device)

                logits, _ = model(s, mask=m)
                loss = criterion(logits, y)
                va_loss_sum += loss.item() * len(y)
                va_total += len(y)
                probs_all.append(F.softmax(logits, dim=-1)[:, 1].cpu().numpy())
                labels_all.append(y.cpu().numpy())

        va_loss = va_loss_sum / max(1, va_total)
        metrics = compute_binary_metrics(np.concatenate(labels_all), np.concatenate(probs_all))

        history.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 6),
            "train_acc": round(tr_acc, 6),
            "val_loss": round(va_loss, 6),
            "val_acc": round(metrics["acc"], 6),
            "val_auc": round(metrics["auc"], 6),
            "val_f1": round(metrics["f1"], 6),
            "val_precision": round(metrics["precision"], 6),
            "val_recall": round(metrics["recall"], 6),
        })

        mark = ""
        if metrics["auc"] > best_auc:
            best_auc = metrics["auc"]
            best_summary = {
                "best_epoch": epoch,
                "val_loss": round(va_loss, 4),
                "val_acc_pct": round(metrics["acc"] * 100, 2),
                "val_auc": round(metrics["auc"], 4),
                "val_f1": round(metrics["f1"], 4),
                "val_precision": round(metrics["precision"], 4),
                "val_recall": round(metrics["recall"], 4),
            }
            torch.save(model.state_dict(), best_ckpt)
            mark = "★ (Best AUC)"

        if epoch == 1 or epoch % 5 == 0 or mark != "":
            print(
                f"Epoch [{epoch:02d}/{epochs:02d}] | Train Loss: {tr_loss:.4f} Acc: {tr_acc*100:.2f}% | "
                f"Val Loss: {va_loss:.4f} Acc: {metrics['acc']*100:.2f}% AUC: {metrics['auc']:.4f} "
                f"F1: {metrics['f1']:.4f} {mark}"
            )

    history_path = OUTPUT_DIR / "training_history_pruned_binary_14d.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump({"best": best_summary, "history": history}, f, ensure_ascii=False, indent=2)

    print("-" * 92)
    print(f"[+] 精簡 14 維二分類訓練完成！最佳表現（Epoch {best_summary.get('best_epoch', 0)}）：")
    print(f"    - Val Acc      : {best_summary.get('val_acc_pct', 0.0):.2f}%")
    print(f"    - ROC-AUC      : {best_summary.get('val_auc', 0.5):.4f}")
    print(f"    - F1 Score     : {best_summary.get('val_f1', 0.0):.4f}")
    print(f"    - Val Loss     : {best_summary.get('val_loss', 0.0):.4f}")
    print(f"[+] 最佳權重已儲存至：{best_ckpt}")
    print(f"[+] 訓練歷程已儲存至：{history_path}")
    print("=" * 92)


if __name__ == "__main__":
    main()