#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pruned 14-Feature (V7 + Q2 + A5) 3-Tier Classification on Full 3,000-Video Dataset
------------------------------------------------------------------------------
結合先前實驗中最穩定的兩項核心發現：
1. **完整 3,000 筆資料 + 原本 3 個 tiers（`tier_label` $in {0, 1, 2}$，即 BAD / NEUTRAL / GOOD）**。
2. **精簡 14 維高訊號特徵組（`V7 + Q2 + A5`）**：
   - 優先讀取 `feature_pruning_33d/selected_features_prune_bottom19_top14d.json` 的 `selected_indices`
     （若尚未存在則使用 `[0, 1, 2, 4, 5, 6, 7, 13, 26, 28, 29, 30, 31, 32]`）。
   - 剔除先前確認為噪聲／冗餘的語意維度與 19 個低貢獻視聽／形變維度，保留 7 維視覺、2 維關鍵臉部 QC 與 5 維音訊特徵。
3. **加入早停（Early Stopping by `val_loss`）與穩健正則化**：
   - 避免訓練到後期過擬合，同步記錄每個 Epoch 的 `train_loss`、`train_acc`、`val_loss`、`val_acc` 與 `val_macro_f1`，
     並儲存最佳權重、正規化參數與訓練歷程至獨立目錄 `pruned_3class_14d_3000/`。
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

SELECTED_14D_JSON = TR_BASE / "feature_pruning_33d" / "selected_features_prune_bottom19_top14d.json"
DEFAULT_14D_INDICES = [0, 1, 2, 4, 5, 6, 7, 13, 26, 28, 29, 30, 31, 32]

OUTPUT_DIR = TR_BASE / "pruned_3class_14d_3000"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
DROPOUT = 0.25
MAX_EPOCHS = 35
BATCH_SIZE = 32
LR = 8e-4
WEIGHT_DECAY = 1e-2
PATIENCE = 8
MIN_DELTA = 1e-4
MAX_SEQ_LEN = 120


def set_seed(seed: int = SEED):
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
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = DROPOUT):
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


class PrunedThreeClassTransformer(nn.Module):
    def __init__(
        self,
        vis_dim: int = 7,
        geom_dim: int = 2,
        aud_dim: int = 5,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        num_classes: int = 3,
        dropout: float = DROPOUT,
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
            nn.Linear(32, num_classes),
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


class PrunedThreeClassDataset(Dataset):
    def __init__(self, records, selected_indices, norm_mean=None, norm_std=None, max_len: int = MAX_SEQ_LEN):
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
            "tier_label": int(item["tier_label"]),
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
        labels[i] = b["tier_label"]

    return {"series": padded, "mask": mask, "labels": labels}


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


def load_selected_14d(raw_record: dict, total_dim: int = 33, vis_dim: int = 8, geom_dim: int = 20, aud_dim: int = 5):
    all_names = raw_record.get("feature_names")
    if not (isinstance(all_names, (list, tuple)) and len(all_names) == total_dim):
        all_names = (
            [f"vis_dim_{i}" for i in range(vis_dim)]
            + [f"qc_roi_{i}" for i in range(geom_dim)]
            + [f"aud_dim_{i}" for i in range(aud_dim)]
        )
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


def main():
    set_seed(SEED)
    print("=" * 96)
    print("【啟動精簡 14-Feature（V7+Q2+A5）3-Tier 三分類訓練（完整 3,000 筆資料）】")
    print("=" * 96)

    if not DATASET_PATH.exists():
        print(f"[-] 找不到資料集：{DATASET_PATH}")
        return

    raw_data = torch.load(DATASET_PATH, weights_only=False)
    valid_records = [
        r for r in raw_data
        if r.get("time_series") is not None and r["time_series"].size(0) >= 1 and r.get("tier_label") is not None and int(r["tier_label"]) in (0, 1, 2)
    ]
    if not valid_records:
        print("[-] 沒有可用的三分類資料。")
        return

    print(f"[*] 載入有效三分類影片：{len(valid_records)} 支")

    total_dim = int(valid_records[0]["time_series"].size(1))
    mod_dims = valid_records[0].get("modality_dims")
    if isinstance(mod_dims, dict) and sum(int(v) for v in mod_dims.values()) == total_dim:
        vis_dim, geom_dim, aud_dim = int(mod_dims["vis_dim"]), int(mod_dims["geom_dim"]), int(mod_dims["aud_dim"])
    else:
        vis_dim, geom_dim, aud_dim = 8, 20, 5

    sel_idx, sel_names, new_vis, new_geom, new_aud = load_selected_14d(
        valid_records[0], total_dim, vis_dim, geom_dim, aud_dim
    )
    print(f"[*] 精簡特徵維度：{len(sel_idx)} 維（Visual={new_vis}, ROI_QC={new_geom}, Audio={new_aud}）")
    print(f"[*] 保留特徵清單：{sel_names}")

    shuffled = list(valid_records)
    random.shuffle(shuffled)
    split_idx = int(len(shuffled) * 0.8)
    train_recs = shuffled[:split_idx]
    val_recs = shuffled[split_idx:]
    print(f"[*] 資料切分完成：訓練集={len(train_recs)} 支，驗證集={len(val_recs)} 支")

    train_ds = PrunedThreeClassDataset(train_recs, sel_idx)
    val_ds = PrunedThreeClassDataset(val_recs, sel_idx, norm_mean=train_ds.norm_mean, norm_std=train_ds.norm_std)

    with open(OUTPUT_DIR / "norm_stats_pruned_3class_14d_3000.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_total_samples": len(valid_records),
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
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    model = PrunedThreeClassTransformer(
        vis_dim=new_vis,
        geom_dim=new_geom,
        aud_dim=new_aud,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        num_classes=3,
        dropout=DROPOUT,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)

    best_val_loss = float("inf")
    best_summary = {}
    no_improve = 0
    best_ckpt = OUTPUT_DIR / "best_pruned_3class_14d_3000.pth"
    history = []

    print(f"\n[*] 開始訓練（3 Tiers, 14 Features, {len(valid_records)} Samples, Patience={PATIENCE}）...")
    print("-" * 96)

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0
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

            tr_loss_sum += loss.item() * len(y)
            tr_correct += (logits.argmax(dim=-1) == y).sum().item()
            tr_total += len(y)

        scheduler.step()
        tr_loss = tr_loss_sum / max(1, tr_total)
        tr_acc = tr_correct / max(1, tr_total)

        model.eval()
        va_loss_sum, va_total = 0.0, 0
        preds_all, labels_all = [], []
        with torch.no_grad():
            for batch in val_loader:
                s = batch["series"].to(device)
                m = batch["mask"].to(device)
                y = batch["labels"].to(device)

                logits, _ = model(s, mask=m)
                loss = criterion(logits, y)
                va_loss_sum += loss.item() * len(y)
                va_total += len(y)
                preds_all.append(logits.argmax(dim=-1).cpu().numpy())
                labels_all.append(y.cpu().numpy())

        va_loss = va_loss_sum / max(1, va_total)
        y_pred = np.concatenate(preds_all)
        y_true = np.concatenate(labels_all)
        va_acc = float((y_pred == y_true).mean())
        macro_f1 = compute_macro_f1(y_true, y_pred, num_classes=3)

        improved = va_loss < (best_val_loss - MIN_DELTA)
        if improved:
            best_val_loss = va_loss
            no_improve = 0
            best_summary = {
                "best_epoch": epoch,
                "val_loss": round(va_loss, 4),
                "val_acc_pct": round(va_acc * 100, 2),
                "val_macro_f1": round(macro_f1, 4),
            }
            torch.save(model.state_dict(), best_ckpt)
            mark = "★ (Best val_loss)"
        else:
            no_improve += 1
            mark = f"({no_improve}/{PATIENCE})"

        history.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 6),
            "train_acc": round(tr_acc, 6),
            "val_loss": round(va_loss, 6),
            "val_acc": round(va_acc, 6),
            "val_macro_f1": round(macro_f1, 6),
            "improved": improved,
        })

        if epoch == 1 or epoch % 5 == 0 or improved or no_improve >= PATIENCE:
            print(
                f"Epoch [{epoch:02d}/{MAX_EPOCHS:02d}] | Train Loss: {tr_loss:.4f} Acc: {tr_acc*100:.2f}% | "
                f"Val Loss: {va_loss:.4f} Acc: {va_acc*100:.2f}% Macro-F1: {macro_f1:.4f} {mark}"
            )

        if no_improve >= PATIENCE:
            print(f"\n[!] 連續 {PATIENCE} 輪 val_loss 未改善，早停於 Epoch {epoch}。")
            break

    history_path = OUTPUT_DIR / "training_history_pruned_3class_14d_3000.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_total_samples": len(valid_records),
                "selected_feature_names": sel_names,
                "best": best_summary,
                "history": history,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("-" * 96)
    print(f"[+] 14D 3-Tier 三分類訓練完成（共 {len(valid_records)} 筆資料）！最佳檢查點位於 Epoch {best_summary.get('best_epoch', 0)}：")
    print(f"    - 最佳 Val Loss : {best_summary.get('val_loss', 0.0):.4f}")
    print(f"    - 驗證準確率 Acc: {best_summary.get('val_acc_pct', 0.0):.2f}%")
    print(f"    - Macro-F1      : {best_summary.get('val_macro_f1', 0.0):.4f}")
    print(f"[+] 最佳權重已儲存至：{best_ckpt}")
    print(f"[+] 訓練歷程已儲存至：{history_path}")
    print("=" * 96)


if __name__ == "__main__":
    main()
