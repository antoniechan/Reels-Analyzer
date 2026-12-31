#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Controlled Vanilla Transformer Benchmark: Semantic v1 vs. Semantic v2
---------------------------------------------------------------------
Runs exact apples-to-apples comparisons (same vanilla architectures, seed=42, 80/20 split)
on both 3-class (bad/neutral/good) and binary (GOOD vs BAD) tasks using:
  - `transformer_multimodal_dataset_semantic_v2.pt`
and compares directly against legacy v1 baselines from:
  - `transformer_engine_all_features/training_history.json`
  - `feature_pruning_33d/feature_pruning_comparison.json`
  - `pruned_binary_14d/training_history_pruned_binary_14d.json`

Optimized for CPU via length-bucketed batching, `torch.set_num_threads(4)`, and
4-worker `ProcessPoolExecutor` parallelism.
"""

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import TRANSFORMER_DIR

EXP_DIR = Path(TRANSFORMER_DIR) / "semantic_v2_experiments"
EXP_DIR.mkdir(parents=True, exist_ok=True)
V2_DATASET_PATH = EXP_DIR / "transformer_multimodal_dataset_semantic_v2.pt"

PRUNED_V7Q2_IDX = [0, 1, 2, 4, 5, 6, 7, 13, 26]

_WORKER_RECORDS = None


def _init_worker(dataset_path_str: str):
    global _WORKER_RECORDS
    torch.set_num_threads(4)
    _WORKER_RECORDS = torch.load(dataset_path_str, map_location="cpu", weights_only=False)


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
        return x + self.pe[:, : x.size(1)]


class VanillaEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float):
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
            src, src, src, key_padding_mask=src_key_padding_mask, average_attn_weights=True
        )
        src = self.norm1(src + self.dropout1(attn_out))
        ff_out = self.linear2(self.dropout(F.gelu(self.linear1(src))))
        src = self.norm2(src + self.dropout2(ff_out))
        return src, attn_weights


class VanillaMultimodalTransformer(nn.Module):
    def __init__(
        self,
        vis_dim: int,
        geom_dim: int,
        aud_dim: int,
        num_classes: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.15,
        use_input_dropout: bool = False,
    ):
        super().__init__()
        self.vis_dim = vis_dim
        self.geom_dim = geom_dim
        self.aud_dim = aud_dim

        self.vis_proj = nn.Linear(vis_dim, d_model) if vis_dim > 0 else None
        self.geom_proj = nn.Linear(geom_dim, d_model) if geom_dim > 0 else None
        self.aud_proj = nn.Linear(aud_dim, d_model) if aud_dim > 0 else None

        active = int(vis_dim > 0) + int(geom_dim > 0) + int(aud_dim > 0)
        self.fusion = nn.Linear(d_model * max(1, active), d_model)
        self.pos_encoder = PositionalEncoding(d_model=d_model, max_len=1000)
        self.norm_input = nn.LayerNorm(d_model)
        self.input_dropout = nn.Dropout(dropout) if use_input_dropout else nn.Identity()

        self.layers = nn.ModuleList(
            [VanillaEncoderLayer(d_model, nhead, dim_feedforward, dropout) for _ in range(num_layers)]
        )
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
            branches.append(F.gelu(self.vis_proj(x_series[:, :, offset : offset + self.vis_dim])))
            offset += self.vis_dim
        if self.geom_dim > 0:
            branches.append(F.gelu(self.geom_proj(x_series[:, :, offset : offset + self.geom_dim])))
            offset += self.geom_dim
        if self.aud_dim > 0:
            branches.append(F.gelu(self.aud_proj(x_series[:, :, offset : offset + self.aud_dim])))
            offset += self.aud_dim

        h_fused = self.input_dropout(self.pos_encoder(self.norm_input(self.fusion(torch.cat(branches, dim=-1)))))
        hidden = h_fused
        for layer in self.layers:
            hidden, _ = layer(hidden, src_key_padding_mask=mask)

        if mask is not None:
            valid_mask = (~mask).unsqueeze(-1).float()
            pooled = (hidden * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1.0)
        else:
            pooled = hidden.mean(dim=1)

        return self.classifier(pooled)


def prepare_normalized_samples(records: list, selected_indices: list, series_key: str, label_key: str, norm_mean=None, norm_std=None, max_len: int = 120):
    if norm_mean is None or norm_std is None:
        all_frames = torch.cat([r[series_key][:max_len][:, selected_indices] for r in records], dim=0)
        norm_mean = all_frames.mean(dim=0)
        norm_std = all_frames.std(dim=0).clamp(min=1e-5)

    samples = []
    for r in records:
        ts = (r[series_key][:max_len][:, selected_indices] - norm_mean) / norm_std
        samples.append((ts, int(r[label_key])))
    return samples, norm_mean, norm_std


def make_bucketed_batches(samples: list, batch_size: int, shuffle: bool, rng: np.random.Generator = None):
    n = len(samples)
    lengths = np.array([s[0].size(0) for s in samples], dtype=np.float32)
    if shuffle and rng is not None:
        noisy_lens = lengths + rng.uniform(-8.0, 8.0, size=n)
        order = np.argsort(noisy_lens)
        chunks = [order[i : i + batch_size] for i in range(0, n, batch_size)]
        rng.shuffle(chunks)
    else:
        order = np.argsort(lengths)
        chunks = [order[i : i + batch_size] for i in range(0, n, batch_size)]

    fdim = samples[0][0].size(1)
    batches = []
    for idxs in chunks:
        ml = max(samples[i][0].size(0) for i in idxs)
        bsz = len(idxs)
        padded = torch.zeros(bsz, ml, fdim, dtype=torch.float32)
        mask = torch.ones(bsz, ml, dtype=torch.bool)
        labels = torch.zeros(bsz, dtype=torch.long)
        for bi, si in enumerate(idxs):
            ts, lbl = samples[si]
            slen = ts.size(0)
            padded[bi, :slen] = ts
            mask[bi, :slen] = False
            labels[bi] = lbl
        batches.append((padded, mask, labels))
    return batches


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


def run_3class_worker(args: tuple) -> dict:
    exp_tag, selected_indices, vis_dim, geom_dim, aud_dim, series_key = args
    set_seed(42)
    shuffled = list(_WORKER_RECORDS)
    random.shuffle(shuffled)
    sp = int(len(shuffled) * 0.8)
    tr_recs, va_recs = shuffled[:sp], shuffled[sp:]

    tr_samples, mean, std = prepare_normalized_samples(tr_recs, selected_indices, series_key, "tier_label")
    va_samples, _, _ = prepare_normalized_samples(va_recs, selected_indices, series_key, "tier_label", mean, std)
    val_batches = make_bucketed_batches(va_samples, batch_size=64, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VanillaMultimodalTransformer(
        vis_dim=vis_dim, geom_dim=geom_dim, aud_dim=aud_dim, num_classes=3, dropout=0.15, use_input_dropout=False
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
    rng = np.random.default_rng(42)

    best_val_acc = 0.0
    macro_f1_at_best_acc = 0.0
    val_loss_at_best_acc = float("inf")
    min_val_loss = float("inf")
    best_macro_f1 = 0.0

    for _ep in range(1, 31):
        model.train()
        for padded, mask, labels in make_bucketed_batches(tr_samples, batch_size=32, shuffle=True, rng=rng):
            padded, mask, labels = padded.to(device), mask.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(padded, mask=mask)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        v_loss, v_total = 0.0, 0
        preds_all, labels_all = [], []
        with torch.no_grad():
            for padded, mask, labels in val_batches:
                padded, mask, labels = padded.to(device), mask.to(device), labels.to(device)
                logits = model(padded, mask=mask)
                v_loss += criterion(logits, labels).item() * len(labels)
                v_total += len(labels)
                preds_all.append(logits.argmax(dim=-1).detach().cpu().numpy())
                labels_all.append(labels.detach().cpu().numpy())

        va_loss = v_loss / max(1, v_total)
        y_pred = np.concatenate(preds_all)
        y_true = np.concatenate(labels_all)
        va_acc = float((y_pred == y_true).mean())
        macro_f1 = compute_macro_f1(y_true, y_pred, num_classes=3)

        min_val_loss = min(min_val_loss, va_loss)
        best_macro_f1 = max(best_macro_f1, macro_f1)
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            macro_f1_at_best_acc = macro_f1
            val_loss_at_best_acc = va_loss

    return {
        "exp_tag": exp_tag,
        "num_dims": len(selected_indices),
        "dims_detail": f"V{vis_dim}+Q{geom_dim}+A{aud_dim}",
        "best_val_acc_pct": round(best_val_acc * 100, 2),
        "macro_f1_at_best_acc": round(macro_f1_at_best_acc, 4),
        "best_macro_f1": round(best_macro_f1, 4),
        "val_loss_at_best_acc": round(val_loss_at_best_acc, 4),
        "min_val_loss": round(min_val_loss, 4),
    }


def run_binary_worker(args: tuple) -> dict:
    exp_tag, selected_indices, vis_dim, geom_dim, aud_dim, series_key = args
    bin_records = []
    for r in _WORKER_RECORDS:
        tl = int(r["tier_label"])
        if tl in (0, 2):
            item = dict(r)
            item["binary_label"] = 1 if tl == 2 else 0
            bin_records.append(item)

    set_seed(42)
    random.shuffle(bin_records)
    sp = int(len(bin_records) * 0.8)
    tr_recs, va_recs = bin_records[:sp], bin_records[sp:]

    tr_samples, mean, std = prepare_normalized_samples(tr_recs, selected_indices, series_key, "binary_label")
    va_samples, _, _ = prepare_normalized_samples(va_recs, selected_indices, series_key, "binary_label", mean, std)
    val_batches = make_bucketed_batches(va_samples, batch_size=64, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VanillaMultimodalTransformer(
        vis_dim=vis_dim, geom_dim=geom_dim, aud_dim=aud_dim, num_classes=2, dropout=0.20, use_input_dropout=True
    ).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=35)
    rng = np.random.default_rng(42)

    best_auc = 0.0
    best_acc_overall = 0.0
    best_summary = {}
    min_val_loss = float("inf")

    for epoch in range(1, 36):
        model.train()
        for padded, mask, labels in make_bucketed_batches(tr_samples, batch_size=32, shuffle=True, rng=rng):
            padded, mask, labels = padded.to(device), mask.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(padded, mask=mask)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        v_loss, v_total = 0.0, 0
        probs_all, labels_all = [], []
        with torch.no_grad():
            for padded, mask, labels in val_batches:
                padded, mask, labels = padded.to(device), mask.to(device), labels.to(device)
                logits = model(padded, mask=mask)
                v_loss += criterion(logits, labels).item() * len(labels)
                v_total += len(labels)
                probs_all.append(F.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy())
                labels_all.append(labels.detach().cpu().numpy())

        va_loss = v_loss / max(1, v_total)
        metrics = compute_binary_metrics(np.concatenate(labels_all), np.concatenate(probs_all))
        min_val_loss = min(min_val_loss, va_loss)
        best_acc_overall = max(best_acc_overall, metrics["acc"])

        if metrics["auc"] > best_auc:
            best_auc = metrics["auc"]
            best_summary = {
                "exp_tag": exp_tag,
                "num_dims": len(selected_indices),
                "dims_detail": f"V{vis_dim}+Q{geom_dim}+A{aud_dim}",
                "best_epoch": epoch,
                "val_acc_pct": round(metrics["acc"] * 100, 2),
                "val_auc": round(metrics["auc"], 4),
                "val_f1": round(metrics["f1"], 4),
                "val_precision": round(metrics["precision"], 4),
                "val_recall": round(metrics["recall"], 4),
                "val_loss": round(va_loss, 4),
            }

    best_summary["best_val_acc_pct_any_epoch"] = round(best_acc_overall * 100, 2)
    best_summary["min_val_loss"] = round(min_val_loss, 4)
    return best_summary


def load_legacy_baselines():
    legacy = {"three_class": [], "binary": []}
    pruning_cmp = Path(TRANSFORMER_DIR) / "feature_pruning_33d" / "feature_pruning_comparison.json"
    if pruning_cmp.exists():
        legacy["three_class"] = json.loads(pruning_cmp.read_text(encoding="utf-8"))

    hist_33d = Path(TRANSFORMER_DIR) / "transformer_engine_all_features" / "training_history.json"
    if hist_33d.exists():
        h = json.loads(hist_33d.read_text(encoding="utf-8"))
        best_ep = max(h, key=lambda x: x["val_acc"])
        legacy["three_class_engine_best"] = {
            "epoch": best_ep["epoch"],
            "val_acc_pct": round(best_ep["val_acc"] * 100, 2),
            "val_loss": round(best_ep["val_loss"], 4),
            "min_val_loss": round(min(x["val_loss"] for x in h), 4),
        }

    bin_hist = Path(TRANSFORMER_DIR) / "pruned_binary_14d" / "training_history_pruned_binary_14d.json"
    if bin_hist.exists():
        bh = json.loads(bin_hist.read_text(encoding="utf-8"))
        legacy["binary"].append({"exp_tag": "v1_pruned_binary_14d", **bh["best"]})
    return legacy


def main():
    t0 = time.time()
    print("=" * 96)
    print("【Controlled Vanilla Transformer Benchmark: Semantic v1 vs. Semantic v2 (Parallel Bucketed)】")
    print("=" * 96)

    legacy = load_legacy_baselines()

    three_class_configs = [
        ("v2_vanilla_33d", list(range(33)), 8, 20, 5, "time_series"),
        ("v2_vanilla_14d", PRUNED_V7Q2_IDX + [28, 29, 30, 31, 32], 7, 2, 5, "time_series"),
        ("v2_vanilla_41d", list(range(41)), 8, 20, 13, "time_series_41d"),
        ("v2_vanilla_22d", PRUNED_V7Q2_IDX + list(range(28, 41)), 7, 2, 13, "time_series_41d"),
    ]

    binary_configs = [
        ("v2_vanilla_binary_14d", PRUNED_V7Q2_IDX + [28, 29, 30, 31, 32], 7, 2, 5, "time_series"),
        ("v2_vanilla_binary_33d", list(range(33)), 8, 20, 5, "time_series"),
        ("v2_vanilla_binary_22d", PRUNED_V7Q2_IDX + list(range(28, 41)), 7, 2, 13, "time_series_41d"),
        ("v2_vanilla_binary_41d", list(range(41)), 8, 20, 13, "time_series_41d"),
    ]

    global _WORKER_RECORDS
    if torch.cuda.is_available():
        print(f"[GPU Mode] Running sequentially on CUDA ({torch.cuda.get_device_name(0)})", flush=True)
        _WORKER_RECORDS = torch.load(str(V2_DATASET_PATH), map_location="cpu", weights_only=False)
        print("\n--- [1] 3-Class Vanilla Transformer (80/20 split, seed=42) ---", flush=True)
        three_class_results = [run_3class_worker(cfg) for cfg in three_class_configs]
        for res in three_class_results:
            print(
                f"  {res['exp_tag']:<18} ({res['dims_detail']:<12}) | Val Acc={res['best_val_acc_pct']:>5.2f}% | "
                f"Macro-F1@Best={res['macro_f1_at_best_acc']:.4f} | Best Macro-F1={res['best_macro_f1']:.4f} | MinLoss={res['min_val_loss']:.4f}",
                flush=True,
            )

        print("\n--- [2] Binary GOOD vs BAD Vanilla Transformer (80/20 split, seed=42) ---", flush=True)
        binary_results = [run_binary_worker(cfg) for cfg in binary_configs]
        for res in binary_results:
            print(
                f"  {res['exp_tag']:<22} ({res['dims_detail']:<12}) | Acc={res['val_acc_pct']:>5.2f}% (Peak {res['best_val_acc_pct_any_epoch']:.2f}%) | "
                f"AUC={res['val_auc']:.4f} | F1={res['val_f1']:.4f} | Ep={res['best_epoch']}",
                flush=True,
            )
    else:
        n_workers = min(4, max(1, (os.cpu_count() or 2) // 2))
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(str(V2_DATASET_PATH),)) as pool:
            print(f"\n--- [1] 3-Class Vanilla Transformer (CPU {n_workers} workers, 80/20 split, seed=42) ---")
            three_class_results = list(pool.map(run_3class_worker, three_class_configs))
            for res in three_class_results:
                print(
                    f"  {res['exp_tag']:<18} ({res['dims_detail']:<12}) | Val Acc={res['best_val_acc_pct']:>5.2f}% | "
                    f"Macro-F1@Best={res['macro_f1_at_best_acc']:.4f} | Best Macro-F1={res['best_macro_f1']:.4f} | MinLoss={res['min_val_loss']:.4f}"
                )

            print(f"\n--- [2] Binary GOOD vs BAD Vanilla Transformer (CPU {n_workers} workers, 80/20 split, seed=42) ---")
            binary_results = list(pool.map(run_binary_worker, binary_configs))
            for res in binary_results:
                print(
                    f"  {res['exp_tag']:<22} ({res['dims_detail']:<12}) | Acc={res['val_acc_pct']:>5.2f}% (Peak {res['best_val_acc_pct_any_epoch']:.2f}%) | "
                    f"AUC={res['val_auc']:.4f} | F1={res['val_f1']:.4f} | Ep={res['best_epoch']}"
                )

    out = {
        "legacy_v1_baselines": legacy,
        "semantic_v2_three_class": three_class_results,
        "semantic_v2_binary": binary_results,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = EXP_DIR / "vanilla_v2_comparison.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[+] Saved vanilla v2 comparison to: {out_path} (elapsed {out['elapsed_sec']:.1f}s)")
    print("=" * 96)


if __name__ == "__main__":
    main()
