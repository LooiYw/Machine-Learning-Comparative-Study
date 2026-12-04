# -*- coding: utf-8 -*-
"""
############## 以下所有代码由AI辅助debug (*/ω＼*)


MTL v6

输出：本脚本旁 MTL_tuning/（--output-dir 可更改）
------------------------------------------------
history.csv          每个 trial 一行：参数、状态、最佳 val 指标、耗时
epoch_history.csv    每个 trial 的逐 epoch 训练/验证记录
batch_benchmark.csv  每次 batch size 测速结果
batch_summary.csv    吞吐量汇总及选中的 batch size
best_params.json     最佳完成 trial 的参数、epoch、验证指标、总耗时
run_summary.json     本次及累计运行耗时
batch_selection.json 固定 batch size、样本单位及选择规则
run_config.json      数据/特征指纹、搜索空间、运行配置
optuna.db            可通过 --resume 恢复的 SQLite study


Optuna API reference:
https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

try:
    import optuna
except ImportError as exc:
    raise SystemExit('Missing Optuna. Install with: python -m pip install "optuna>=3.0"') from exc


SCRIPT_VERSION = 2
MODEL_NAME = "MTL"
SAMPLE_UNIT = "rating_interactions"
BASE_DIR = Path(__file__).resolve().parent
BASELINE = {"lr": 1e-3, "weight_decay": 1e-5, "hidden_dim": 128,
            "latent_dim": 32, "like_loss_weight": 0.5,
    "optimizer": "Adam", "activation": "ReLU",
}
SEARCH_SPACE = {
    "lr": [1e-4, 1e-2],
    "weight_decay": [1e-7, 1e-3],
    "hidden_dim": [64, 128, 256],
    "latent_dim": [16, 32, 64],
    "like_loss_weight": [0.1, 1.0],
    "optimizer": ["Adam", "AdamW", "Adagrad", "RMSProp", "SGD with Momentum"],
    "activation": ["ReLU", "LeakyReLU", "PReLU", "GELU", "SiLU", "Mish", "ELU"],
}
STUDY_NAME = "mtl_tpe_val"


def make_activation(name):
    """Create a separate module per hidden layer, including independent PReLU weights."""
    activations = {
        "ReLU": nn.ReLU,
        "LeakyReLU": nn.LeakyReLU,
        "PReLU": nn.PReLU,
        "GELU": nn.GELU,
        "SiLU": nn.SiLU,
        "Mish": nn.Mish,
        "ELU": nn.ELU,
    }
    if name not in activations:
        raise ValueError(f"Unknown activation: {name}")
    return activations[name]()


def make_optimizer(model, params):
    """Tune optimizer type; keep lr/weight_decay searches and fix SGD momentum to 0.9."""
    optimizers = {
        "Adam": torch.optim.Adam,
        "AdamW": torch.optim.AdamW,
        "Adagrad": torch.optim.Adagrad,
        "RMSProp": torch.optim.RMSprop,
        "SGD with Momentum": torch.optim.SGD,
    }
    name = params["optimizer"]
    if name not in optimizers:
        raise ValueError(f"Unknown optimizer: {name}")
    kwargs = {"lr": params["lr"], "weight_decay": params["weight_decay"]}
    if name == "SGD with Momentum":
        kwargs["momentum"] = 0.9
    return optimizers[name](model.parameters(), **kwargs)


def resolve_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else BASE_DIR / path).resolve()


def save_json(path, payload):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def save_csv(path, rows, columns=None):
    temporary = path.with_name(path.name + ".tmp")
    pd.DataFrame(rows, columns=columns).to_csv(temporary, index=False)
    os.replace(temporary, path)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def release_memory(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def is_out_of_memory(exc):
    return isinstance(exc, MemoryError) or "out of memory" in str(exc).lower()


def read_mapping(path, id_column, index_column, size, unk_index):
    table = pd.read_csv(path, dtype={id_column: "Int64"})
    required = {id_column, index_column, "is_unk"}
    if not required.issubset(table.columns):
        raise ValueError(f"{path.name}: missing mapping columns")
    table = table.sort_values(index_column).reset_index(drop=True)
    if not np.array_equal(table[index_column].to_numpy(), np.arange(size)):
        raise ValueError(f"{path.name}: indices must be complete and contiguous")
    unknown = np.arange(size) == unk_index
    if (not np.array_equal(table.is_unk.to_numpy(), unknown.astype(int))
            or not np.array_equal(table[id_column].isna().to_numpy(), unknown)):
        raise ValueError(f"{path.name}: UNK does not match metadata")
    known = table.loc[~unknown, id_column]
    if known.duplicated().any() or (known <= 0).any():
        raise ValueError(f"{path.name}: duplicate or invalid IDs")
    return table[id_column].to_numpy(dtype=np.int64, na_value=-1)


def read_features(path, index_column, id_column, ids, columns):
    """Use only encoded, aligned features from the existing preprocessing outputs."""
    forbidden = {"rating", "user_avg", "movie_avg", "age", "userId", "movieId",
                 "user_idx", "item_idx", "split", "is_unk"}
    if not columns or len(columns) != len(set(columns)) or forbidden.intersection(columns):
        raise ValueError(f"{path.name}: feature list contains target/ID/unencoded values")
    table = pd.read_parquet(path, engine="pyarrow")
    if not {index_column, id_column, *columns}.issubset(table.columns):
        raise ValueError(f"{path.name}: missing feature or index columns")
    table = table.sort_values(index_column).reset_index(drop=True)
    if not np.array_equal(table[index_column].to_numpy(), np.arange(len(ids))):
        raise ValueError(f"{path.name}: row indices do not match mapping")
    if not np.array_equal(table[id_column].to_numpy(dtype=np.int64, na_value=-1), ids):
        raise ValueError(f"{path.name}: original IDs do not match mapping")
    values = table[columns].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"{path.name}: non-finite feature values")
    return table, values


def make_dataset(frame):
    return TensorDataset(
        torch.tensor(frame.user_idx.to_numpy(), dtype=torch.long),
        torch.tensor(frame.item_idx.to_numpy(), dtype=torch.long),
        torch.tensor(frame.rating.to_numpy(), dtype=torch.float32),
    )


@dataclass
class TuningData:
    user_features: torch.Tensor
    item_features: torch.Tensor
    metadata: dict
    train: TensorDataset
    val: TensorDataset
    candidates: np.ndarray
    positives: dict
    seen_positions: dict
    fingerprint: str
    info: dict


def load_train_val(args):
    """Select only train/val rows; verify that R contains exactly train ratings."""
    if args.data_path:
        path = resolve_path(args.data_path)
        directory = path.parent
        if args.processed_dir and resolve_path(args.processed_dir) != directory:
            raise ValueError("--data-path and --processed-dir must refer to the same directory")
    else:
        directory = resolve_path(args.processed_dir or "data/processed")
        path = directory / "uncleaned_ratings.parquet"
    required = [path, directory / "metadata.json", directory / "R_train.npz",
                directory / "user_mapping.csv", directory / "item_mapping.csv",
                directory / "user_features.parquet", directory / "item_features.parquet"]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Run your existing preprocessing first. Missing: " + ", ".join(missing))
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("schema_version") != 2:
        raise ValueError("Expected preprocessing schema_version=2")
    n_users, n_items = int(metadata["n_users"]), int(metadata["n_items"])
    unk_u, unk_i = int(metadata["unk_user_idx"]), int(metadata["unk_item_idx"])
    if min(n_users, n_items) < 2 or (unk_u, unk_i) != (n_users - 1, n_items - 1):
        raise ValueError("Invalid catalog dimensions / UNK indices")
    user_ids = read_mapping(directory / "user_mapping.csv", "userId", "user_idx", n_users, unk_u)
    item_ids = read_mapping(directory / "item_mapping.csv", "movieId", "item_idx", n_items, unk_i)
    columns = ["userId", "movieId", "rating", "split", "user_idx", "item_idx"]
    # Never fall back to loading the full parquet and filtering it afterwards.
    frame = pd.read_parquet(path, engine="pyarrow", columns=columns,
                            filters=[("split", "in", ["train", "val"])])
    if frame.isna().any().any() or set(frame["split"].astype(str)) != {"train", "val"}:
        raise ValueError("Need non-empty, complete train and val splits")
    if not frame.rating.between(1, 5).all() or not np.equal(frame.rating, np.floor(frame.rating)).all():
        raise ValueError("Expected integer MovieLens ratings from 1 to 5")
    if frame.duplicated(["userId", "movieId"]).any():
        raise ValueError("Duplicate train/val user-item pairs; potential validation leakage")
    for column, size in [("user_idx", n_users), ("item_idx", n_items)]:
        values = frame[column].to_numpy()
        if not (np.isfinite(values).all() and np.equal(values, np.floor(values)).all()
                and (values >= 0).all() and (values < size).all()):
            raise ValueError(f"Invalid {column}")
        frame[column] = values.astype(np.int64)
    if (not np.array_equal(user_ids[frame.user_idx], frame.userId.to_numpy())
            or not np.array_equal(item_ids[frame.item_idx], frame.movieId.to_numpy())):
        raise ValueError("Mappings do not align with train/val IDs")
    train = frame.loc[frame["split"] == "train"].copy()
    val = frame.loc[frame["split"] == "val"].copy()
    matrix = sparse.load_npz(directory / "R_train.npz").tocsr().astype(np.float32)
    if (matrix.shape != (n_users, n_items)
            or list(matrix.shape) != metadata["R_train"]["shape"]
            or not matrix.has_canonical_format or not np.isfinite(matrix.data).all()):
        raise ValueError("Invalid R_train shape / sparse format / values")
    observed = np.asarray(matrix[train.user_idx.to_numpy(), train.item_idx.to_numpy()]).ravel()
    if matrix.nnz != len(train) or not np.array_equal(observed, train.rating.to_numpy(np.float32)):
        raise ValueError("R_train must contain exactly train ratings; extra or held-out entries are forbidden")
    if matrix[unk_u, :].nnz or matrix[:, unk_i].nnz:
        raise ValueError("UNK row/column must contain no train ratings")
    warm_users = np.asarray(matrix.getnnz(axis=1)).ravel() > 0
    warm_items = np.asarray(matrix.getnnz(axis=0)).ravel() > 0
    user_table, user_features = read_features(
        directory / "user_features.parquet", "user_idx", "userId", user_ids,
        metadata["user_feature_columns"])
    item_table, item_features = read_features(
        directory / "item_features.parquet", "item_idx", "movieId", item_ids,
        metadata["item_feature_columns"])
    if ("is_cold_user" not in user_table
            or not np.array_equal(user_table.is_cold_user.to_numpy(), (~warm_users).astype(int))):
        raise ValueError("is_cold_user does not match R_train")
    if ("is_cold_item" not in item_table
            or not np.array_equal(item_table.is_cold_item.to_numpy(), (~warm_items).astype(int))):
        raise ValueError("is_cold_item does not match R_train")
    keep = warm_users[val.user_idx.to_numpy()] & warm_items[val.item_idx.to_numpy()]
    total_val = len(val)
    val = val.loc[keep].reset_index(drop=True)
    if val.empty:
        raise ValueError("No warm-start validation interactions")
    positives = val.loc[val.rating >= 4].groupby("user_idx")["item_idx"].agg(set).to_dict()
    candidates = np.flatnonzero(warm_items)
    positions = np.full(n_items, -1, dtype=np.int64)
    positions[candidates] = np.arange(len(candidates))
    seen = {int(u): positions[matrix.getrow(u).indices] for u in positives}
    # Fingerprint train/val, structural mappings and consumed features; never test labels/counts.
    digest = hashlib.sha256()
    canonical = frame[columns].copy()
    canonical["split"] = canonical["split"].astype(str)
    digest.update(pd.util.hash_pandas_object(canonical, index=False).to_numpy().tobytes())
    digest.update(user_ids.tobytes())
    digest.update(item_ids.tobytes())
    digest.update(user_features.tobytes())
    digest.update(item_features.tobytes())
    digest.update(json.dumps([metadata["user_feature_columns"], metadata["item_feature_columns"]],
                             ensure_ascii=False).encode("utf-8"))
    info = {"n_users": n_users, "n_items": n_items, "train_rows": len(train),
            "val_rows_original": total_val, "val_rows_warm": len(val),
            "val_rows_cold_dropped": total_val - len(val), "ranking_users": len(positives),
            "val_users_without_positive": int(val.user_idx.nunique() - len(positives)),
            "warm_items": len(candidates), "processed_dir": str(directory), "data_path": str(path)}
    info.update({"model": MODEL_NAME, "sample_unit": SAMPLE_UNIT,
                 "training_samples": len(train)})
    print("Data:", json.dumps(info, ensure_ascii=False), flush=True)
    return TuningData(torch.from_numpy(user_features), torch.from_numpy(item_features), metadata,
                      make_dataset(train), make_dataset(val), candidates, positives, seen, digest.hexdigest(), info)


class MTL(nn.Module):
    """Uploaded v6 ID embeddings/shared MLP with rating and like/dislike heads."""

    def __init__(self, data, hidden_dim=128, latent_dim=32, like_loss_weight=0.5, activation="ReLU"):
        super().__init__()
        self.metadata = data.metadata
        n_users, n_items = int(data.metadata["n_users"]), int(data.metadata["n_items"])
        self.register_buffer("user_features", data.user_features)
        self.register_buffer("item_features", data.item_features)
        self.like_loss_weight = like_loss_weight
        unk_u, unk_i = int(data.metadata["unk_user_idx"]), int(data.metadata["unk_item_idx"])
        self.user_embedding = nn.Embedding(n_users, latent_dim, padding_idx=unk_u)
        self.item_embedding = nn.Embedding(n_items, latent_dim, padding_idx=unk_i)
        nn.init.normal_(self.user_embedding.weight, std=0.05)
        nn.init.normal_(self.item_embedding.weight, std=0.05)
        with torch.no_grad():
            self.user_embedding.weight[unk_u].zero_()
            self.item_embedding.weight[unk_i].zero_()
        input_dim = latent_dim * 2 + self.user_features.shape[1] + self.item_features.shape[1]
        self.shared = nn.Sequential(nn.Linear(input_dim, hidden_dim), make_activation(activation),
                                    nn.Linear(hidden_dim, latent_dim), make_activation(activation))
        self.rating_head = nn.Linear(latent_dim, 1)
        self.like_head = nn.Linear(latent_dim, 1)

    def forward(self, u, i):
        inputs = torch.cat([self.user_embedding(u), self.item_embedding(i),
                            self.user_features[u], self.item_features[i]], dim=-1)
        features = self.shared(inputs)
        rating = 1.0 + 4.0 * torch.sigmoid(self.rating_head(features).squeeze(-1))
        logits = self.like_head(features).squeeze(-1)
        return rating, logits

    def make_cache(self):
        return None

    def predict(self, u, i, cache):
        return self(u, i)[0]


def build_model(data, params):
    return MTL(data, hidden_dim=params["hidden_dim"], latent_dim=params["latent_dim"],
               like_loss_weight=params["like_loss_weight"], activation=params["activation"])


def make_loader(dataset, batch_size, seed, device, shuffle=False):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      pin_memory=device.type == "cuda", generator=generator, drop_last=False)


def training_step(model, batch, optimizer, device):
    u, i, truth = (x.to(device, non_blocking=True) for x in batch)
    optimizer.zero_grad(set_to_none=True)
    rating, logits = model(u, i)
    loss = F.mse_loss(rating, truth) + model.like_loss_weight * F.binary_cross_entropy_with_logits(
        logits, (truth >= 4).float())
    loss.backward()
    optimizer.step()
    return loss.detach(), len(truth)


def train_epoch(model, loader, optimizer, device):
    model.train()
    total = torch.zeros((), device=device)
    count = 0
    for batch in loader:
        loss, size = training_step(model, batch, optimizer, device)
        total += loss * size
        count += size
    return total.item() / count


def benchmark_once(data, batch_size, args, device, repeat):
    """Time real DataLoader + transfer + forward + backward + Adam updates."""
    model = optimizer = loader = iterator = None
    try:
        seed_everything(args.seed + repeat)
        benchmark_params = {**BASELINE, "hidden_dim": max(SEARCH_SPACE["hidden_dim"])}
        benchmark_params["latent_dim"] = max(SEARCH_SPACE["latent_dim"])
        model = build_model(data, benchmark_params).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=BASELINE["lr"], weight_decay=BASELINE["weight_decay"])
        loader = make_loader(data.train, batch_size, args.seed + repeat, device, shuffle=True)
        iterator = iter(loader)
        model.train()

        def next_batch():
            nonlocal iterator
            try:
                return next(iterator)
            except StopIteration:
                iterator = iter(loader)
                return next(iterator)

        for _ in range(args.warmup_steps):
            training_step(model, next_batch(), optimizer, device)
        synchronize(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        count = 0
        total_loss = torch.zeros((), device=device)
        for _ in range(args.benchmark_steps):
            loss, size = training_step(model, next_batch(), optimizer, device)
            total_loss += loss * size
            count += size
        synchronize(device)
        elapsed = time.perf_counter() - start
        if not math.isfinite(total_loss.item() / count):
            raise FloatingPointError("Non-finite training loss during batch benchmark")
        return {"batch_size": batch_size, "repeat": repeat + 1, "status": "OK",
                "samples": count, "sample_unit": SAMPLE_UNIT, "seconds": elapsed, "samples_per_second": count / elapsed,
                "peak_cuda_MiB": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None,
                "error": ""}
    finally:
        del model, optimizer, loader, iterator
        release_memory(device)


def benchmark_batches(data, args, device, output):
    candidates = sorted({min(b, len(data.train)) for b in args.batch_sizes})
    records, summaries = [], []
    # Shuffle measurement order each repeat to reduce systematic warm-device bias.
    schedule_rng = random.Random(args.seed)
    failed = set()
    for repeat in range(args.benchmark_repeats):
        order = candidates.copy()
        schedule_rng.shuffle(order)
        for batch_size in order:
            if batch_size in failed:
                continue
            try:
                record = benchmark_once(data, batch_size, args, device, repeat)
            except (RuntimeError, MemoryError) as exc:
                if not is_out_of_memory(exc):
                    raise
                failed.add(batch_size)
                record = {"batch_size": batch_size, "repeat": repeat + 1, "sample_unit": SAMPLE_UNIT, "status": "OOM", "error": str(exc)[:500]}
            records.append(record)
            save_csv(output / "batch_benchmark.csv", records)
            print(f"Benchmark batch={batch_size}, repeat={repeat + 1}: "
                  f"{record.get('samples_per_second', 0):,.1f} {SAMPLE_UNIT}/s ({record['status']})", flush=True)
    release_memory(device)
    for batch_size in candidates:
        good = [r for r in records if r["batch_size"] == batch_size and r["status"] == "OK"]
        valid = batch_size not in failed and len(good) == args.benchmark_repeats
        rate = float(np.median([r["samples_per_second"] for r in good])) if valid else None
        summaries.append({"batch_size": batch_size, "status": "OK" if valid else "OOM",
                          "sample_unit": SAMPLE_UNIT, "successful_repeats": len(good), "median_samples_per_second": rate,
                          "estimated_train_epoch_seconds": len(data.train) / rate if rate else None,
                          "selected": False})
    valid = [r for r in summaries if r["status"] == "OK"]
    if not valid:
        save_csv(output / "batch_summary.csv", summaries)
        raise RuntimeError("No batch size fits. Try --batch-sizes 16 32 64, or reduce the search dimensions.")
    fastest = max(r["median_samples_per_second"] for r in valid)
    cutoff = fastest * (1.0 - args.throughput_tolerance)
    selected = min(r["batch_size"] for r in valid if r["median_samples_per_second"] >= cutoff)
    for row in summaries:
        row["selected"] = row["batch_size"] == selected
    save_csv(output / "batch_summary.csv", summaries)
    selection = {"batch_size": selected, "sample_unit": SAMPLE_UNIT, "fastest_samples_per_second": fastest,
                 "throughput_cutoff": cutoff, "throughput_tolerance": args.throughput_tolerance,
                 "rule": "smallest batch within tolerance of fastest median training throughput",
                 "benchmark_hidden_dim": max(SEARCH_SPACE["hidden_dim"]),
                 "benchmark_latent_dim": max(SEARCH_SPACE["latent_dim"]),
                 "benchmark_like_loss_weight": BASELINE["like_loss_weight"]}
    save_json(output / "batch_selection.json", selection)
    return selected


def ranking_scores(model, users, items, cache, batch_size):
    """Score every user/item pair in bounded chunks without candidate sampling."""
    n_items = len(items)
    total = len(users) * n_items
    scores = np.empty(total, dtype=np.float32)
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        positions = torch.arange(start, end, device=items.device)
        u = users[torch.div(positions, n_items, rounding_mode="floor")]
        i = items[positions.remainder(n_items)]
        scores[start:end] = model.predict(u, i, cache).cpu().numpy()
    return scores.reshape(len(users), n_items)


@torch.no_grad()
def validate(model, data, args, device):
    """Full warm catalog validation. No test frame/labels are accepted here."""
    model.eval()
    cache = model.make_cache()
    squared = absolute = correct = binary_correct = count = 0
    for u, i, truth in make_loader(data.val, args.eval_batch_size, args.seed, device):
        pred = model.predict(u.to(device), i.to(device), cache).clamp(1, 5).cpu().double()
        truth = truth.double()
        if not torch.isfinite(pred).all():
            raise FloatingPointError("Non-finite validation predictions")
        squared += (pred - truth).square().sum().item()
        absolute += (pred - truth).abs().sum().item()
        correct += (torch.floor(pred + 0.5) == truth).sum().item()
        binary_correct += ((pred >= 4) == (truth >= 4)).sum().item()
        count += len(truth)
    metrics = {"RMSE": math.sqrt(squared / count), "MAE": absolute / count,
               "Accuracy": correct / count, "BinaryAccuracy": binary_correct / count,
               "rating_count": count}
    candidates = data.candidates
    items = torch.as_tensor(candidates, dtype=torch.long, device=device)
    users = sorted(data.positives)
    values = []
    # Evaluate user blocks, still against ALL warm items; this is not sampling.
    for start in range(0, len(users), args.eval_user_batch_size):
        block = users[start:start + args.eval_user_batch_size]
        uu = torch.tensor(block, dtype=torch.long, device=device)
        scores = ranking_scores(model, uu, items, cache, args.eval_batch_size)
        if not np.isfinite(scores).all():
            raise FloatingPointError("Non-finite validation ranking scores")
        for index, user in enumerate(block):
            scores[index, data.seen_positions[user]] = -np.inf
            available = np.flatnonzero(np.isfinite(scores[index]))
            # Descending continuous rating, then ascending item_idx for ties.
            order = np.lexsort((candidates[available], -scores[index, available]))[:args.k]
            top = candidates[available[order]]
            relevant = data.positives[user]
            hits = np.array([item in relevant for item in top], dtype=float)
            n_hits = float(hits.sum())
            precision, recall = n_hits / args.k, n_hits / len(relevant)
            dcg = float((hits / np.log2(np.arange(len(top)) + 2)).sum())
            ideal = float((1.0 / np.log2(np.arange(min(args.k, len(relevant))) + 2)).sum())
            f1 = 2 * precision * recall / (precision + recall) if n_hits else 0.0
            values.append((precision, recall, dcg / ideal, f1))
    metrics.update(dict(zip([f"Precision@{args.k}", f"Recall@{args.k}", f"NDCG@{args.k}", f"F1@{args.k}"],
                            np.mean(values, axis=0).tolist() if values else [None] * 4)))
    metrics["ranking_users"] = len(values)
    return metrics


def selection_key(metrics, k):
    # Keep the signature unchanged; K only affects auxiliary ranking metrics.
    return (metrics["RMSE"],)


class InvalidTrialError(Exception):
    """Expected OOM/non-finite failure; allow remaining Optuna trials to proceed."""


def append_epoch(path, row):
    exists = path.is_file() and path.stat().st_size > 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def objective(trial, data, args, device, batch_size, output):
    params = {
        "lr": trial.suggest_float("lr", *SEARCH_SPACE["lr"], log=True),
        "weight_decay": trial.suggest_float("weight_decay", *SEARCH_SPACE["weight_decay"], log=True),
        "hidden_dim": trial.suggest_categorical("hidden_dim", SEARCH_SPACE["hidden_dim"]),
        "optimizer": trial.suggest_categorical("optimizer", SEARCH_SPACE["optimizer"]),
        "activation": trial.suggest_categorical("activation", SEARCH_SPACE["activation"]),
        "latent_dim": trial.suggest_categorical("latent_dim", SEARCH_SPACE["latent_dim"]),
        "like_loss_weight": trial.suggest_float("like_loss_weight", *SEARCH_SPACE["like_loss_weight"], log=True),
    }
    trial.set_user_attr("batch_size", batch_size)
    model = optimizer = loader = None
    train_seconds = val_seconds = 0.0
    epochs_run = 0
    try:
        seed_everything(args.seed)
        model = build_model(data, params).to(device)
        optimizer = make_optimizer(model, params)
        loader = make_loader(data.train, batch_size, args.seed, device, shuffle=True)
        best_key, best_metrics, best_epoch, stale = None, None, 0, 0
        for epoch in range(1, args.epochs + 1):
            synchronize(device)
            tick = time.perf_counter()
            loss = train_epoch(model, loader, optimizer, device)
            synchronize(device)
            train_elapsed = time.perf_counter() - tick
            train_seconds += train_elapsed
            if not math.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            tick = time.perf_counter()
            metrics = validate(model, data, args, device)
            synchronize(device)
            val_elapsed = time.perf_counter() - tick
            val_seconds += val_elapsed
            epochs_run = epoch
            key = selection_key(metrics, args.k)
            improved = best_key is None or key < best_key
            if improved:
                best_key, best_metrics, best_epoch, stale = key, metrics.copy(), epoch, 0
                trial.set_user_attr("best_epoch", epoch)
                trial.set_user_attr("best_val_metrics", best_metrics)
            else:
                stale += 1
            append_epoch(output / "epoch_history.csv", {
                "trial": trial.number, "epoch": epoch, "batch_size": batch_size, **params,
                "train_loss": loss, **{f"val_{k}": v for k, v in metrics.items()},
                "best_epoch_so_far": best_epoch, "is_best_epoch": improved,
                "train_seconds": train_elapsed, "validation_seconds": val_elapsed,
            })
            recall = metrics[f"Recall@{args.k}"]
            ndcg = metrics[f"NDCG@{args.k}"]
            recall_text = f"{recall:.6f}" if recall is not None else "N/A"
            ndcg_text = f"{ndcg:.6f}" if ndcg is not None else "N/A"
            print(f"Trial {trial.number:03d} | epoch {epoch:03d} | loss={loss:.6f} | "
                  f"val RMSE={metrics['RMSE']:.6f} | Recall@{args.k}={recall_text} | "
                  f"NDCG@{args.k}={ndcg_text}", flush=True)
            # Report current RMSE; the minimizing study also controls MedianPruner.
            trial.report(metrics["RMSE"], step=epoch)
            if trial.should_prune():
                trial.set_user_attr("stop_reason", "median_pruning")
                raise optuna.TrialPruned(f"Pruned on validation at epoch {epoch}")
            if args.patience and stale >= args.patience:
                trial.set_user_attr("stop_reason", "early_stopping")
                break
        else:
            trial.set_user_attr("stop_reason", "max_epochs")
        return best_metrics["RMSE"]
    except (RuntimeError, MemoryError, FloatingPointError) as exc:
        if not (is_out_of_memory(exc) or isinstance(exc, FloatingPointError)):
            raise
        trial.set_user_attr("error", str(exc)[:1000])
        trial.set_user_attr("stop_reason", "oom" if is_out_of_memory(exc) else "non_finite")
        raise InvalidTrialError(str(exc)) from exc
    finally:
        trial.set_user_attr("epochs_run", epochs_run)
        trial.set_user_attr("train_seconds", train_seconds)
        trial.set_user_attr("validation_seconds", val_seconds)
        del model, optimizer, loader
        release_memory(device)


def export_results(study, args, batch_size, data, output, timing):
    metric_names = [f"Recall@{args.k}", f"Precision@{args.k}", f"NDCG@{args.k}", f"F1@{args.k}",
                    "RMSE", "MAE", "Accuracy", "BinaryAccuracy", "rating_count", "ranking_users"]
    columns = ["trial", "state", "objective_value", "batch_size", *BASELINE,
               "best_epoch", "epochs_run", *[f"val_{m}" for m in metric_names],
               "train_seconds", "validation_seconds", "duration_seconds", "stop_reason", "error",
               "total_seconds", "total_time"]
    trials = study.get_trials(deepcopy=False)
    rows = []
    for trial in trials:
        attrs = trial.user_attrs
        metrics = attrs.get("best_val_metrics", {})
        rows.append({"trial": trial.number, "state": trial.state.name, "objective_value": trial.value,
                     "batch_size": batch_size, **trial.params,
                     "best_epoch": attrs.get("best_epoch"), "epochs_run": attrs.get("epochs_run"),
                     **{f"val_{m}": metrics.get(m) for m in metric_names},
                     "train_seconds": attrs.get("train_seconds"), "validation_seconds": attrs.get("validation_seconds"),
                     "duration_seconds": trial.duration.total_seconds() if trial.duration else None,
                     "stop_reason": attrs.get("stop_reason"), "error": attrs.get("error"),
                     "total_seconds": timing["total_seconds"], "total_time": timing["total_time"]})
    save_csv(output / "history.csv", rows, columns)
    save_json(output / "run_summary.json", timing)
    complete = [t for t in trials if t.state == optuna.trial.TrialState.COMPLETE
                and t.value is not None and math.isfinite(t.value)]
    if not complete:
        return None
    # Minimize validation RMSE; exact ties retain the earlier completed trial.
    best = min(complete, key=lambda t: (*selection_key(t.user_attrs["best_val_metrics"], args.k), t.number))
    result = {"model": "MTL_v6", "best_trial": best.number,
              "objective": "val_RMSE", "direction": "minimize",
              "selection_rule": "lower validation RMSE, then earlier epoch / trial",
              "batch_size": batch_size, "sample_unit": SAMPLE_UNIT, "best_params": {**best.params, "batch_size": batch_size},
              "best_epoch": best.user_attrs["best_epoch"], "max_epochs": args.epochs,
              "best_val_metrics": best.user_attrs["best_val_metrics"], "seed": args.seed, "k": args.k,
              "data_fingerprint": data.fingerprint, "test_used": False, **timing,
              "note": "Validation-selected parameters only; retrain separately. No model weights or test evaluation saved."}
    save_json(output / "best_params.json", result)
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="MTL batch throughput benchmark + train/val-only Optuna TPE tuning")
    parser.add_argument("--processed-dir", default=None, help="Default: data/processed beside this script")
    parser.add_argument("--data-path", default=None, help="Optional parquet path; artifacts must be in the same directory")
    parser.add_argument("--output-dir", default="MTL_tuning")
    parser.add_argument("--n-trials", type=int, default=30, help="Total trial budget including existing trials on resume")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5, help="Validation early stopping; 0 disables")
    parser.add_argument("--k", type=int, default=20, help="Same default as MTL")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[128, 256, 512, 1024, 2048, 4096])
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--benchmark-steps", type=int, default=30)
    parser.add_argument("--benchmark-repeats", type=int, default=3)
    parser.add_argument("--throughput-tolerance", type=float, default=0.05)
    parser.add_argument("--startup-trials", type=int, default=10, help="TPE initial exploration trials")
    parser.add_argument("--pruning-warmup-epochs", type=int, default=5)
    parser.add_argument("--no-pruning", action="store_true")
    parser.add_argument("--eval-batch-size", type=int, default=4096)
    parser.add_argument("--eval-user-batch-size", type=int, default=128)
    parser.add_argument("--num-threads", type=int, default=None, help="Optional CPU thread count; keep unchanged during resume")
    parser.add_argument("--timeout", type=float, default=None, help="Seconds for this Optuna session, excluding batch benchmark")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    positive = [args.n_trials, args.epochs, args.k, args.warmup_steps, args.benchmark_steps,
                args.benchmark_repeats, args.startup_trials, args.eval_batch_size,
                args.eval_user_batch_size, *args.batch_sizes]
    if min(positive) < 1 or args.patience < 0 or args.pruning_warmup_epochs < 0:
        parser.error("Counts must be positive; patience/pruning-warmup-epochs must be nonnegative")
    if not 0 <= args.throughput_tolerance < 1:
        parser.error("--throughput-tolerance must be in [0, 1)")
    if args.num_threads is not None and args.num_threads < 1:
        parser.error("--num-threads must be positive")
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("--timeout must be finite and positive")
    if not 0 <= args.seed < 2**32 - args.benchmark_repeats:
        parser.error("--seed is outside the supported nonnegative range")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; install a matching PyTorch build or use --device cpu")
    return args


def main(argv=None):
    run_started = time.perf_counter()
    args = parse_args(argv)
    if args.num_threads is not None:
        torch.set_num_threads(args.num_threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    print(f"Device: {device}; objective: minimize val RMSE; test set is not used.", flush=True)
    output = resolve_path(args.output_dir)
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError(f"{output} is not empty. Use --resume or a different --output-dir.")
    if args.resume and not (output / "run_config.json").is_file():
        raise FileNotFoundError("--resume requires an existing run_config.json")
    data = load_train_val(args)
    output.mkdir(parents=True, exist_ok=True)
    # Do not mix studies with different data, metrics, search spaces or budgets per trial.
    variable = {"n_trials", "timeout", "resume", "output_dir", "processed_dir", "data_path", "device"}
    contract = {"script_version": SCRIPT_VERSION, "model": MODEL_NAME, "sample_unit": SAMPLE_UNIT,
                "data_fingerprint": data.fingerprint,
                "objective": "val_RMSE", "direction": "minimize",
                "search_space": SEARCH_SPACE, "baseline": BASELINE,
                "arguments": {k: v for k, v in vars(args).items() if k not in variable},
                "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                "torch_threads": torch.get_num_threads(),
                "versions": {"torch": str(torch.__version__), "optuna": optuna.__version__,
                             "numpy": np.__version__, "pandas": pd.__version__}}
    config_path = output / "run_config.json"
    if args.resume:
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        if saved["contract"] != contract:
            raise ValueError("Data/config/environment differs from the saved run. Reuse original settings or choose a new output directory.")
    else:
        save_json(config_path, {"created_utc": datetime.now(timezone.utc).isoformat(), "contract": contract,
                                "data": data.info, "objective": "val_RMSE", "test_used": False})
    summary_path = output / "run_summary.json"
    previous_seconds = (float(json.loads(summary_path.read_text(encoding="utf-8"))["total_seconds"])
                        if args.resume and summary_path.is_file() else 0.0)

    def elapsed_timing():
        session_seconds = time.perf_counter() - run_started
        total_seconds = previous_seconds + session_seconds
        hours, remainder = divmod(int(total_seconds), 3600)
        minutes, seconds = divmod(remainder, 60)
        return {"session_seconds": session_seconds, "total_seconds": total_seconds,
                "total_time": f"{hours:02d}:{minutes:02d}:{seconds:02d}"}

    selection_path = output / "batch_selection.json"
    if selection_path.is_file():
        batch_size = int(json.loads(selection_path.read_text(encoding="utf-8"))["batch_size"])
    else:
        if (output / "optuna.db").exists():
            raise RuntimeError("Existing study is missing batch_selection.json; cannot safely change fixed batch size")
        batch_size = benchmark_batches(data, args, device, output)
    print(f"Fixed batch size: {batch_size}. Starting TPE search.", flush=True)
    sampler = optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=args.startup_trials, multivariate=False)
    pruner = (optuna.pruners.NopPruner() if args.no_pruning else
              optuna.pruners.MedianPruner(n_startup_trials=args.startup_trials,
                                          n_warmup_steps=args.pruning_warmup_epochs, interval_steps=1))
    storage = "sqlite:///" + (output / "optuna.db").as_posix()
    study = optuna.create_study(study_name=STUDY_NAME, direction="minimize", sampler=sampler,
                                pruner=pruner, storage=storage, load_if_exists=args.resume)
    if study.direction != optuna.study.StudyDirection.MINIMIZE:
        raise ValueError("This study uses a different objective direction; use a new --output-dir for RMSE tuning")
    for trial in study.get_trials(deepcopy=False):
        if trial.state == optuna.trial.TrialState.RUNNING:
            # Only use --resume after the previous process has stopped.
            study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
    if not study.get_trials(deepcopy=False):
        study.enqueue_trial(BASELINE)
    finished = sum(t.state.is_finished() for t in study.get_trials(deepcopy=False))
    remaining = max(0, args.n_trials - finished)
    interrupted = False
    try:
        if remaining:
            study.optimize(lambda trial: objective(trial, data, args, device, batch_size, output),
                           n_trials=remaining, timeout=args.timeout, n_jobs=1,
                           catch=(InvalidTrialError,), gc_after_trial=True,
                           callbacks=[lambda st, tr: export_results(st, args, batch_size, data, output, elapsed_timing())])
    except KeyboardInterrupt:
        interrupted = True
        print("Interrupted. Saving current history; use --resume to continue.", flush=True)
    finally:
        timing = elapsed_timing()
        best = export_results(study, args, batch_size, data, output, timing)
        print(f"Total elapsed time: {timing['total_time']} ({timing['total_seconds']:.2f}s)", flush=True)
    if best is not None:
        print("Best parameters:", json.dumps(best["best_params"], indent=2), flush=True)
        print(f"Best trial: {best['best_trial']}; epoch: {best['best_epoch']}; "
              f"val RMSE: {best['best_val_metrics']['RMSE']:.6f}")
    elif not interrupted:
        raise RuntimeError(f"No trial completed successfully. Inspect {output / 'history.csv'}")
    print(f"History: {output / 'history.csv'}")
    if best is not None:
        print(f"Best parameters: {output / 'best_params.json'}")
    return best


if __name__ == "__main__":
    main()
