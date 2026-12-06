# -*- coding: utf-8 -*-
"""
############## 以下所有代码由AI辅助debug (*/ω＼*)


MTL tuning v3
------------------------------------------------
history.csv          每个 trial 一行：参数、状态、最佳 val 指标、耗时
epoch_history.csv    每个 trial 的逐 epoch 训练/验证记录
batch_benchmark.csv  每次 batch size 测速结果
batch_summary.csv    吞吐量汇总及选中的 batch size
best_params.json     最佳完成 trial 的参数、epoch、验证指标、总耗时
run_summary.json     本次及累计运行耗时
batch_selection.json 固定 batch size 及选择规则
run_config.json      数据指纹、搜索空间、运行配置
optuna.db            可通过 --resume 恢复的 SQLite study


Optuna API reference:
https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html
"""

from __future__ import annotations

import argparse
import copy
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

import MTL_v7 as base
from utils import save_tuning_results, track_resources

try:
    import optuna
except ImportError as exc:
    raise SystemExit('Missing Optuna. Install with: python -m pip install "optuna>=3.0"') from exc


SCRIPT_VERSION = 4
MODEL_NAME = "MTL"
SAMPLE_UNIT = "rating_interactions"
BASE_DIR = Path(__file__).resolve().parent
# Only used to benchmark batch sizes; it is NOT enqueued as trial 0.
BENCHMARK_PARAMS = {"lr": 1e-3, "weight_decay": 1e-5, "hidden_dim": 128,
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
USE_FEATURES = True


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


@dataclass
class TuningData:
    splits: dict          # v7 prepare_data output (tensors on the training device)
    meta: dict
    model_info: dict      # v7 info: n_users, n_movies, feature_cols, global_mean, ...
    train: TensorDataset
    candidates: np.ndarray
    positives: dict
    seen_positions: dict
    fingerprint: str
    info: dict
    user_cols: list
    item_cols: list
    user_table: torch.Tensor
    item_table: torch.Tensor


def load_data(loader, args, device):
    """Same data pipeline as v7. Tuning only learns from train rows and selects on val rows."""
    df = loader()
    splits, meta, model_info = base.prepare_data(df, device)
    del df
    gc.collect()
    for name in ("train", "val"):
        if not len(splits[name]["rating"]):
            raise ValueError(f"Empty {name} split")
    train = {k: v.cpu() for k, v in splits["train"].items()}
    val = {k: v.cpu() for k, v in splits["val"].items()}
    users, movies = train["user"].numpy(), train["movie"].numpy()
    n_users, n_items = model_info["n_users"], model_info["n_movies"]

    # Auxiliary full-catalog ranking metrics (history only): warm users / warm movies.
    matrix = sparse.csr_matrix((np.ones(len(users), dtype=np.float32), (users, movies)),
                               shape=(n_users, n_items))
    candidates = np.unique(movies)
    positions = np.full(n_items, -1, dtype=np.int64)
    positions[candidates] = np.arange(len(candidates))
    frame = pd.DataFrame({"user": val["user"].numpy(), "movie": val["movie"].numpy(),
                          "rating": val["rating"].numpy()})
    liked = frame[(frame.rating >= 4) & frame.user.isin(np.unique(users)) & frame.movie.isin(candidates)]
    positives = {int(u): set(g) for u, g in liked.groupby("user")["movie"]}
    seen = {u: positions[matrix.getrow(u).indices] for u in positives}

    # Per-user / per-movie feature tables, needed to score unrated pairs when ranking.
    user_cols, item_cols = base.split_user_item_features(model_info["feature_cols"])
    user_table = torch.zeros((n_users, len(user_cols)), device=device)
    item_table = torch.zeros((n_items, len(item_cols)), device=device)
    for part in splits.values():       # features only, no ratings
        user_table[part["user"]] = part["features"][:, user_cols]
        item_table[part["movie"]] = part["features"][:, item_cols]

    # Fingerprint train/val only; never test labels.
    digest = hashlib.sha256()
    for part in (train, val):
        for key in ("user", "movie", "features", "rating"):
            digest.update(part[key].numpy().tobytes())
    digest.update(json.dumps(model_info["feature_cols"], ensure_ascii=False).encode("utf-8"))
    info = {"model": MODEL_NAME, "n_users": n_users, "n_items": n_items,
            "train_rows": len(users), "val_rows": len(frame), "ranking_users": len(positives),
            "warm_items": len(candidates), "training_samples": len(users)}
    print("Data:", json.dumps(info, ensure_ascii=False), flush=True)
    train_dataset = TensorDataset(train["user"], train["movie"], train["features"], train["rating"])
    return TuningData(splits, meta, model_info, train_dataset, candidates, positives, seen,
                      digest.hexdigest(), info,
                      user_cols, item_cols, user_table, item_table)


def rating_metrics(model, data, batch_size):
    """Val rating metrics through the same predictor path as v7 (all val rows)."""
    part = data.splits["val"]
    predictor = base.NCFPredictor(model, part, USE_FEATURES, batch_size=batch_size)
    pred = torch.from_numpy(predictor.predict(np.arange(len(part["rating"])))).double()
    truth = part["rating"].cpu().double()
    if not torch.isfinite(pred).all():
        raise FloatingPointError("Non-finite validation predictions")
    return {"RMSE": (pred - truth).square().mean().sqrt().item(),
            "MAE": (pred - truth).abs().mean().item(),
            "Accuracy": (torch.floor(pred + 0.5) == truth).double().mean().item(),
            "BinaryAccuracy": ((pred >= 4) == (truth >= 4)).double().mean().item(),
            "rating_count": len(truth)}


def build_model(data, params):
    """The v7 MTL, unchanged; only the activations and the like-loss weight are tuned."""
    info = data.model_info
    model = base.MTL(info["n_users"], info["n_movies"], info["n_features"],
                     global_mean=info["global_mean"],
                     hidden_dim=params["hidden_dim"], latent_dim=params["latent_dim"])
    model.shared[1] = make_activation(params["activation"])
    model.shared[3] = make_activation(params["activation"])
    model.like_loss_weight = params["like_loss_weight"]
    return model


def make_loader(dataset, batch_size, seed, device, shuffle=False):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      pin_memory=device.type == "cuda", generator=generator, drop_last=False)


def training_step(model, batch, optimizer, device):
    u, i, features, truth = (x.to(device, non_blocking=True) for x in batch)
    optimizer.zero_grad(set_to_none=True)
    rating, logits = model.forward_multi(u, i, features)
    loss = F.mse_loss(rating, truth) + model.like_loss_weight * F.binary_cross_entropy_with_logits(
        logits, (truth >= base.LIKE_THRESHOLD).float())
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
        benchmark_params = {**BENCHMARK_PARAMS, "hidden_dim": max(SEARCH_SPACE["hidden_dim"])}
        benchmark_params["latent_dim"] = max(SEARCH_SPACE["latent_dim"])
        model = build_model(data, benchmark_params).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=BENCHMARK_PARAMS["lr"], weight_decay=BENCHMARK_PARAMS["weight_decay"])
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
                 "benchmark_like_loss_weight": BENCHMARK_PARAMS["like_loss_weight"]}
    save_json(output / "batch_selection.json", selection)
    return selected


def ranking_scores(model, users, items, data, batch_size):
    """Score every user/item pair in bounded chunks without candidate sampling."""
    n_items = len(items)
    total = len(users) * n_items
    scores = np.empty(total, dtype=np.float32)
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        positions = torch.arange(start, end, device=items.device)
        u = users[torch.div(positions, n_items, rounding_mode="floor")]
        i = items[positions.remainder(n_items)]
        # v7 takes row features: rebuild them for arbitrary pairs from the per-user / per-movie tables.
        features = torch.empty((len(u), data.model_info["n_features"]), device=items.device)
        features[:, data.user_cols] = data.user_table[u]
        features[:, data.item_cols] = data.item_table[i]
        scores[start:end] = model(u, i, features).cpu().numpy()
    return scores.reshape(len(users), n_items)


@torch.no_grad()
def validate(model, data, args, device):
    """Val rating metrics (selection) + full warm-catalog ranking metrics. Test is never read."""
    model.eval()
    metrics = rating_metrics(model, data, args.eval_batch_size)
    candidates = data.candidates
    items = torch.as_tensor(candidates, dtype=torch.long, device=device)
    users = sorted(data.positives)
    values = []
    # Evaluate user blocks, still against ALL warm items; this is not sampling.
    for start in range(0, len(users), args.eval_user_batch_size):
        block = users[start:start + args.eval_user_batch_size]
        uu = torch.tensor(block, dtype=torch.long, device=device)
        scores = ranking_scores(model, uu, items, data, args.eval_batch_size)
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
    columns = ["trial", "state", "objective_value", "batch_size", *BENCHMARK_PARAMS,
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
    result = {"model": "MTL_v7", "best_trial": best.number,
              "objective": "val_RMSE", "direction": "minimize",
              "selection_rule": "lower validation RMSE, then earlier epoch / trial",
              "batch_size": batch_size, "sample_unit": SAMPLE_UNIT, "best_params": {**best.params, "batch_size": batch_size},
              "best_epoch": best.user_attrs["best_epoch"], "max_epochs": args.epochs,
              "best_val_metrics": best.user_attrs["best_val_metrics"], "seed": args.seed, "k": args.k,
              "data_fingerprint": data.fingerprint, "test_used_for_selection": False, **timing,
              "note": "Validation-selected parameters; retrained and evaluated after tuning. No model weights saved."}
    save_json(output / "best_params.json", result)
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="MTL batch throughput benchmark + train/val-only Optuna TPE tuning")
    parser.add_argument("--datasets", nargs="+", choices=["preprocessed", "scaled"],
                        default=["preprocessed", "scaled"], help="Default: both")
    parser.add_argument("--output-dir", default="MTL_tuning_v3")
    parser.add_argument("--n-trials", type=int, default=30, help="Trial budget per dataset, including existing trials on resume")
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
    parser.add_argument("--timeout", type=float, default=None, help="Seconds per dataset for this Optuna session, excluding batch benchmark")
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


def retrain_and_evaluate(label, data, args, device, batch_size, best):
    """
    Retrains the best parameters (same seed, epochs and patience as the trials), then
    evaluates train / val / test with v7's utils.evaluate_nn pipeline and saves the rows.
    As in v7, time / memory cover model creation, optimizer, epochs and val RMSE passes.
    """
    params = dict(best["best_params"])
    print(f"\nRetraining {label} with the best parameters of trial {best['best_trial']}", flush=True)
    seed_everything(args.seed)
    best_rmse, best_state, best_epoch, stale, epochs_run = float("inf"), None, 0, 0, 0
    release_memory(device)

    with track_resources(device) as res:
        model = build_model(data, params).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        optimizer = make_optimizer(model, params)
        loader = make_loader(data.train, batch_size, args.seed, device, shuffle=True)
        for epoch in range(1, args.epochs + 1):
            loss = train_epoch(model, loader, optimizer, device)
            rmse = rating_metrics(model, data, args.eval_batch_size)["RMSE"]
            epochs_run = epoch
            print(f"Epoch {epoch:02d} | loss {loss:.4f} | val RMSE {rmse:.4f}", flush=True)
            if rmse < best_rmse:
                best_rmse, best_epoch, stale = rmse, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
                if args.patience and stale >= args.patience:
                    break

    model.load_state_dict(best_state)
    print(f"Best epoch: {best_epoch} (val RMSE {best_rmse:.4f})")
    print(f"Training cost: {res['time_s']:.1f}s | {res['mem_mb']:.1f} MB peak extra memory")

    stats = {"train_time_s": res["time_s"], "train_mem_mb": res["mem_mb"]}
    rows = base.evaluate_all_splits(
        label, lambda s: base.NCFPredictor(model, data.splits[s], USE_FEATURES),
        data.splits, data.meta, stats)
    save_tuning_results(rows, {**params, "best_trial": best["best_trial"], "best_epoch": best_epoch,
                               "epochs_run": epochs_run, "max_epochs": args.epochs,
                               "patience": args.patience, "seed": args.seed,
                               "n_parameters": n_params, "use_side_features": USE_FEATURES})
    del model, optimizer, loader, best_state
    release_memory(device)
    return rows


def tune_dataset(label, loader, args, device, output):
    """Tune one dataset, then retrain / evaluate its best parameters."""
    run_started = time.perf_counter()
    resume = args.resume and (output / "run_config.json").is_file()
    data = load_data(loader, args, device)
    output.mkdir(parents=True, exist_ok=True)
    # Do not mix studies with different data, metrics, search spaces or budgets per trial.
    variable = {"n_trials", "timeout", "resume", "output_dir", "datasets", "device"}
    contract = {"script_version": SCRIPT_VERSION, "dataset": label, "model": MODEL_NAME, "sample_unit": SAMPLE_UNIT,
                "data_fingerprint": data.fingerprint,
                "objective": "val_RMSE", "direction": "minimize",
                "search_space": SEARCH_SPACE, "benchmark_params": BENCHMARK_PARAMS,
                "arguments": {k: v for k, v in vars(args).items() if k not in variable},
                "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                "torch_threads": torch.get_num_threads(),
                "versions": {"torch": str(torch.__version__), "optuna": optuna.__version__,
                             "numpy": np.__version__, "pandas": pd.__version__}}
    config_path = output / "run_config.json"
    if resume:
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        if saved["contract"] != contract:
            raise ValueError("Data/config/environment differs from the saved run. Reuse original settings or choose a new output directory.")
    else:
        save_json(config_path, {"created_utc": datetime.now(timezone.utc).isoformat(), "contract": contract,
                                "data": data.info, "objective": "val_RMSE", "test_used_for_selection": False})
    summary_path = output / "run_summary.json"
    previous_seconds = (float(json.loads(summary_path.read_text(encoding="utf-8"))["total_seconds"])
                        if resume and summary_path.is_file() else 0.0)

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
                                pruner=pruner, storage=storage, load_if_exists=resume)
    if study.direction != optuna.study.StudyDirection.MINIMIZE:
        raise ValueError("This study uses a different objective direction; use a new --output-dir for RMSE tuning")
    for trial in study.get_trials(deepcopy=False):
        if trial.state == optuna.trial.TrialState.RUNNING:
            # Only use --resume after the previous process has stopped.
            study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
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
    if interrupted:
        raise SystemExit("Stopped by user. Run again with --resume to continue.")
    if best is None:
        raise RuntimeError(f"No trial completed successfully. Inspect {output / 'history.csv'}")
    print("Best parameters:", json.dumps(best["best_params"], indent=2), flush=True)
    print(f"Best trial: {best['best_trial']}; epoch: {best['best_epoch']}; "
          f"val RMSE: {best['best_val_metrics']['RMSE']:.6f}")
    print(f"History: {output / 'history.csv'}")
    print(f"Best parameters: {output / 'best_params.json'}")
    return retrain_and_evaluate(label, data, args, device, batch_size, best)


def main(argv=None):
    args = parse_args(argv)
    if args.num_threads is not None:
        torch.set_num_threads(args.num_threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    print(f"Device: {device}; objective: minimize val RMSE; test set is only used after tuning.", flush=True)
    root = resolve_path(args.output_dir)
    selected = [(label, loader) for label, loader in base.DATASETS
                if label.split("_", 1)[1].lower() in args.datasets]
    outputs = {label: root / label.split("_", 1)[1].lower() for label, _ in selected}
    # Check every dataset folder before spending hours on the first one.
    for output in outputs.values():
        if output.exists() and any(output.iterdir()):
            if not args.resume:
                raise FileExistsError(f"{output} is not empty. Use --resume or a different --output-dir.")
            if not (output / "run_config.json").is_file():
                raise FileNotFoundError(f"--resume requires {output / 'run_config.json'}")

    results = {}
    for label, loader in selected:
        dataset = label.split("_", 1)[1].lower()
        print(f"\n{'=' * 60}\n=== TUNING: {label} ===\n{'=' * 60}", flush=True)
        results[dataset] = tune_dataset(label, loader, args, device, outputs[label])
        release_memory(device)

    print("\nResults appended to results/tuned_model_evaluation_results.csv")
    base.print_results(results)
    return results


if __name__ == "__main__":
    main()
