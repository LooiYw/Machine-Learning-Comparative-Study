# -*- coding: utf-8 -*-
"""
SAPR: Baseline vs Tuned 曲线

放在 SAPR_v7.py、preprocessing.py、utils.py、SAPR_tuning_v3.py 和调参结果文件夹所在的目录运行：
    python SAPR_baseline_vs_tuned_curve.py                          preprocessed 和 scaled 都画
    python SAPR_baseline_vs_tuned_curve.py --datasets scaled
    python SAPR_baseline_vs_tuned_curve.py --tuning-dir <调参时的 --output-dir>

Baseline = SAPR_v7.py 的默认参数（lr、batch size、early stopping 与 v7 完全一致）。
v7 不保存每个 epoch 的记录，所以第一次运行会按 v7 的方式训练一次并记录曲线，缓存到
    <tuning-dir>/<dataset>/baseline_epoch_history.csv（之后直接读取；--retrain 可强制重训）。
Tuned    = tuning v3 的最佳 trial，读取 <tuning-dir>/<dataset>/epoch_history.csv。

图片保存到 <tuning-dir>/<dataset>/SAPR_baseline_vs_tuned_curve.png
SAPR：左图 val RMSE，右图 train loss。train loss 是多任务加权总 loss（rating MSE + first / side loss），
不是纯评分 RMSE，且 Baseline 与 Tuned 的权重不同，右图请比较曲线形状，不要比较绝对值。
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL = "SAPR"
DEFAULT_TUNING_DIR = "SAPR_tuning_v3"
DATASETS = ("preprocessed", "scaled")
HISTORY_COLUMNS = ["epoch", "train_loss", "train_rmse", "val_RMSE", "best_epoch_so_far"]


def resolve(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else BASE_DIR / path).resolve()


# =====================================================================
# Baseline: v7 default parameters, per-epoch history
# =====================================================================

def _val_rmse(base, model, splits, use_features):
    val = splits["val"]
    pred = base.NCFPredictor(model, val, use_features).predict(np.arange(len(val["rating"])))
    truth = val["rating"].cpu().numpy()
    return float(np.sqrt(np.mean((pred.astype(np.float64) - truth) ** 2)))


def _epoch_sapr(base, model, optimizer, splits, device):
    import torch
    import torch.nn.functional as F
    warm = torch.unique(splits["train"]["movie"])
    perm = warm[torch.randperm(len(warm), device=device)]
    total_loss = sq_err = 0.0
    n_obs = 0
    for start in range(0, len(warm), base.ITEM_BATCH_SIZE):
        items = perm[start:start + base.ITEM_BATCH_SIZE]
        truth = model.item_ratings[items] * 5.0
        observed = truth > 0
        first, attributes, final = model.forward_items(items)
        rating_loss = F.mse_loss(final[observed], truth[observed])
        first_loss = F.mse_loss(first[observed], truth[observed])
        side_loss = F.mse_loss(attributes, model.side[items])
        loss = (rating_loss + base.FIRST_LOSS_WEIGHT * first_loss + base.SIDE_LOSS_WEIGHT * side_loss)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(items)
        n_batch = int(observed.sum())
        sq_err += rating_loss.item() * n_batch
        n_obs += n_batch
    return total_loss / len(warm), (sq_err / n_obs) ** 0.5


def train_baseline(model_name, label, loader):
    """Trains the v7 default model and returns its per-epoch history as a DataFrame."""
    import torch
    base = importlib.import_module(f"{model_name}_v7")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = loader()
    splits, meta, info = base.prepare_data(df, device)
    del df

    base.set_seed()
    attr_cols = base.item_attribute_columns(info["feature_cols"])
    ratings, side = base.build_item_tensors(splits, info, attr_cols, device)
    model = base.SAPR(ratings, side).to(device)
    run_epoch, use_features = _epoch_sapr, False
    optimizer = torch.optim.Adam(model.parameters(), lr=base.LEARNING_RATE, weight_decay=base.WEIGHT_DECAY)
    rows, best_rmse, best_epoch, stale = [], float("inf"), 0, 0
    for epoch in range(1, base.MAX_EPOCHS + 1):
        model.train()
        train_loss, train_rmse = run_epoch(base, model, optimizer, splits, device)
        val_rmse = _val_rmse(base, model, splits, use_features)
        if val_rmse < best_rmse - 1e-4:          # same rule as v7
            best_rmse, best_epoch, stale = val_rmse, epoch, 0
        else:
            stale += 1
        rows.append({"epoch": epoch, "train_loss": train_loss, "train_rmse": train_rmse,
                     "val_RMSE": val_rmse, "best_epoch_so_far": best_epoch})
        print(f"[{label} baseline] epoch {epoch:02d} | train RMSE {train_rmse:.4f} | val RMSE {val_rmse:.4f}", flush=True)
        if stale >= base.PATIENCE:
            print(f"[{label} baseline] early stopping", flush=True)
            break
    del model, optimizer, splits, meta
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pd.DataFrame(rows, columns=HISTORY_COLUMNS)


def baseline_curve(model_name, dataset, folder, retrain):
    cache = folder / "baseline_epoch_history.csv"
    if cache.is_file() and not retrain:
        history = pd.read_csv(cache)
        print(f"Baseline: loaded {cache}", flush=True)
    else:
        base = importlib.import_module(f"{model_name}_v7")
        loader = dict((l.split("_", 1)[1].lower(), f) for l, f in base.DATASETS)[dataset]
        history = train_baseline(model_name, f"{model_name}_{dataset}", loader)
        history.to_csv(cache, index=False)
        print(f"Baseline: saved {cache}", flush=True)
    return to_curve(history, "train_rmse")


# =====================================================================
# Tuned: best trial of tuning v3
# =====================================================================

def to_curve(rows, rmse_column=None):
    rows = rows.drop_duplicates("epoch", keep="last").sort_values("epoch")
    train_loss = rows["train_loss"].to_numpy(dtype=float)
    return {"epoch": rows["epoch"].to_numpy(dtype=int),
            "train_loss": train_loss,
            "train_rmse": rows[rmse_column].to_numpy(dtype=float) if rmse_column else np.sqrt(train_loss),
            "val": rows["val_RMSE"].to_numpy(dtype=float),
            "best_epoch": int(rows["best_epoch_so_far"].iloc[-1]),
            "stopped": int(rows["epoch"].iloc[-1])}


def tuned_curve(folder, trial):
    path = folder / "epoch_history.csv"
    if not path.is_file():
        raise FileNotFoundError(f"epoch_history.csv not found in {folder}")
    history = pd.read_csv(path)
    if trial is None:
        best_path = folder / "best_params.json"
        if best_path.is_file():
            trial = int(json.loads(best_path.read_text(encoding="utf-8"))["best_trial"])
        else:
            trial = int(history.loc[history["val_RMSE"].idxmin(), "trial"])
            print("best_params.json not found; using the trial with the lowest val RMSE.", flush=True)
    rows = history[history["trial"] == trial]
    if rows.empty:
        raise ValueError(f"No rows for trial {trial} in {path}")
    # For DeepMF train_loss is plain MSE, so sqrt gives train RMSE. For MTL / SAPR the
    # train loss is a weighted multi-task loss; its RMSE column is not used there.
    return to_curve(rows), trial


# =====================================================================
# Plot
# =====================================================================

def plot(model_name, dataset, folder, baseline, tuned, trial, show):
    try:
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MaxNLocator
    except ImportError:
        print("Skip plot: matplotlib is missing. Install with: python -m pip install matplotlib", flush=True)
        return None

    styles = [
        ("Baseline", baseline, {"train": "#7fb2dc", "val": "#f5a05a", "ls": "--", "lw": 1.6,
                                "mark": "#e8483a", "vline_ls": ":"}),
        ("Tuned", tuned, {"train": "#1b5aa0", "val": "#d4500f", "ls": "-", "lw": 2.4,
                          "mark": "#2ca02c", "vline_ls": "-."}),
    ]
    single = model_name == "DeepMF"
    if single:
        fig, ax = plt.subplots(figsize=(8.5, 5.4))
        panels = [(ax, ("train_rmse", "val"), "RMSE", None)]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
        panels = [(axes[0], ("val",), "RMSE", "Validation RMSE"),
                  (axes[1], ("train_loss",), "Train loss", "Training loss (weighted multi-task objective)")]

    for ax, keys, ylabel, panel_title in panels:
        for name, c, s in styles:
            other = tuned if c is baseline else baseline
            for key in keys:
                kind = "val" if key == "val" else "train"
                ax.plot(c["epoch"], c[key], s["ls"], color=s[kind], lw=s["lw"],
                        label=f"{name} {'Val' if kind == 'val' else 'Train'}")
            ax.scatter([c["stopped"]] * len(keys), [c[k][-1] for k in keys], marker="x", s=80,
                       linewidths=2.5, color=s["mark"], zorder=5, label=f"{name} stopped: ep {c['stopped']}")
            ax.axvline(c["best_epoch"], color=s["mark"], ls=s["vline_ls"], lw=1.4, alpha=0.9,
                       label=f"Best {name}: ep {c['best_epoch']}")
            idx = int(np.where(c["epoch"] == c["best_epoch"])[0][0])
            ax.scatter([c["best_epoch"]] * len(keys), [c[k][idx] for k in keys], s=45,
                       color=[s["val" if k == "val" else "train"] for k in keys],
                       edgecolors="black", zorder=6)
            # The earlier best epoch gets its labels on the left so the two sets do not overlap.
            left = c["best_epoch"] < other["best_epoch"] or (c["best_epoch"] == other["best_epoch"] and c is tuned)
            dx, ha = (-6, "right") if left else (6, "left")
            for key in keys:
                kind = "val" if key == "val" else "train"
                dy, va = (10, "bottom") if kind == "val" else (-10, "top")
                ax.annotate(f"{c[key][idx]:.4f}", (c["best_epoch"], c[key][idx]), xytext=(dx, dy),
                            textcoords="offset points", ha=ha, va=va, fontsize=8, fontweight="bold",
                            color=s[kind], bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": s[kind]})
        if panel_title:
            ax.set_title(panel_title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Training epochs (simple -> complex)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(left=0)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, ls="--", alpha=0.4)
        ax.legend(fontsize=8, loc="best", framealpha=0.9)

    title = f"{model_name} ({dataset}): Baseline vs Tuned - Complexity Comparison"
    if single:
        panels[0][0].set_title(title, fontsize=11, fontweight="bold")
        fig.tight_layout()
    else:
        fig.suptitle(title, fontsize=12, fontweight="bold")
        fig.text(0.5, 0.005, "Train loss includes auxiliary loss terms whose weights differ between Baseline and Tuned, "
                 "so compare its shape, not its absolute level.", ha="center", fontsize=8, color="#555555")
        fig.tight_layout(rect=(0, 0.03, 1, 1))
    figure_path = folder / f"{model_name}_baseline_vs_tuned_curve.png"
    fig.savefig(figure_path, dpi=150)
    print(f"Curve figure: {figure_path}  (tuned = trial {trial})", flush=True)
    if show:
        try:
            plt.show()
        except Exception as exc:  # the png is already saved
            print(f"Figure saved but could not be displayed ({type(exc).__name__}: {exc}).", flush=True)
    plt.close(fig)
    return figure_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=f"{MODEL}: Baseline (v7 defaults) vs Tuned (tuning v3 best trial) curves")
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    parser.add_argument("--tuning-dir", default=DEFAULT_TUNING_DIR,
                        help=f"Output dir used for the tuning run (default: {DEFAULT_TUNING_DIR})")
    parser.add_argument("--trial", type=int, default=None, help="Override the Tuned trial (single --datasets value)")
    parser.add_argument("--retrain", action="store_true", help="Ignore cached baseline_epoch_history.csv")
    parser.add_argument("--no-show", action="store_true", help="Save the png only")
    args = parser.parse_args(argv)
    if args.trial is not None and len(args.datasets) != 1:
        parser.error("--trial needs a single --datasets value")

    root = resolve(args.tuning_dir)
    done = 0
    for dataset in args.datasets:
        folder = root / dataset
        print(f"\n=== {MODEL} / {dataset} ===", flush=True)
        try:
            tuned, trial = tuned_curve(folder, args.trial)
            baseline = baseline_curve(MODEL, dataset, folder, args.retrain)
            plot(MODEL, dataset, folder, baseline, tuned, trial, not args.no_show)
            done += 1
        except Exception as exc:   # one missing result must not stop the other dataset
            print(f"Skip {MODEL}/{dataset}: {type(exc).__name__}: {exc}", flush=True)
    if not done:
        raise SystemExit("Nothing was plotted. Check the messages above.")


if __name__ == "__main__":
    main()
