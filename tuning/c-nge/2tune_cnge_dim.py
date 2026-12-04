"""
Hyperparameter Tuning for Collaborative Neural Generative Embedding (C-NGE)
Stage 1: Embedding Dimensions (embed_dim x meta_dim Grid Search, 5-Seed Average — GPU Optimized).

Fixes Optimizer = Adam and Learning Rate = 0.003 (winner from Stage 0),
and tunes R-NGE latent embedding dimension (`embed_dim`) and M-NE metadata
embedding dimension (`meta_dim`) on MovieLens 1M (SCALED) across 5 seeds using
ONLY train and validation splits (no test split leakage).

Outputs (saved in the same directory as this .py file):
- cnge_embed_tune_history.csv         : Full per-seed & epoch-level tuning history (train/val only).
- cnge_embed_seed_summary.csv         : 5-seed aggregated mean & std summary per (embed_dim, meta_dim).
- cngescaled_embed_heatmap.png        : 2D Heatmap of 5-Seed Mean Best Val RMSE (embed_dim x meta_dim).
- cngescaled_embed_sensitivity.png    : 5-Seed Mean Best Val RMSE (+/- 1 SD) vs. embed_dim.
- cngescaled_embed_top_summary.png    : Top configurations 5-seed Train vs. Val RMSE (with lowest-RMSE pointer line) & time.
- cngescaled_embed_seed_stability.png : Seed-to-Seed Stability strip/diamond plot across configurations.

Requires: torch (with CUDA), numpy, pandas, matplotlib, pyarrow, scikit-learn, psutil
"""
import gc
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from models.ncf import (
    MAX_EPOCHS,
    PATIENCE,
    SEED,
    prepare_data,
    set_seed,
    split_user_item_features,
)
from preprocessing import load_ratings_preprocessed
from utils import track_resources

# =====================================================================
# GPU Setup & Verification
# =====================================================================

def get_gpu_device(require_gpu: bool = True) -> torch.device:
    """Selects CUDA GPU, configures performance flags, and prints device info."""
    if not torch.cuda.is_available():
        msg = (
            "CUDA GPU is NOT available to PyTorch.\n"
            f"  PyTorch version : {torch.__version__}\n"
            f"  CUDA built with : {torch.version.cuda}\n"
            "Install the CUDA-enabled PyTorch build:\n"
            "  pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128"
        )
        if require_gpu:
            raise RuntimeError(msg)
        print(f"[WARNING] {msg}\nFalling back to CPU.", flush=True)
        return torch.device("cpu")

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    gpu_name = torch.cuda.get_device_name(device)
    vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    print(f"Using GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | CUDA {torch.version.cuda}", flush=True)
    return device


# =====================================================================
# Tuning Configuration (100% Consistent with Nahta et al., 2025)
# =====================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HISTORY_CSV = os.path.join(SCRIPT_DIR, "cnge_embed_tune_history.csv")
SUMMARY_CSV = os.path.join(SCRIPT_DIR, "cnge_embed_seed_summary.csv")
PLOT_DIR = SCRIPT_DIR  # Save plots in the exact same directory as this .py file

# Fixed winners from Stage 0 (Optimizer + LR tuning)
BEST_OPTIMIZER = "Adam"
BEST_LR = 0.003

# Paper-consistent fixed hyperparameters
MLP_LAYERS = (64, 32, 16)
DROPOUT = 0.2
BATCH_SIZE = 512
WEIGHT_DECAY = 1e-5

# 5 seeds for multi-seed stability averaging
SEEDS = [SEED, SEED + 60, SEED + 160, SEED + 260, SEED + 360]

# Embedding dimension search grid (includes paper's best K = 256)
EMBED_DIMS = [8, 16, 32, 64, 128, 256]
META_DIMS = [8, 16, 32, 64]

BASELINE_EMBED_DIM = 256
BASELINE_META_DIM = 16

TUNE_DATASETS = [
    ("C-NGE_PREPROCESSED", load_ratings_preprocessed),
]


# =====================================================================
# C-NGE Model Definition
# =====================================================================

class CNGE(nn.Module):
    def __init__(
        self,
        n_users,
        n_movies,
        user_idx,
        item_idx,
        embed_dim=BASELINE_EMBED_DIM,
        meta_dim=BASELINE_META_DIM,
        mlp_layers=MLP_LAYERS,
        dropout=DROPOUT,
        global_mean=3.5,
    ):
        super().__init__()
        self.register_buffer("user_idx", torch.tensor(user_idx, dtype=torch.long))
        self.register_buffer("item_idx", torch.tensor(item_idx, dtype=torch.long))
        n_user_meta, n_item_meta = len(user_idx), len(item_idx)

        # ---- R-NGE: generated user / movie embeddings --------------------------
        self.user_mu = nn.Embedding(n_users, embed_dim)
        self.user_sigma = nn.Embedding(n_users, embed_dim)
        self.movie_mu = nn.Embedding(n_movies, embed_dim)
        self.movie_sigma = nn.Embedding(n_movies, embed_dim)
        self.user_noise = nn.Linear(n_user_meta, embed_dim)
        self.movie_noise = nn.Linear(n_item_meta, embed_dim)

        # ---- M-NE: metadata embedding + deep MLP -------------------------------
        self.user_meta = nn.Linear(n_user_meta, meta_dim)
        self.movie_meta = nn.Linear(n_item_meta, meta_dim)
        layers, in_dim = [], 2 * meta_dim
        for out_dim in mlp_layers:
            layers += [nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = out_dim
        self.mne = nn.Sequential(*layers)

        # ---- C-NGE: fuse R-NGE and M-NE ----------------------------------------
        self.head = nn.Linear(embed_dim + mlp_layers[-1], 1)
        nn.init.constant_(self.head.bias, global_mean)

        for emb in (self.user_mu, self.user_sigma, self.movie_mu, self.movie_sigma):
            nn.init.normal_(emb.weight, std=0.01)

    def forward(self, user, movie, features):
        user_meta = features[:, self.user_idx]
        movie_meta = features[:, self.item_idx]

        # R-NGE: z = mu + sigma * eps
        eps_u = self.user_noise(user_meta)
        eps_i = self.movie_noise(movie_meta)
        z_u = self.user_mu(user) + self.user_sigma(user) * eps_u
        z_i = self.movie_mu(movie) + self.movie_sigma(movie) * eps_i
        phi_r = z_u * z_i

        # M-NE
        m_in = torch.cat([self.user_meta(user_meta), self.movie_meta(movie_meta)], dim=1)
        phi_m = self.mne(m_in)

        # C-NGE: concatenate -> linear output
        return self.head(torch.cat([phi_r, phi_m], dim=1)).squeeze(1)


@torch.inference_mode()
def evaluate_val_rmse_gpu(model: nn.Module, val: dict, eval_batch_size: int = 8192) -> float:
    """Computes validation RMSE entirely on GPU without CPU/NumPy round-trips."""
    model.eval()
    n_val = len(val["rating"])
    sq_err_sum = torch.zeros((), device=val["rating"].device, dtype=torch.float64)

    for start in range(0, n_val, eval_batch_size):
        end = start + eval_batch_size
        pred = model(val["user"][start:end], val["movie"][start:end], val["features"][start:end])
        diff = (pred - val["rating"][start:end]).to(torch.float64)
        sq_err_sum += torch.sum(diff * diff)

    return float(torch.sqrt(sq_err_sum / n_val).item())


# =====================================================================
# Single Seed Trial Training (Train + Val Only)
# =====================================================================

def run_trial(dataset_label, embed_dim, meta_dim, seed, splits, info, user_idx, item_idx, device):
    """Trains one (embed_dim, meta_dim, seed) configuration on GPU using only train and val splits."""
    set_seed(seed)
    train, val = splits["train"], splits["val"]
    n_train = len(train["rating"])

    best = {"val_rmse": float("inf"), "train_rmse": float("inf"), "epoch": 0}
    stale, epochs_run = 0, 0
    epoch_records = []

    with track_resources(device) as res:
        model = CNGE(
            info["n_users"],
            info["n_movies"],
            user_idx,
            item_idx,
            embed_dim=embed_dim,
            meta_dim=meta_dim,
            mlp_layers=MLP_LAYERS,
            dropout=DROPOUT,
            global_mean=info["global_mean"],
        ).to(device)

        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        optimizer = torch.optim.Adam(model.parameters(), lr=BEST_LR, weight_decay=WEIGHT_DECAY)
        loss_fn = nn.MSELoss()

        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()
            perm = torch.randperm(n_train, device=device)
            running_loss = torch.zeros((), device=device, dtype=torch.float64)

            for start in range(0, n_train, BATCH_SIZE):
                idx = perm[start : start + BATCH_SIZE]
                pred = model(train["user"][idx], train["movie"][idx], train["features"][idx])
                loss = loss_fn(pred, train["rating"][idx])

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                running_loss += loss.detach().to(torch.float64) * len(idx)

            epochs_run = epoch
            train_rmse = float(torch.sqrt(running_loss / n_train).item())
            val_rmse = evaluate_val_rmse_gpu(model, val)

            print(
                f"  [embed={embed_dim} | meta={meta_dim} | seed={seed}] "
                f"Epoch {epoch:02d}/{MAX_EPOCHS:02d} | "
                f"train RMSE {train_rmse:.4f} | val RMSE {val_rmse:.4f}",
                flush=True,
            )

            epoch_records.append({
                "dataset": dataset_label,
                "optimizer": BEST_OPTIMIZER,
                "lr": BEST_LR,
                "embed_dim": embed_dim,
                "meta_dim": meta_dim,
                "seed": seed,
                "n_params": n_params,
                "epoch": epoch,
                "train_rmse": train_rmse,
                "val_rmse": val_rmse,
            })

            if np.isnan(val_rmse) or np.isinf(val_rmse):
                print(
                    f"  [Diverged] embed={embed_dim}, meta={meta_dim}, seed={seed} at epoch {epoch}",
                    flush=True,
                )
                break

            if val_rmse < best["val_rmse"] - 1e-4:
                best.update(val_rmse=val_rmse, train_rmse=train_rmse, epoch=epoch)
                stale = 0
            else:
                stale += 1
                if stale >= PATIENCE:
                    print(f"  [Early Stop] No val improvement for {PATIENCE} epochs", flush=True)
                    break

    trial_summary = {
        "dataset": dataset_label,
        "optimizer": BEST_OPTIMIZER,
        "lr": BEST_LR,
        "embed_dim": embed_dim,
        "meta_dim": meta_dim,
        "seed": seed,
        "n_params": n_params,
        "best_epoch": best["epoch"],
        "epochs_run": epochs_run,
        "best_train_rmse": best["train_rmse"],
        "best_val_rmse": best["val_rmse"],
        "train_time_s": res["time_s"],
        "train_mem_mb": res["mem_mb"],
    }

    for rec in epoch_records:
        rec["best_epoch"] = best["epoch"]
        rec["best_train_rmse"] = best["train_rmse"]
        rec["best_val_rmse"] = best["val_rmse"]
        rec["train_time_s"] = res["time_s"]
        rec["train_mem_mb"] = res["mem_mb"]

    del model, optimizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return trial_summary, epoch_records


# =====================================================================
# Visualization (5-Seed Aggregated Validation-Only)
# =====================================================================

def plot_seed_stability(history_df, out_dir, top_n=8):
    """
    Generates a Seed-to-Seed Stability scatter + mean diamond plot matching the
    reference layout: blue dots for individual seeds, red diamonds for mean Val RMSE,
    and a horizontal dashed red line at the lowest mean Val RMSE.
    """
    plt.style.use("seaborn-v0_8-whitegrid")

    for dataset_label, df_ds in history_df.groupby("dataset"):
        safe_prefix = dataset_label.lower().replace("-", "")

        trials = (
            df_ds.drop_duplicates(subset=["embed_dim", "meta_dim", "seed"])
            .loc[lambda d: np.isfinite(d["best_val_rmse"])]
            .copy()
        )
        if trials.empty:
            continue

        stats = (
            trials.groupby(["embed_dim", "meta_dim"], as_index=False)
            .agg(
                mean_val_rmse=("best_val_rmse", "mean"),
                n_seeds=("seed", "count"),
            )
            .sort_values("mean_val_rmse")
            .head(top_n)
            .reset_index(drop=True)
        )

        n_seeds_actual = int(stats["n_seeds"].max())
        x_labels = [
            f"e={int(r['embed_dim'])}, m={int(r['meta_dim'])}"
            for _, r in stats.iterrows()
        ]

        fig, ax = plt.subplots(figsize=(max(7.5, len(stats) * 1.15), 5.5))
        rng = np.random.default_rng(42)

        for idx, row in stats.iterrows():
            e_dim = row["embed_dim"]
            m_dim = row["meta_dim"]
            seed_vals = trials[
                (trials["embed_dim"] == e_dim) & (trials["meta_dim"] == m_dim)
            ]["best_val_rmse"].values

            jitter = rng.uniform(-0.14, 0.14, size=len(seed_vals))
            ax.scatter(
                np.full(len(seed_vals), idx) + jitter,
                seed_vals,
                color="#4C72B0",
                s=65,
                alpha=0.9,
                zorder=3,
                label="Individual Seed" if idx == 0 else None,
            )

        ax.scatter(
            np.arange(len(stats)),
            stats["mean_val_rmse"].values,
            color="#C44E52",
            marker="D",
            s=95,
            edgecolors="black",
            linewidths=0.9,
            zorder=4,
            label="Mean Val RMSE",
        )

        lowest_mean = float(stats["mean_val_rmse"].min())
        ax.axhline(
            lowest_mean,
            color="#C44E52",
            linestyle="--",
            linewidth=1.5,
            zorder=2,
        )

        ax.set_xticks(np.arange(len(stats)))
        ax.set_xticklabels(x_labels, fontsize=10)
        ax.set_ylabel("Validation RMSE", fontsize=11)
        ax.set_title(
            f"Seed-to-Seed Stability ({n_seeds_actual} Seeds) — Top {len(stats)} Configs ({dataset_label})",
            fontsize=12,
            fontweight="bold",
        )
        ax.legend(loc="upper right", frameon=True, fontsize=9.5)

        plt.tight_layout()
        out_path = os.path.join(out_dir, f"{safe_prefix}_embed_seed_stability.png")
        plt.savefig(out_path, dpi=300)
        plt.close(fig)
        print(f"Saved seed-to-seed stability plot to: '{out_path}'", flush=True)


def generate_comparison_plots(agg_df, out_dir):
    """Generates and saves 3 diagnostic charts from 5-seed aggregated results."""
    plt.style.use("seaborn-v0_8-whitegrid")

    for dataset_label, df_ds in agg_df.groupby("dataset"):
        safe_prefix = dataset_label.lower().replace("-", "")

        # -------------------------------------------------------------
        # Plot 1: 2D Heatmap of 5-Seed Mean Best Val RMSE (embed_dim x meta_dim)
        # -------------------------------------------------------------
        pivot_mean = df_ds.pivot(index="meta_dim", columns="embed_dim", values="val_rmse_mean")
        pivot_std = df_ds.pivot(index="meta_dim", columns="embed_dim", values="val_rmse_std")
        pivot_mean = pivot_mean.reindex(index=META_DIMS, columns=EMBED_DIMS)
        pivot_std = pivot_std.reindex(index=META_DIMS, columns=EMBED_DIMS)

        fig, ax = plt.subplots(figsize=(9.5, 6))
        im = ax.imshow(pivot_mean.values, cmap="YlGnBu_r", aspect="auto")
        ax.set_xticks(range(len(EMBED_DIMS)))
        ax.set_xticklabels([str(d) for d in EMBED_DIMS], fontsize=10)
        ax.set_yticks(range(len(META_DIMS)))
        ax.set_yticklabels([str(d) for d in META_DIMS], fontsize=10)
        ax.set_xlabel("R-NGE Latent Embedding Dimension (embed_dim)", fontsize=11)
        ax.set_ylabel("M-NE Metadata Embedding Dimension (meta_dim)", fontsize=11)
        ax.set_title(
            f"{len(SEEDS)}-Seed Mean Best Validation RMSE: embed_dim vs. meta_dim ({dataset_label})\n"
            f"Fixed: {BEST_OPTIMIZER}, lr={BEST_LR:g}",
            fontsize=12,
            fontweight="bold",
        )
        ax.grid(False)

        best_val = np.nanmin(pivot_mean.values)
        for i, m_dim in enumerate(META_DIMS):
            for j, e_dim in enumerate(EMBED_DIMS):
                val = pivot_mean.values[i, j]
                sd = pivot_std.values[i, j]
                if np.isnan(val):
                    continue
                is_best = np.isclose(val, best_val)
                is_base = (e_dim == BASELINE_EMBED_DIM) and (m_dim == BASELINE_META_DIM)
                tag = "\n(best)" if is_best else ("\n(base)" if is_base else "")
                ax.text(
                    j,
                    i,
                    f"{val:.4f}\n±{sd:.4f}{tag}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold" if (is_best or is_base) else "normal",
                    color="black",
                )

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="5-Seed Mean Best Val RMSE")
        plt.tight_layout()
        p1 = os.path.join(out_dir, f"{safe_prefix}_embed_heatmap.png")
        plt.savefig(p1, dpi=300)
        plt.close(fig)

        # -------------------------------------------------------------
        # Plot 2: Scaling Curves (5-Seed Mean +/- 1 SD vs embed_dim per meta_dim)
        # -------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for m_dim, grp in df_ds.groupby("meta_dim"):
            valid = grp[np.isfinite(grp["val_rmse_mean"])].sort_values("embed_dim")
            if valid.empty:
                continue
            line, = ax.plot(
                valid["embed_dim"],
                valid["val_rmse_mean"],
                marker="o",
                linewidth=2,
                label=f"meta_dim = {m_dim}",
            )
            ax.fill_between(
                valid["embed_dim"],
                valid["val_rmse_mean"] - valid["val_rmse_std"].fillna(0),
                valid["val_rmse_mean"] + valid["val_rmse_std"].fillna(0),
                color=line.get_color(),
                alpha=0.15,
            )
            best_row = valid.loc[valid["val_rmse_mean"].idxmin()]
            ax.scatter(
                [best_row["embed_dim"]],
                [best_row["val_rmse_mean"]],
                color=line.get_color(),
                s=150,
                marker="*",
                zorder=5,
                edgecolors="black",
                linewidths=0.8,
            )

        ax.set_xscale("log", base=2)
        ax.set_xticks(EMBED_DIMS)
        ax.set_xticklabels([str(d) for d in EMBED_DIMS])
        ax.set_xlabel("R-NGE Embedding Dimension (embed_dim, log2 scale)", fontsize=11)
        ax.set_ylabel(f"{len(SEEDS)}-Seed Mean Validation RMSE (lower is better)", fontsize=11)
        ax.set_title(
            f"Embedding Dimension Sensitivity ({dataset_label}, {len(SEEDS)}-Seed Mean ± 1 SD)\n"
            "Stars indicate optimal embed_dim per meta_dim",
            fontsize=12,
            fontweight="bold",
        )
        ax.legend(title="Metadata Dim", frameon=True)
        plt.tight_layout()
        p2 = os.path.join(out_dir, f"{safe_prefix}_embed_sensitivity.png")
        plt.savefig(p2, dpi=300)
        plt.close(fig)

        # -------------------------------------------------------------
        # Plot 3: Top 6 Configurations — 5-Seed Mean Bar Chart + Lowest RMSE Pointer Line
        # -------------------------------------------------------------
        top_df = (
            df_ds[np.isfinite(df_ds["val_rmse_mean"])]
            .sort_values("val_rmse_mean")
            .head(6)
            .reset_index(drop=True)
        )

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
        labels = [
            f"embed={int(r['embed_dim'])}\nmeta={int(r['meta_dim'])}"
            for _, r in top_df.iterrows()
        ]
        x = np.arange(len(labels))
        width = 0.36

        rects1 = ax1.bar(
            x - width / 2,
            top_df["train_rmse_mean"],
            width,
            yerr=top_df["train_rmse_std"].fillna(0),
            capsize=3,
            label=f"Train RMSE ({len(SEEDS)}-seed mean)",
            color="#4C72B0",
            error_kw={"elinewidth": 1, "alpha": 0.75},
        )
        rects2 = ax1.bar(
            x + width / 2,
            top_df["val_rmse_mean"],
            width,
            yerr=top_df["val_rmse_std"].fillna(0),
            capsize=3,
            label=f"Val RMSE ({len(SEEDS)}-seed mean)",
            color="#DD8452",
            error_kw={"elinewidth": 1, "alpha": 0.75},
        )

        best_idx = int(top_df["val_rmse_mean"].idxmin())
        lowest_val = float(top_df.loc[best_idx, "val_rmse_mean"])
        lowest_bar_tip_x = x[best_idx] + width / 2
        best_embed = int(top_df.loc[best_idx, "embed_dim"])
        best_meta = int(top_df.loc[best_idx, "meta_dim"])

        ax1.axhline(
            lowest_val,
            color="#C44E52",
            linestyle="--",
            linewidth=1.5,
            zorder=4,
            label=f"Lowest Val RMSE: {lowest_val:.4f} (e={best_embed}, m={best_meta})",
        )
        ax1.annotate(
            f"Lowest Val RMSE\n{lowest_val:.4f} (e={best_embed}, m={best_meta})",
            xy=(lowest_bar_tip_x, lowest_val),
            xytext=(min(best_idx + 1.1, len(labels) - 1.2), lowest_val + 0.014),
            fontsize=8.5,
            fontweight="bold",
            color="#C44E52",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#C44E52", lw=1),
            arrowprops=dict(arrowstyle="->", color="#C44E52", lw=1.4, shrinkA=0, shrinkB=2),
            zorder=6,
        )

        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=9.5)
        ax1.set_ylabel("RMSE", fontsize=11)
        ax1.set_title(
            f"Top 6: {len(SEEDS)}-Seed Mean Train vs. Val RMSE",
            fontsize=11,
            fontweight="bold",
        )
        min_rmse = min(
            (top_df["train_rmse_mean"] - top_df["train_rmse_std"].fillna(0)).min(),
            (top_df["val_rmse_mean"] - top_df["val_rmse_std"].fillna(0)).min(),
        )
        max_rmse = max(
            (top_df["train_rmse_mean"] + top_df["train_rmse_std"].fillna(0)).max(),
            (top_df["val_rmse_mean"] + top_df["val_rmse_std"].fillna(0)).max(),
        )
        ax1.set_ylim(max(0, min_rmse - 0.025), max_rmse + 0.035)
        ax1.legend(loc="upper right", fontsize=8.5)

        for rect, sd in zip(rects1, top_df["train_rmse_std"].fillna(0)):
            h = rect.get_height()
            ax1.annotate(
                f"{h:.4f}",
                xy=(rect.get_x() + rect.get_width() / 2, h + sd),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

        for rect, sd in zip(rects2, top_df["val_rmse_std"].fillna(0)):
            h = rect.get_height()
            ax1.annotate(
                f"{h:.4f}",
                xy=(rect.get_x() + rect.get_width() / 2, h + sd),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

        bars_time = ax2.bar(
            x,
            top_df["train_time_mean"],
            width=0.5,
            yerr=top_df["train_time_std"].fillna(0),
            capsize=3,
            color="#55A868",
            error_kw={"elinewidth": 1, "alpha": 0.75},
        )
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=9.5)
        ax2.set_ylabel("Training Time per Run (seconds)", fontsize=11)
        ax2.set_title(
            f"Top 6: {len(SEEDS)}-Seed Mean Wall-Clock Training Time",
            fontsize=11,
            fontweight="bold",
        )

        for rect, sd in zip(bars_time, top_df["train_time_std"].fillna(0)):
            h = rect.get_height()
            ax2.annotate(
                f"{h:.1f}s",
                xy=(rect.get_x() + rect.get_width() / 2, h + sd),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

        plt.suptitle(
            f"Top Embedding Configurations Summary ({dataset_label}, {len(SEEDS)}-Seed Average)",
            fontsize=13,
            fontweight="bold",
        )
        plt.tight_layout()
        p3 = os.path.join(out_dir, f"{safe_prefix}_embed_top_summary.png")
        plt.savefig(p3, dpi=300)
        plt.close(fig)

        print(f"Saved 5-seed embedding tuning plots for {dataset_label} in '{out_dir}'", flush=True)


# =====================================================================
# Main Tuning Loop
# =====================================================================

def main():
    device = get_gpu_device(require_gpu=True)
    print(f"Fixed: {BEST_OPTIMIZER} (lr={BEST_LR}) | Seeds: {SEEDS}", flush=True)

    os.makedirs(PLOT_DIR, exist_ok=True)
    all_epoch_history = []
    all_trial_summaries = []

    for dataset_label, loader in TUNE_DATASETS:
        print(f"\n{'=' * 65}\n=== TUNING EMBEDDING DIMS (5 SEEDS) ON: {dataset_label} ===\n{'=' * 65}", flush=True)
        df = loader()
        splits, meta, info = prepare_data(df, device)
        user_idx, item_idx = split_user_item_features(info["feature_cols"])

        # Ensure all train/val tensors reside on GPU
        for split_name in ("train", "val"):
            for k, v in splits[split_name].items():
                if torch.is_tensor(v) and v.device != device:
                    splits[split_name][k] = v.to(device, non_blocking=True)

        # Drop test tensor and meta immediately so it cannot be touched during tuning
        del df, meta, splits["test"]
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        for embed_dim in EMBED_DIMS:
            for meta_dim in META_DIMS:
                is_base = (embed_dim == BASELINE_EMBED_DIM) and (meta_dim == BASELINE_META_DIM)
                tag = " [BASELINE DIMS]" if is_base else ""
                print(f"\n--- embed_dim={embed_dim}, meta_dim={meta_dim}{tag} ---", flush=True)

                seed_val_rmses = []
                for seed in SEEDS:
                    summary, epoch_records = run_trial(
                        dataset_label,
                        embed_dim,
                        meta_dim,
                        seed,
                        splits,
                        info,
                        user_idx,
                        item_idx,
                        device,
                    )
                    all_trial_summaries.append(summary)
                    all_epoch_history.extend(epoch_records)
                    seed_val_rmses.append(summary["best_val_rmse"])

                    print(
                        f"  >> seed={seed} | Best Epoch={summary['best_epoch']:02d} | "
                        f"Train RMSE={summary['best_train_rmse']:.4f} | "
                        f"Val RMSE={summary['best_val_rmse']:.4f} | "
                        f"Time={summary['train_time_s']:.1f}s",
                        flush=True,
                    )

                print(
                    f"==> 5-Seed Summary (embed={embed_dim}, meta={meta_dim}): "
                    f"Val RMSE = {np.mean(seed_val_rmses):.4f} ± {np.std(seed_val_rmses, ddof=1):.4f}",
                    flush=True,
                )

        del splits
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    history_df = pd.DataFrame(all_epoch_history)
    history_df.to_csv(HISTORY_CSV, index=False)
    print(f"\nSaved full per-seed epoch history to '{HISTORY_CSV}'", flush=True)

    summary_df = pd.DataFrame(all_trial_summaries)
    valid_df = summary_df[np.isfinite(summary_df["best_val_rmse"])]

    agg_df = (
        valid_df.groupby(["dataset", "optimizer", "lr", "embed_dim", "meta_dim", "n_params"], as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            best_epoch_mean=("best_epoch", "mean"),
            train_rmse_mean=("best_train_rmse", "mean"),
            train_rmse_std=("best_train_rmse", "std"),
            val_rmse_mean=("best_val_rmse", "mean"),
            val_rmse_std=("best_val_rmse", "std"),
            train_time_mean=("train_time_s", "mean"),
            train_time_std=("train_time_s", "std"),
        )
        .sort_values(["dataset", "val_rmse_mean"])
    )
    agg_df.to_csv(SUMMARY_CSV, index=False)
    print(f"Saved 5-seed aggregated summary to '{SUMMARY_CSV}'", flush=True)

    print("\n=== 5-SEED EMBEDDING DIMENSIONS LEADERBOARD (VALIDATION ONLY) ===", flush=True)
    print(agg_df.to_string(index=False), flush=True)

    generate_comparison_plots(agg_df, PLOT_DIR)
    plot_seed_stability(history_df, PLOT_DIR)


if __name__ == "__main__":
    main()