"""
Hyperparameter Tuning for Collaborative Neural Generative Embedding (C-NGE)
Stage 2: M-NE Activation Function Sweep (Multi-Seed Average — GPU Optimized).

Aligned with Stage 1 (Script 1) CNGE formulation, hyperparameters, and GPU evaluation.

Execution Flow:
1. Runs Seed 1 across all M-NE activations (ReLU, LeakyReLU, GELU, ELU, SiLU)
     and immediately saves the Seed 1 bar chart (`cngescaled_activation_seed1_summary.png`).
2. Runs remaining seeds across all M-NE activations.
3. Aggregates all seeds and generates the final multi-seed plots.

Outputs (saved in the same directory as this .py file):
- cnge_activation_seed1_summary.csv              : Seed 1 summary table.
- cngescaled_activation_seed1_summary.png        : Immediate Seed 1 Train vs. Val RMSE bar chart & time.
- cnge_activation_tune_history.csv               : Full multi-seed epoch-level tuning history (train/val only).
- cnge_activation_seed_summary.csv               : Multi-seed aggregated mean & std summary per activation.
- cngescaled_activation_<N>seed_summary.png      : Multi-seed Train vs. Val RMSE bar chart & time.
- cngescaled_activation_<N>seed_convergence.png  : Multi-seed mean validation RMSE convergence curves (+/- 1 SD).
- cngescaled_activation_<N>seed_stability.png    : Seed-to-Seed Stability strip/diamond plot across activations.

Requires: torch (with CUDA), numpy, pandas, matplotlib, pyarrow, scikit-learn, psutil
"""
import gc
import os

import matplotlib
matplotlib.use("Agg")  # Ensure reliable PNG rendering without GUI backend issues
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
from preprocessing import load_ratings_scaled
from utils import track_resources


# =====================================================================
# GPU Setup & Verification (Aligned with Script 1)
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
# Tuning Configuration (Aligned with Script 1)
# =====================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SEED1_SUMMARY_CSV = os.path.join(SCRIPT_DIR, "cnge_activation_seed1_summary.csv")
HISTORY_CSV = os.path.join(SCRIPT_DIR, "cnge_activation_tune_history.csv")
SUMMARY_CSV = os.path.join(SCRIPT_DIR, "cnge_activation_seed_summary.csv")
PLOT_DIR = SCRIPT_DIR  # Save plots in the exact same directory as this .py file

# Fixed winners from Stage 0 (Optimizer + LR) and Stage 1 (Embedding Dimensions)
BEST_OPTIMIZER = "Adam"
BEST_LR = 0.003
BEST_EMBED_DIM = 8
BEST_META_DIM = 8

# Paper-consistent fixed hyperparameters (explicitly matching Script 1)
MLP_LAYERS = (64, 32, 16)
DROPOUT = 0.2
BATCH_SIZE = 512
WEIGHT_DECAY = 1e-5

# Seeds (first 5 preserved in exact order + optional additional seeds)
SEEDS = [
    SEED,
    SEED + 60,
    SEED + 160,
    SEED + 260,
    SEED + 360,
    # SEED + 460,
    # SEED + 560,
    # SEED + 660,
    # SEED + 760,
    # SEED + 860,
]

# M-NE activation function search space
ACTIVATIONS = ["ReLU", "LeakyReLU", "GELU", "ELU", "SiLU"]
BASELINE_ACTIVATION = "ReLU"

TUNE_DATASETS = [
    ("C-NGE_SCALED", load_ratings_scaled),
]


def build_activation(act_name: str) -> nn.Module:
    """Returns a fresh activation layer instance for the M-NE tower."""
    if act_name == "ReLU":
        return nn.ReLU()
    elif act_name == "LeakyReLU":
        return nn.LeakyReLU(negative_slope=0.01)
    elif act_name == "GELU":
        return nn.GELU()
    elif act_name == "ELU":
        return nn.ELU()
    elif act_name == "SiLU":
        return nn.SiLU()
    else:
        raise ValueError(f"Unsupported activation function: {act_name}")


# =====================================================================
# C-NGE Model Definition (Aligned with Script 1)
# =====================================================================

class CNGE(nn.Module):
    def __init__(
        self,
        n_users,
        n_movies,
        user_idx,
        item_idx,
        embed_dim=BEST_EMBED_DIM,
        meta_dim=BEST_META_DIM,
        mlp_layers=MLP_LAYERS,
        activation=BASELINE_ACTIVATION,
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
            layers += [
                nn.Linear(in_dim, out_dim),
                build_activation(activation),
                nn.Dropout(dropout),
            ]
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

def run_trial(dataset_label, activation, seed, splits, info, user_idx, item_idx, device):
    """Trains one (activation, seed) configuration on GPU using only train and val splits."""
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
            embed_dim=BEST_EMBED_DIM,
            meta_dim=BEST_META_DIM,
            mlp_layers=MLP_LAYERS,
            activation=activation,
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
                f"  [act={activation:<9} | seed={seed}] "
                f"Epoch {epoch:02d}/{MAX_EPOCHS:02d} | "
                f"train RMSE {train_rmse:.4f} | val RMSE {val_rmse:.4f}",
                flush=True,
            )

            epoch_records.append({
                "dataset": dataset_label,
                "optimizer": BEST_OPTIMIZER,
                "lr": BEST_LR,
                "embed_dim": BEST_EMBED_DIM,
                "meta_dim": BEST_META_DIM,
                "activation": activation,
                "seed": seed,
                "n_params": n_params,
                "epoch": epoch,
                "train_rmse": train_rmse,
                "val_rmse": val_rmse,
            })

            if np.isnan(val_rmse) or np.isinf(val_rmse):
                print(f"  [Diverged] activation={activation}, seed={seed} at epoch {epoch}", flush=True)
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
        "embed_dim": BEST_EMBED_DIM,
        "meta_dim": BEST_META_DIM,
        "activation": activation,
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
# Visualization Functions
# =====================================================================

def plot_seed1_barchart(seed1_summary_df, out_dir):
    """Generates and saves the Seed 1 Train vs. Val RMSE bar chart with orange lowest-RMSE line."""
    plt.style.use("seaborn-v0_8-whitegrid")

    for dataset_label, df_ds in seed1_summary_df.groupby("dataset"):
        safe_prefix = dataset_label.lower().replace("-", "")
        sorted_df = (
            df_ds[np.isfinite(df_ds["best_val_rmse"])]
            .sort_values("best_val_rmse")
            .reset_index(drop=True)
        )
        if sorted_df.empty:
            continue

        seed_used = int(sorted_df["seed"].iloc[0])
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
        labels = [
            f"{r['activation']}\n(base)" if r["activation"] == BASELINE_ACTIVATION else r["activation"]
            for _, r in sorted_df.iterrows()
        ]
        x = np.arange(len(labels))
        width = 0.36

        rects1 = ax1.bar(
            x - width / 2,
            sorted_df["best_train_rmse"],
            width,
            label=f"Train RMSE (seed={seed_used})",
            color="#4C72B0",
        )
        rects2 = ax1.bar(
            x + width / 2,
            sorted_df["best_val_rmse"],
            width,
            label=f"Val RMSE (seed={seed_used})",
            color="#DD8452",
        )

        best_idx = int(sorted_df["best_val_rmse"].idxmin())
        lowest_val = float(sorted_df.loc[best_idx, "best_val_rmse"])
        best_act = sorted_df.loc[best_idx, "activation"]

        ax1.axhline(
            lowest_val,
            color="#DD8452",
            linestyle="--",
            linewidth=1.5,
            zorder=4,
            label=f"Lowest Val RMSE: {lowest_val:.4f} ({best_act})",
        )

        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=9.5)
        ax1.set_ylabel("RMSE", fontsize=11)
        ax1.set_title(
            f"Seed 1 (seed={seed_used}): Train vs. Val RMSE",
            fontsize=11,
            fontweight="bold",
        )
        min_rmse = min(sorted_df["best_train_rmse"].min(), sorted_df["best_val_rmse"].min())
        max_rmse = max(sorted_df["best_train_rmse"].max(), sorted_df["best_val_rmse"].max())
        ax1.set_ylim(max(0, min_rmse - 0.025), max_rmse + 0.03)
        ax1.legend(loc="upper right", fontsize=8.5)

        for rect in list(rects1) + list(rects2):
            h = rect.get_height()
            ax1.annotate(
                f"{h:.4f}",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

        bars_time = ax2.bar(x, sorted_df["train_time_s"], width=0.5, color="#55A868")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=9.5)
        ax2.set_ylabel("Training Time (seconds)", fontsize=11)
        ax2.set_title(
            f"Seed 1 (seed={seed_used}): Wall-Clock Training Time",
            fontsize=11,
            fontweight="bold",
        )

        for rect in bars_time:
            h = rect.get_height()
            ax2.annotate(
                f"{h:.1f}s",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

        plt.suptitle(
            f"M-NE Activation Function Comparison — Seed 1 ({dataset_label}, e={BEST_EMBED_DIM}, m={BEST_META_DIM})",
            fontsize=13,
            fontweight="bold",
        )
        plt.tight_layout()
        p1 = os.path.join(out_dir, f"{safe_prefix}_activation_seed1_summary.png")
        plt.savefig(p1, dpi=300)
        plt.close(fig)
        print(f"Saved Seed 1 bar chart to: '{p1}' (exists={os.path.exists(p1)})", flush=True)


def plot_seed_stability(history_df, out_dir):
    """
    Generates a Seed-to-Seed Stability scatter + mean diamond plot across activations:
    blue dots for individual seeds, red diamonds for mean Val RMSE,
    and a horizontal dashed red line at the lowest mean Val RMSE.
    """
    plt.style.use("seaborn-v0_8-whitegrid")

    for dataset_label, df_ds in history_df.groupby("dataset"):
        safe_prefix = dataset_label.lower().replace("-", "")

        trials = (
            df_ds.drop_duplicates(subset=["activation", "seed"])
            .loc[lambda d: np.isfinite(d["best_val_rmse"])]
            .copy()
        )
        if trials.empty:
            continue

        stats = (
            trials.groupby("activation", as_index=False)
            .agg(
                mean_val_rmse=("best_val_rmse", "mean"),
                n_seeds=("seed", "count"),
            )
            .sort_values("mean_val_rmse")
            .reset_index(drop=True)
        )

        n_seeds_actual = int(stats["n_seeds"].max())
        x_labels = [
            f"{r['activation']} (base)" if r["activation"] == BASELINE_ACTIVATION else r["activation"]
            for _, r in stats.iterrows()
        ]

        fig, ax = plt.subplots(figsize=(8.5, 5.5))
        rng = np.random.default_rng(42)

        for idx, row in stats.iterrows():
            act = row["activation"]
            seed_vals = trials[trials["activation"] == act]["best_val_rmse"].values

            jitter = rng.uniform(-0.15, 0.15, size=len(seed_vals))
            ax.scatter(
                np.full(len(seed_vals), idx) + jitter,
                seed_vals,
                color="#4C72B0",
                s=60,
                alpha=0.85,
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
            f"Seed-to-Seed Stability ({n_seeds_actual} Seeds) — M-NE Activations ({dataset_label})",
            fontsize=12,
            fontweight="bold",
        )
        ax.legend(loc="upper right", frameon=True, fontsize=9.5)

        plt.tight_layout()
        out_path = os.path.join(out_dir, f"{safe_prefix}_activation_{n_seeds_actual}seed_stability.png")
        plt.savefig(out_path, dpi=300)
        plt.close(fig)
        print(f"Saved {n_seeds_actual}-seed stability plot to: '{out_path}'", flush=True)


def generate_multiseed_plots(history_df, agg_df, out_dir):
    """Generates multi-seed bar summary (with orange lowest-RMSE line), convergence, and stability plots."""
    plt.style.use("seaborn-v0_8-whitegrid")
    n_seeds = len(SEEDS)

    for dataset_label, df_ds in agg_df.groupby("dataset"):
        safe_prefix = dataset_label.lower().replace("-", "")
        sorted_df = (
            df_ds[np.isfinite(df_ds["val_rmse_mean"])]
            .sort_values("val_rmse_mean")
            .reset_index(drop=True)
        )

        # -------------------------------------------------------------
        # Plot 1: Multi-Seed Mean Bar Chart + Orange Lowest RMSE Line
        # -------------------------------------------------------------
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
        labels = [
            f"{r['activation']}\n(base)" if r["activation"] == BASELINE_ACTIVATION else r["activation"]
            for _, r in sorted_df.iterrows()
        ]
        x = np.arange(len(labels))
        width = 0.36

        rects1 = ax1.bar(
            x - width / 2,
            sorted_df["train_rmse_mean"],
            width,
            yerr=sorted_df["train_rmse_std"].fillna(0),
            capsize=3,
            label=f"Train RMSE ({n_seeds}-seed mean)",
            color="#4C72B0",
            error_kw={"elinewidth": 1, "alpha": 0.75},
        )
        rects2 = ax1.bar(
            x + width / 2,
            sorted_df["val_rmse_mean"],
            width,
            yerr=sorted_df["val_rmse_std"].fillna(0),
            capsize=3,
            label=f"Val RMSE ({n_seeds}-seed mean)",
            color="#DD8452",
            error_kw={"elinewidth": 1, "alpha": 0.75},
        )

        best_idx = int(sorted_df["val_rmse_mean"].idxmin())
        lowest_val = float(sorted_df.loc[best_idx, "val_rmse_mean"])
        best_act = sorted_df.loc[best_idx, "activation"]

        ax1.axhline(
            lowest_val,
            color="#DD8452",
            linestyle="--",
            linewidth=1.5,
            zorder=4,
            label=f"Lowest Val RMSE: {lowest_val:.4f} ({best_act})",
        )

        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=9.5)
        ax1.set_ylabel("RMSE", fontsize=11)
        ax1.set_title(
            f"{n_seeds}-Seed Mean Train vs. Val RMSE",
            fontsize=11,
            fontweight="bold",
        )
        min_rmse = min(
            (sorted_df["train_rmse_mean"] - sorted_df["train_rmse_std"].fillna(0)).min(),
            (sorted_df["val_rmse_mean"] - sorted_df["val_rmse_std"].fillna(0)).min(),
        )
        max_rmse = max(
            (sorted_df["train_rmse_mean"] + sorted_df["train_rmse_std"].fillna(0)).max(),
            (sorted_df["val_rmse_mean"] + sorted_df["val_rmse_std"].fillna(0)).max(),
        )
        ax1.set_ylim(max(0, min_rmse - 0.025), max_rmse + 0.035)
        ax1.legend(loc="upper right", fontsize=8.5)

        for rect, sd in zip(rects1, sorted_df["train_rmse_std"].fillna(0)):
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

        for rect, sd in zip(rects2, sorted_df["val_rmse_std"].fillna(0)):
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
            sorted_df["train_time_mean"],
            width=0.5,
            yerr=sorted_df["train_time_std"].fillna(0),
            capsize=3,
            color="#55A868",
            error_kw={"elinewidth": 1, "alpha": 0.75},
        )
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=9.5)
        ax2.set_ylabel("Training Time per Run (seconds)", fontsize=11)
        ax2.set_title(
            f"{n_seeds}-Seed Mean Wall-Clock Training Time",
            fontsize=11,
            fontweight="bold",
        )

        for rect, sd in zip(bars_time, sorted_df["train_time_std"].fillna(0)):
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
            f"M-NE Activation Function Comparison ({dataset_label}, e={BEST_EMBED_DIM}, m={BEST_META_DIM}, {n_seeds}-Seed Avg)",
            fontsize=13,
            fontweight="bold",
        )
        plt.tight_layout()
        p1 = os.path.join(out_dir, f"{safe_prefix}_activation_{n_seeds}seed_summary.png")
        plt.savefig(p1, dpi=300)
        plt.close(fig)

        # -------------------------------------------------------------
        # Plot 2: Multi-Seed Mean Validation Convergence Curves (+/- 1 SD)
        # -------------------------------------------------------------
        hist_ds = history_df[history_df["dataset"] == dataset_label]
        fig, ax = plt.subplots(figsize=(9, 5.5))

        for _, row in sorted_df.iterrows():
            act = row["activation"]
            sub = hist_ds[hist_ds["activation"] == act]
            ep_stats = (
                sub.groupby("epoch", as_index=False)
                .agg(val_mean=("val_rmse", "mean"), val_std=("val_rmse", "std"))
                .sort_values("epoch")
            )
            line, = ax.plot(
                ep_stats["epoch"],
                ep_stats["val_mean"],
                marker="o",
                markersize=4,
                linewidth=2,
                label=f"{act} (best mean={row['val_rmse_mean']:.4f})",
            )
            ax.fill_between(
                ep_stats["epoch"],
                ep_stats["val_mean"] - ep_stats["val_std"].fillna(0),
                ep_stats["val_mean"] + ep_stats["val_std"].fillna(0),
                color=line.get_color(),
                alpha=0.12,
            )

        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_ylabel(f"{n_seeds}-Seed Mean Validation RMSE", fontsize=11)
        ax.set_title(
            f"Validation Convergence by M-NE Activation ({dataset_label}, {n_seeds}-Seed Mean ± 1 SD)",
            fontsize=12,
            fontweight="bold",
        )
        ax.legend(title="M-NE Activation", frameon=True)
        plt.tight_layout()
        p2 = os.path.join(out_dir, f"{safe_prefix}_activation_{n_seeds}seed_convergence.png")
        plt.savefig(p2, dpi=300)
        plt.close(fig)

        print(f"Saved {n_seeds}-seed bar & convergence plots for {dataset_label} in '{out_dir}'", flush=True)

    plot_seed_stability(history_df, out_dir)


# =====================================================================
# Main Tuning Loop
# =====================================================================

def main():
    device = get_gpu_device(require_gpu=True)
    n_seeds = len(SEEDS)
    print(
        f"Fixed: {BEST_OPTIMIZER} (lr={BEST_LR}), "
        f"e={BEST_EMBED_DIM}, m={BEST_META_DIM} | {n_seeds} Seeds: {SEEDS}",
        flush=True,
    )

    os.makedirs(PLOT_DIR, exist_ok=True)
    all_epoch_history = []
    all_trial_summaries = []

    first_seed = SEEDS[0]
    remaining_seeds = SEEDS[1:]

    for dataset_label, loader in TUNE_DATASETS:
        print(
            f"\n{'=' * 65}\n=== TUNING M-NE ACTIVATIONS ({n_seeds} SEEDS) ON: {dataset_label} ===\n{'=' * 65}",
            flush=True,
        )
        df = loader()
        splits, meta, info = prepare_data(df, device)
        user_idx, item_idx = split_user_item_features(info["feature_cols"])

        # Ensure train and val tensors reside on GPU
        for split_name in ("train", "val"):
            for k, v in splits[split_name].items():
                if torch.is_tensor(v) and v.device != device:
                    splits[split_name][k] = v.to(device, non_blocking=True)

        # Drop test tensor and meta immediately so it cannot be touched during tuning
        del df, meta, splits["test"]
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # -------------------------------------------------------------
        # PHASE 1: Run First Seed & Generate Immediate Bar Chart
        # -------------------------------------------------------------
        print(f"\n>>> PHASE 1: Running Seed 1 (seed={first_seed}) across all activations <<<", flush=True)
        seed1_summaries = []

        for activation in ACTIVATIONS:
            tag = " [BASELINE]" if activation == BASELINE_ACTIVATION else ""
            print(f"\n--- M-NE Activation: {activation}{tag} (seed={first_seed}) ---", flush=True)

            summary, epoch_records = run_trial(
                dataset_label,
                activation,
                first_seed,
                splits,
                info,
                user_idx,
                item_idx,
                device,
            )
            seed1_summaries.append(summary)
            all_trial_summaries.append(summary)
            all_epoch_history.extend(epoch_records)

            print(
                f"  >> seed={first_seed} | Best Epoch={summary['best_epoch']:02d} | "
                f"Train RMSE={summary['best_train_rmse']:.4f} | "
                f"Val RMSE={summary['best_val_rmse']:.4f} | "
                f"Time={summary['train_time_s']:.1f}s",
                flush=True,
            )

        seed1_df = pd.DataFrame(seed1_summaries).sort_values("best_val_rmse")
        seed1_df.to_csv(SEED1_SUMMARY_CSV, index=False)
        print(f"\nSaved Seed 1 summary to '{SEED1_SUMMARY_CSV}'", flush=True)
        print("\n=== SEED 1 LEADERBOARD (VALIDATION ONLY) ===", flush=True)
        print(seed1_df.to_string(index=False), flush=True)

        # Immediately plot the Seed 1 bar chart before proceeding to remaining seeds
        plot_seed1_barchart(seed1_df, PLOT_DIR)

        # -------------------------------------------------------------
        # PHASE 2: Run Remaining Seeds
        # -------------------------------------------------------------
        print(
            f"\n>>> PHASE 2: Running Remaining {len(remaining_seeds)} Seeds {remaining_seeds} across all activations <<<",
            flush=True,
        )
        for activation in ACTIVATIONS:
            tag = " [BASELINE]" if activation == BASELINE_ACTIVATION else ""
            print(f"\n--- M-NE Activation: {activation}{tag} (Seeds {remaining_seeds}) ---", flush=True)

            for seed in remaining_seeds:
                summary, epoch_records = run_trial(
                    dataset_label,
                    activation,
                    seed,
                    splits,
                    info,
                    user_idx,
                    item_idx,
                    device,
                )
                all_trial_summaries.append(summary)
                all_epoch_history.extend(epoch_records)

                print(
                    f"  >> seed={seed} | Best Epoch={summary['best_epoch']:02d} | "
                    f"Train RMSE={summary['best_train_rmse']:.4f} | "
                    f"Val RMSE={summary['best_val_rmse']:.4f} | "
                    f"Time={summary['train_time_s']:.1f}s",
                    flush=True,
                )

        del splits
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # -----------------------------------------------------------------
    # PHASE 3: Aggregate All Seeds & Generate Final Multi-Seed Plots
    # -----------------------------------------------------------------
    history_df = pd.DataFrame(all_epoch_history)
    history_df.to_csv(HISTORY_CSV, index=False)
    print(f"\nSaved full {n_seeds}-seed epoch history to '{HISTORY_CSV}'", flush=True)

    summary_df = pd.DataFrame(all_trial_summaries)
    valid_df = summary_df[np.isfinite(summary_df["best_val_rmse"])]

    agg_df = (
        valid_df.groupby(
            ["dataset", "optimizer", "lr", "embed_dim", "meta_dim", "activation", "n_params"],
            as_index=False,
        )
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
    print(f"Saved {n_seeds}-seed aggregated summary to '{SUMMARY_CSV}'", flush=True)

    print(f"\n=== {n_seeds}-SEED M-NE ACTIVATION LEADERBOARD (VALIDATION ONLY) ===", flush=True)
    print(agg_df.to_string(index=False), flush=True)

    generate_multiseed_plots(history_df, agg_df, PLOT_DIR)


# =====================================================================
# Plot First Seed Performance Bar Chart from Existing CSV Data
# =====================================================================

def plot_seed1_from_existing_csv():
    """
    Loads existing CSV results in SCRIPT_DIR and saves the first-seed
    performance bar chart (`cngescaled_activation_seed1_summary.png`).
    """
    os.makedirs(PLOT_DIR, exist_ok=True)
    first_seed = SEEDS[0]

    if os.path.exists(SEED1_SUMMARY_CSV):
        seed1_df = pd.read_csv(SEED1_SUMMARY_CSV)
    elif os.path.exists(HISTORY_CSV):
        history_df = pd.read_csv(HISTORY_CSV)
        seed1_df = (
            history_df[history_df["seed"] == first_seed]
            .drop_duplicates(subset=["dataset", "activation", "seed"])
            .copy()
        )
        if seed1_df.empty:
            detected_first_seed = history_df["seed"].iloc[0]
            seed1_df = (
                history_df[history_df["seed"] == detected_first_seed]
                .drop_duplicates(subset=["dataset", "activation", "seed"])
                .copy()
            )
    else:
        raise FileNotFoundError(
            f"Neither '{SEED1_SUMMARY_CSV}' nor '{HISTORY_CSV}' was found in '{SCRIPT_DIR}'."
        )

    seed1_df = seed1_df.sort_values("best_val_rmse").reset_index(drop=True)
    print("\n=== LOADED SEED 1 LEADERBOARD ===")
    print(seed1_df.to_string(index=False), flush=True)

    plot_seed1_barchart(seed1_df, PLOT_DIR)


if __name__ == "__main__":
    main()
    # plot_seed1_from_existing_csv()