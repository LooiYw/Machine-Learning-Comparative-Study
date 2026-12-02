"""
Hyperparameter Tuning for Collaborative Neural Generative Embedding (C-NGE)
Stage 5: M-NE Dropout Rate Sweep (5-Seed Average).

Fixes:
  - Optimizer = Adam, Learning Rate = 0.003 (winner from Stage 0 & Stage 3b)
  - embed_dim = 32, meta_dim = 64 (winner from Stage 1)
  - M-NE Activation = SiLU (winner from Stage 2)
  - M-NE Structure = (128, 64, 32) (winner from Stage 4)

Tunes M-NE Dropout Rate across:
  0.0, 0.1, 0.2, 0.3, 0.4, 0.5
across 5 seeds on MovieLens 1M (SCALED) using ONLY train and validation splits
(no test split leakage).

Outputs (saved in the same directory as this .py file):
- cnge_dropout_5seed_history.csv          : Full per-seed & epoch-level tuning history (train/val only).
- cnge_dropout_5seed_summary.csv          : 5-seed aggregated mean & std summary per dropout rate.
- cngescaled_dropout_5seed_summary.png    : 5-seed Train vs. Val RMSE bar chart (with orange lowest-RMSE line) & time.
- cngescaled_dropout_5seed_convergence.png: 5-seed mean validation RMSE convergence curves (+/- 1 SD).
- cngescaled_dropout_5seed_stability.png  : Seed-to-Seed Stability strip/diamond plot across dropout rates.

Requires: torch, numpy, pandas, matplotlib, pyarrow, scikit-learn, psutil
"""
import gc
import math
import os

import matplotlib
matplotlib.use("Agg")  # Ensure reliable PNG rendering without GUI backend issues
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.ncf import (
    BATCH_SIZE,
    DROPOUT,
    MAX_EPOCHS,
    NCFPredictor,
    PATIENCE,
    RATING_MAX,
    RATING_MIN,
    SEED,
    WEIGHT_DECAY,
    prepare_data,
    set_seed,
    split_user_item_features,
)
from preprocessing import load_ratings_scaled
from utils import track_resources

# =====================================================================
# Tuning Configuration
# =====================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HISTORY_CSV = os.path.join(SCRIPT_DIR, "cnge_dropout_5seed_history.csv")
SUMMARY_CSV = os.path.join(SCRIPT_DIR, "cnge_dropout_5seed_summary.csv")
PLOT_DIR = SCRIPT_DIR  # Save plots in the exact same directory as this .py file

# Fixed winners from Stages 0, 1, 2, 3b, and 4
BEST_OPTIMIZER = "Adam"
BEST_LR = 0.003
BEST_EMBED_DIM = 32
BEST_META_DIM = 64
BEST_ACTIVATION = "SiLU"
BEST_MLP_LAYERS = (128, 64, 32)

# M-NE Dropout rate search space
DROPOUT_RATES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
BASELINE_DROPOUT = float(DROPOUT)

# 5 seeds for multi-seed stability averaging
SEEDS = [SEED, SEED + 60, SEED + 160, SEED + 260, SEED + 360]

TUNE_DATASETS = [
    ("C-NGE_SCALED", load_ratings_scaled),
]


def format_structure(layers_tuple) -> str:
    """Formats a tuple like (128, 64, 32) into a clean label '(128,64,32)'."""
    return "(" + ",".join(str(x) for x in layers_tuple) + ")"


def format_dropout(d: float) -> str:
    """Formats dropout float cleanly (e.g., 0.0 -> '0', 0.2 -> '0.2')."""
    return "0" if d == 0.0 else f"{d:g}"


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
# C-NGE Model Definition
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
        mlp_layers=BEST_MLP_LAYERS,
        activation=BEST_ACTIVATION,
        dropout=BASELINE_DROPOUT,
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

        # ---- M-NE: metadata embedding + 3-layer MLP ----------------------------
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
        p = (global_mean - RATING_MIN) / (RATING_MAX - RATING_MIN)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

        for emb in (self.user_mu, self.user_sigma, self.movie_mu, self.movie_sigma):
            nn.init.normal_(emb.weight, std=0.01)

    def forward(self, user, movie, features):
        user_meta = features[:, self.user_idx]
        movie_meta = features[:, self.item_idx]

        # R-NGE: z = mu + sigma * eps (reparameterization trick, eps from metadata)
        eps_u = torch.tanh(self.user_noise(user_meta))
        eps_i = torch.tanh(self.movie_noise(movie_meta))
        z_u = self.user_mu(user) + F.softplus(self.user_sigma(user)) * eps_u
        z_i = self.movie_mu(movie) + F.softplus(self.movie_sigma(movie)) * eps_i
        phi_r = z_u * z_i

        # M-NE
        m_in = torch.cat([self.user_meta(user_meta), self.movie_meta(movie_meta)], dim=1)
        phi_m = self.mne(m_in)

        # C-NGE: concatenate -> sigmoid output rescaled to 1-5
        logit = self.head(torch.cat([phi_r, phi_m], dim=1)).squeeze(1)
        return RATING_MIN + (RATING_MAX - RATING_MIN) * torch.sigmoid(logit)


# =====================================================================
# Single Seed Trial Training (Train + Val Only)
# =====================================================================

def run_trial(dataset_label, dropout_rate, seed, splits, info, user_idx, item_idx, device):
    """Trains one (dropout_rate, seed) configuration using only train and val splits."""
    set_seed(seed)
    train, val = splits["train"], splits["val"]
    n_train = len(train["rating"])
    struct_label = format_structure(BEST_MLP_LAYERS)
    drop_label = format_dropout(dropout_rate)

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
            mlp_layers=BEST_MLP_LAYERS,
            activation=BEST_ACTIVATION,
            dropout=dropout_rate,
            global_mean=info["global_mean"],
        ).to(device)

        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        optimizer = torch.optim.Adam(model.parameters(), lr=BEST_LR, weight_decay=WEIGHT_DECAY)
        loss_fn = nn.MSELoss()
        val_pred_model = NCFPredictor(model, val, use_features=True)

        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()
            perm = torch.randperm(n_train, device=device)
            running_loss = 0.0

            for start in range(0, n_train, BATCH_SIZE):
                idx = perm[start : start + BATCH_SIZE]
                pred = model(train["user"][idx], train["movie"][idx], train["features"][idx])
                loss = loss_fn(pred, train["rating"][idx])

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * len(idx)

            epochs_run = epoch
            train_rmse = (running_loss / n_train) ** 0.5
            val_p = torch.from_numpy(
                val_pred_model.predict(np.arange(len(val["rating"])))
            ).to(device)
            val_rmse = float(torch.sqrt(((val_p - val["rating"]) ** 2).mean()))

            print(
                f"  [dropout={drop_label:<4} | seed={seed}] "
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
                "activation": BEST_ACTIVATION,
                "mlp_layers": struct_label,
                "dropout": dropout_rate,
                "seed": seed,
                "n_params": n_params,
                "epoch": epoch,
                "train_rmse": train_rmse,
                "val_rmse": val_rmse,
            })

            if np.isnan(val_rmse) or np.isinf(val_rmse):
                print(
                    f"  [Diverged] dropout={drop_label}, seed={seed} at epoch {epoch}",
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
        "embed_dim": BEST_EMBED_DIM,
        "meta_dim": BEST_META_DIM,
        "activation": BEST_ACTIVATION,
        "mlp_layers": struct_label,
        "dropout": dropout_rate,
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

    del model, optimizer, val_pred_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return trial_summary, epoch_records


# =====================================================================
# Visualization Functions (5-Seed Multi-Seed Suite)
# =====================================================================

def plot_seed_stability(history_df, out_dir):
    """
    Generates a Seed-to-Seed Stability scatter + mean diamond plot across dropout rates:
    blue dots for individual seeds, red diamonds for mean Val RMSE,
    and a horizontal dashed red line at the lowest mean Val RMSE.
    """
    plt.style.use("seaborn-v0_8-whitegrid")

    for dataset_label, df_ds in history_df.groupby("dataset"):
        safe_prefix = dataset_label.lower().replace("-", "")

        trials = (
            df_ds.drop_duplicates(subset=["dropout", "seed"])
            .loc[lambda d: np.isfinite(d["best_val_rmse"])]
            .copy()
        )
        if trials.empty:
            continue

        stats = (
            trials.groupby("dropout", as_index=False)
            .agg(
                mean_val_rmse=("best_val_rmse", "mean"),
                n_seeds=("seed", "count"),
            )
            .sort_values("dropout")
            .reset_index(drop=True)
        )

        n_seeds_actual = int(stats["n_seeds"].max())
        x_labels = [
            f"{format_dropout(r['dropout'])}\n(base)"
            if np.isclose(r["dropout"], BASELINE_DROPOUT)
            else format_dropout(r["dropout"])
            for _, r in stats.iterrows()
        ]

        fig, ax = plt.subplots(figsize=(9, 5.5))
        rng = np.random.default_rng(42)

        for idx, row in stats.iterrows():
            dr = row["dropout"]
            seed_vals = trials[np.isclose(trials["dropout"], dr)]["best_val_rmse"].values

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
        ax.set_xticklabels(x_labels, fontsize=9.5)
        ax.set_xlabel("Dropout Rate", fontsize=11)
        ax.set_ylabel("Validation RMSE", fontsize=11)
        ax.set_title(
            f"Seed-to-Seed Stability ({n_seeds_actual} Seeds) — M-NE Dropout Rate ({dataset_label})",
            fontsize=12,
            fontweight="bold",
        )
        ax.legend(loc="upper right", frameon=True, fontsize=9.5)

        plt.tight_layout()
        out_path = os.path.join(
            out_dir, f"{safe_prefix}_dropout_{n_seeds_actual}seed_stability.png"
        )
        plt.savefig(out_path, dpi=300)
        plt.close(fig)
        print(f"Saved {n_seeds_actual}-seed stability plot to: '{out_path}'", flush=True)


def generate_5seed_plots(history_df, agg_df, out_dir):
    """Generates 5-seed bar summary (with orange lowest-RMSE line), convergence, and stability plots."""
    plt.style.use("seaborn-v0_8-whitegrid")
    n_seeds = len(SEEDS)
    struct_label = format_structure(BEST_MLP_LAYERS)

    for dataset_label, df_ds in agg_df.groupby("dataset"):
        safe_prefix = dataset_label.lower().replace("-", "")
        sorted_df = (
            df_ds[np.isfinite(df_ds["val_rmse_mean"])]
            .sort_values("dropout")
            .reset_index(drop=True)
        )
        if sorted_df.empty:
            continue

        # -------------------------------------------------------------
        # Plot 1: 5-Seed Mean Bar Chart + Orange Lowest RMSE Line
        # -------------------------------------------------------------
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5))
        labels = [
            f"{format_dropout(r['dropout'])}\n(base)"
            if np.isclose(r["dropout"], BASELINE_DROPOUT)
            else format_dropout(r["dropout"])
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
        best_drop = format_dropout(float(sorted_df.loc[best_idx, "dropout"]))

        ax1.axhline(
            lowest_val,
            color="#DD8452",
            linestyle="--",
            linewidth=1.5,
            zorder=4,
            label=f"Lowest Val RMSE: {lowest_val:.4f} (dropout={best_drop})",
        )

        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=9.5)
        ax1.set_xlabel("Dropout Rate", fontsize=11)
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
        ax2.set_xlabel("Dropout Rate", fontsize=11)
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
            f"M-NE Dropout Rate Comparison ({dataset_label}, {struct_label}, lr={BEST_LR:g}, e={BEST_EMBED_DIM}, m={BEST_META_DIM}, {BEST_ACTIVATION}, {n_seeds}-Seed Avg)",
            fontsize=12,
            fontweight="bold",
        )
        plt.tight_layout()
        p1 = os.path.join(out_dir, f"{safe_prefix}_dropout_{n_seeds}seed_summary.png")
        plt.savefig(p1, dpi=300)
        plt.close(fig)

        # -------------------------------------------------------------
        # Plot 2: 5-Seed Mean Validation Convergence Curves (+/- 1 SD)
        # -------------------------------------------------------------
        hist_ds = history_df[history_df["dataset"] == dataset_label]
        fig, ax = plt.subplots(figsize=(9.5, 5.5))

        for _, row in sorted_df.iterrows():
            dr = row["dropout"]
            drop_lbl = format_dropout(dr)
            sub = hist_ds[np.isclose(hist_ds["dropout"], dr)]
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
                label=f"dropout={drop_lbl} (best mean={row['val_rmse_mean']:.4f})",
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
            f"Validation Convergence by M-NE Dropout Rate ({dataset_label}, {n_seeds}-Seed Mean ± 1 SD)",
            fontsize=12,
            fontweight="bold",
        )
        ax.legend(title="M-NE Dropout Rate", frameon=True, fontsize=8.5)
        plt.tight_layout()
        p2 = os.path.join(out_dir, f"{safe_prefix}_dropout_{n_seeds}seed_convergence.png")
        plt.savefig(p2, dpi=300)
        plt.close(fig)

        print(f"Saved M-NE dropout {n_seeds}-seed plots for {dataset_label} in '{out_dir}'", flush=True)

    plot_seed_stability(history_df, out_dir)


# =====================================================================
# Main Tuning Loop (6 Dropout Rates x 5 Seeds)
# =====================================================================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_seeds = len(SEEDS)
    struct_label = format_structure(BEST_MLP_LAYERS)
    print(
        f"Using device: {device} | Fixed: {BEST_OPTIMIZER} (lr={BEST_LR}), "
        f"e={BEST_EMBED_DIM}, m={BEST_META_DIM}, act={BEST_ACTIVATION}, "
        f"struct={struct_label} | {len(DROPOUT_RATES)} Dropout Rates x {n_seeds} Seeds: {SEEDS}",
        flush=True,
    )

    os.makedirs(PLOT_DIR, exist_ok=True)
    all_epoch_history = []
    all_trial_summaries = []

    for dataset_label, loader in TUNE_DATASETS:
        print(
            f"\n{'=' * 65}\n=== TUNING M-NE DROPOUT RATE ({len(DROPOUT_RATES)} RATES x {n_seeds} SEEDS) ON: {dataset_label} ===\n{'=' * 65}",
            flush=True,
        )
        df = loader()
        splits, meta, info = prepare_data(df, device)
        user_idx, item_idx = split_user_item_features(info["feature_cols"])

        # Drop test tensor and meta immediately so it cannot be touched during tuning
        del df, meta, splits["test"]
        gc.collect()

        for idx, dropout_rate in enumerate(DROPOUT_RATES, start=1):
            drop_label = format_dropout(dropout_rate)
            tag = " [BASELINE]" if np.isclose(dropout_rate, BASELINE_DROPOUT) else ""
            print(
                f"\n--- Config {idx}/{len(DROPOUT_RATES)}: Dropout Rate = {drop_label}{tag} ({n_seeds} Seeds) ---",
                flush=True,
            )

            seed_val_rmses = []
            for seed in SEEDS:
                summary, epoch_records = run_trial(
                    dataset_label,
                    dropout_rate,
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
                f"==> {n_seeds}-Seed Summary (dropout={drop_label}): "
                f"Val RMSE = {np.mean(seed_val_rmses):.4f} ± {np.std(seed_val_rmses, ddof=1):.4f}",
                flush=True,
            )

        del splits
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    history_df = pd.DataFrame(all_epoch_history)
    history_df.to_csv(HISTORY_CSV, index=False)
    print(f"\nSaved full {n_seeds}-seed epoch history to '{HISTORY_CSV}'", flush=True)

    summary_df = pd.DataFrame(all_trial_summaries)
    valid_df = summary_df[np.isfinite(summary_df["best_val_rmse"])]

    agg_df = (
        valid_df.groupby(
            [
                "dataset",
                "optimizer",
                "lr",
                "embed_dim",
                "meta_dim",
                "activation",
                "mlp_layers",
                "dropout",
                "n_params",
            ],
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
        .reset_index(drop=True)
    )
    agg_df.to_csv(SUMMARY_CSV, index=False)
    print(f"Saved {n_seeds}-seed dropout tuning summary to '{SUMMARY_CSV}'", flush=True)

    print(f"\n=== M-NE DROPOUT RATE ({n_seeds}-SEED LEADERBOARD, VALIDATION ONLY) ===", flush=True)
    print(agg_df.to_string(index=False), flush=True)

    generate_5seed_plots(history_df, agg_df, PLOT_DIR)


if __name__ == "__main__":
    main()