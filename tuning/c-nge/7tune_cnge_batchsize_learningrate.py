"""
Hyperparameter Tuning for Collaborative Neural Generative Embedding (C-NGE)
Stage 6: Batch Size x Learning Rate Grid Search (Single Run).

Fixes:
  - Optimizer = Adam (winner from Stage 0)
  - embed_dim = 32, meta_dim = 64 (winner from Stage 1)
  - M-NE Activation = SiLU (winner from Stage 2)
  - M-NE Structure = (128, 64, 32) (winner from Stage 4)
  - M-NE Dropout = 0.1 (winner from Stage 5)

Tunes combinations of:
  - Batch Size    : 256, 512, 1024, 2048, 4096
  - Learning Rate : 0.0002, 0.0005, 0.001, 0.002, 0.003
on MovieLens 1M (SCALED) using ONLY train and validation splits (no test split leakage).

Outputs (saved in the same directory as this .py file):
- cnge_batch_lr_tune_history.csv       : Full epoch-level tuning history (train/val only).
- cnge_batch_lr_summary.csv            : Validation leaderboard summary per (batch_size, lr).
- cngescaled_batch_lr_heatmap.png      : 2D Heatmap of Best Val RMSE (Batch Size x LR).
- cngescaled_batch_lr_sensitivity.png  : Best Val RMSE vs. LR curves per batch size.
- cngescaled_batch_lr_top_summary.png  : Top 6 Train vs. Val RMSE bar chart (with orange lowest-RMSE line) & time.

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
HISTORY_CSV = os.path.join(SCRIPT_DIR, "cnge_batch_lr_tune_history.csv")
SUMMARY_CSV = os.path.join(SCRIPT_DIR, "cnge_batch_lr_summary.csv")
PLOT_DIR = SCRIPT_DIR  # Save plots in the exact same directory as this .py file

# Fixed winners from Stages 0 through 5
BEST_OPTIMIZER = "Adam"
BEST_EMBED_DIM = 32
BEST_META_DIM = 64
BEST_ACTIVATION = "SiLU"
BEST_MLP_LAYERS = (128, 64, 32)
BEST_DROPOUT = 0.1

# Batch Size x Learning Rate search space
BATCH_SIZES = [4096]
#[256, 512, 1024, 2048, 4096]
LEARNING_RATES = [0.006]
#[0.0002, 0.0005, 0.001, 0.002, 0.003]

BASELINE_BATCH_SIZE = int(BATCH_SIZE)
BASELINE_LR = 0.003

TUNE_DATASETS = [
    ("C-NGE_SCALED", load_ratings_scaled),
]


def format_structure(layers_tuple) -> str:
    """Formats a tuple like (128, 64, 32) into a clean label '(128,64,32)'."""
    return "(" + ",".join(str(x) for x in layers_tuple) + ")"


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
        dropout=BEST_DROPOUT,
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
# Single Trial Training (Train + Val Only)
# =====================================================================

def run_trial(dataset_label, batch_size, lr, splits, info, user_idx, item_idx, device):
    """Trains one (batch_size, lr) configuration using only train and val splits."""
    set_seed(SEED)
    train, val = splits["train"], splits["val"]
    n_train = len(train["rating"])
    struct_label = format_structure(BEST_MLP_LAYERS)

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
            dropout=BEST_DROPOUT,
            global_mean=info["global_mean"],
        ).to(device)

        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
        loss_fn = nn.MSELoss()
        val_pred_model = NCFPredictor(model, val, use_features=True)

        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()
            perm = torch.randperm(n_train, device=device)
            running_loss = 0.0

            for start in range(0, n_train, batch_size):
                idx = perm[start : start + batch_size]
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
                f"  [bs={batch_size:<4} | lr={lr:<6g}] "
                f"Epoch {epoch:02d}/{MAX_EPOCHS:02d} | "
                f"train RMSE {train_rmse:.4f} | val RMSE {val_rmse:.4f}",
                flush=True,
            )

            epoch_records.append({
                "dataset": dataset_label,
                "optimizer": BEST_OPTIMIZER,
                "embed_dim": BEST_EMBED_DIM,
                "meta_dim": BEST_META_DIM,
                "activation": BEST_ACTIVATION,
                "mlp_layers": struct_label,
                "dropout": BEST_DROPOUT,
                "batch_size": batch_size,
                "lr": lr,
                "n_params": n_params,
                "epoch": epoch,
                "train_rmse": train_rmse,
                "val_rmse": val_rmse,
            })

            if np.isnan(val_rmse) or np.isinf(val_rmse):
                print(
                    f"  [Diverged] batch_size={batch_size}, lr={lr:g} at epoch {epoch}",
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
        "embed_dim": BEST_EMBED_DIM,
        "meta_dim": BEST_META_DIM,
        "activation": BEST_ACTIVATION,
        "mlp_layers": struct_label,
        "dropout": BEST_DROPOUT,
        "batch_size": batch_size,
        "lr": lr,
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
# Visualization Functions
# =====================================================================

def generate_comparison_plots(summary_df, out_dir):
    """Generates 2D heatmap, LR sensitivity curves per batch size, and top-6 bar chart."""
    plt.style.use("seaborn-v0_8-whitegrid")
    struct_label = format_structure(BEST_MLP_LAYERS)

    for dataset_label, df_ds in summary_df.groupby("dataset"):
        safe_prefix = dataset_label.lower().replace("-", "")
        valid_df = df_ds[np.isfinite(df_ds["best_val_rmse"])].copy()
        if valid_df.empty:
            continue

        # Dynamically include ALL batch sizes and learning rates present in the combined CSV
        all_batch_sizes = sorted(valid_df["batch_size"].unique().astype(int).tolist())
        all_lrs = sorted(valid_df["lr"].unique().astype(float).tolist())

        # -------------------------------------------------------------
        # Plot 1: 2D Heatmap of Best Validation RMSE (Batch Size x LR)
        # -------------------------------------------------------------
        pivot = valid_df.pivot(index="batch_size", columns="lr", values="best_val_rmse")
        pivot = pivot.reindex(index=all_batch_sizes, columns=all_lrs)

        fig, ax = plt.subplots(figsize=(max(9.5, 1.5 * len(all_lrs) + 2), 6))
        im = ax.imshow(pivot.values, cmap="YlGnBu_r", aspect="auto")
        ax.set_xticks(range(len(all_lrs)))
        ax.set_xticklabels([f"{lr:g}" for lr in all_lrs], fontsize=10)
        ax.set_yticks(range(len(all_batch_sizes)))
        ax.set_yticklabels([str(bs) for bs in all_batch_sizes], fontsize=10)
        ax.set_xlabel("Learning Rate", fontsize=11)
        ax.set_ylabel("Batch Size", fontsize=11)
        ax.set_title(
            f"Best Validation RMSE: Batch Size vs. Learning Rate ({dataset_label})\n"
            f"Fixed: {BEST_OPTIMIZER}, e={BEST_EMBED_DIM}, m={BEST_META_DIM}, {BEST_ACTIVATION}, {struct_label}, drop={BEST_DROPOUT:g}",
            fontsize=11.5,
            fontweight="bold",
        )
        ax.grid(False)

        best_val = np.nanmin(pivot.values)
        for i, bs_val in enumerate(all_batch_sizes):
            for j, lr_val in enumerate(all_lrs):
                val = pivot.values[i, j]
                if np.isnan(val):
                    continue
                is_best = np.isclose(val, best_val)
                is_base = (bs_val == BASELINE_BATCH_SIZE) and np.isclose(lr_val, BASELINE_LR)
                tag = "\n(best)" if is_best else ("\n(base)" if is_base else "")
                ax.text(
                    j,
                    i,
                    f"{val:.4f}{tag}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="bold" if (is_best or is_base) else "normal",
                    color="black",
                )

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Best Validation RMSE")
        plt.tight_layout()
        p1 = os.path.join(out_dir, f"{safe_prefix}_batch_lr_heatmap.png")
        plt.savefig(p1, dpi=300)
        plt.close(fig)

        # -------------------------------------------------------------
        # Plot 2: Learning Rate Sensitivity Curves per Batch Size
        # -------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(9.5, 5.5))
        for bs_val in all_batch_sizes:
            grp = valid_df[valid_df["batch_size"] == bs_val].sort_values("lr")
            if grp.empty:
                continue
            lbl = f"bs={bs_val} (base)" if bs_val == BASELINE_BATCH_SIZE else f"bs={bs_val}"
            line, = ax.plot(
                grp["lr"],
                grp["best_val_rmse"],
                marker="o",
                linewidth=2,
                label=lbl,
            )
            best_row = grp.loc[grp["best_val_rmse"].idxmin()]
            ax.scatter(
                [best_row["lr"]],
                [best_row["best_val_rmse"]],
                color=line.get_color(),
                s=150,
                marker="*",
                zorder=5,
                edgecolors="black",
                linewidths=0.8,
            )

        ax.set_xscale("log")
        ax.set_xticks(all_lrs)
        ax.set_xticklabels([f"{lr:g}" for lr in all_lrs], rotation=30 if len(all_lrs) > 6 else 0)
        ax.set_xlabel("Learning Rate (log scale)", fontsize=11)
        ax.set_ylabel("Best Validation RMSE (lower is better)", fontsize=11)
        ax.set_title(
            f"Learning Rate Sensitivity Across Batch Sizes ({dataset_label})\n"
            "Stars indicate optimal LR per batch size",
            fontsize=12,
            fontweight="bold",
        )
        ax.legend(title="Batch Size", frameon=True)
        plt.tight_layout()
        p2 = os.path.join(out_dir, f"{safe_prefix}_batch_lr_sensitivity.png")
        plt.savefig(p2, dpi=300)
        plt.close(fig)

        # -------------------------------------------------------------
        # Plot 3: Top 6 Configurations — Bar Chart + Orange Lowest RMSE Line
        # -------------------------------------------------------------
        top_df = valid_df.sort_values("best_val_rmse").head(6).reset_index(drop=True)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5))
        labels = [
            f"bs={int(r['batch_size'])}\nlr={r['lr']:g}"
            for _, r in top_df.iterrows()
        ]
        x = np.arange(len(labels))
        width = 0.36

        rects1 = ax1.bar(
            x - width / 2,
            top_df["best_train_rmse"],
            width,
            label="Train RMSE",
            color="#4C72B0",
        )
        rects2 = ax1.bar(
            x + width / 2,
            top_df["best_val_rmse"],
            width,
            label="Val RMSE",
            color="#DD8452",
        )

        best_idx = int(top_df["best_val_rmse"].idxmin())
        lowest_val = float(top_df.loc[best_idx, "best_val_rmse"])
        best_bs = int(top_df.loc[best_idx, "batch_size"])
        best_lr_val = float(top_df.loc[best_idx, "lr"])

        ax1.axhline(
            lowest_val,
            color="#DD8452",
            linestyle="--",
            linewidth=1.5,
            zorder=4,
            label=f"Lowest Val RMSE: {lowest_val:.4f} (bs={best_bs}, lr={best_lr_val:g})",
        )

        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=9)
        ax1.set_ylabel("RMSE", fontsize=11)
        ax1.set_title("Top 6: Train vs. Validation RMSE", fontsize=11, fontweight="bold")
        min_rmse = min(top_df["best_train_rmse"].min(), top_df["best_val_rmse"].min())
        max_rmse = max(top_df["best_train_rmse"].max(), top_df["best_val_rmse"].max())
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

        bars_time = ax2.bar(x, top_df["train_time_s"], width=0.5, color="#55A868")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=9)
        ax2.set_ylabel("Training Time (seconds)", fontsize=11)
        ax2.set_title("Top 6: Wall-Clock Training Time", fontsize=11, fontweight="bold")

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
            f"Top Batch Size & Learning Rate Combinations ({dataset_label}, {struct_label}, drop={BEST_DROPOUT:g})",
            fontsize=12.5,
            fontweight="bold",
        )
        plt.tight_layout()
        p3 = os.path.join(out_dir, f"{safe_prefix}_batch_lr_top_summary.png")
        plt.savefig(p3, dpi=300)
        plt.close(fig)

        print(f"Saved combined Batch Size x LR plots for {dataset_label} in '{out_dir}'", flush=True)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    struct_label = format_structure(BEST_MLP_LAYERS)
    print(
        f"Using device: {device} | Fixed: {BEST_OPTIMIZER}, "
        f"e={BEST_EMBED_DIM}, m={BEST_META_DIM}, act={BEST_ACTIVATION}, "
        f"struct={struct_label}, drop={BEST_DROPOUT:g}",
        flush=True,
    )

    os.makedirs(PLOT_DIR, exist_ok=True)

    # Load existing results so previously completed (batch_size, lr) pairs are preserved & skipped
    existing_history_df = pd.read_csv(HISTORY_CSV) if os.path.exists(HISTORY_CSV) else pd.DataFrame()
    existing_summary_df = pd.read_csv(SUMMARY_CSV) if os.path.exists(SUMMARY_CSV) else pd.DataFrame()

    completed_keys = set()
    if not existing_summary_df.empty:
        for _, r in existing_summary_df.iterrows():
            completed_keys.add((str(r["dataset"]), int(r["batch_size"]), round(float(r["lr"]), 10)))
        print(f"Loaded {len(completed_keys)} previously completed (batch_size, lr) runs from '{SUMMARY_CSV}'.", flush=True)

    new_epoch_history = []
    new_trial_summaries = []

    for dataset_label, loader in TUNE_DATASETS:
        pending_pairs = [
            (bs, lr)
            for bs in BATCH_SIZES
            for lr in LEARNING_RATES
            if (dataset_label, int(bs), round(float(lr), 10)) not in completed_keys
        ]

        if not pending_pairs:
            print(f"\nAll requested (batch_size, lr) pairs for {dataset_label} are already completed!", flush=True)
            continue

        print(
            f"\n{'=' * 65}\n=== TUNING {len(pending_pairs)} NEW BATCH SIZE x LR PAIRS ON: {dataset_label} ===\n{'=' * 65}",
            flush=True,
        )
        df = loader()
        splits, meta, info = prepare_data(df, device)
        user_idx, item_idx = split_user_item_features(info["feature_cols"])

        del df, meta, splits["test"]
        gc.collect()

        for combo_num, (batch_size, lr) in enumerate(pending_pairs, start=1):
            is_base = (batch_size == BASELINE_BATCH_SIZE) and np.isclose(lr, BASELINE_LR)
            tag = " [BASELINE COMBO]" if is_base else ""
            print(
                f"\n--- New Combo {combo_num}/{len(pending_pairs)}: Batch Size = {batch_size} | LR = {lr:g}{tag} ---",
                flush=True,
            )

            summary, epoch_records = run_trial(
                dataset_label,
                batch_size,
                lr,
                splits,
                info,
                user_idx,
                item_idx,
                device,
            )
            new_trial_summaries.append(summary)
            new_epoch_history.extend(epoch_records)

            print(
                f"  >> bs={batch_size} | lr={lr:g} | "
                f"Best Epoch={summary['best_epoch']:02d} | "
                f"Train RMSE={summary['best_train_rmse']:.4f} | "
                f"Val RMSE={summary['best_val_rmse']:.4f} | "
                f"Time={summary['train_time_s']:.1f}s",
                flush=True,
            )

        del splits
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Merge previous runs + new runs
    if new_epoch_history:
        history_df = pd.concat([existing_history_df, pd.DataFrame(new_epoch_history)], ignore_index=True)
        history_df = history_df.drop_duplicates(subset=["dataset", "batch_size", "lr", "epoch"], keep="last")
        history_df.to_csv(HISTORY_CSV, index=False)
        print(f"\nUpdated combined epoch history in '{HISTORY_CSV}'", flush=True)
    else:
        history_df = existing_history_df

    if new_trial_summaries:
        summary_df = pd.concat([existing_summary_df, pd.DataFrame(new_trial_summaries)], ignore_index=True)
        summary_df = summary_df.drop_duplicates(subset=["dataset", "batch_size", "lr"], keep="last")
    else:
        summary_df = existing_summary_df

    summary_df = summary_df.sort_values(["dataset", "best_val_rmse"]).reset_index(drop=True)
    summary_df.to_csv(SUMMARY_CSV, index=False)
    print(f"Updated combined summary in '{SUMMARY_CSV}'", flush=True)

    print("\n=== COMBINED BATCH SIZE x LR LEADERBOARD (VALIDATION ONLY) ===", flush=True)
    print(summary_df.to_string(index=False), flush=True)

    generate_comparison_plots(summary_df, PLOT_DIR)


if __name__ == "__main__":
    main()