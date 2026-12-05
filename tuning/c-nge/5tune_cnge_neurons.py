"""
Hyperparameter Tuning for Collaborative Neural Generative Embedding (C-NGE)
Stage 4: Number of Neurons Sweep across 8 Combinations of M-NE (Seed 42 — GPU Optimized).

Fixes (winners from Stages 0–3):
- Optimizer = Adam, Learning Rate = 0.003
- embed_dim = 8, meta_dim = 8
- M-NE Activation = GELU

Tunes 8 different neuron combinations on Seed 42 on MovieLens 1M (preprocessed)
using ONLY train and validation splits (no test split leakage).

Outputs (saved in the same directory as this .py file):
- cnge_neurons_seed42_history.csv                   : Full epoch-level tuning history (train/val only).
- cnge_neurons_seed42_summary.csv                   : Seed 42 summary per neuron config.
- cngepreprocessed_neurons_seed42_summary.png       : Dual-axis Val (left) vs. Train (right) RMSE bar chart & time.
- cngepreprocessed_neurons_seed42_convergence.png   : Validation RMSE convergence curves across configs.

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
# Tuning Configuration (Seed 42 Only)
# =====================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RUN_SEED = 42

HISTORY_CSV = os.path.join(SCRIPT_DIR, f"cnge_neurons_seed{RUN_SEED}_history.csv")
SUMMARY_CSV = os.path.join(SCRIPT_DIR, f"cnge_neurons_seed{RUN_SEED}_summary.csv")
PLOT_DIR = SCRIPT_DIR  # Save plots in the exact same directory as this .py file

# Fixed winners from previous stages
BEST_OPTIMIZER = "Adam"
BEST_LR = 0.003
BEST_EMBED_DIM = 8
BEST_META_DIM = 8
BEST_ACTIVATION = "GELU"

# Paper-consistent fixed hyperparameters
DROPOUT = 0.2
BATCH_SIZE = 512
WEIGHT_DECAY = 1e-5

# 8 combinations of M-NE neuron widths (narrow to wide)
NEURON_CONFIGS = [
    (8, 4),
    (16, 8),
    (32, 16),
    (64, 32),
    (128, 64),
    (256, 128),
    (512, 256),
    (1024, 512),
]

TUNE_DATASETS = [
    ("C-NGE_preprocessed", load_ratings_preprocessed),
]


def format_structure(layers_tuple) -> str:
    """Formats a tuple like (256, 128) into a clean label '(256,128)'."""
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


def build_optimizer(opt_name: str, parameters, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    """Returns the configured optimizer instance."""
    if opt_name == "Adam":
        return torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)
    elif opt_name == "AdamW":
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {opt_name}")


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
        mlp_layers=NEURON_CONFIGS[0],
        activation=BEST_ACTIVATION,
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

        # ---- M-NE: metadata embedding + MLP ------------------------------------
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
# Single Seed Trial Training (Train + Val Only, Seed 42)
# =====================================================================

def run_trial(dataset_label, mlp_layers, splits, info, user_idx, item_idx, device, seed=RUN_SEED):
    """Trains one M-NE neuron config on Seed 42 using only train and val splits."""
    set_seed(seed)
    train, val = splits["train"], splits["val"]
    n_train = len(train["rating"])
    neurons_label = format_structure(mlp_layers)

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
            mlp_layers=mlp_layers,
            activation=BEST_ACTIVATION,
            dropout=DROPOUT,
            global_mean=info["global_mean"],
        ).to(device)

        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        optimizer = build_optimizer(
            BEST_OPTIMIZER, model.parameters(), lr=BEST_LR, weight_decay=WEIGHT_DECAY
        )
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
                f"  [neurons={neurons_label:<12} | seed={seed}] "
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
                "mlp_layers": neurons_label,
                "seed": seed,
                "n_params": n_params,
                "epoch": epoch,
                "train_rmse": train_rmse,
                "val_rmse": val_rmse,
            })

            if np.isnan(val_rmse) or np.isinf(val_rmse):
                print(
                    f"  [Diverged] neurons={neurons_label}, seed={seed} at epoch {epoch}",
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
        "mlp_layers": neurons_label,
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
# Visualization Functions (Seed 42 Dual-Axis Bar & Convergence)
# =====================================================================

def generate_seed42_plots(history_df, summary_df, out_dir):
    """Generates dual-axis Seed 42 bar summary (Val RMSE left, Train RMSE right) and convergence plots."""
    plt.style.use("seaborn-v0_8-whitegrid")
    ordered_labels = [format_structure(cfg) for cfg in NEURON_CONFIGS]

    for dataset_label, df_ds in summary_df.groupby("dataset"):
        safe_prefix = dataset_label.lower().replace("-", "")
        ordered_df = df_ds[np.isfinite(df_ds["best_val_rmse"])].copy()
        if ordered_df.empty:
            continue

        # Sort in exact ascending order of total neurons (NEURON_CONFIGS order)
        ordered_df["mlp_layers"] = pd.Categorical(
            ordered_df["mlp_layers"], categories=ordered_labels, ordered=True
        )
        ordered_df = ordered_df.sort_values("mlp_layers").reset_index(drop=True)

        # -------------------------------------------------------------
        # Plot 1: Dual Y-Axis Bar Chart (Left = Val RMSE, Right = Train RMSE)
        # -------------------------------------------------------------
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(16.5, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]}
        )
        ax1_right = ax1.twinx()

        labels = list(ordered_df["mlp_layers"])
        x = np.arange(len(labels))
        width = 0.36

        val_vals = ordered_df["best_val_rmse"]
        train_vals = ordered_df["best_train_rmse"]

        val_color = "#DD8452"
        train_color = "#4C72B0"

        # Left Y-Axis: Validation RMSE
        rects_val = ax1.bar(
            x - width / 2,
            val_vals,
            width,
            label=f"Val RMSE (seed={RUN_SEED}, left axis)",
            color=val_color,
        )

        # Right Y-Axis: Train RMSE
        rects_train = ax1_right.bar(
            x + width / 2,
            train_vals,
            width,
            label=f"Train RMSE (seed={RUN_SEED}, right axis)",
            color=train_color,
        )

        best_idx = int(val_vals.idxmin())
        lowest_val = float(val_vals.iloc[best_idx])
        best_neurons = ordered_df.loc[best_idx, "mlp_layers"]

        ref_line = ax1.axhline(
            lowest_val,
            color=val_color,
            linestyle="--",
            linewidth=1.5,
            zorder=4,
            label=f"Lowest Val RMSE: {lowest_val:.4f} ({best_neurons})",
        )

        # Tightly scale left y-axis around Validation RMSE
        val_low = float(val_vals.min())
        val_high = float(val_vals.max())
        val_span = max(val_high - val_low, 0.0012)
        ax1.set_ylim(val_low - 0.25 * val_span, val_high + 0.45 * val_span)
        ax1.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.4f"))

        # Tightly scale right y-axis around Train RMSE
        tr_low = float(train_vals.min())
        tr_high = float(train_vals.max())
        tr_span = max(tr_high - tr_low, 0.005)
        ax1_right.set_ylim(max(0.0, tr_low - 0.25 * tr_span), tr_high + 0.45 * tr_span)
        ax1_right.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.4f"))
        ax1_right.grid(False)

        # Color-code left and right y-axes for immediate visual clarity
        ax1.set_ylabel("Validation RMSE", fontsize=11, color=val_color, fontweight="bold")
        ax1.tick_params(axis="y", labelcolor=val_color)
        ax1_right.set_ylabel("Train RMSE", fontsize=11, color=train_color, fontweight="bold")
        ax1_right.tick_params(axis="y", labelcolor=train_color)

        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=8.2, rotation=25, ha="right")
        ax1.set_title(
            f"Seed {RUN_SEED} Validation vs. Train RMSE (8 Neuron Configs)",
            fontsize=11,
            fontweight="bold",
        )

        # Combine handles from both axes into one clean legend
        handles = [rects_val, rects_train, ref_line]
        legend_labels = [h.get_label() for h in handles]
        ax1.legend(handles, legend_labels, loc="upper left", fontsize=8.2, frameon=True)

        for rect in rects_val:
            h = rect.get_height()
            ax1.annotate(
                f"{h:.4f}",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#A85D32",
                fontweight="bold",
            )

        for rect in rects_train:
            h = rect.get_height()
            ax1_right.annotate(
                f"{h:.4f}",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#2E4A7D",
            )

        # Right Panel: Wall-Clock Training Time
        bars_time = ax2.bar(
            x,
            ordered_df["train_time_s"],
            width=0.5,
            color="#55A868",
        )
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=8.2, rotation=25, ha="right")
        ax2.set_ylabel("Training Time per Run (seconds)", fontsize=11)
        ax2.set_title(
            f"Seed {RUN_SEED} Wall-Clock Training Time",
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
                fontsize=8,
            )

        plt.suptitle(
            f"M-NE Number of Neurons Comparison ({dataset_label}, lr={BEST_LR:g}, e={BEST_EMBED_DIM}, m={BEST_META_DIM}, {BEST_ACTIVATION}, Seed {RUN_SEED})",
            fontsize=12.5,
            fontweight="bold",
        )
        plt.tight_layout()
        p1 = os.path.join(out_dir, f"{safe_prefix}_neurons_seed{RUN_SEED}_summary.png")
        plt.savefig(p1, dpi=300)
        plt.close(fig)

        # -------------------------------------------------------------
        # Plot 2: Seed 42 Validation Convergence Curves
        # -------------------------------------------------------------
        hist_ds = history_df[history_df["dataset"] == dataset_label]
        fig, ax = plt.subplots(figsize=(10, 5.8))

        for _, row in ordered_df.iterrows():
            neurons = row["mlp_layers"]
            sub = hist_ds[hist_ds["mlp_layers"] == neurons].sort_values("epoch")
            ax.plot(
                sub["epoch"],
                sub["val_rmse"],
                marker="o",
                markersize=4,
                linewidth=2,
                label=f"{neurons} (best={row['best_val_rmse']:.4f})",
            )

        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_ylabel(f"Validation RMSE (Seed {RUN_SEED})", fontsize=11)
        ax.set_title(
            f"Validation Convergence by M-NE Neuron Width ({dataset_label}, Seed {RUN_SEED})",
            fontsize=12,
            fontweight="bold",
        )
        ax.legend(title="M-NE Neurons", frameon=True, fontsize=8.5)
        plt.tight_layout()
        p2 = os.path.join(out_dir, f"{safe_prefix}_neurons_seed{RUN_SEED}_convergence.png")
        plt.savefig(p2, dpi=300)
        plt.close(fig)

        print(f"Saved M-NE neuron Seed {RUN_SEED} plots for {dataset_label} in '{out_dir}'", flush=True)


# =====================================================================
# Main Tuning Loop (8 Neuron Configs on Seed 42 Only)
# =====================================================================

def main():
    device = get_gpu_device(require_gpu=True)
    print(
        f"Fixed: {BEST_OPTIMIZER} (lr={BEST_LR}), "
        f"e={BEST_EMBED_DIM}, m={BEST_META_DIM}, act={BEST_ACTIVATION} | "
        f"{len(NEURON_CONFIGS)} Configs | Seed = {RUN_SEED}",
        flush=True,
    )

    os.makedirs(PLOT_DIR, exist_ok=True)
    all_epoch_history = []
    all_trial_summaries = []

    for dataset_label, loader in TUNE_DATASETS:
        print(
            f"\n{'=' * 65}\n=== TUNING M-NE NEURONS (8 CONFIGS | SEED={RUN_SEED}) ON: {dataset_label} ===\n{'=' * 65}",
            flush=True,
        )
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

        for idx, mlp_layers in enumerate(NEURON_CONFIGS, start=1):
            neurons_label = format_structure(mlp_layers)
            print(
                f"\n--- Config {idx}/{len(NEURON_CONFIGS)}: M-NE Neurons {neurons_label} (Seed {RUN_SEED}) ---",
                flush=True,
            )

            summary, epoch_records = run_trial(
                dataset_label,
                mlp_layers,
                splits,
                info,
                user_idx,
                item_idx,
                device,
                seed=RUN_SEED,
            )
            all_trial_summaries.append(summary)
            all_epoch_history.extend(epoch_records)

            print(
                f"  >> seed={RUN_SEED} | Best Epoch={summary['best_epoch']:02d} | "
                f"Train RMSE={summary['best_train_rmse']:.4f} | "
                f"Val RMSE={summary['best_val_rmse']:.4f} | "
                f"Time={summary['train_time_s']:.1f}s",
                flush=True,
            )

        del splits
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    history_df = pd.DataFrame(all_epoch_history)
    history_df.to_csv(HISTORY_CSV, index=False)
    print(f"\nSaved full Seed {RUN_SEED} epoch history to '{HISTORY_CSV}'", flush=True)

    summary_df = (
        pd.DataFrame(all_trial_summaries)
        .sort_values(["dataset", "best_val_rmse"])
        .reset_index(drop=True)
    )
    summary_df.to_csv(SUMMARY_CSV, index=False)
    print(f"Saved Seed {RUN_SEED} neuron tuning summary to '{SUMMARY_CSV}'", flush=True)

    print(f"\n=== M-NE NEURONS (SEED {RUN_SEED} LEADERBOARD, VALIDATION ONLY) ===", flush=True)
    print(summary_df.to_string(index=False), flush=True)

    generate_seed42_plots(history_df, summary_df, PLOT_DIR)


if __name__ == "__main__":
    main()