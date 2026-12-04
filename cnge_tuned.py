"""
Collaborative Neural Generative Embedding (C-NGE) — Baseline vs. Tuned Complexity Comparison
Evaluates three configurations using SEED = 42 on MovieLens 1M (SCALED and PREPROCESSED)
for a fixed 20 epochs (no early stopping / patience ignored), saves epoch-level history and
summary metrics to CSV files, and provides a standalone `generate_plots()` function to print
the summary table and render plots from the saved CSVs:
- Baseline               = Blue  (#1F77B4)
- Tuned (Preprocessed)   = Red   (#D62728)
- Tuned (Scaled)         = Green (#2CA02C)
- All Validation RMSE curves = Solid lines  (-)
- All Train RMSE curves      = Dotted lines (:)
- Vertical dash-dotted markers (-.) at each model's Optimal Epoch

Outputs (saved in the same directory as this .py file):
- cnge_baseline_vs_tuned_seed42_history.csv               : Epoch-by-epoch Train & Val RMSE (both datasets).
- cnge_baseline_vs_tuned_seed42_summary.csv               : Seed 42 Train, Val, and Test RMSE/MAE summary (both datasets).
- cngescaled_baseline_vs_tuned_learning_curve.png         : 6-curve learning comparison for C-NGE_SCALED.
- cngepreprocessed_baseline_vs_tuned_learning_curve.png   : 6-curve learning comparison for C-NGE_PREPROCESSED.

Requires: torch (with CUDA), numpy, pandas, matplotlib, pyarrow, scikit-learn, psutil
"""
import copy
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
    prepare_data,
    set_seed,
    split_user_item_features,
)
from preprocessing import load_ratings_preprocessed, load_ratings_scaled
from utils import track_resources


# =====================================================================
# GPU Setup & Verification
# =====================================================================

def get_gpu_device(require_gpu: bool = True) -> torch.device:
    """Selects CUDA GPU, configures deterministic flags, and prints device info."""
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
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    gpu_name = torch.cuda.get_device_name(device)
    vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    print(f"Using GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | CUDA {torch.version.cuda}", flush=True)
    return device


# =====================================================================
# Baseline vs. Tuned Configurations & Datasets (Seed 42 Only)
# =====================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HISTORY_CSV = os.path.join(SCRIPT_DIR, "tuning/c-nge/cnge_baseline_vs_tuned_seed42_history.csv")
SUMMARY_CSV = os.path.join(SCRIPT_DIR, "tuning/c-nge/cnge_baseline_vs_tuned_seed42_summary.csv")

RUN_SEED = 42
FIXED_EPOCHS = 20  # Run all models for 20 epochs (ignore early stopping / patience)

DATASETS = [
    ("C-NGE_SCALED", "C-NGE (SCALED)", load_ratings_scaled),
    ("C-NGE_PREPROCESSED", "C-NGE (PREPROCESSED)", load_ratings_preprocessed),
]

CONFIGS = {
    "Baseline": {
        "optimizer": "Adam",
        "embed_dim": 256,
        "meta_dim": 16,
        "mlp_layers": (64, 32, 16),
        "activation": "ReLU",
        "dropout": 0.2,
        "lr": 0.001,
        "batch_size": 512,
        "weight_decay": 1e-5,
    },
    "Tuned (Preprocessed)": {
        "optimizer": "Adam",
        "embed_dim": 8,
        "meta_dim": 8,
        "mlp_layers": (256, 128),
        "activation": "GELU",
        "dropout": 0.2,
        "lr": 0.003,
        "batch_size": 512,
        "weight_decay": 1e-5,
    },
    "Tuned (Scaled)": {
        "optimizer": "AdamW",
        "embed_dim": 256,
        "meta_dim": 16,
        "mlp_layers": (1024, 512, 256, 128),
        "activation": "GELU",
        "dropout": 0.3,
        "lr": 0.0002,
        "batch_size": 512,
        "weight_decay": 1e-5,
    },
}


def format_structure(layers_tuple) -> str:
    return "(" + ",".join(str(x) for x in layers_tuple) + ")"


def build_activation(act_name: str) -> nn.Module:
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
        embed_dim=256,
        meta_dim=16,
        mlp_layers=(64, 32, 16),
        activation="ReLU",
        dropout=0.2,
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
    """Computes validation RMSE entirely on GPU matching the tuning script."""
    model.eval()
    n_val = len(val["rating"])
    sq_err_sum = torch.zeros((), device=val["rating"].device, dtype=torch.float64)

    for start in range(0, n_val, eval_batch_size):
        end = start + eval_batch_size
        pred = model(val["user"][start:end], val["movie"][start:end], val["features"][start:end])
        diff = (pred - val["rating"][start:end]).to(torch.float64)
        sq_err_sum += torch.sum(diff * diff)

    return float(torch.sqrt(sq_err_sum / n_val).item())


@torch.inference_mode()
def evaluate_split_gpu(model: nn.Module, split_dict: dict, eval_batch_size: int = 8192) -> tuple[float, float]:
    """Computes (RMSE, MAE) entirely on GPU for held-out test evaluation."""
    model.eval()
    n_samples = len(split_dict["rating"])
    sq_err_sum = torch.zeros((), device=split_dict["rating"].device, dtype=torch.float64)
    abs_err_sum = torch.zeros((), device=split_dict["rating"].device, dtype=torch.float64)

    for start in range(0, n_samples, eval_batch_size):
        end = start + eval_batch_size
        pred = model(
            split_dict["user"][start:end],
            split_dict["movie"][start:end],
            split_dict["features"][start:end],
        )
        diff = (pred - split_dict["rating"][start:end]).to(torch.float64)
        sq_err_sum += torch.sum(diff * diff)
        abs_err_sum += torch.sum(torch.abs(diff))

    rmse = float(torch.sqrt(sq_err_sum / n_samples).item())
    mae = float((abs_err_sum / n_samples).item())
    return rmse, mae


# =====================================================================
# Single Seed Trial Training & Evaluation (Fixed 20 Epochs, No Patience)
# =====================================================================

def run_trial(dataset_label: str, model_variant: str, cfg: dict, splits: dict, info: dict, user_idx, item_idx, device):
    """Trains one configuration on seed=42 for a fixed 20 epochs without early stopping."""
    set_seed(RUN_SEED)
    train, val, test = splits["train"], splits["val"], splits["test"]
    n_train = len(train["rating"])
    struct_label = format_structure(cfg["mlp_layers"])

    best = {"val_rmse": float("inf"), "train_rmse": float("inf"), "epoch": 0}
    best_weights = None
    epochs_run = 0
    epoch_records = []

    with track_resources(device) as res:
        model = CNGE(
            info["n_users"],
            info["n_movies"],
            user_idx,
            item_idx,
            embed_dim=cfg["embed_dim"],
            meta_dim=cfg["meta_dim"],
            mlp_layers=cfg["mlp_layers"],
            activation=cfg["activation"],
            dropout=cfg["dropout"],
            global_mean=info["global_mean"],
        ).to(device)

        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        optimizer = build_optimizer(
            cfg["optimizer"], model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
        )
        loss_fn = nn.MSELoss()

        for epoch in range(1, FIXED_EPOCHS + 1):
            model.train()
            perm = torch.randperm(n_train, device=device)
            running_loss = torch.zeros((), device=device, dtype=torch.float64)

            for start in range(0, n_train, cfg["batch_size"]):
                idx = perm[start : start + cfg["batch_size"]]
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
                f"  [{dataset_label} | {model_variant:<20} | seed={RUN_SEED}] "
                f"Epoch {epoch:02d}/{FIXED_EPOCHS:02d} | "
                f"train RMSE {train_rmse:.4f} | val RMSE {val_rmse:.4f}",
                flush=True,
            )

            epoch_records.append({
                "dataset": dataset_label,
                "variant": model_variant,
                "seed": RUN_SEED,
                "optimizer": cfg["optimizer"],
                "lr": cfg["lr"],
                "embed_dim": cfg["embed_dim"],
                "meta_dim": cfg["meta_dim"],
                "activation": cfg["activation"],
                "mlp_layers": struct_label,
                "dropout": cfg["dropout"],
                "batch_size": cfg["batch_size"],
                "epoch": epoch,
                "train_rmse": train_rmse,
                "val_rmse": val_rmse,
            })

            if np.isnan(val_rmse) or np.isinf(val_rmse):
                print(f"  [Diverged] {dataset_label} {model_variant} at epoch {epoch}", flush=True)
                break

            if val_rmse < best["val_rmse"] - 1e-4:
                best.update(val_rmse=val_rmse, train_rmse=train_rmse, epoch=epoch)
                best_weights = copy.deepcopy(model.state_dict())

    # Restore best validation weights and evaluate once on held-out test split
    if best_weights is not None:
        model.load_state_dict(best_weights)
    test_rmse, test_mae = evaluate_split_gpu(model, test)

    trial_summary = {
        "dataset": dataset_label,
        "variant": model_variant,
        "seed": RUN_SEED,
        "optimizer": cfg["optimizer"],
        "lr": cfg["lr"],
        "embed_dim": cfg["embed_dim"],
        "meta_dim": cfg["meta_dim"],
        "activation": cfg["activation"],
        "mlp_layers": struct_label,
        "dropout": cfg["dropout"],
        "batch_size": cfg["batch_size"],
        "n_params": n_params,
        "best_epoch": best["epoch"],
        "epochs_run": epochs_run,
        "best_train_rmse": best["train_rmse"],
        "best_val_rmse": best["val_rmse"],
        "test_rmse": test_rmse,
        "test_mae": test_mae,
        "train_time_s": res["time_s"],
        "train_mem_mb": res["mem_mb"],
    }

    for rec in epoch_records:
        rec["best_epoch"] = best["epoch"]
        rec["best_train_rmse"] = best["train_rmse"]
        rec["best_val_rmse"] = best["val_rmse"]
        rec["test_rmse"] = test_rmse
        rec["test_mae"] = test_mae

    del model, optimizer, best_weights
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return trial_summary, epoch_records


# =====================================================================
# Standalone Plot & Report Function (Reads from Saved CSVs)
# =====================================================================

def _place_non_overlapping_annotations(
    target_ax,
    items,
    is_main: bool,
    xlim: tuple[float, float],
):
    """
    Places callout annotations for optimal validation points while preventing
    text-to-text collisions when multiple optimal epochs occur at or near
    the same epoch (e.g., Epoch 2), and nudging labels inward near axis edges.
    """
    if not items:
        return

    # Sort by (epoch, val_rmse ascending) so lower RMSE stays closer to its point
    # and higher RMSE stacks cleanly above it
    sorted_items = sorted(items, key=lambda d: (d["opt_ep"], d["opt_val"]))

    x_min, x_max = xlim
    x_span = max(x_max - x_min, 1e-6)
    base_y_offset = 9.0 if is_main else 6.5
    stack_step = 13.5 if is_main else 10.5
    # Epochs closer than ~14% of the x-axis span risk horizontal text overlap
    x_prox_thresh = 0.14 * x_span

    placed = []  # list of (opt_ep, opt_val, y_offset_pts)

    for item in sorted_items:
        ep = item["opt_ep"]
        val = item["opt_val"]
        y_off = base_y_offset

        # Stack upward whenever an already-placed label is horizontally close
        while any(
            abs(ep - prev_ep) < x_prox_thresh and abs(y_off - prev_y) < stack_step
            for prev_ep, _, prev_y in placed
        ):
            y_off += stack_step

        placed.append((ep, val, y_off))

        # Keep horizontal alignment inside the plot frame near left/right borders
        rel_x = (ep - x_min) / x_span
        if rel_x < 0.09:
            ha, x_off = "left", -2
        elif rel_x > 0.91:
            ha, x_off = "right", 2
        else:
            ha, x_off = "center", 0

        target_ax.annotate(
            f"{item['short_tag']}: {val:.4f}",
            xy=(ep, val),
            xytext=(x_off, y_off),
            textcoords="offset points",
            ha=ha,
            va="bottom",
            fontsize=8.5 if is_main else 7.0,
            fontweight="bold",
            color=item["color"],
            bbox=dict(
                boxstyle="round,pad=0.14",
                facecolor="white",
                edgecolor="none",
                alpha=0.82,
            ),
            zorder=7,
        )


def generate_plots(
    history_csv_path: str = HISTORY_CSV,
    summary_csv_path: str = SUMMARY_CSV,
    out_dir: str = SCRIPT_DIR,
):
    """
    Reads the saved history and summary CSV files, prints out full summary tables
    and per-epoch details, and generates/updates the 6-line complexity comparison plots
    with non-overlapping optimal RMSE annotations and a compact inset window:
    - Baseline               = Blue  (#1F77B4) — circle marker at optimal epoch
    - Tuned (Preprocessed)   = Red   (#D62728) — star marker at optimal epoch
    - Tuned (Scaled)         = Green (#2CA02C) — star marker at optimal epoch
    - All Validation RMSE    = Solid lines  (-) without per-epoch dots
    - All Train RMSE         = Dotted lines (:) without per-epoch dots
    - Optimal validation RMSE value annotated cleanly without overlapping
    """
    if not os.path.exists(history_csv_path) or not os.path.exists(summary_csv_path):
        raise FileNotFoundError(
            f"Missing CSV files. Expected:\n  - {history_csv_path}\n  - {summary_csv_path}"
        )

    hist_all = pd.read_csv(history_csv_path)
    summ_all = pd.read_csv(summary_csv_path)

    print(f"\n=== LOADED SUMMARY FROM '{summary_csv_path}' ===", flush=True)
    print(summ_all.to_string(index=False), flush=True)

    print(f"\n=== EPOCH-LEVEL HISTORY OVERVIEW FROM '{history_csv_path}' ===", flush=True)
    for (dataset_label, variant_name), grp in hist_all.groupby(["dataset", "variant"], sort=False):
        best_row = grp.loc[grp["val_rmse"].idxmin()]
        final_row = grp.sort_values("epoch").iloc[-1]
        print(
            f"  [{dataset_label} | {variant_name:<20}] "
            f"Epochs={len(grp):02d} | "
            f"Best Val={best_row['val_rmse']:.4f} (ep {int(best_row['epoch']):02d}, train={best_row['train_rmse']:.4f}) | "
            f"Final Ep {int(final_row['epoch']):02d}: train={final_row['train_rmse']:.4f}, val={final_row['val_rmse']:.4f}",
            flush=True,
        )

    title_map = {label: title for label, title, _ in DATASETS}

    variant_styles = {
        "Baseline": {
            "color": "#2F90D4",       # Blue
            "marker": "o",
            "size_main": 55,
            "size_ins": 45,
            "short_tag": "Base",
        },
        "Tuned (Preprocessed)": {
            "color": "#EB8F3A",       # Red
            "marker": "*",
            "size_main": 115,
            "size_ins": 95,
            "short_tag": "Tuned (Pre)",
        },
        "Tuned (Scaled)": {
            "color": "#861D1D",       # Green
            "marker": "*",
            "size_main": 115,
            "size_ins": 95,
            "short_tag": "Tuned (Scaled)",
        },
    }

    # Compact standalone inset window placement & bounds
    zoom_configs = {
        "C-NGE_SCALED": {
            "xlim": (0.85, 4.15),
            "ylim": (0.68, 1.06),
            "xticks": [1, 2, 3, 4],
            "title": "Zoom: Epoch 1 to 4 (RMSE)",
            "rect": [0.52, 0.38, 0.34, 0.30],
        },
        "C-NGE_PREPROCESSED": {
            "xlim": (0.85, 3.65),
            "ylim": (0.62, 1.22),
            "xticks": [1, 2, 3],
            "title": "Zoom: Epoch 1 to 3 (RMSE)",
            "rect": [0.52, 0.48, 0.34, 0.30],
        },
    }

    for dataset_label, hist_ds in hist_all.groupby("dataset"):
        summ_ds = summ_all[summ_all["dataset"] == dataset_label]
        if summ_ds.empty:
            continue

        display_title_prefix = title_map.get(dataset_label, dataset_label)

        plt.rcdefaults()
        fig, ax = plt.subplots(figsize=(12.2, 6.4))

        zcfg = zoom_configs.get(
            dataset_label,
            {
                "xlim": (0.85, 4.15),
                "ylim": (0.65, 1.15),
                "xticks": [1, 2, 3, 4],
                "title": "Zoom: Epoch 1 to 4 (RMSE)",
                "rect": [0.52, 0.42, 0.34, 0.30],
            },
        )
        axins = ax.inset_axes(zcfg["rect"])

        max_ep = 1

        # 1. Plot Train (dotted, no markers) & Validation (solid, no markers) on both axes
        for variant_name, vstyle in variant_styles.items():
            color = vstyle["color"]
            var_summ_rows = summ_ds[summ_ds["variant"] == variant_name]
            var_hist = hist_ds[hist_ds["variant"] == variant_name].sort_values("epoch").reset_index(drop=True)
            if var_summ_rows.empty or var_hist.empty:
                continue

            var_summary = var_summ_rows.iloc[0]
            opt_train = float(var_summary["best_train_rmse"])
            opt_val = float(var_summary["best_val_rmse"])
            max_ep = max(max_ep, int(np.ceil(var_hist["epoch"].max())))

            for target_ax, is_main in ((ax, True), (axins, False)):
                target_ax.plot(
                    var_hist["epoch"],
                    var_hist["val_rmse"],
                    linestyle="-",
                    linewidth=2.2 if is_main else 1.8,
                    color=color,
                    label=f"{variant_name} Val RMSE ({opt_val:.4f})" if is_main else None,
                )
                target_ax.plot(
                    var_hist["epoch"],
                    var_hist["train_rmse"],
                    linestyle=":",
                    linewidth=2.0 if is_main else 1.7,
                    color=color,
                    label=f"{variant_name} Train RMSE ({opt_train:.4f})" if is_main else None,
                )

        # 2. Plot Optimal Epoch Vertical Lines & Markers, and collect items for non-overlapping labels
        main_annot_items = []
        ins_annot_items = []

        for variant_name, vstyle in variant_styles.items():
            color = vstyle["color"]
            var_summ_rows = summ_ds[summ_ds["variant"] == variant_name]
            if var_summ_rows.empty:
                continue

            var_summary = var_summ_rows.iloc[0]
            opt_ep = int(var_summary["best_epoch"])
            opt_val = float(var_summary["best_val_rmse"])

            for target_ax, is_main in ((ax, True), (axins, False)):
                target_ax.axvline(
                    opt_ep,
                    color=color,
                    linestyle="-.",
                    linewidth=1.4 if is_main else 1.2,
                    alpha=0.85,
                    label=f"{variant_name} Optimal Epoch ({opt_ep}) ({opt_val:.4f})" if is_main else None,
                )
                target_ax.scatter(
                    [opt_ep],
                    [opt_val],
                    marker=vstyle["marker"],
                    s=vstyle["size_main"] if is_main else vstyle["size_ins"],
                    color=color,
                    zorder=6,
                )

            item_payload = {
                "opt_ep": opt_ep,
                "opt_val": opt_val,
                "short_tag": vstyle["short_tag"],
                "color": color,
            }
            main_annot_items.append(item_payload)
            if zcfg["xlim"][0] <= opt_ep <= zcfg["xlim"][1]:
                ins_annot_items.append(item_payload)

        main_xlim = (0.7, max_ep + 0.3)
        _place_non_overlapping_annotations(ax, main_annot_items, is_main=True, xlim=main_xlim)
        _place_non_overlapping_annotations(axins, ins_annot_items, is_main=False, xlim=zcfg["xlim"])

        # Configure compact zoom inset window
        axins.set_xlim(*zcfg["xlim"])
        axins.set_ylim(*zcfg["ylim"])
        axins.set_xticks(zcfg["xticks"])
        axins.tick_params(labelsize=7.5)
        axins.set_facecolor("white")
        axins.grid(True, linestyle=":", alpha=0.6, color="#BBBBBB")
        axins.set_title(zcfg["title"], fontsize=8.5, pad=3)

        # Main axes formatting
        ax.set_xlim(*main_xlim)
        ax.set_xticks(np.arange(1, max_ep + 1, 1))
        ax.set_xlabel("Training Epoch", fontsize=11.5)
        ax.set_ylabel("RMSE", fontsize=11.5)
        ax.set_title(
            f"{display_title_prefix} Learning Curve (Baseline vs. Tuned Preprocessed & Tuned Scaled)",
            fontsize=13.0,
            fontweight="bold",
            pad=10,
        )
        ax.grid(True, linestyle="--", alpha=0.55, color="#CCCCCC")

        # Bottom external legend
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.14),
            ncol=3,
            frameon=True,
            facecolor="white",
            framealpha=0.95,
            fontsize=8.8,
        )

        safe_prefix = dataset_label.lower().replace("-", "")
        out_path = os.path.join(out_dir, f"{safe_prefix}_baseline_vs_tuned_learning_curve.png")
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved 6-line complexity comparison plot with inset to: '{out_path}'", flush=True)


# =====================================================================
# Main Execution Loop (Train Fixed 20 Epochs -> Save CSVs)
# =====================================================================

def main():
    device = get_gpu_device(require_gpu=True)
    os.makedirs(SCRIPT_DIR, exist_ok=True)

    all_trial_summaries = []
    all_epoch_history = []

    for dataset_label, display_title_prefix, loader in DATASETS:
        print(
            f"\n{'#' * 75}\n"
            f"### DATASET: {dataset_label} ({display_title_prefix}) | SEED={RUN_SEED} | EPOCHS={FIXED_EPOCHS} ###\n"
            f"{'#' * 75}",
            flush=True,
        )
        df = loader()
        splits, meta, info = prepare_data(df, device)
        user_idx, item_idx = split_user_item_features(info["feature_cols"])

        # Ensure all train/val/test tensors reside on GPU
        for split_name in ("train", "val", "test"):
            for k, v in splits[split_name].items():
                if torch.is_tensor(v) and v.device != device:
                    splits[split_name][k] = v.to(device, non_blocking=True)

        del df, meta
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        for variant_name, cfg in CONFIGS.items():
            struct_label = format_structure(cfg["mlp_layers"])
            print(
                f"\n{'=' * 70}\n"
                f"=== RUNNING {variant_name.upper()} ON {dataset_label} (SEED={RUN_SEED}, {FIXED_EPOCHS} EPOCHS) ===\n"
                f"Optimizer={cfg['optimizer']}, lr={cfg['lr']:g}, bs={cfg['batch_size']}, "
                f"e={cfg['embed_dim']}, m={cfg['meta_dim']}, act={cfg['activation']}, "
                f"struct={struct_label}, drop={cfg['dropout']:g}\n"
                f"{'=' * 70}",
                flush=True,
            )

            summary, epoch_records = run_trial(
                dataset_label, variant_name, cfg, splits, info, user_idx, item_idx, device
            )
            all_trial_summaries.append(summary)
            all_epoch_history.extend(epoch_records)

            print(
                f"  >> [{dataset_label} | {variant_name} | seed={RUN_SEED}] "
                f"Best Epoch={summary['best_epoch']:02d}/{FIXED_EPOCHS:02d} | "
                f"Train RMSE={summary['best_train_rmse']:.4f} | "
                f"Val RMSE={summary['best_val_rmse']:.4f} | "
                f"Test RMSE={summary['test_rmse']:.4f} | "
                f"Test MAE={summary['test_mae']:.4f} | "
                f"Time={summary['train_time_s']:.1f}s",
                flush=True,
            )

        del splits
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Save epoch-level history CSV
    history_df = pd.DataFrame(all_epoch_history)
    history_df.to_csv(HISTORY_CSV, index=False)
    print(f"\nSaved epoch-by-epoch history to '{HISTORY_CSV}'", flush=True)

    # Save summary CSV
    summary_df = (
        pd.DataFrame(all_trial_summaries)
        .sort_values(["dataset", "best_val_rmse"])
        .reset_index(drop=True)
    )
    summary_df.to_csv(SUMMARY_CSV, index=False)
    print(f"Saved seed {RUN_SEED} comparison summary for both datasets to '{SUMMARY_CSV}'", flush=True)

    # Uncomment below to print full CSV details & generate/update plots manually:
    # generate_plots(HISTORY_CSV, SUMMARY_CSV, SCRIPT_DIR)
def generate_rmse_vs_params_plot(
    summary_csv_path: str = SUMMARY_CSV,
    out_dir: str = SCRIPT_DIR,
):
    """
    Reads the saved summary CSV (`cnge_baseline_vs_tuned_seed42_summary.csv`) and
    generates a two-panel scatter plot of RMSE (Best Validation and Best Train only)
    against `n_params` without connecting lines, with outlined markers, non-overlapping
    borderless annotations, and a y-axis upper limit of 0.92.
    """
    if not os.path.exists(summary_csv_path):
        raise FileNotFoundError(f"Missing summary CSV file: {summary_csv_path}")

    summ_all = pd.read_csv(summary_csv_path)
    title_map = {label: title for label, title, _ in DATASETS}

    variant_styles = {
        "Baseline": {"color": "#2F90D4", "marker": "o"},
        "Tuned (Preprocessed)": {"color": "#EB8F3A", "marker": "*"},
        "Tuned (Scaled)": {"color": "#861D1D", "marker": "*"},
    }

    # Dataset-specific non-overlapping offsets:
    # - Preprocessed: Tuned (Scaled) is at 0.9073 (near top), so place it to the right
    #   of its star (ha="left") and Baseline to the left of its circle (ha="right").
    # - Scaled: Baseline is above Tuned (Scaled), so place Baseline above its circle
    #   (ha="center") and Tuned (Scaled) to the right of its star (ha="left").
    label_offsets_by_dataset = {
        "C-NGE_PREPROCESSED": {
            "Tuned (Preprocessed)": {"x_off": 0, "y_off": 11, "ha": "center", "va": "bottom"},
            "Baseline": {"x_off": -12, "y_off": 0, "ha": "right", "va": "center"},
            "Tuned (Scaled)": {"x_off": 11, "y_off": -2, "ha": "left", "va": "center"},
        },
        "C-NGE_SCALED": {
            "Tuned (Preprocessed)": {"x_off": 0, "y_off": 11, "ha": "center", "va": "bottom"},
            "Baseline": {"x_off": -4, "y_off": 11, "ha": "center", "va": "bottom"},
            "Tuned (Scaled)": {"x_off": 11, "y_off": -4, "ha": "left", "va": "center"},
        },
    }

    dataset_order = [
        ds for ds in ("C-NGE_PREPROCESSED", "C-NGE_SCALED")
        if ds in summ_all["dataset"].unique()
    ]
    if not dataset_order:
        dataset_order = list(summ_all["dataset"].unique())

    plt.rcdefaults()
    fig, axes = plt.subplots(
        1,
        len(dataset_order),
        figsize=(7.2 * len(dataset_order), 5.6),
        sharey=True,
    )
    if len(dataset_order) == 1:
        axes = [axes]

    for ax, dataset_label in zip(axes, dataset_order):
        sub = (
            summ_all[summ_all["dataset"] == dataset_label]
            .sort_values("n_params", ascending=True)
            .reset_index(drop=True)
        )
        if sub.empty:
            continue

        x_params = sub["n_params"].to_numpy()
        val_rmse = sub["best_val_rmse"].to_numpy()
        train_rmse = sub["best_train_rmse"].to_numpy()
        ds_offsets = label_offsets_by_dataset.get(dataset_label, {})

        # Plot outlined markers only (Best Validation & Best Train — no Test split, no lines)
        for _, row in sub.iterrows():
            vname = row["variant"]
            vstyle = variant_styles.get(vname, {"color": "#1F77B4", "marker": "o"})
            color = vstyle["color"]
            marker = vstyle["marker"]
            msize = 145 if marker == "*" else 72
            px = float(row["n_params"])

            # Best Validation RMSE (full opacity, dark outline)
            ax.scatter(
                [px],
                [row["best_val_rmse"]],
                marker=marker,
                s=msize,
                color=color,
                edgecolors="#1A1A1A",
                linewidths=0.95,
                zorder=5,
            )
            # Best Train RMSE (lighter opacity, dark outline)
            ax.scatter(
                [px],
                [row["best_train_rmse"]],
                marker=marker,
                s=msize * 0.72,
                color=color,
                alpha=0.65,
                edgecolors="#1A1A1A",
                linewidths=0.75,
                zorder=3,
            )

            # Borderless text label (Val RMSE only) positioned to avoid collisions
            pos = ds_offsets.get(
                vname, {"x_off": 0, "y_off": 11, "ha": "center", "va": "bottom"}
            )
            ax.annotate(
                f"{vname}\n({int(px):,} params)\nVal: {row['best_val_rmse']:.4f}",
                xy=(px, row["best_val_rmse"]),
                xytext=(pos["x_off"], pos["y_off"]),
                textcoords="offset points",
                ha=pos["ha"],
                va=pos["va"],
                fontsize=8.0,
                fontweight="bold",
                color=color,
                zorder=7,
            )

        ax.set_xscale("log")
        ax.set_xticks(x_params)
        ax.set_xticklabels([f"{int(p):,}" for p in x_params], fontsize=9.0)
        ax.xaxis.set_minor_locator(plt.NullLocator())

        # Prevent adjacent x-tick labels (5,010,177 and 5,728,385) from overlapping
        tick_labels = ax.get_xticklabels()
        if len(tick_labels) >= 3:
            tick_labels[0].set_ha("center")
            tick_labels[1].set_ha("right")
            tick_labels[2].set_ha("left")

        # Extra right-side headroom on log-x so right-aligned Tuned (Scaled) text fits cleanly inside frame
        ax.set_xlim(x_params.min() * 0.48, x_params.max() * 4.8)
        y_min = min(train_rmse.min(), val_rmse.min())
        y_pad = max((0.92 - y_min) * 0.12, 0.015)
        ax.set_ylim(y_min - y_pad, 0.92)

        # Keep existing subplot titles unchanged
        ax.set_title(title_map.get(dataset_label, dataset_label), fontsize=12.0, fontweight="bold")
        ax.set_xlabel("Trainable Parameters (`n_params`, log scale)", fontsize=10.5)
        ax.grid(True, linestyle="--", alpha=0.5, color="#CCCCCC")

    axes[0].set_ylabel("RMSE", fontsize=11.0)

    # Clean marker legend (Validation vs. Train only)
    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", label="Best Validation RMSE (top)",
                   markerfacecolor="#555555", markeredgecolor="#1A1A1A", markeredgewidth=0.9, markersize=8.5),
        plt.Line2D([0], [0], marker="o", color="w", label="Best Train RMSE (bottom)",
                   markerfacecolor="#555555", markeredgecolor="#1A1A1A", markeredgewidth=0.75, alpha=0.65, markersize=6.8),
    ]
    axes[0].legend(
        handles=legend_handles,
        loc="lower left",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        fontsize=8.5,
    )

    fig.suptitle(
        "C-NGE Complexity Comparison based on Trainable Parameters",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    out_path = os.path.join(out_dir, "cnge_rmse_vs_n_params.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved RMSE vs. n_params plot to: '{out_path}'", flush=True)
    
import json

@torch.inference_mode()
def _predict_cnge_clamped(
    model: nn.Module,
    split_dict: dict,
    eval_batch_size: int = 8192,
    rating_min: float = 1.0,
    rating_max: float = 5.0,
) -> np.ndarray:
    """Generates clamped rating predictions on GPU and returns a 1D NumPy array."""
    model.eval()
    n_samples = len(split_dict["rating"])
    preds = []

    for start in range(0, n_samples, eval_batch_size):
        end = start + eval_batch_size
        out = model(
            split_dict["user"][start:end],
            split_dict["movie"][start:end],
            split_dict["features"][start:end],
        )
        preds.append(out.clamp(rating_min, rating_max))

    return torch.cat(preds, dim=0).cpu().numpy()


def _compute_cnge_split_metrics(
    split_dict: dict,
    y_pred: np.ndarray,
    top_k: int = 20,
    relevance_threshold: float = 4.0,
    rating_min: float = 1.0,
    rating_max: float = 5.0,
) -> dict:
    """Computes RMSE, MAE, R2, Classification Accuracy, Precision@20, Recall@20, and F1@20."""
    y_true = split_dict["rating"].cpu().numpy()
    users = split_dict["user"].cpu().numpy()

    diff = y_pred - y_true
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))

    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    pred_cls = np.clip(np.rint(y_pred), rating_min, rating_max)
    true_cls = np.rint(y_true)
    cls_acc = float(np.mean(pred_cls == true_cls))

    # Macro-averaged Precision@K, Recall@K, and F1@K across users with >= 1 relevant item
    order = np.argsort(users, kind="mergesort")
    users_s = users[order]
    true_s = y_true[order]
    pred_s = y_pred[order]
    _, start_idx, counts = np.unique(users_s, return_index=True, return_counts=True)

    precisions, recalls, f1s = [], [], []
    for start, count in zip(start_idx, counts):
        u_true = true_s[start : start + count]
        u_pred = pred_s[start : start + count]

        relevant_mask = u_true >= relevance_threshold
        n_rel = int(relevant_mask.sum())
        if n_rel == 0:
            continue

        top_idx = np.argsort(-u_pred, kind="mergesort")[:top_k]
        hits = int(relevant_mask[top_idx].sum())

        p_at_k = hits / min(top_k, count)
        r_at_k = hits / n_rel
        f1_at_k = (2.0 * p_at_k * r_at_k / (p_at_k + r_at_k)) if (p_at_k + r_at_k) > 0 else 0.0

        precisions.append(p_at_k)
        recalls.append(r_at_k)
        f1s.append(f1_at_k)

    p20 = float(np.mean(precisions)) if precisions else 0.0
    r20 = float(np.mean(recalls)) if recalls else 0.0
    f1_20 = float(np.mean(f1s)) if f1s else 0.0

    return {
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "R2": round(r2, 4),
        "Classification Accuracy": round(cls_acc, 4),
        "Precision@20": round(p20, 4),
        "Recall@20": round(r20, 4),
        "F1@20": round(f1_20, 4),
    }

import csv
import json


@torch.inference_mode()
def _evaluate_cnge_full_gpu(
    model: nn.Module,
    split_dict: dict,
    eval_batch_size: int = 8192,
    top_k: int = 20,
    relevance_threshold: float = 4.0,
    rating_min: float = 1.0,
    rating_max: float = 5.0,
) -> dict:
    """
    Evaluates raw (unclamped) C-NGE predictions entirely on GPU in `float64`
    for RMSE/MAE/R2 (matching `evaluate_split_gpu()` in `run_trial()`), plus
    discrete Classification Accuracy and macro-averaged Precision@20, Recall@20,
    and F1@20.
    """
    model.eval()
    device = split_dict["rating"].device
    y_true = split_dict["rating"]
    users = split_dict["user"]
    n_samples = len(y_true)

    preds_chunks = []
    sq_err_sum = torch.zeros((), device=device, dtype=torch.float64)
    abs_err_sum = torch.zeros((), device=device, dtype=torch.float64)

    for start in range(0, n_samples, eval_batch_size):
        end = start + eval_batch_size
        pred = model(
            split_dict["user"][start:end],
            split_dict["movie"][start:end],
            split_dict["features"][start:end],
        )
        preds_chunks.append(pred)
        diff = (pred - y_true[start:end]).to(torch.float64)
        sq_err_sum += torch.sum(diff * diff)
        abs_err_sum += torch.sum(torch.abs(diff))

    y_pred = torch.cat(preds_chunks, dim=0)

    # Exact float64 GPU RMSE, MAE, and R2 (identical to evaluate_split_gpu)
    rmse = float(torch.sqrt(sq_err_sum / n_samples).item())
    mae = float((abs_err_sum / n_samples).item())

    y_true_f64 = y_true.to(torch.float64)
    ss_tot = torch.sum((y_true_f64 - torch.mean(y_true_f64)) ** 2)
    r2 = float((1.0 - (sq_err_sum / ss_tot)).item()) if float(ss_tot.item()) > 0.0 else 0.0

    # Discrete 1..5 star Classification Accuracy on GPU
    pred_cls = torch.clamp(torch.round(y_pred), rating_min, rating_max)
    true_cls = torch.round(y_true)
    cls_acc = float((pred_cls == true_cls).to(torch.float64).mean().item())

    # GPU-sorted user grouping for Top-K ranking metrics
    order = torch.argsort(users, stable=True)
    users_s = users[order]
    true_s = y_true[order]
    pred_s = y_pred[order]

    _, counts = torch.unique_consecutive(users_s, return_counts=True)
    counts_list = counts.tolist()

    precisions, recalls, f1s = [], [], []
    offset = 0
    for count in counts_list:
        u_true = true_s[offset : offset + count]
        u_pred = pred_s[offset : offset + count]
        offset += count

        relevant_mask = u_true >= relevance_threshold
        n_rel = int(relevant_mask.sum().item())
        if n_rel == 0:
            continue

        k_eff = min(top_k, count)
        top_idx = torch.topk(u_pred, k=k_eff, largest=True, sorted=False).indices
        hits = int(relevant_mask[top_idx].sum().item())

        p_at_k = hits / k_eff
        r_at_k = hits / n_rel
        f1_at_k = (2.0 * p_at_k * r_at_k / (p_at_k + r_at_k)) if (p_at_k + r_at_k) > 0.0 else 0.0

        precisions.append(p_at_k)
        recalls.append(r_at_k)
        f1s.append(f1_at_k)

    p20 = float(np.mean(precisions)) if precisions else 0.0
    r20 = float(np.mean(recalls)) if recalls else 0.0
    f1_20 = float(np.mean(f1s)) if f1s else 0.0

    return {
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "R2": round(r2, 4),
        "Classification Accuracy": round(cls_acc, 4),
        "Precision@20": round(p20, 4),
        "Recall@20": round(r20, 4),
        "F1@20": round(f1_20, 4),
    }


def run_tuned_evaluation(
    out_csv_path: str = os.path.join(SCRIPT_DIR, "results", "tuned_model_evaluation_results.csv"),
):
    """
    Standalone runner: trains the `Tuned (Preprocessed)` configuration on BOTH
    `preprocessed` and `scaled` datasets (SEED=42, FIXED_EPOCHS=20), restores best
    validation weights, evaluates raw (unclamped) predictions across `train`, `val`,
    and `test` on GPU (6 rows total), and APPENDS them to
    `results/tuned_model_evaluation_results.csv`.
    """
    device = get_gpu_device(require_gpu=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_csv_path)), exist_ok=True)

    cfg = CONFIGS["Tuned (Preprocessed)"]
    struct_label = format_structure(cfg["mlp_layers"])

    datasets_to_run = [
        ("C-NGE_PREPROCESSED", "preprocessed", load_ratings_preprocessed),
        ("C-NGE_SCALED", "scaled", load_ratings_scaled),
    ]

    fieldnames = [
        "Algorithm",
        "Dataset",
        "Split",
        "RMSE",
        "MAE",
        "R2",
        "Classification Accuracy",
        "Precision@20",
        "Recall@20",
        "F1@20",
        "Training Time (s)",
        "Training Memory (MB)",
        "Predict Time (s)",
        "Predict Memory (MB)",
        "Parameters",
    ]

    all_new_rows = []

    for dataset_label, ds_short, loader in datasets_to_run:
        print(
            f"\n{'=' * 72}\n"
            f"=== INDIVIDUAL RUN: Tuned (Preprocessed) config on {dataset_label} ({ds_short}) | SEED={RUN_SEED} ===\n"
            f"{'=' * 72}",
            flush=True,
        )

        df = loader()
        splits, meta, info = prepare_data(df, device)
        user_idx, item_idx = split_user_item_features(info["feature_cols"])

        for split_name in ("train", "val", "test"):
            for k, v in splits[split_name].items():
                if torch.is_tensor(v) and v.device != device:
                    splits[split_name][k] = v.to(device, non_blocking=True)

        del df, meta
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        set_seed(RUN_SEED)
        train, val = splits["train"], splits["val"]
        n_train = len(train["rating"])

        best = {"val_rmse": float("inf"), "train_rmse": float("inf"), "epoch": 0}
        best_weights = None
        epochs_run = 0

        with track_resources(device) as train_res:
            model = CNGE(
                info["n_users"],
                info["n_movies"],
                user_idx,
                item_idx,
                embed_dim=cfg["embed_dim"],
                meta_dim=cfg["meta_dim"],
                mlp_layers=cfg["mlp_layers"],
                activation=cfg["activation"],
                dropout=cfg["dropout"],
                global_mean=info["global_mean"],
            ).to(device)

            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            optimizer = build_optimizer(
                cfg["optimizer"], model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
            )
            loss_fn = nn.MSELoss()

            for epoch in range(1, FIXED_EPOCHS + 1):
                model.train()
                perm = torch.randperm(n_train, device=device)
                running_loss = torch.zeros((), device=device, dtype=torch.float64)

                for start in range(0, n_train, cfg["batch_size"]):
                    idx = perm[start : start + cfg["batch_size"]]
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
                    f"  [{ds_short} | seed={RUN_SEED}] "
                    f"Epoch {epoch:02d}/{FIXED_EPOCHS:02d} | "
                    f"train RMSE {train_rmse:.4f} | val RMSE {val_rmse:.4f}",
                    flush=True,
                )

                if np.isnan(val_rmse) or np.isinf(val_rmse):
                    print(f"  [Diverged] {ds_short} at epoch {epoch}", flush=True)
                    break

                if val_rmse < best["val_rmse"] - 1e-4:
                    best.update(val_rmse=val_rmse, train_rmse=train_rmse, epoch=epoch)
                    best_weights = copy.deepcopy(model.state_dict())

        if best_weights is not None:
            model.load_state_dict(best_weights)

        params_json = json.dumps({
            "embed_dim": cfg["embed_dim"],
            "meta_dim": cfg["meta_dim"],
            "mlp_layers": list(cfg["mlp_layers"]),
            "structure": struct_label,
            "dropout": cfg["dropout"],
            "lr": cfg["lr"],
            "weight_decay": cfg["weight_decay"],
            "batch_size": cfg["batch_size"],
            "optimizer": cfg["optimizer"],
            "activation": cfg["activation"],
            "seed": RUN_SEED,
            "best_epoch": best["epoch"],
            "epochs_run": epochs_run,
            "n_parameters": n_params,
            "use_side_features": True,
        })

        for split_name in ("train", "val", "test"):
            split_dict = splits[split_name]
            with track_resources(device) as pred_res:
                metrics = _evaluate_cnge_full_gpu(model, split_dict)

            row = {
                "Algorithm": "C-NGE",
                "Dataset": ds_short,
                "Split": split_name,
                "RMSE": metrics["RMSE"],
                "MAE": metrics["MAE"],
                "R2": metrics["R2"],
                "Classification Accuracy": metrics["Classification Accuracy"],
                "Precision@20": metrics["Precision@20"],
                "Recall@20": metrics["Recall@20"],
                "F1@20": metrics["F1@20"],
                "Training Time (s)": round(float(train_res["time_s"]), 2),
                "Training Memory (MB)": round(float(train_res["mem_mb"]), 2),
                "Predict Time (s)": round(float(pred_res["time_s"]), 4),
                "Predict Memory (MB)": round(float(pred_res["mem_mb"]), 2),
                "Parameters": params_json,
            }
            all_new_rows.append(row)

            print(
                f"  [{ds_short} | {split_name:<5}] "
                f"RMSE={row['RMSE']:.4f} | MAE={row['MAE']:.4f} | R2={row['R2']:.4f} | "
                f"Acc={row['Classification Accuracy']:.4f} | "
                f"P@20={row['Precision@20']:.4f} | R@20={row['Recall@20']:.4f} | F1@20={row['F1@20']:.4f} | "
                f"PredTime={row['Predict Time (s)']}s | PredMem={row['Predict Memory (MB)']}MB",
                flush=True,
            )

        del model, optimizer, best_weights, splits
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    file_exists = os.path.exists(out_csv_path) and os.path.getsize(out_csv_path) > 0
    with open(out_csv_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(all_new_rows)

    print(
        f"\nAppended {len(all_new_rows)} rows (preprocessed & scaled x train/val/test) to: '{out_csv_path}'",
        flush=True,
    )
    return all_new_rows



if __name__ == "__main__":
    # main()
    # Or run standalone after training without re-running main():
    # generate_plots()
    # generate_rmse_vs_params_plot()
    run_tuned_evaluation()