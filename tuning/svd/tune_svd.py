import csv
import gc
import itertools
import json
import os
import sys
import time
import tracemalloc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(MODEL_DIR, '..', '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import utils
from utils import get_splits, evaluate, save_results
from models.svd import build_model, DATASETS, SVD_BASELINE, RIDGE_BASELINE

HISTORY_CSV = os.path.join(MODEL_DIR, 'svd_tune_history.csv')
RESULTS_DIR = os.path.join(ROOT_DIR, 'results')
TUNED_RESULTS_PATH = os.path.join(RESULTS_DIR, 'tuned_model_evaluation_results.csv')

# Stage 1: 2D Grid over n_components and alpha
STAGE1_COMPONENTS = [2, 5, 10, 20, 30, 40, 50, 55]
STAGE1_ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 5000.0, 20000.0, 100000.0]

# Stage 2: Sequential refinement
STAGE2_SWEEPS = [
    ('svd__n_iter', [1, 2, 3, 5]),
    ('svd__n_oversamples', [1, 2, 5, 10]),
    ('ridge__fit_intercept', [True, False]),
]


# Compute clipped RMSE within the valid 1-5 rating range
def calc_rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, np.clip(y_pred, 1, 5))))


# Sample n rows with a fixed seed for faster evaluation
def sample_rows(X, y, meta_df, n, seed=42):
    if n is None or n >= len(y):
        return X, y, meta_df
    idx = np.random.default_rng(seed).choice(len(y), size=n, replace=False)
    X_sub = X.iloc[idx] if hasattr(X, 'iloc') else X[idx]
    y_sub = y.iloc[idx] if hasattr(y, 'iloc') else y[idx]
    meta_sub = meta_df.iloc[idx].reset_index(drop=True) if meta_df is not None else None
    return X_sub, y_sub, meta_sub


# Split prefixed pipeline params into separate SVD and Ridge dicts
def split_cfg(cfg):
    svd_cfg = {k.split('__', 1)[1]: v for k, v in cfg.items() if k.startswith('svd__')}
    ridge_cfg = {k.split('__', 1)[1]: v for k, v in cfg.items() if k.startswith('ridge__')}
    return svd_cfg, ridge_cfg


# Log RMSE-only tuning step into the model's history CSV
def log_tune_history(target_path, stage, label, train_rmse, val_rmse, fit_time, cfg):
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    write_header = not os.path.exists(target_path) or os.path.getsize(target_path) == 0
    with open(target_path, 'a', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(['Stage', 'Model', 'Train RMSE', 'Val RMSE', 'Fit Time (s)', 'Parameters'])
        writer.writerow([stage, label, f'{train_rmse:.4f}', f'{val_rmse:.4f}', f'{fit_time:.2f}', json.dumps(cfg)])


# Append evaluation metrics to a target CSV using utils.save_results
def append_via_save_results(target_path, rows, full_params):
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    orig_file = utils.RESULTS_FILE
    utils.RESULTS_FILE = target_path
    try:
        save_results(rows, full_params)
    finally:
        utils.RESULTS_FILE = orig_file


# Remove any divider rows and keep only the latest 6 rows per model (2 datasets x 3 splits)
def clean_tuned_csv(target_path):
    if not os.path.exists(target_path) or os.path.getsize(target_path) == 0:
        return
    df = pd.read_csv(target_path)
    df = df[~df['Algorithm'].astype(str).str.startswith('#####')]
    df = df.drop_duplicates(subset=['Algorithm', 'Dataset', 'Split'], keep='last')
    df.to_csv(target_path, index=False)


# Print a borderless pandas leaderboard table at the end of a stage
def print_leaderboard(title, records, sort_by=None):
    if not records:
        return
    df_out = pd.DataFrame(records)
    if sort_by and sort_by in df_out.columns:
        df_out = df_out.sort_values(sort_by, ascending=True)
    print(f"\n--- {title} ---")
    with pd.option_context('display.max_columns', None, 'display.width', 1000, 'display.float_format', '{:.4f}'.format):
        print(df_out.to_string(index=False))


# Plot Stage 1 multi-line validation RMSE sensitivity chart
def save_svd_2d_sensitivity(grid_records, label):
    comps = sorted({r['n_components'] for r in grid_records})
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    best_overall = min(grid_records, key=lambda r: r['val_rmse'])
    all_vals = []

    for comp in comps:
        pts = sorted([(r['alpha'], r['val_rmse']) for r in grid_records if r['n_components'] == comp])
        alphas = [p[0] for p in pts]
        rmses = [p[1] for p in pts]
        all_vals.extend(rmses)

        min_idx = int(np.argmin(rmses))
        line, = ax.plot(
            alphas,
            rmses,
            marker='o',
            markersize=4.5,
            linewidth=1.6,
            label=f'k={comp} (best={rmses[min_idx]:.4f})'
        )
        ax.plot(
            alphas[min_idx],
            rmses[min_idx],
            marker='*',
            linestyle='None',
            markersize=12,
            color=line.get_color(),
            markeredgecolor='black',
            markeredgewidth=0.8,
            zorder=5
        )

    ymin, ymax = min(all_vals), max(all_vals)
    span = max(ymax - ymin, 0.002)
    ax.set_xscale('log')
    ax.set_ylim(ymin - span * 0.30, ymax + span * 0.45)
    ax.set_xlabel('Ridge alpha (log scale)')
    ax.set_ylabel('Validation RMSE (lower is better)')
    ax.set_title(f'SVD + Ridge Sensitivity: n_components vs alpha ({label})\nStars indicate optimal alpha per component count')
    ax.legend(loc='upper left', fontsize=7.6, ncol=2, framealpha=0.92)
    ax.grid(True, linestyle='--', alpha=0.6)

    ax.annotate(
        f"Best: k={best_overall['n_components']}, alpha={best_overall['alpha']:g}\nRMSE={best_overall['val_rmse']:.4f}",
        xy=(best_overall['alpha'], best_overall['val_rmse']),
        xytext=(-55, -26),
        textcoords='offset points',
        fontsize=8.2,
        fontweight='bold',
        ha='left',
        va='top',
        bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='red', lw=1.2, alpha=0.95),
        arrowprops=dict(arrowstyle='->', color='red', lw=1.1, connectionstyle='arc3,rad=-0.15'),
        zorder=6
    )

    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "svd_2d_sensitivity.png"), dpi=150)
    plt.close(fig)


# Plot Stage 2 train vs. validation RMSE (grouped bars for categorical, two lines for numeric)
def save_stage2_plot(raw_vals, train_rmses, val_rmses, param_name, label):
    clean_name = param_name.replace('__', '_')
    is_cat = any(isinstance(v, (str, bool)) for v in raw_vals)

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    best_idx = int(np.argmin(val_rmses))
    all_v = train_rmses + val_rmses
    ymin, ymax = min(all_v), max(all_v)
    pad = max((ymax - ymin) * 0.30, 0.004)

    if is_cat:
        x = np.arange(len(raw_vals))
        w = 0.35
        x_labels = [str(v) for v in raw_vals]
        b1 = ax.bar(x - w / 2, train_rmses, w, label='Train RMSE', color='#4C72B0')
        b2 = ax.bar(x + w / 2, val_rmses, w, label='Validation RMSE', color='#DD8452')

        for rect in list(b1) + list(b2):
            h = rect.get_height()
            ax.annotate(f'{h:.4f}', xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=8.5)

        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        ax.grid(True, axis='y', linestyle='--', alpha=0.6)
    else:
        nums = [float(v) for v in raw_vals]
        ax.plot(nums, train_rmses, marker='o', linewidth=1.8, color='#4C72B0', label='Train RMSE')
        ax.plot(nums, val_rmses, marker='s', linewidth=1.8, color='#DD8452', label='Validation RMSE')
        ax.plot(nums[best_idx], val_rmses[best_idx], marker='*', linestyle='None', markersize=14,
                color='#D62728', markeredgecolor='black', zorder=5,
                label=f'Best Val={raw_vals[best_idx]} ({val_rmses[best_idx]:.4f})')
        for xv, tr_v, val_v in zip(nums, train_rmses, val_rmses):
            ax.annotate(f'{val_v:.4f}', (xv, val_v), textcoords='offset points', xytext=(0, 7), ha='center', fontsize=8)
            ax.annotate(f'{tr_v:.4f}', (xv, tr_v), textcoords='offset points', xytext=(0, -13), ha='center', fontsize=8)
        ax.grid(True, linestyle='--', alpha=0.6)

    ax.set_ylim(max(0.0, ymin - pad), ymax + pad)
    ax.set_xlabel(clean_name)
    ax.set_ylabel('RMSE (lower is better)')
    ax.set_title(f'SVD: {clean_name} Tuning ({label})')
    ax.legend(loc='best', fontsize=8.5, framealpha=0.92)
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, f"svd_{clean_name}.png"), dpi=150)
    plt.close(fig)


# Plot train vs. validation RMSE across increasing training sizes
def save_learning_curve(best_cfg, X_train, y_train, X_val_tune, y_val_tune, label):
    svd_cfg, ridge_cfg = split_cfg(best_cfg)
    sizes, train_curve, val_curve = [], [], []
    for frac in (0.001, 0.005, 0.02, 0.1, 0.4, 1.0):
        X_part, y_part, _ = sample_rows(X_train, y_train, None, max(int(len(y_train) * frac), 100))
        model = build_model(svd_cfg, ridge_cfg)
        model.fit(X_part, y_part)
        X_eval, y_eval, _ = sample_rows(X_part, y_part, None, 20000)
        sizes.append(len(y_part))
        train_curve.append(calc_rmse(y_eval, model.predict(X_eval)))
        val_curve.append(calc_rmse(y_val_tune, model.predict(X_val_tune)))

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ax.plot(sizes, train_curve, label='Train RMSE', marker='o', linewidth=1.8, color='#4C72B0')
    ax.plot(sizes, val_curve, label='Validation RMSE', marker='s', linewidth=1.8, color='#DD8452')
    ax.set_xlabel('Training Set Size')
    ax.set_ylabel('RMSE (lower is better)')
    ax.set_title(f'SVD: Learning Curve ({label})')
    ax.legend(loc='best', fontsize=8.5, framealpha=0.92)
    ax.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "svd_learning.png"), dpi=150)
    plt.close(fig)


# Run staged tuning (RMSE-only on SCALED train/val), save plots, and log final train/val/test on both datasets
def tune_svd():
    best_cfg = {}

    for label, loader in DATASETS:
        if "SCALED" not in label.upper():
            continue

        print(f"\n=== TUNING {label} (2D GRID + SEQUENTIAL REFINEMENT | RMSE-ONLY) ===")

        df = loader()
        splits, meta = get_splits(df)
        del df
        gc.collect()

        X_train, y_train = splits['train']
        X_val, y_val = splits['val']
        n_features = X_train.shape[1]

        X_val_tune, y_val_tune, _ = sample_rows(X_val, y_val, meta['val'], 50000)
        X_tr_eval, y_tr_eval, _ = sample_rows(X_train, y_train, meta['train'], 20000)

        valid_comps = [v for v in STAGE1_COMPONENTS if v < n_features] or [max(2, n_features - 1)]

        # Stage 1: 2D Grid over (n_components, ridge__alpha) — RMSE-only, test split untouched
        print("\n--- Stage 1: 2D Grid (svd__n_components x ridge__alpha) ---")
        grid_records = []
        best_val = float('inf')

        for comp, alpha in itertools.product(valid_comps, STAGE1_ALPHAS):
            cfg = {'svd__n_components': comp, 'ridge__alpha': alpha}
            svd_cfg, ridge_cfg = split_cfg(cfg)
            try:
                start = time.time()
                model = build_model(svd_cfg, ridge_cfg)
                model.fit(X_train, y_train)
                fit_time = time.time() - start
                train_rmse = calc_rmse(y_tr_eval, model.predict(X_tr_eval))
                val_rmse = calc_rmse(y_val_tune, model.predict(X_val_tune))
            except Exception as e:
                print(f"  [k={comp:2d}  alpha={alpha:<8g}] SKIPPED: {e}")
                continue

            used = {'svd': {**SVD_BASELINE, **svd_cfg}, 'ridge': {**RIDGE_BASELINE, **ridge_cfg}}
            log_tune_history(HISTORY_CSV, 'Stage1', label, train_rmse, val_rmse, fit_time, used)

            grid_records.append({
                'dataset': label,
                'n_components': comp,
                'alpha': alpha,
                'train_rmse': train_rmse,
                'val_rmse': val_rmse,
                'fit_time_s': fit_time,
            })
            print(f"  [k={comp:2d}  alpha={alpha:<8g}] | Train RMSE {train_rmse:.4f} | Val RMSE {val_rmse:.4f} | Time {fit_time:5.2f}s")

            if val_rmse < best_val:
                best_val = val_rmse
                best_cfg = dict(cfg)

        if grid_records:
            save_svd_2d_sensitivity(grid_records, label)
            print(f"  >> Best Stage 1 | k={best_cfg['svd__n_components']} | alpha={best_cfg['ridge__alpha']:g} | Val RMSE={best_val:.4f}")
            print_leaderboard(f"STAGE 1 LEADERBOARD (VALIDATION ONLY) | {label}", grid_records, sort_by='val_rmse')

        # Stage 2: Sequential refinement — RMSE-only, test split untouched
        for param_name, values in STAGE2_SWEEPS:
            print(f"\n--- Stage 2: Tuning {param_name} ---")
            train_rmses, val_rmses, raw_vals, stage_records = [], [], [], []
            stage_best_val = float('inf')
            stage_best_param = values[0]

            for val in values:
                cfg = {**best_cfg, param_name: val}
                svd_cfg, ridge_cfg = split_cfg(cfg)
                try:
                    start = time.time()
                    model = build_model(svd_cfg, ridge_cfg)
                    model.fit(X_train, y_train)
                    fit_time = time.time() - start
                    train_rmse = calc_rmse(y_tr_eval, model.predict(X_tr_eval))
                    val_rmse = calc_rmse(y_val_tune, model.predict(X_val_tune))
                except Exception as e:
                    print(f"  [{param_name:<20} | val={str(val):<6}] SKIPPED: {e}")
                    continue

                used = {'svd': {**SVD_BASELINE, **svd_cfg}, 'ridge': {**RIDGE_BASELINE, **ridge_cfg}}
                log_tune_history(HISTORY_CSV, f'Stage2:{param_name}', label, train_rmse, val_rmse, fit_time, used)

                raw_vals.append(val)
                train_rmses.append(train_rmse)
                val_rmses.append(val_rmse)
                stage_records.append({
                    'dataset': label,
                    param_name: val,
                    'train_rmse': train_rmse,
                    'val_rmse': val_rmse,
                    'fit_time_s': fit_time,
                })
                print(f"  [{param_name:<20} | val={str(val):<6}] | Train RMSE {train_rmse:.4f} | Val RMSE {val_rmse:.4f} | Time {fit_time:5.2f}s")

                if val_rmse < stage_best_val:
                    stage_best_val = val_rmse
                    stage_best_param = val

            best_cfg[param_name] = stage_best_param
            if val_rmses:
                save_stage2_plot(raw_vals, train_rmses, val_rmses, param_name, label)
                print(f"  >> Best {param_name}={stage_best_param} | Val RMSE={stage_best_val:.4f}")
                print_leaderboard(f"STAGE 2 LEADERBOARD: {param_name} (VALIDATION ONLY)", stage_records, sort_by='val_rmse')

        save_learning_curve(best_cfg, X_train, y_train, X_val_tune, y_val_tune, label)
        print(f"\nBest SVD config (locked): {best_cfg}")
        del splits, meta, X_train, y_train, X_val, y_val
        gc.collect()

    # Final evaluation of locked best_cfg on BOTH datasets across train, val, and test (all 15 metrics, 6 rows)
    svd_cfg, ridge_cfg = split_cfg(best_cfg)
    full_used = {'svd': {**SVD_BASELINE, **svd_cfg}, 'ridge': {**RIDGE_BASELINE, **ridge_cfg}}
    final_rows = []

    for ds_label, ds_loader in DATASETS:
        print(f"\n--- Final Locked Evaluation (Train/Val/Test): {ds_label} ---")
        df = ds_loader()
        splits, meta = get_splits(df)
        del df
        gc.collect()

        X_train, y_train = splits['train']
        best_model = build_model(svd_cfg, ridge_cfg)
        tracemalloc.start()
        try:
            start = time.time()
            best_model.fit(X_train, y_train)
            train_time = time.time() - start
            _, peak_mem = tracemalloc.get_traced_memory()
        finally:
            if tracemalloc.is_tracing():
                tracemalloc.stop()

        rows = []
        for split_name in ('train', 'val', 'test'):
            if split_name not in splits:
                continue
            X_s, y_s = splits[split_name]
            res = evaluate(split_name, best_model, X_s, y_s, meta[split_name])
            res.update(model=ds_label, train_time_s=train_time, train_mem_mb=peak_mem / 1e6)
            rows.append(res)

        append_via_save_results(TUNED_RESULTS_PATH, rows, full_used)
        final_rows.extend(rows)
        del best_model, splits, meta
        gc.collect()

    clean_tuned_csv(TUNED_RESULTS_PATH)
    print_leaderboard("FINAL SVD EVALUATION SUMMARY (ALL SPLITS)", final_rows)
    print(f"\nSaved SVD to '{TUNED_RESULTS_PATH}'")


if __name__ == "__main__":
    tune_svd()