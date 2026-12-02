import csv
import datetime
import gc
import itertools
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
from models.svm import build_model, DATASETS, BASELINE_PARAMS

HISTORY_CSV = os.path.join(MODEL_DIR, 'svm_tune_history.csv')
RESULTS_DIR = os.path.join(ROOT_DIR, 'results')
TUNED_RESULTS_PATH = os.path.join(RESULTS_DIR, 'tuned_model_evaluation_results.csv')

# Stage 1: 2D Grid over C and loss (finer step around 1e-3)
STAGE1_C = [1e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 0.1, 1.0, 10.0]
STAGE1_LOSS = ['squared_epsilon_insensitive', 'epsilon_insensitive']

# Stage 2: Sequential refinement (expanded front boundaries, fit_intercept before intercept_scaling)
STAGE2_SWEEPS = [
    ('epsilon', [0.0, 0.05, 0.1, 0.25, 0.5]),
    ('tol', [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1]),
    ('fit_intercept', [True, False]),
    ('intercept_scaling', [0.1, 0.5, 1.0, 2.5, 5.0, 10.0]),
    ('max_iter', [5, 10, 25, 50, 100, 500, 1000]),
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


# Merge BASELINE_PARAMS first so loss is never None when setting dual
def make_cfg(base_cfg, updates):
    cfg = {**BASELINE_PARAMS, **base_cfg, **updates}
    cfg['dual'] = (cfg['loss'] == 'epsilon_insensitive')
    return cfg


# Add a timestamped divider row to separate new runs in the CSV
def mark_new_run(target_path, run_tag):
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    if not os.path.exists(target_path) or os.path.getsize(target_path) == 0:
        return
    with open(target_path, 'r', encoding='utf-8', newline='') as f:
        header = next(csv.reader(f), None)
    if not header:
        return
    ts = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    divider = [f"##### NEW RUN {ts} | {run_tag} #####"] + [""] * (len(header) - 1)
    with open(target_path, 'a', encoding='utf-8', newline='') as f:
        csv.writer(f).writerow(divider)


# Append evaluation metrics to a target CSV using utils.save_results
def append_via_save_results(target_path, rows, full_params):
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    orig_file = utils.RESULTS_FILE
    utils.RESULTS_FILE = target_path
    try:
        save_results(rows, full_params)
    finally:
        utils.RESULTS_FILE = orig_file


# Remove any divider rows and keep only the latest rows per model/dataset/split
def clean_tuned_csv(target_path):
    if not os.path.exists(target_path) or os.path.getsize(target_path) == 0:
        return
    df = pd.read_csv(target_path)
    df = df[~df['Algorithm'].astype(str).str.startswith('#####')]
    df = df.drop_duplicates(subset=['Algorithm', 'Dataset', 'Split'], keep='last')
    df.to_csv(target_path, index=False)


# Plot Stage 1 multi-line validation RMSE sensitivity chart
def save_svm_2d_sensitivity(grid_records, label):
    losses = sorted({r['loss'] for r in grid_records})
    fig, ax = plt.subplots(figsize=(8.8, 4.9))
    best_overall = min(grid_records, key=lambda r: r['val_rmse'])
    all_vals = []

    for loss_fn in losses:
        pts = sorted([(r['C'], r['val_rmse']) for r in grid_records if r['loss'] == loss_fn])
        cs = [p[0] for p in pts]
        rmses = [p[1] for p in pts]
        all_vals.extend(rmses)

        min_idx = int(np.argmin(rmses))
        line, = ax.plot(cs, rmses, marker='o', linewidth=1.8,
                        label=f'{loss_fn} (C={cs[min_idx]:g}, best={rmses[min_idx]:.4f})')
        ax.plot(cs[min_idx], rmses[min_idx], marker='*', linestyle='None', markersize=13,
                color=line.get_color(), markeredgecolor='black', markeredgewidth=0.8, zorder=5)

    ymin, ymax = min(all_vals), max(all_vals)
    span = max(ymax - ymin, 0.002)
    ax.set_xscale('log')
    ax.set_ylim(ymin - span * 0.35, ymax + span * 0.28)
    ax.set_xlabel('Regularization Parameter C (log scale)')
    ax.set_ylabel('Validation RMSE (lower is better)')
    ax.set_title(f'LinearSVR Sensitivity: Loss Function vs C ({label})\nStars indicate optimal C per loss function')
    ax.legend(fontsize=8.2, loc='upper right', framealpha=0.92)
    ax.grid(True, linestyle='--', alpha=0.6)

    ax.annotate(
        f"Best: {best_overall['loss']}\nC={best_overall['C']:g}, RMSE={best_overall['val_rmse']:.4f}",
        xy=(best_overall['C'], best_overall['val_rmse']),
        xytext=(24, -28),
        textcoords='offset points',
        fontsize=8.3,
        fontweight='bold',
        ha='left',
        va='top',
        bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='red', lw=1.2, alpha=0.95),
        arrowprops=dict(arrowstyle='->', color='red', lw=1.1, connectionstyle='arc3,rad=0.15'),
        zorder=6,
    )

    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "svm_2d_sensitivity.png"), dpi=150)
    plt.close(fig)


# Plot Stage 2 train vs. validation RMSE (grouped bars for categorical, two lines for numeric)
def save_stage2_plot(raw_vals, train_rmses, val_rmses, param_name, label):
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
        use_log = len(nums) >= 3 and min(nums) > 0 and (max(nums) / min(nums)) >= 100
        ax.plot(nums, train_rmses, marker='o', linewidth=1.8, color='#4C72B0', label='Train RMSE')
        ax.plot(nums, val_rmses, marker='s', linewidth=1.8, color='#DD8452', label='Validation RMSE')
        ax.plot(nums[best_idx], val_rmses[best_idx], marker='*', linestyle='None', markersize=14,
                color='#D62728', markeredgecolor='black', zorder=5,
                label=f'Best Val={raw_vals[best_idx]} ({val_rmses[best_idx]:.4f})')
        if use_log:
            ax.set_xscale('log')
        for xv, tr_v, val_v in zip(nums, train_rmses, val_rmses):
            ax.annotate(f'{val_v:.4f}', (xv, val_v), textcoords='offset points', xytext=(0, 7), ha='center', fontsize=7.6)
            ax.annotate(f'{tr_v:.4f}', (xv, tr_v), textcoords='offset points', xytext=(0, -13), ha='center', fontsize=7.6)
        ax.grid(True, linestyle='--', alpha=0.6)

    ax.set_ylim(max(0.0, ymin - pad), ymax + pad)
    ax.set_xlabel(param_name)
    ax.set_ylabel('RMSE (lower is better)')
    ax.set_title(f'LinearSVR: {param_name} Tuning ({label})')
    ax.legend(loc='best', fontsize=8.5, framealpha=0.92)
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, f"svm_{param_name}.png"), dpi=150)
    plt.close(fig)


# Plot train vs. validation RMSE across increasing training sizes
def save_learning_curve(best_cfg, X_train, y_train, X_val_tune, y_val_tune, label):
    sizes, train_curve, val_curve = [], [], []
    for frac in (0.2, 0.4, 0.6, 0.8, 1.0):
        X_part, y_part, _ = sample_rows(X_train, y_train, None, max(int(len(y_train) * frac), 100))
        model = build_model(best_cfg)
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
    ax.set_title(f'LinearSVR: Learning Curve ({label})')
    ax.legend(loc='best', fontsize=8.5, framealpha=0.92)
    ax.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "svm_learning.png"), dpi=150)
    plt.close(fig)


# Run staged tuning, save plots, and log final train/val evaluation
def tune_svm():
    for label, loader in DATASETS:
        if "SCALED" not in label.upper():
            continue

        print(f"\n=== TUNING {label} (2D GRID + SEQUENTIAL REFINEMENT) ===")
        mark_new_run(HISTORY_CSV, f"SVM Staged | {label}")

        df = loader()
        splits, meta = get_splits(df)
        del df
        gc.collect()

        X_train, y_train = splits['train']
        X_val, y_val = splits['val']

        X_val_tune, y_val_tune, meta_val_tune = sample_rows(X_val, y_val, meta['val'], 50000)
        X_tr_eval, y_tr_eval, meta_tr_eval = sample_rows(X_train, y_train, meta['train'], 20000)

        # Stage 1: 2D Grid over (C, loss)
        print("\n--- Stage 1: 2D Grid (C x loss) ---")
        grid_records = []
        best_val = float('inf')
        best_cfg = dict(BASELINE_PARAMS)

        for loss_fn, c_val in itertools.product(STAGE1_LOSS, STAGE1_C):
            cfg = make_cfg({}, {'loss': loss_fn, 'C': c_val})
            try:
                model = build_model(cfg)
                start = time.time()
                model.fit(X_train, y_train)
                fit_time = time.time() - start
                tr_res = evaluate('train', model, X_tr_eval, y_tr_eval, meta_tr_eval)
                val_res = evaluate('val', model, X_val_tune, y_val_tune, meta_val_tune)
            except Exception as e:
                print(f"  loss={loss_fn}, C={c_val} SKIPPED: {e}")
                continue

            train_rmse = tr_res.get('RMSE', tr_res.get('rmse'))
            val_rmse = val_res.get('RMSE', val_res.get('rmse'))

            for res in (tr_res, val_res):
                res.update(model=label, train_time_s=fit_time, train_mem_mb=float('nan'))
            append_via_save_results(HISTORY_CSV, [tr_res, val_res], cfg)

            grid_records.append({'loss': loss_fn, 'C': c_val, 'train_rmse': train_rmse, 'val_rmse': val_rmse})
            print(f"  loss={loss_fn}, C={c_val} -> Train: {train_rmse:.4f} | Val: {val_rmse:.4f}")

            if val_rmse < best_val:
                best_val = val_rmse
                best_cfg = dict(cfg)

        if grid_records:
            save_svm_2d_sensitivity(grid_records, label)
        print(f"Stage 1 Best: loss={best_cfg['loss']}, C={best_cfg['C']} (Val RMSE={best_val:.4f})")

        # Stage 2: Sequential refinement
        for param_name, values in STAGE2_SWEEPS:
            if param_name == 'intercept_scaling' and not best_cfg.get('fit_intercept', True):
                print("\n--- Skipping intercept_scaling (fit_intercept=False) ---")
                continue

            print(f"\n--- Stage 2: Tuning {param_name} ---")
            raw_vals, train_rmses, val_rmses = [], [], []
            stage_best_val = float('inf')
            stage_best_param = best_cfg.get(param_name, values[0])

            for val in values:
                cfg = make_cfg(best_cfg, {param_name: val})
                try:
                    model = build_model(cfg)
                    start = time.time()
                    model.fit(X_train, y_train)
                    fit_time = time.time() - start
                    tr_res = evaluate('train', model, X_tr_eval, y_tr_eval, meta_tr_eval)
                    val_res = evaluate('val', model, X_val_tune, y_val_tune, meta_val_tune)
                except Exception as e:
                    print(f"  {param_name}={val} SKIPPED: {e}")
                    continue

                train_rmse = tr_res.get('RMSE', tr_res.get('rmse'))
                val_rmse = val_res.get('RMSE', val_res.get('rmse'))
                for res in (tr_res, val_res):
                    res.update(model=label, train_time_s=fit_time, train_mem_mb=float('nan'))
                append_via_save_results(HISTORY_CSV, [tr_res, val_res], cfg)

                raw_vals.append(val)
                train_rmses.append(train_rmse)
                val_rmses.append(val_rmse)
                print(f"  {param_name}={val} -> Train: {train_rmse:.4f} | Val: {val_rmse:.4f}")

                if val_rmse < stage_best_val:
                    stage_best_val = val_rmse
                    stage_best_param = val

            best_cfg = make_cfg(best_cfg, {param_name: stage_best_param})
            if val_rmses:
                save_stage2_plot(raw_vals, train_rmses, val_rmses, param_name, label)

        save_learning_curve(best_cfg, X_train, y_train, X_val_tune, y_val_tune, label)
        print(f"\nBest SVM config: {best_cfg}")

        # Final fit on full train, evaluate on train and val only (test untouched)
        best_model = build_model(best_cfg)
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
        for split_name in ('train', 'val'):
            X_s, y_s = splits[split_name]
            res = evaluate(split_name, best_model, X_s, y_s, meta[split_name])
            res.update(model=label, train_time_s=train_time, train_mem_mb=peak_mem / 1e6)
            rows.append(res)

        append_via_save_results(TUNED_RESULTS_PATH, rows, best_cfg)
        clean_tuned_csv(TUNED_RESULTS_PATH)
        print(f"Appended final train/val results to {TUNED_RESULTS_PATH}")
        gc.collect()


if __name__ == "__main__":
    tune_svm()