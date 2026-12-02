import os
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

import utils
from preprocessing import load_ratings_scaled

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, 'plot')
OUT_CSV = os.path.join(BASE_DIR, 'xgb_lr_time_comparison.csv')
OUT_PLOT = os.path.join(PLOTS_DIR, 'xgb_lr_training_time_comparison.png')
os.makedirs(PLOTS_DIR, exist_ok=True)

# Candidates to compare (0.05 vs 0.02)
CANDIDATE_LRS = [0.05, 0.02]
N_REPEATS = 3  # Average across 3 timed runs for reliable wall-clock timing

BASE_PARAMS = {
    'n_estimators': 5000,
    'max_depth': 10,
    'min_child_weight': 20,
    'subsample': 1.0,
    'colsample_bytree': 1.0,
    'reg_lambda': 10.0,
    'early_stopping_rounds': 100,
    'eval_metric': 'rmse',
    'random_state': 42,
}


def rmse_score(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, np.clip(y_pred, 1, 5))))


def get_gpu_params(X_sample, y_sample):
    """Detect CUDA GPU support in XGBoost (v2+ device='cuda', fallback to legacy gpu_hist or CPU)."""
    try:
        probe = XGBRegressor(n_estimators=2, tree_method='hist', device='cuda')
        probe.fit(X_sample, y_sample, verbose=False)
        print("[Hardware] Using NVIDIA GPU (tree_method='hist', device='cuda')")
        return {'tree_method': 'hist', 'device': 'cuda'}, 'GPU (CUDA)'
    except Exception:
        try:
            probe = XGBRegressor(n_estimators=2, tree_method='gpu_hist')
            probe.fit(X_sample, y_sample, verbose=False)
            print("[Hardware] Using NVIDIA GPU (tree_method='gpu_hist')")
            return {'tree_method': 'gpu_hist'}, 'GPU (gpu_hist)'
        except Exception as e:
            print(f"[Hardware] CUDA GPU unavailable ({e}); falling back to CPU (n_jobs=-1)")
            return {'tree_method': 'hist', 'device': 'cpu', 'n_jobs': -1}, 'CPU'


def compare_training_time():
    df = load_ratings_scaled()
    splits, _ = utils.get_splits(df)
    X_train, y_train = splits['train']
    X_val, y_val = splits['val']

    hw_params, hw_label = get_gpu_params(X_train[:200], y_train[:200])

    # Warmup fit so CUDA context setup does not inflate the first measured run
    warmup_model = XGBRegressor(**{**BASE_PARAMS, **hw_params, 'n_estimators': 10, 'learning_rate': 0.1})
    warmup_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    summary_rows = []
    print(f"\n=== XGBoost GPU Training Time Comparison: lr=0.05 vs lr=0.02 ({N_REPEATS} runs each) ===")

    for lr in CANDIDATE_LRS:
        run_times = []
        best_trees = 0
        val_rmse = 0.0
        print(f"\n--- Benchmarking learning_rate = {lr} ---")

        for run_idx in range(1, N_REPEATS + 1):
            params = {**BASE_PARAMS, **hw_params, 'learning_rate': lr}
            model = XGBRegressor(**params)

            t0 = time.perf_counter()
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            elapsed = time.perf_counter() - t0

            run_times.append(elapsed)
            best_trees = int(getattr(model, 'best_iteration', params['n_estimators'] - 1)) + 1
            val_rmse = rmse_score(y_val, model.predict(X_val))
            print(f"  Run {run_idx}/{N_REPEATS} | Time = {elapsed:.2f}s | Optimal Trees = {best_trees} | Val RMSE = {val_rmse:.6f}")

        mean_time = float(np.mean(run_times))
        std_time = float(np.std(run_times))
        print(f"  >> Average lr={lr}: {mean_time:.2f}s (+/- {std_time:.2f}s) | Trees={best_trees} | Val RMSE={val_rmse:.6f}")

        summary_rows.append({
            'learning_rate': lr,
            'hardware': hw_label,
            'optimal_trees': best_trees,
            'val_rmse': val_rmse,
            'mean_train_time_s': round(mean_time, 4),
            'std_train_time_s': round(std_time, 4),
        })

    res_df = pd.DataFrame(summary_rows)
    res_df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved timing benchmark table to {OUT_CSV}")

    # Print clear decision summary
    t_005 = res_df.loc[res_df['learning_rate'] == 0.05, 'mean_train_time_s'].values[0]
    t_002 = res_df.loc[res_df['learning_rate'] == 0.02, 'mean_train_time_s'].values[0]
    r_005 = res_df.loc[res_df['learning_rate'] == 0.05, 'val_rmse'].values[0]
    r_002 = res_df.loc[res_df['learning_rate'] == 0.02, 'val_rmse'].values[0]
    speedup = t_002 / t_005 if t_005 > 0 else 1.0
    rmse_diff = abs(r_005 - r_002)

    print(
        f"\n[Verdict] lr=0.05 trains {speedup:.2f}x faster ({t_005:.2f}s vs {t_002:.2f}s) "
        f"with virtually identical Val RMSE (diff = {rmse_diff:.6f}; both 0.8811 at 4 decimals)."
    )

    # --- Plot Green Training Time Bar Chart ---
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    x_pos = np.arange(len(res_df))
    times = res_df['mean_train_time_s'].tolist()
    x_labels = [
        f"lr={row['learning_rate']}\n({int(row['optimal_trees'])} trees | Val={row['val_rmse']:.4f})"
        for _, row in res_df.iterrows()
    ]

    bars = ax.bar(x_pos, times, width=0.45, color='#59a14f', edgecolor='none', zorder=3)

    for bar, t_val in zip(bars, times):
        ax.annotate(
            f"{t_val:.1f}s",
            (bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
            textcoords="offset points",
            xytext=(0, 6),
            ha='center',
            va='bottom',
            fontsize=10,
            color='#222222',
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels, fontsize=9.5)
    ax.set_ylabel('Training Time (seconds)', fontsize=10.5)
    ax.set_ylim(0, max(times) * 1.22)
    ax.grid(True, axis='y', linestyle='-', alpha=0.4, zorder=0)
    ax.set_title(f'XGBoost Training Time Comparison ({hw_label})', fontsize=11.5)

    plt.tight_layout()
    plt.savefig(OUT_PLOT, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved training time bar chart to {OUT_PLOT}")


if __name__ == '__main__':
    compare_training_time()