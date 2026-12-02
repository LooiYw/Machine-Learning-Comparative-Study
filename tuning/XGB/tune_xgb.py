import datetime
import json
import os
import time
import tracemalloc
import matplotlib
matplotlib.use('Agg')
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

import utils
from preprocessing import load_ratings_scaled

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, 'plot')
HISTORY_FILE = os.path.join(BASE_DIR, 'xgb_tune_history.csv')
os.makedirs(PLOTS_DIR, exist_ok=True)

utils.RESULTS_FILE = os.path.join('results', 'tuned_model_evaluation_results.csv')

# Baseline parameters (Official XGBoost defaults; Chen & Guestrin, 2016)
BASELINE_PARAMS = {
    'n_estimators': 100,
    'learning_rate': 0.3,
    'max_depth': 6,
    'subsample': 1.0,
    'colsample_bytree': 1.0,
    'tree_method': 'hist',
    'n_jobs': -1,
    'random_state': 42,
}


def rmse_score(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, np.clip(y_pred, 1, 5))))


def _take_rows(data, idx):
    return data.iloc[idx] if hasattr(data, 'iloc') else data[idx]


def configure_hardware(base_params, X_sample, y_sample):
    """Enable NVIDIA CUDA GPU if available; otherwise fall back cleanly to CPU."""
    params = base_params.copy()
    try:
        probe = XGBRegressor(n_estimators=2, tree_method='hist', device='cuda')
        probe.fit(X_sample, y_sample, verbose=False)
        params['tree_method'] = 'hist'
        params['device'] = 'cuda'
        params.pop('n_jobs', None)
        print("[Hardware] Using NVIDIA GPU (tree_method='hist', device='cuda')")
    except Exception:
        try:
            probe = XGBRegressor(n_estimators=2, tree_method='gpu_hist')
            probe.fit(X_sample, y_sample, verbose=False)
            params['tree_method'] = 'gpu_hist'
            params.pop('n_jobs', None)
            print("[Hardware] Using NVIDIA GPU (tree_method='gpu_hist')")
        except Exception as e:
            print(f"[Hardware] GPU unavailable ({e}); using CPU (tree_method='hist', n_jobs=-1)")
    return params


def save_history(rows):
    df_hist = pd.DataFrame(rows)
    if os.path.exists(HISTORY_FILE):
        try:
            existing_cols = pd.read_csv(HISTORY_FILE, nrows=0).columns.tolist()
            if existing_cols != df_hist.columns.tolist():
                backup = HISTORY_FILE.replace('.csv', '_optuna_backup.csv')
                os.replace(HISTORY_FILE, backup)
                print(f"  [Info] Backed up old CSV format to {backup}")
        except Exception:
            pass
    write_header = not os.path.exists(HISTORY_FILE)
    df_hist.to_csv(HISTORY_FILE, mode='a', header=write_header, index=False)


def remove_previous_model_rows(results_path, model_name="XGB_scaled"):
    """Remove any older rows for XGB_scaled so the final results CSV stays clean."""
    if os.path.exists(results_path):
        try:
            existing = pd.read_csv(results_path)
            if 'model' in existing.columns and (existing['model'] == model_name).any():
                existing = existing[existing['model'] != model_name]
                existing.to_csv(results_path, index=False)
                print(f"  [Info] Cleared previous '{model_name}' rows from {results_path}")
        except Exception:
            pass


def _draw_stage_panel(ax, stage_num, param_name, values, tr_list, va_list, best_idx):
    labels = [
        f"{v:.3f}".rstrip('0').rstrip('.') if isinstance(v, float) and not v.is_integer() else str(v)
        for v in values
    ]
    x_pos = np.arange(len(values))
    best_lbl = labels[best_idx]

    ax.plot(x_pos, tr_list, marker='o', color='#1f77b4', label='Train RMSE')
    ax.plot(x_pos, va_list, marker='s', color='#ff7f0e', label='Validation RMSE')
    ax.axvline(best_idx, color='red', linestyle='--', label=f'Best={best_lbl}')
    ax.scatter([best_idx], [va_list[best_idx]], marker='*', s=180, color='red', zorder=5)

    for xi, yv in zip(x_pos, va_list):
        ax.annotate(
            f"{yv:.4f}",
            (xi, yv),
            textcoords="offset points",
            xytext=(0, 7),
            ha='center',
            fontsize=8,
            color='darkorange',
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.margins(y=0.18)
    ax.set_title(f'Stage {stage_num}: {param_name} (Best={best_lbl})')
    ax.set_xlabel(param_name)
    ax.set_ylabel('RMSE')
    ax.legend(fontsize=8.5)
    ax.grid(True, linestyle='--', alpha=0.6)


def plot_single_stage(stage_num, param_name, values, tr_list, va_list, best_idx):
    fig, ax = plt.subplots(figsize=(8.5, 5))
    _draw_stage_panel(ax, stage_num, param_name, values, tr_list, va_list, best_idx)
    plt.tight_layout()
    out_path = os.path.join(PLOTS_DIR, f'xgb_stage{stage_num}_{param_name}.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_combined_stages(stage_results):
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
    for ax, res in zip(axes.flat, stage_results):
        _draw_stage_panel(
            ax,
            res['stage'],
            res['param'],
            res['values'],
            res['train_rmses'],
            res['val_rmses'],
            res['best_idx'],
        )

    fig.suptitle('XGBoost: Stage-by-Stage Sequential Hyperparameter Tuning', fontsize=14, y=1.01)
    plt.tight_layout()
    out_path = os.path.join(PLOTS_DIR, 'xgb_sequential_tuning.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved combined XGB sequential plot to {out_path}")


def plot_stage6_lr_trees_bar(stage6_res, patience):
    """Blue bar chart showing both learning_rate and optimal n_estimators (Trees) from Stage 6."""
    lrs = stage6_res['values']
    trees = stage6_res['trees']
    val_rmses = stage6_res['val_rmses']
    best_idx = stage6_res['best_idx']

    labels = [f"{v:.3f}".rstrip('0').rstrip('.') for v in lrs]
    x_pos = np.arange(len(lrs))

    bar_colors = ['#1f77b4' if i == best_idx else '#89b4dc' for i in range(len(lrs))]
    edge_colors = ['#08306b' if i == best_idx else '#2b5c8f' for i in range(len(lrs))]
    line_widths = [1.8 if i == best_idx else 1.0 for i in range(len(lrs))]

    fig, ax1 = plt.subplots(figsize=(9.5, 5.5))
    bars = ax1.bar(
        x_pos, trees, width=0.55,
        color=bar_colors, edgecolor=edge_colors, linewidth=line_widths, alpha=0.92
    )

    for i, (bar, t_cnt) in enumerate(zip(bars, trees)):
        tag = f"{t_cnt}\n(Selected)" if i == best_idx else f"{t_cnt}"
        ax1.annotate(
            tag,
            (bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
            textcoords="offset points",
            xytext=(0, 6),
            ha='center',
            va='bottom',
            fontsize=8.5,
            fontweight='bold' if i == best_idx else 'normal',
            color='#08306b' if i == best_idx else '#1f3b5c',
        )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel('learning_rate')
    ax1.set_ylabel('Optimal n_estimators (Trees)', color='#1f3b5c')
    ax1.set_ylim(0, max(trees) * 1.25)
    ax1.grid(True, axis='y', linestyle='--', alpha=0.5)

    ax2 = ax1.twinx()
    line = ax2.plot(
        x_pos, val_rmses, color='#ff7f0e', marker='o', linewidth=2.2,
        markersize=7, label='Validation RMSE', zorder=5
    )
    ax2.scatter(
        [best_idx], [val_rmses[best_idx]],
        marker='*', s=240, color='gold', edgecolor='black', zorder=7
    )

    for xi, yv in zip(x_pos, val_rmses):
        ax2.annotate(
            f"{yv:.4f}",
            (xi, yv),
            textcoords="offset points",
            xytext=(0, 11),
            ha='center',
            fontsize=8,
            fontweight='bold',
            color='#cc5500',
            bbox=dict(
                boxstyle='round,pad=0.2',
                facecolor='white',
                edgecolor='#ff7f0e',
                alpha=0.94,
                lw=0.8,
            ),
            zorder=8,
        )

    v_min, v_max = min(val_rmses), max(val_rmses)
    v_pad = max((v_max - v_min) * 0.45, 0.002)
    ax2.set_ylabel('Validation RMSE', color='#cc5500')
    ax2.set_ylim(v_min - v_pad * 0.65, v_max + v_pad * 1.45)

    legend_handles = [
        Patch(facecolor='#89b4dc', edgecolor='#2b5c8f', alpha=0.92, label='Optimal Trees (Other lr)'),
        Patch(facecolor='#1f77b4', edgecolor='#08306b', linewidth=1.8, alpha=0.92,
              label=f'Selected Best (lr={labels[best_idx]}, Trees={trees[best_idx]})'),
        line[0],
    ]
    ax1.legend(handles=legend_handles, loc='upper right', fontsize=8.5)

    plt.title(f'XGBoost Stage 6: learning_rate vs. Optimal Trees (patience={patience})')
    plt.tight_layout()
    out_path = os.path.join(PLOTS_DIR, 'xgb_stage6_lr_vs_trees.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved Stage 6 learning_rate vs. trees bar chart to {out_path}")


def plot_early_stopping_curve(best_params, X_train, y_train, X_val, y_val, best_tree=None):
    """Draw the full Train vs. Val RMSE curve up to n_estimators (5000) while marking the early-stop optimum."""
    print(f"\n--- Generating Full n_estimators Curve (1 to {best_params['n_estimators']} trees) ---")

    plot_params = {k: v for k, v in best_params.items() if k != 'early_stopping_rounds'}
    patience = best_params.get('early_stopping_rounds', 100)

    model = XGBRegressor(**plot_params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=False,
    )

    evals = model.evals_result()
    train_rmse = evals['validation_0']['rmse']
    val_rmse = evals['validation_1']['rmse']
    max_trees = len(val_rmse)
    trees = np.arange(1, max_trees + 1)

    if best_tree is None:
        best_idx = 0
        best_score = val_rmse[0]
        no_improve = 0
        stop_tree = max_trees
        for i in range(1, max_trees):
            if val_rmse[i] < best_score:
                best_score = val_rmse[i]
                best_idx = i
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    stop_tree = i + 1
                    break
        best_tree = best_idx + 1
    else:
        stop_tree = min(best_tree + patience, max_trees)

    best_val = val_rmse[best_tree - 1]

    plt.figure(figsize=(9, 5))
    plt.plot(trees, train_rmse, color='#1f77b4', linewidth=1.8, label='Train RMSE')
    plt.plot(trees, val_rmse, color='#ff7f0e', linewidth=1.8, label='Validation RMSE')
    plt.axvline(best_tree, color='red', linestyle='--', label=f'Best n_estimators={best_tree}')

    if stop_tree < max_trees:
        plt.axvline(stop_tree, color='gray', linestyle=':', label=f'Early Stop Triggered={stop_tree}')
        plt.axvspan(stop_tree, max_trees, color='gray', alpha=0.12, label='Post-Early-Stop Region (Skipped)')

    plt.scatter([best_tree], [best_val], marker='*', s=180, color='red', zorder=5)

    x_offset = -105 if best_tree > max_trees * 0.65 else 25
    plt.annotate(
        f"Best={best_tree}\n(Val={best_val:.4f})",
        (best_tree, best_val),
        textcoords="offset points",
        xytext=(x_offset, 22),
        fontsize=8.5,
        color='red',
        arrowprops=dict(arrowstyle='->', color='red', lw=1),
    )

    lr = best_params['learning_rate']
    plt.xlim(0, max_trees)
    plt.title(f'XGBoost: RMSE vs. n_estimators (Full Curve to {max_trees}, lr={lr}, patience={patience})')
    plt.xlabel('n_estimators (Number of Boosting Trees)')
    plt.ylabel('RMSE')
    plt.legend(loc='upper right', fontsize=8.5)
    plt.grid(True, linestyle='--', alpha=0.6)

    out_path = os.path.join(PLOTS_DIR, 'xgb_n_estimators_early_stopping.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved full curve to {out_path} | Best Trees={best_tree} | Early Stop={stop_tree} | Plotted to={max_trees}")


def plot_learning_curve(best_params, X_train, y_train, X_val, y_val,
                        final_train_rmse, final_val_rmse):
    print("\n--- Generating Learning Curve (RMSE vs. Training Set Size) ---")
    n_total = len(y_train)
    rng = np.random.RandomState(42)
    shuffled_idx = rng.permutation(n_total)

    sizes, tr_list, va_list = [], [], []
    for frac in [0.2, 0.4, 0.6, 0.8, 1.0]:
        if frac == 1.0:
            n_sub = n_total
            t_r, v_r = final_train_rmse, final_val_rmse
        else:
            n_sub = int(round(n_total * frac))
            sub_idx = shuffled_idx[:n_sub]
            X_sub = _take_rows(X_train, sub_idx)
            y_sub = _take_rows(y_train, sub_idx)

            m = XGBRegressor(**best_params)
            m.fit(X_sub, y_sub, eval_set=[(X_val, y_val)], verbose=False)
            t_r = rmse_score(y_sub, m.predict(X_sub))
            v_r = rmse_score(y_val, m.predict(X_val))

        sizes.append(n_sub)
        tr_list.append(t_r)
        va_list.append(v_r)
        print(f"  Size={n_sub:<7} ({int(frac * 100):>3}%) | Train={t_r:.4f} | Val={v_r:.4f}")

    plt.figure(figsize=(8.5, 5))
    plt.plot(sizes, tr_list, marker='o', color='#1f77b4', label='Train RMSE')
    plt.plot(sizes, va_list, marker='s', color='#ff7f0e', label='Validation RMSE')
    plt.title('XGBoost: Learning Curve')
    plt.xlabel('Training Set Size')
    plt.ylabel('RMSE')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig(os.path.join(PLOTS_DIR, 'xgb_learning_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()


def tune_xgb():
    df = load_ratings_scaled()
    splits, meta = utils.get_splits(df)

    X_train, y_train = splits['train']
    X_val, y_val = splits['val']

    run_time = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    history_rows = []
    stage_results = []
    cache = {}
    current_params = configure_hardware(BASELINE_PARAMS, X_train[:200], y_train[:200])

    def eval_params(params):
        key = tuple(sorted((k, str(v)) for k, v in params.items()))
        if key in cache:
            return cache[key]
        m = XGBRegressor(**params)
        if 'early_stopping_rounds' in params:
            m.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            best_trees = int(getattr(m, 'best_iteration', params['n_estimators'] - 1)) + 1
        else:
            m.fit(X_train, y_train, verbose=False)
            best_trees = int(params['n_estimators'])
        t_r = rmse_score(y_train, m.predict(X_train))
        v_r = rmse_score(y_val, m.predict(X_val))
        cache[key] = (t_r, v_r, best_trees)
        return t_r, v_r, best_trees

    def run_stage(stage_num, param_name, candidates):
        print(f"\n--- XGB Stage {stage_num}: Tuning {param_name} ---")
        tr_list, va_list, tree_list = [], [], []
        for val in candidates:
            test_p = {**current_params, param_name: val}
            t_r, v_r, n_trees = eval_params(test_p)
            tr_list.append(t_r)
            va_list.append(v_r)
            tree_list.append(n_trees)
            print(f"  {param_name}={str(val):<6} | Trees={n_trees:<4} | Train={t_r:.4f} | Val={v_r:.4f}")

            snapshot = {**test_p, 'best_iteration_trees': n_trees}
            history_rows.append({
                'Timestamp': run_time,
                'Stage': stage_num,
                'Parameter': param_name,
                'Value': val,
                'Train RMSE': round(t_r, 4),
                'Val RMSE': round(v_r, 4),
                'Params Snapshot': json.dumps(snapshot, default=str),
            })

        # Select lowest 4-decimal Val RMSE; break ties by fewest trees (parsimony / efficiency)
        best_idx = min(
            range(len(va_list)),
            key=lambda i: (round(va_list[i], 4), tree_list[i], i),
        )
        best_val = candidates[best_idx]
        current_params[param_name] = best_val
        print(
            f"  >> Locked {param_name}={best_val} "
            f"(Trees={tree_list[best_idx]}, Val RMSE={va_list[best_idx]:.4f})"
        )

        plot_single_stage(stage_num, param_name, candidates, tr_list, va_list, best_idx)
        res_dict = {
            'stage': stage_num,
            'param': param_name,
            'values': candidates,
            'train_rmses': tr_list,
            'val_rmses': va_list,
            'trees': tree_list,
            'best_idx': best_idx,
        }
        stage_results.append(res_dict)
        return res_dict

    print("=== Sequential Hyperparameter Tuning: XGBoost (XGB) ===")
    print(f"Starting Baseline Params: {current_params}")
    base_tr, base_va, _ = eval_params(current_params)
    print(f"  [Baseline] Train={base_tr:.4f} | Val={base_va:.4f}")

    # Stages 1-5: Strictly start from BASELINE_PARAMS (n_estimators=100, learning_rate=0.3)
    run_stage(1, 'max_depth', [4, 6, 8, 10, 12, 14])
    run_stage(2, 'min_child_weight', [1, 3, 5, 10, 20, 50])
    run_stage(3, 'colsample_bytree', [0.3, 0.45, 0.6, 0.8, 1.0])
    run_stage(4, 'subsample', [0.6, 0.7, 0.8, 0.9, 1.0])
    run_stage(5, 'reg_lambda', [0.1, 1.0, 3.0, 10.0, 30.0])

    # Stage 6: Unlock n_estimators up to 5000 with early stopping (patience=100)
    current_params['n_estimators'] = 5000
    current_params['early_stopping_rounds'] = 100
    current_params['eval_metric'] = 'rmse'
    stage6_res = run_stage(6, 'learning_rate', [0.02, 0.03, 0.05, 0.1, 0.2, 0.3])

    save_history(history_rows)
    plot_combined_stages(stage_results)
    plot_stage6_lr_trees_bar(stage6_res, patience=current_params['early_stopping_rounds'])

    best_params = current_params.copy()
    print(f"\nSaved tuning history to {HISTORY_FILE}")

    # Final fit (timed cleanly with val-only eval_set and early stopping active)
    final_model = XGBRegressor(**best_params)
    tracemalloc.start()
    t0 = time.time()
    final_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    train_time = time.time() - t0
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    train_mem_mb = peak_mem / 1e6

    best_trees = int(getattr(final_model, 'best_iteration', best_params['n_estimators'] - 1)) + 1
    logged_best_params = {**best_params, 'optimal_n_estimators': best_trees}
    print(f"Final Best XGB Params (Optimal Trees={best_trees}): {logged_best_params}")

    # Automatically generate the full 1..5000 curve showing the early-stopping point
    plot_early_stopping_curve(best_params, X_train, y_train, X_val, y_val, best_tree=best_trees)

    final_train_rmse = rmse_score(y_train, final_model.predict(X_train))
    final_val_rmse = rmse_score(y_val, final_model.predict(X_val))
    plot_learning_curve(best_params, X_train, y_train, X_val, y_val,
                        final_train_rmse, final_val_rmse)

    rows = []
    for split_name, (X, y) in [('train', (X_train, y_train)), ('val', (X_val, y_val))]:
        res = utils.evaluate(split_name, final_model, X, y, meta[split_name])
        res['model'] = "XGB_scaled"
        res['train_time_s'] = train_time
        res['train_mem_mb'] = train_mem_mb
        rows.append(res)

    remove_previous_model_rows(utils.RESULTS_FILE, model_name="XGB_scaled")
    utils.save_results(rows, logged_best_params)
    print(f"Saved tuned XGB results to {utils.RESULTS_FILE}")


if __name__ == "__main__":
    tune_xgb()