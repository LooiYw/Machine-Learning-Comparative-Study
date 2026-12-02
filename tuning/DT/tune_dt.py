import datetime
import json
import os
import time
import tracemalloc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error
from sklearn.tree import DecisionTreeRegressor

import utils
from preprocessing import load_ratings_scaled

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, 'plot')
HISTORY_FILE = os.path.join(BASE_DIR, 'dt_tune_history.csv')
os.makedirs(PLOTS_DIR, exist_ok=True)

utils.RESULTS_FILE = os.path.join('results', 'tuned_model_evaluation_results.csv')

# Baseline parameters (Official scikit-learn defaults; Breiman et al., 1984; Pedregosa et al., 2011)
BASELINE_PARAMS = {
    'criterion': 'squared_error',
    'max_depth': None,
    'min_samples_split': 2,
    'min_samples_leaf': 1,
    'max_features': None,
    'ccp_alpha': 0.0,
    'random_state': 42,
}


def rmse_score(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, np.clip(y_pred, 1, 5))))


def _take_rows(data, idx):
    return data.iloc[idx] if hasattr(data, 'iloc') else data[idx]


def _format_val(v):
    if v is None:
        return "None"
    if isinstance(v, float):
        if v == 0.0:
            return "0"
        if abs(v) < 1e-3:
            return f"{v:.0e}".replace("e-0", "e-")
        return f"{v:.4f}".rstrip('0').rstrip('.')
    return str(v)


def save_history(rows):
    df_hist = pd.DataFrame(rows)
    if os.path.exists(HISTORY_FILE):
        try:
            existing_cols = pd.read_csv(HISTORY_FILE, nrows=0).columns.tolist()
            if existing_cols != df_hist.columns.tolist():
                backup = HISTORY_FILE.replace('.csv', '_old_backup.csv')
                os.replace(HISTORY_FILE, backup)
                print(f"  [Info] Backed up old CSV format to {backup}")
        except Exception:
            pass
    write_header = not os.path.exists(HISTORY_FILE)
    df_hist.to_csv(HISTORY_FILE, mode='a', header=write_header, index=False)


def remove_previous_model_rows(results_path, model_name="DT_scaled"):
    """Remove any older rows for DT_scaled so the final results CSV stays clean."""
    if os.path.exists(results_path):
        try:
            existing = pd.read_csv(results_path)
            if 'model' in existing.columns and (existing['model'] == model_name).any():
                existing = existing[existing['model'] != model_name]
                existing.to_csv(results_path, index=False)
                print(f"  [Info] Cleared previous '{model_name}' rows from {results_path}")
        except Exception:
            pass


def _parsimony_key(param_name, val):
    """Break 4-decimal Val RMSE ties by preferring the simpler / more regularized tree."""
    if param_name == 'max_depth':
        return float('inf') if val is None else float(val)   # shallower depth is simpler
    # Larger min_samples_leaf, min_samples_split, or ccp_alpha yields fewer leaves
    return -float(val)


def _draw_stage_panel(ax, stage_num, param_name, values, tr_list, va_list, best_idx):
    labels = [_format_val(v) for v in values]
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
    out_path = os.path.join(PLOTS_DIR, f'dt_stage{stage_num}_{param_name}.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_combined_stages(stage_results):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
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

    fig.suptitle('Decision Tree: Stage-by-Stage Sequential Hyperparameter Tuning', fontsize=14, y=1.01)
    plt.tight_layout()
    out_path = os.path.join(PLOTS_DIR, 'dt_sequential_tuning.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved combined DT sequential plot to {out_path}")


def plot_learning_curve(best_params, X_train_raw, y_train, X_val_raw, y_val,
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
            imp = SimpleImputer(strategy='mean')
            X_sub = imp.fit_transform(_take_rows(X_train_raw, sub_idx))
            y_sub = _take_rows(y_train, sub_idx)
            X_val_cur = imp.transform(X_val_raw)

            m = DecisionTreeRegressor(**best_params)
            m.fit(X_sub, y_sub)
            t_r = rmse_score(y_sub, m.predict(X_sub))
            v_r = rmse_score(y_val, m.predict(X_val_cur))

        sizes.append(n_sub)
        tr_list.append(t_r)
        va_list.append(v_r)
        print(f"  Size={n_sub:<7} ({int(frac * 100):>3}%) | Train={t_r:.4f} | Val={v_r:.4f}")

    plt.figure(figsize=(8.5, 5))
    plt.plot(sizes, tr_list, marker='o', color='#1f77b4', label='Train RMSE')
    plt.plot(sizes, va_list, marker='s', color='#ff7f0e', label='Validation RMSE')
    plt.title('Decision Tree: Learning Curve')
    plt.xlabel('Training Set Size')
    plt.ylabel('RMSE')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig(os.path.join(PLOTS_DIR, 'dt_learning_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()


def tune_dt():
    df = load_ratings_scaled()
    splits, meta = utils.get_splits(df)

    X_train_raw, y_train = splits['train']
    X_val_raw, y_val = splits['val']

    imputer = SimpleImputer(strategy='mean')
    X_train = imputer.fit_transform(X_train_raw)
    X_val = imputer.transform(X_val_raw)

    run_time = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    history_rows = []
    stage_results = []
    cache = {}
    current_params = BASELINE_PARAMS.copy()

    def eval_params(params):
        key = tuple(sorted((k, str(v)) for k, v in params.items()))
        if key in cache:
            return cache[key]
        m = DecisionTreeRegressor(**params)
        m.fit(X_train, y_train)
        t_r = rmse_score(y_train, m.predict(X_train))
        v_r = rmse_score(y_val, m.predict(X_val))
        cache[key] = (t_r, v_r)
        return t_r, v_r

    def run_stage(stage_num, param_name, candidates):
        print(f"\n--- DT Stage {stage_num}: Tuning {param_name} ---")
        tr_list, va_list = [], []
        for val in candidates:
            test_p = {**current_params, param_name: val}
            t_r, v_r = eval_params(test_p)
            tr_list.append(t_r)
            va_list.append(v_r)
            print(f"  {param_name}={_format_val(val):<7} | Train={t_r:.4f} | Val={v_r:.4f}")

            history_rows.append({
                'Timestamp': run_time,
                'Stage': stage_num,
                'Parameter': param_name,
                'Value': val,
                'Train RMSE': round(t_r, 4),
                'Val RMSE': round(v_r, 4),
                'Params Snapshot': json.dumps(test_p, default=str),
            })

        # Select lowest 4-decimal Val RMSE; break ties by simpler/more regularized tree
        best_idx = min(
            range(len(va_list)),
            key=lambda i: (round(va_list[i], 4), _parsimony_key(param_name, candidates[i]), i),
        )
        best_val = candidates[best_idx]
        current_params[param_name] = best_val
        print(f"  >> Locked {param_name}={_format_val(best_val)} (Val RMSE={va_list[best_idx]:.4f})")

        plot_single_stage(stage_num, param_name, candidates, tr_list, va_list, best_idx)
        stage_results.append({
            'stage': stage_num,
            'param': param_name,
            'values': candidates,
            'train_rmses': tr_list,
            'val_rmses': va_list,
            'best_idx': best_idx,
        })

    print("=== Sequential Hyperparameter Tuning: Decision Tree (DT) ===")
    print(f"Starting Baseline Params: {current_params}")
    base_tr, base_va = eval_params(current_params)
    print(f"  [Baseline] Train={base_tr:.4f} | Val={base_va:.4f}")

    # Stage 1: Tree depth
    run_stage(1, 'max_depth', [5, 8, 10, 12, 15, 20, 25, 30])

    # Stage 2: Minimum leaf size
    run_stage(2, 'min_samples_leaf', [1, 5, 10, 20, 50, 100, 200])

    # Stage 3: Minimum split size (strictly >= 2 * min_samples_leaf so every candidate is active)
    best_leaf = current_params['min_samples_leaf']
    if best_leaf == 1:
        split_candidates = [2, 10, 20, 50, 100, 200]
    else:
        base_split = 2 * best_leaf
        split_candidates = [base_split, base_split * 2, base_split * 3, base_split * 5, base_split * 10]
    run_stage(3, 'min_samples_split', split_candidates)

    # Stage 4: Cost-complexity post-pruning
    run_stage(4, 'ccp_alpha', [0.0, 1e-6, 1e-5, 5e-5, 1e-4, 5e-4])

    save_history(history_rows)
    plot_combined_stages(stage_results)

    best_params = current_params.copy()
    print(f"\nSaved tuning history to {HISTORY_FILE}")
    print(f"Final Best DT Params: {best_params}")

    # Final fit (train/val only — strict split segregation)
    final_model = DecisionTreeRegressor(**best_params)
    tracemalloc.start()
    t0 = time.time()
    final_model.fit(X_train, y_train)
    train_time = time.time() - t0
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    train_mem_mb = peak_mem / 1e6

    final_train_rmse = rmse_score(y_train, final_model.predict(X_train))
    final_val_rmse = rmse_score(y_val, final_model.predict(X_val))
    plot_learning_curve(best_params, X_train_raw, y_train, X_val_raw, y_val,
                        final_train_rmse, final_val_rmse)

    rows = []
    for split_name, (X, y) in [('train', (X_train, y_train)), ('val', (X_val, y_val))]:
        res = utils.evaluate(split_name, final_model, X, y, meta[split_name])
        res['model'] = "DT_scaled"
        res['train_time_s'] = train_time
        res['train_mem_mb'] = train_mem_mb
        rows.append(res)

    remove_previous_model_rows(utils.RESULTS_FILE, model_name="DT_scaled")
    utils.save_results(rows, best_params)
    print(f"Saved tuned DT results to {utils.RESULTS_FILE}")


if __name__ == "__main__":
    tune_dt()