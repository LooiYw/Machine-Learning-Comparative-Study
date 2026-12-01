import csv
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

import utils
from preprocessing import load_ratings_scaled

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, 'plot')
HISTORY_FILE = os.path.join(BASE_DIR, 'xgb_tune_history.csv')
os.makedirs(PLOTS_DIR, exist_ok=True)


def rmse_score(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, np.clip(y_pred, 1, 5))))


def load_best_xgb_params(history_file=HISTORY_FILE, latest_run_only=True):
    """Retrieve the winning XGB hyperparameter dict safely even if CSV columns shifted."""
    records = []
    with open(history_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader, None)  # skip header
        for row in reader:
            row = [c.strip() for c in row if c.strip() != '']
            if not row:
                continue

            # Locate the JSON Params Snapshot column from the right
            json_idx = next(
                (i for i in range(len(row) - 1, -1, -1)
                 if row[i].startswith('{') and row[i].endswith('}')),
                None,
            )
            if json_idx is None or json_idx < 2:
                continue

            try:
                val_rmse = float(row[json_idx - 1])
                params = json.loads(row[json_idx])
                records.append({
                    'timestamp': row[0],
                    'val_rmse': val_rmse,
                    'params': params,
                })
            except (ValueError, json.JSONDecodeError):
                continue

    if not records:
        raise ValueError(f"No valid tuning records found in {history_file}")

    if latest_run_only:
        latest_ts = max(r['timestamp'] for r in records)
        records = [r for r in records if r['timestamp'] == latest_ts]

    best = min(records, key=lambda r: r['val_rmse'])
    params = best['params']
    params['n_estimators'] = 2000
    params['early_stopping_rounds'] = 50
    params.setdefault('tree_method', 'hist')
    params.setdefault('eval_metric', 'rmse')
    params.setdefault('n_jobs', -1)
    params.setdefault('random_state', 42)
    print(f"Matched XGB run {best['timestamp']} | Val RMSE={best['val_rmse']:.4f}")
    return params


def _merge_best_value(grid_values, best_val, tol=None):
    """Ensure Optuna's retrieved best_val is included cleanly in the sweep list."""
    vals = list(grid_values)
    if tol is not None:
        nearest = min(vals, key=lambda v: abs(v - best_val))
        if abs(nearest - best_val) <= tol:
            vals[vals.index(nearest)] = best_val
            return sorted(vals)
    if best_val not in vals:
        vals.append(best_val)
    return sorted(vals)


def plot_xgb_sensitivity(best_params, X_train, y_train, X_val, y_val, plots_dir=PLOTS_DIR):
    """Sweep top 4 XGBoost parameters around the retrieved Optuna best_params."""
    base_cfg = best_params.copy()
    base_cfg['n_estimators'] = 2000
    base_cfg['early_stopping_rounds'] = 50

    sweeps = [
        (
            'min_child_weight',
            _merge_best_value([1, 3, 5, 10, 20], base_cfg['min_child_weight']),
            base_cfg['min_child_weight'],
        ),
        (
            'max_depth',
            _merge_best_value([4, 6, 8, 10, 12, 14], base_cfg['max_depth']),
            base_cfg['max_depth'],
        ),
        (
            'colsample_bytree',
            _merge_best_value([0.3, 0.45, 0.6, 0.8, 1.0], base_cfg['colsample_bytree'], tol=0.03),
            base_cfg['colsample_bytree'],
        ),
        (
            'learning_rate',
            _merge_best_value([0.015, 0.025, 0.05, 0.1, 0.2], base_cfg['learning_rate'], tol=0.004),
            base_cfg['learning_rate'],
        ),
    ]

    cache = {}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    for ax, (param_name, values, chosen_val) in zip(axes.flat, sweeps):
        tr_list, va_list = [], []
        labels = [
            f"{v:.3f}".rstrip('0').rstrip('.') if isinstance(v, float) else str(v)
            for v in values
        ]
        chosen_idx = values.index(chosen_val)
        chosen_lbl = labels[chosen_idx]

        print(f"\n=== XGB Sensitivity: {param_name} (Retrieved Best={chosen_lbl}) ===")
        for val, lbl in zip(values, labels):
            params = base_cfg.copy()
            params[param_name] = val
            key = tuple(sorted((k, str(v)) for k, v in params.items()))

            if key in cache:
                t_r, v_r, n_trees = cache[key]
            else:
                model = XGBRegressor(**params)
                model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
                t_r = rmse_score(y_train, model.predict(X_train))
                v_r = rmse_score(y_val, model.predict(X_val))
                n_trees = getattr(model, 'best_iteration', params['n_estimators']) + 1
                cache[key] = (t_r, v_r, n_trees)

            tr_list.append(t_r)
            va_list.append(v_r)
            print(f"  {param_name}={lbl:<6} | Trees={n_trees:<4} | Train={t_r:.4f} | Val={v_r:.4f}")

        x_pos = np.arange(len(values))
        min_idx = int(np.argmin(va_list))
        if min_idx != chosen_idx:
            print(
                f"  [Note] Swept min is {labels[min_idx]} ({va_list[min_idx]:.4f}) "
                f"vs Optuna Best {chosen_lbl} ({va_list[chosen_idx]:.4f})"
            )

        ax.plot(x_pos, tr_list, marker='o', color='#1f77b4', label='Train RMSE')
        ax.plot(x_pos, va_list, marker='s', color='#ff7f0e', label='Validation RMSE')
        ax.axvline(chosen_idx, color='red', linestyle='--', label=f'Optuna Best={chosen_lbl}')
        ax.scatter([chosen_idx], [va_list[chosen_idx]], marker='*', s=180, color='red', zorder=5)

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
        ax.set_title(f'{param_name} (Optuna Best={chosen_lbl})')
        ax.set_xlabel(param_name)
        ax.set_ylabel('RMSE')
        ax.legend(fontsize=8.5)
        ax.grid(True, linestyle='--', alpha=0.6)

    fig.suptitle('XGBoost: Hyperparameter Sensitivity Around Optuna Optimum', fontsize=13, y=1.01)
    plt.tight_layout()
    out_path = os.path.join(plots_dir, 'xgb_param_sensitivity.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\nSaved {out_path}")


def main():
    best_params = load_best_xgb_params()
    print(f"Loaded Best XGB Params from CSV:\n  {best_params}")

    df = load_ratings_scaled()
    splits, _ = utils.get_splits(df)

    X_train, y_train = splits['train']
    X_val, y_val = splits['val']

    plot_xgb_sensitivity(best_params, X_train, y_train, X_val, y_val)


if __name__ == "__main__":
    main()