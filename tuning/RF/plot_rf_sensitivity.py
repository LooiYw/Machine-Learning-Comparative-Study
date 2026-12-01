import csv
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error

import utils
from preprocessing import load_ratings_scaled

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, 'plot')
HISTORY_FILE = os.path.join(BASE_DIR, 'rf_tune_history.csv')
os.makedirs(PLOTS_DIR, exist_ok=True)


def rmse_score(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, np.clip(y_pred, 1, 5))))


def load_best_rf_params(history_file=HISTORY_FILE, latest_run_only=True):
    """Retrieve the winning RF hyperparameter dict safely even if CSV columns shifted."""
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
    params.setdefault('n_jobs', -1)
    params.setdefault('random_state', 42)
    print(f"Matched RF run {best['timestamp']} | Val RMSE={best['val_rmse']:.4f}")
    return params


def _merge_best_value(grid_values, best_val, tol=None):
    """Ensure Optuna's retrieved best_val is included cleanly in the sweep list."""
    vals = list(grid_values)
    if best_val is None:
        if None not in vals:
            vals.append(None)
        return vals

    if tol is not None and isinstance(best_val, (int, float)):
        numeric_vals = [v for v in vals if isinstance(v, (int, float))]
        if numeric_vals:
            nearest = min(numeric_vals, key=lambda v: abs(v - best_val))
            if abs(nearest - best_val) <= tol:
                vals[vals.index(nearest)] = best_val
                return vals

    if best_val not in vals:
        vals.append(best_val)

    nums = sorted(v for v in vals if isinstance(v, (int, float)))
    others = [v for v in vals if not isinstance(v, (int, float))]
    return nums + others


def plot_rf_sensitivity(best_params, X_train, y_train, X_val, y_val, plots_dir=PLOTS_DIR):
    """Sweep 4 key RF parameters around the retrieved Optuna best_params."""
    # Hold n_estimators=100 for structural sweeps (matches Optuna Phase 1 & runs 3x faster)
    struct_base = best_params.copy()
    final_n_est = struct_base.get('n_estimators', 300)
    struct_base['n_estimators'] = 100

    sweeps = [
        (
            'min_samples_leaf',
            _merge_best_value([1, 2, 5, 10, 20], best_params['min_samples_leaf']),
            best_params['min_samples_leaf'],
            struct_base,
        ),
        (
            'max_features',
            _merge_best_value([0.1, 0.2, 0.4, 0.6, 0.8, 1.0], best_params['max_features'], tol=0.02),
            best_params['max_features'],
            struct_base,
        ),
        (
            'max_depth',
            _merge_best_value([10, 15, 20, 25, 30, 40], best_params['max_depth']),
            best_params['max_depth'],
            struct_base,
        ),
        (
            'n_estimators',
            _merge_best_value([50, 100, 200, 300], final_n_est),
            final_n_est,
            best_params,
        ),
    ]

    cache = {}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    for ax, (param_name, values, chosen_val, base_cfg) in zip(axes.flat, sweeps):
        tr_list, va_list = [], []
        labels = [
            f"{v:.2f}".rstrip('0').rstrip('.') if isinstance(v, float) and not v.is_integer() else str(v)
            for v in values
        ]
        chosen_idx = values.index(chosen_val)
        chosen_lbl = labels[chosen_idx]

        print(f"\n=== RF Sensitivity: {param_name} (Retrieved Best={chosen_lbl}) ===")
        for val, lbl in zip(values, labels):
            params = base_cfg.copy()
            params[param_name] = val
            key = tuple(sorted((k, str(v)) for k, v in params.items()))

            if key in cache:
                t_r, v_r = cache[key]
            else:
                model = RandomForestRegressor(**params)
                model.fit(X_train, y_train)
                t_r = rmse_score(y_train, model.predict(X_train))
                v_r = rmse_score(y_val, model.predict(X_val))
                cache[key] = (t_r, v_r)

            tr_list.append(t_r)
            va_list.append(v_r)
            print(f"  {param_name}={lbl:<6} | Train={t_r:.4f} | Val={v_r:.4f}")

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

    fig.suptitle('Random Forest: Hyperparameter Sensitivity Around Optuna Optimum', fontsize=13, y=1.01)
    plt.tight_layout()
    out_path = os.path.join(plots_dir, 'rf_param_sensitivity.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\nSaved {out_path}")


def main():
    best_params = load_best_rf_params()
    print(f"Loaded Best RF Params from CSV:\n  {best_params}")

    df = load_ratings_scaled()
    splits, _ = utils.get_splits(df)

    imputer = SimpleImputer(strategy='mean')
    X_train = imputer.fit_transform(splits['train'][0])
    y_train = splits['train'][1]
    X_val = imputer.transform(splits['val'][0])
    y_val = splits['val'][1]

    plot_rf_sensitivity(best_params, X_train, y_train, X_val, y_val)


if __name__ == "__main__":
    main()