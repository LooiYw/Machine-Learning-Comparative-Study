import datetime
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error

import utils
from preprocessing import load_ratings_scaled

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, 'plot')
HISTORY_FILE = os.path.join(BASE_DIR, 'rf_tune_history.csv')
os.makedirs(PLOTS_DIR, exist_ok=True)

# Baseline parameters (Official scikit-learn defaults; max_depth=15 memory guard on 1M rows)
BASELINE_PARAMS = {
    'n_estimators': 100,
    'criterion': 'squared_error',
    'max_depth': 15,
    'min_samples_split': 2,
    'min_samples_leaf': 1,
    'max_features': 1.0,
    'n_jobs': -1,
    'random_state': 42,
}

STAGE5_MAIN_TICKS = [50, 100, 200, 300, 400, 500, 600, 700]
STAGE5_ZOOM_STEPS = [300, 350, 400, 450, 500, 550, 600, 650, 700]


def rmse_score(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, np.clip(y_pred, 1, 5))))


def _take_rows(data, idx):
    return data.iloc[idx] if hasattr(data, 'iloc') else data[idx]


def _parsimony_key(param_name, val):
    """Break 4-decimal Val RMSE ties by preferring simpler / lower-cost configurations."""
    if param_name in ('max_depth', 'max_features', 'n_estimators'):
        return float(val)
    return -float(val)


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


def _draw_stage_panel(ax, stage_num, param_name, values, tr_list, va_list, best_idx,
                      zoom_data=None, compact=False):
    labels = [
        f"{v:.2f}".rstrip('0').rstrip('.') if isinstance(v, float) and not v.is_integer() else str(v)
        for v in values
    ]
    x_pos = np.arange(len(values))
    best_val = values[best_idx]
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
            fontsize=7.5 if compact else 8,
            color='darkorange',
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_title(f'Stage {stage_num}: {param_name} (Best={best_lbl})')
    ax.set_xlabel(param_name)
    ax.set_ylabel('RMSE')
    ax.grid(True, linestyle='--', alpha=0.6)

    if zoom_data is not None:
        ax.set_ylim(0.705, 0.935)
        ax.legend(loc='center left', fontsize=7.5 if compact else 8.5)

        zoom_steps = zoom_data['steps']
        zoom_scores = zoom_data['scores']
        zoom_y = [zoom_scores[n] for n in zoom_steps]

        inset_rect = [0.37, 0.22, 0.56, 0.45] if compact else [0.36, 0.22, 0.56, 0.46]
        axins = ax.inset_axes(inset_rect)
        axins.plot(
            zoom_steps, zoom_y,
            marker='s', markersize=4.5 if compact else 5.5,
            linewidth=1.6 if compact else 1.8, color='#ff7f0e', zorder=4
        )
        if best_val in zoom_scores:
            axins.axvline(best_val, color='red', linestyle='--', linewidth=1.1, zorder=3)
            axins.scatter([best_val], [zoom_scores[best_val]], marker='*',
                          s=130 if compact else 170, color='red', zorder=6)

        for zn, zy in zip(zoom_steps, zoom_y):
            if zn % 100 == 0:
                axins.annotate(
                    f"{zy:.5f}",
                    (zn, zy),
                    textcoords="offset points",
                    xytext=(0, 7),
                    ha='center',
                    fontsize=6.5 if compact else 7.5,
                    fontweight='bold' if zn == best_val else 'normal',
                    color='#cc5500',
                )

        y_min, y_max = min(zoom_y), max(zoom_y)
        y_pad = max((y_max - y_min) * 0.45, 0.00018)
        axins.set_xlim(min(zoom_steps) - 20, max(zoom_steps) + 20)
        axins.set_ylim(y_min - y_pad * 0.7, y_max + y_pad * 1.45)
        axins.set_xticks(zoom_steps)
        axins.set_xticklabels([str(n) for n in zoom_steps], fontsize=6.5 if compact else 7.5)
        axins.yaxis.set_major_locator(MaxNLocator(4))
        axins.yaxis.set_major_formatter(FormatStrFormatter('%.5f'))
        axins.tick_params(axis='y', labelsize=6.5 if compact else 7.5)
        axins.set_title(
            'Zoom: 300–700 (50-tree steps, Val RMSE)',
            fontsize=7.2 if compact else 8.5,
            pad=3,
        )
        axins.grid(True, linestyle='--', alpha=0.55)
    else:
        ax.margins(y=0.18)
        ax.legend(fontsize=8.5)


def plot_single_stage(stage_num, param_name, values, tr_list, va_list, best_idx, zoom_data=None):
    fig, ax = plt.subplots(figsize=(9.5 if zoom_data else 8.5, 5.5 if zoom_data else 5.0))
    _draw_stage_panel(ax, stage_num, param_name, values, tr_list, va_list, best_idx,
                      zoom_data=zoom_data, compact=False)
    plt.tight_layout()
    out_path = os.path.join(PLOTS_DIR, f'rf_stage{stage_num}_{param_name}.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    if zoom_data is not None:
        zoom_path = os.path.join(PLOTS_DIR, f'rf_stage{stage_num}_{param_name}_zoom.png')
        plt.savefig(zoom_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_combined_stages(stage_results):
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.8))
    for ax, res in zip(axes.flat, stage_results):
        _draw_stage_panel(
            ax,
            res['stage'],
            res['param'],
            res['values'],
            res['train_rmses'],
            res['val_rmses'],
            res['best_idx'],
            zoom_data=res.get('zoom_data'),
            compact=True,
        )
    for ax in axes.flat[len(stage_results):]:
        ax.axis('off')

    fig.suptitle('Random Forest: Stage-by-Stage Sequential Hyperparameter Tuning', fontsize=14, y=1.01)
    plt.tight_layout()
    out_path = os.path.join(PLOTS_DIR, 'rf_sequential_tuning.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved combined RF sequential plot to {out_path}")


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

            m = RandomForestRegressor(**best_params)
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
    plt.title('Random Forest: Learning Curve')
    plt.xlabel('Training Set Size')
    plt.ylabel('RMSE')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig(os.path.join(PLOTS_DIR, 'rf_learning_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()


def tune_rf():
    df = load_ratings_scaled()
    splits, _ = utils.get_splits(df)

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
        m = RandomForestRegressor(**params)
        m.fit(X_train, y_train)
        t_r = rmse_score(y_train, m.predict(X_train))
        v_r = rmse_score(y_val, m.predict(X_val))
        cache[key] = (t_r, v_r)
        return t_r, v_r

    def run_stage(stage_num, param_name, candidates):
        print(f"\n--- RF Stage {stage_num}: Tuning {param_name} ---")
        tr_list, va_list = [], []
        for val in candidates:
            test_p = {**current_params, param_name: val}
            t_r, v_r = eval_params(test_p)
            tr_list.append(t_r)
            va_list.append(v_r)
            print(f"  {param_name}={str(val):<6} | Train={t_r:.4f} | Val={v_r:.4f}")

            history_rows.append({
                'Timestamp': run_time,
                'Stage': stage_num,
                'Parameter': param_name,
                'Value': val,
                'Train RMSE': round(t_r, 4),
                'Val RMSE': round(v_r, 4),
                'Params Snapshot': json.dumps(test_p, default=str),
            })

        best_idx = min(
            range(len(va_list)),
            key=lambda i: (round(va_list[i], 4), _parsimony_key(param_name, candidates[i]), i),
        )
        best_val = candidates[best_idx]
        current_params[param_name] = best_val
        print(f"  >> Locked {param_name}={best_val} (Val RMSE={va_list[best_idx]:.4f})")

        plot_single_stage(stage_num, param_name, candidates, tr_list, va_list, best_idx)
        stage_results.append({
            'stage': stage_num,
            'param': param_name,
            'values': candidates,
            'train_rmses': tr_list,
            'val_rmses': va_list,
            'best_idx': best_idx,
        })

    def run_stage5_n_estimators(main_ticks, zoom_steps):
        """Fit a single max-tree forest (700) and evaluate all 50-tree checkpoints sequentially."""
        print("\n--- RF Stage 5: Tuning n_estimators (50 to 700 + 50-tree zoom checkpoints) ---")
        all_checkpoints = sorted(set(main_ticks + zoom_steps))
        max_trees = max(all_checkpoints)

        base_s5 = {k: v for k, v in current_params.items() if k != 'n_estimators'}
        rf_full = RandomForestRegressor(n_estimators=max_trees, **base_s5)
        rf_full.fit(X_train, y_train)

        train_sum = np.zeros(len(y_train), dtype=np.float64)
        val_sum = np.zeros(len(y_val), dtype=np.float64)
        checkpoint_set = set(all_checkpoints)
        tr_scores, va_scores = {}, {}

        for idx, est in enumerate(rf_full.estimators_, start=1):
            train_sum += est.predict(X_train)
            val_sum += est.predict(X_val)
            if idx in checkpoint_set:
                tr_scores[idx] = rmse_score(y_train, train_sum / idx)
                va_scores[idx] = rmse_score(y_val, val_sum / idx)
                print(f"  n_estimators={idx:<4} | Train={tr_scores[idx]:.5f} | Val={va_scores[idx]:.5f}")

        tr_main = [tr_scores[n] for n in main_ticks]
        va_main = [va_scores[n] for n in main_ticks]

        for n_est, t_r, v_r in zip(main_ticks, tr_main, va_main):
            test_p = {**base_s5, 'n_estimators': n_est}
            history_rows.append({
                'Timestamp': run_time,
                'Stage': 5,
                'Parameter': 'n_estimators',
                'Value': n_est,
                'Train RMSE': round(t_r, 4),
                'Val RMSE': round(v_r, 4),
                'Params Snapshot': json.dumps(test_p, default=str),
            })

        best_idx = min(
            range(len(va_main)),
            key=lambda i: (round(va_main[i], 4), main_ticks[i], i),
        )
        best_val = main_ticks[best_idx]
        current_params['n_estimators'] = best_val
        print(f"  >> Locked n_estimators={best_val} (Val RMSE={va_main[best_idx]:.5f})")

        zoom_data = {
            'steps': zoom_steps,
            'scores': {n: va_scores[n] for n in zoom_steps},
        }
        plot_single_stage(5, 'n_estimators', main_ticks, tr_main, va_main, best_idx,
                          zoom_data=zoom_data)
        stage_results.append({
            'stage': 5,
            'param': 'n_estimators',
            'values': main_ticks,
            'train_rmses': tr_main,
            'val_rmses': va_main,
            'best_idx': best_idx,
            'zoom_data': zoom_data,
        })
        return tr_scores[best_val], va_scores[best_val]

    print("=== Sequential Hyperparameter Tuning: Random Forest (RF) ===")
    print(f"Starting Baseline Params: {current_params}")
    base_tr, base_va = eval_params(current_params)
    print(f"  [Baseline] Train={base_tr:.4f} | Val={base_va:.4f}")

    run_stage(1, 'max_depth', [10, 15, 20, 25, 30, 35])
    run_stage(2, 'max_features', [0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
    run_stage(3, 'min_samples_leaf', [1, 2, 5, 10, 20])

    best_leaf = current_params['min_samples_leaf']
    if best_leaf == 1:
        split_candidates = [2, 5, 10, 20, 50]
    else:
        base_split = 2 * best_leaf
        split_candidates = [base_split, base_split * 2, base_split * 3, base_split * 5]
    run_stage(4, 'min_samples_split', split_candidates)

    final_train_rmse, final_val_rmse = run_stage5_n_estimators(STAGE5_MAIN_TICKS, STAGE5_ZOOM_STEPS)

    save_history(history_rows)
    plot_combined_stages(stage_results)

    best_params = current_params.copy()
    plot_learning_curve(best_params, X_train_raw, y_train, X_val_raw, y_val,
                        final_train_rmse, final_val_rmse)

    print(f"\nSaved tuning history to {HISTORY_FILE}")
    print(f"Final Best RF Params: {best_params}")
    print("Tuning complete. Run test_rf.py to evaluate across train, val, and test splits.")


if __name__ == "__main__":
    tune_rf()