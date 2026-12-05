import json
import os
import sys
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import preprocessing
import utils

BASELINE_CSV = os.path.join(ROOT_DIR, 'results', 'model_evaluation_results.csv')
TUNED_CSV = os.path.join(ROOT_DIR, 'results', 'tuned_model_evaluation_results.csv')

# Save all images directly inside results\ModelComplexity\
OUTPUT_DIR = os.path.join(ROOT_DIR, 'results', 'ModelComplexity')
os.makedirs(OUTPUT_DIR, exist_ok=True)
CURVE_CACHE_CSV = os.path.join(OUTPUT_DIR, 'model_complexity_curve_data.csv')
LEGACY_CACHE_CSV = os.path.join(ROOT_DIR, 'ModelComplexity', 'model_complexity_curve_data.csv')

# Complexity grids ordered from simple (high bias) -> complex (high variance)
# Extended DT to 30 and RF to 35 to clearly show convergence/overfitting
COMPLEXITY_GRIDS = {
    'DT': {
        'param': 'max_depth',
        'xlabel': 'Tree max_depth (simple -> complex)',
        'title_prefix': 'DT (DecisionTreeRegressor)',
        'grid': [2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30],
        'zoom_range': (5, 20),
    },
    'RF': {
        'param': 'max_depth',
        'xlabel': 'Tree max_depth (simple -> complex)',
        'title_prefix': 'RF (RandomForestRegressor)',
        'grid': [5, 8, 10, 12, 15, 20, 25, 30, 35],
        'zoom_range': (10, 30),
    },
    'XGB': {
        'param': 'max_depth',
        'xlabel': 'Tree max_depth (simple -> complex)',
        'title_prefix': 'XGB (XGBRegressor)',
        'grid': [2, 4, 6, 8, 10, 12],
        'zoom_range': (6, 12),
    },
}


def rmse_score(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, np.clip(y_pred, 1, 5))))


def _load_preprocessed():
    for fn_name in ('load_ratings_preprocessed', 'load_preprocessed_ratings', 'load_preprocessed'):
        if hasattr(preprocessing, fn_name):
            return getattr(preprocessing, fn_name)()
    raise AttributeError("Could not find preprocessed data loader in preprocessing.py")


def configure_xgb_hardware(params, X_sample, y_sample):
    hw = params.copy()
    try:
        probe = XGBRegressor(n_estimators=2, tree_method='hist', device='cuda')
        probe.fit(X_sample, y_sample, verbose=False)
        hw['tree_method'] = 'hist'
        hw['device'] = 'cuda'
        hw.pop('n_jobs', None)
    except Exception:
        hw['tree_method'] = 'hist'
        hw['n_jobs'] = -1
    return hw


def load_latest_csv_summary(csv_path):
    """
    Read an evaluation CSV and extract the LATEST entry for each
    (Algorithm, Dataset, Split) combination along with its parsed parameters.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Evaluation CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    cols_lower = {c.lower().strip(): c for c in df.columns}

    alg_col = cols_lower.get('algorithm') or cols_lower.get('model')
    ds_col = cols_lower.get('dataset')
    split_col = cols_lower.get('split')
    rmse_col = cols_lower.get('rmse')
    param_col = next((c for c in df.columns if 'param' in c.lower()), df.columns[-1])

    summary = {}
    for _, row in df.iterrows():
        raw_alg = str(row[alg_col]).strip()
        if ds_col and pd.notna(row[ds_col]):
            alg = raw_alg.split('_')[0].upper()
            ds = str(row[ds_col]).strip().lower()
        elif '_' in raw_alg:
            parts = raw_alg.split('_', 1)
            alg, ds = parts[0].upper(), parts[1].lower()
        else:
            continue

        split = str(row[split_col]).strip().lower()
        rmse_val = float(row[rmse_col])

        params_dict = {}
        raw_p = row[param_col]
        if pd.notna(raw_p):
            try:
                params_dict = json.loads(str(raw_p))
            except Exception:
                params_dict = {}

        # Overwrite so the final entry per (alg, ds, split) is always the latest run
        summary[(alg, ds, split)] = {
            'rmse': rmse_val,
            'params': params_dict,
        }
    return summary


def _clean_estimator_params(alg, raw_params):
    if alg == 'DT':
        valid = set(DecisionTreeRegressor().get_params().keys())
        clean = {k: v for k, v in raw_params.items() if k in valid}
        clean.setdefault('random_state', 42)
        return clean
    if alg == 'RF':
        valid = set(RandomForestRegressor().get_params().keys())
        clean = {k: v for k, v in raw_params.items() if k in valid}
        clean.setdefault('n_jobs', -1)
        clean.setdefault('random_state', 42)
        return clean
    if alg == 'XGB':
        valid = set(XGBRegressor().get_params().keys())
        clean = {k: v for k, v in raw_params.items() if k in valid}
        if 'optimal_n_estimators' in raw_params:
            clean['n_estimators'] = int(raw_params['optimal_n_estimators'])
        clean.pop('early_stopping_rounds', None)
        clean.pop('eval_metric', None)
        clean.setdefault('random_state', 42)
        return clean
    raise ValueError(f"Unsupported algorithm: {alg}")


def _build_and_fit(alg, params, X_train, y_train):
    if alg == 'DT':
        m = DecisionTreeRegressor(**params)
        m.fit(X_train, y_train)
        return m
    if alg == 'RF':
        m = RandomForestRegressor(**params)
        m.fit(X_train, y_train)
        return m
    if alg == 'XGB':
        hw_params = configure_xgb_hardware(params, X_train[:200], y_train[:200])
        m = XGBRegressor(**hw_params)
        m.fit(X_train, y_train, verbose=False)
        return m
    raise ValueError(f"Unsupported algorithm: {alg}")


def _load_existing_cache(baseline_summary, tuned_summary):
    """Load previously computed points so only newly added depths (e.g. DT 25/30, RF 30/35) are trained."""
    cached_points = {}
    for cache_path in (CURVE_CACHE_CSV, LEGACY_CACHE_CSV):
        if not os.path.exists(cache_path):
            continue
        try:
            df_c = pd.read_csv(cache_path)
            for _, row in df_c.iterrows():
                ds = str(row['Dataset']).strip().lower()
                alg = str(row['Algorithm']).strip().upper()
                val = int(row['Value']) if float(row['Value']).is_integer() else float(row['Value'])

                # Only reuse cached point if baseline & tuned reference RMSEs still match latest CSVs
                b_csv = round(baseline_summary[(alg, ds, 'val')]['rmse'], 4)
                t_csv = round(tuned_summary[(alg, ds, 'val')]['rmse'], 4)
                if (round(float(row['Best_Baseline_Val_RMSE']), 4) == b_csv and
                        round(float(row['Best_Tuned_Val_RMSE']), 4) == t_csv):
                    cached_points[(ds, alg, val)] = (
                        float(row['Baseline_Train_RMSE']),
                        float(row['Baseline_Val_RMSE']),
                        float(row['Tuned_Train_RMSE']),
                        float(row['Tuned_Val_RMSE']),
                    )
            if cached_points:
                print(f"[Cache] Reusing {len(cached_points)} matching curve points from {cache_path}")
                break
        except Exception:
            pass
    return cached_points


def compute_complexity_curves(baseline_summary, tuned_summary):
    """Compute Train and Validation RMSE curves across complexity grids for both datasets."""
    cached_points = _load_existing_cache(baseline_summary, tuned_summary)
    results = {'preprocessed': {}, 'scaled': {}}
    cache_rows = []

    for ds_label, loader_fn in [
        ('preprocessed', _load_preprocessed),
        ('scaled', preprocessing.load_ratings_scaled),
    ]:
        print(f"\n==================== Computing Complexity Curves: {ds_label.upper()} ====================")
        X_tr_raw = X_va_raw = y_train = y_val = X_tr_imp = X_va_imp = None

        for alg in ['DT', 'RF', 'XGB']:
            spec = COMPLEXITY_GRIDS[alg]
            param_name = spec['param']

            base_tr_info = baseline_summary[(alg, ds_label, 'train')]
            base_va_info = baseline_summary[(alg, ds_label, 'val')]
            tune_tr_info = tuned_summary[(alg, ds_label, 'train')]
            tune_va_info = tuned_summary[(alg, ds_label, 'val')]

            base_params = _clean_estimator_params(alg, base_va_info['params'])
            tune_params = _clean_estimator_params(alg, tune_va_info['params'])

            best_base_val = base_params.get(param_name)
            best_tune_val = tune_params.get(param_name)

            grid_vals = sorted(set(
                spec['grid']
                + ([best_base_val] if best_base_val is not None else [])
                + ([best_tune_val] if best_tune_val is not None else [])
            ))

            print(f"\n--- {alg} ({ds_label}) | Sweep '{param_name}': {grid_vals} ---")
            print(f"    Baseline {param_name}={best_base_val} (Val RMSE={base_va_info['rmse']:.4f}) | "
                  f"Tuned {param_name}={best_tune_val} (Val RMSE={tune_va_info['rmse']:.4f})")

            b_tr_list, b_va_list = [], []
            t_tr_list, t_va_list = [], []

            for val in grid_vals:
                if (ds_label, alg, val) in cached_points:
                    b_tr, b_va, t_tr, t_va = cached_points[(ds_label, alg, val)]
                    print(f"  {param_name}={val:<3} | Base(Tr={b_tr:.4f}, Va={b_va:.4f}) | "
                          f"Tuned(Tr={t_tr:.4f}, Va={t_va:.4f}) [cached]")
                else:
                    # Lazy-load dataset only when at least one uncached depth needs fitting
                    if X_tr_raw is None:
                        df = loader_fn()
                        splits, _ = utils.get_splits(df)
                        X_tr_raw, y_train = splits['train']
                        X_va_raw, y_val = splits['val']
                        imputer = SimpleImputer(strategy='mean')
                        X_tr_imp = imputer.fit_transform(X_tr_raw)
                        X_va_imp = imputer.transform(X_va_raw)

                    X_tr_use = X_tr_raw if alg == 'XGB' else X_tr_imp
                    X_va_use = X_va_raw if alg == 'XGB' else X_va_imp

                    t0 = time.time()
                    if val == best_base_val:
                        b_tr, b_va = base_tr_info['rmse'], base_va_info['rmse']
                    else:
                        p_b = {**base_params, param_name: val}
                        m_b = _build_and_fit(alg, p_b, X_tr_use, y_train)
                        b_tr = rmse_score(y_train, m_b.predict(X_tr_use))
                        b_va = rmse_score(y_val, m_b.predict(X_va_use))

                    if val == best_tune_val:
                        t_tr, t_va = tune_tr_info['rmse'], tune_va_info['rmse']
                    else:
                        p_t = {**tune_params, param_name: val}
                        m_t = _build_and_fit(alg, p_t, X_tr_use, y_train)
                        t_tr = rmse_score(y_train, m_t.predict(X_tr_use))
                        t_va = rmse_score(y_val, m_t.predict(X_va_use))

                    elapsed = time.time() - t0
                    print(f"  {param_name}={val:<3} | Base(Tr={b_tr:.4f}, Va={b_va:.4f}) | "
                          f"Tuned(Tr={t_tr:.4f}, Va={t_va:.4f}) [{elapsed:.1f}s]")

                b_tr_list.append(b_tr)
                b_va_list.append(b_va)
                t_tr_list.append(t_tr)
                t_va_list.append(t_va)

                cache_rows.append({
                    'Dataset': ds_label,
                    'Algorithm': alg,
                    'Parameter': param_name,
                    'Value': val,
                    'Baseline_Train_RMSE': round(b_tr, 4),
                    'Baseline_Val_RMSE': round(b_va, 4),
                    'Tuned_Train_RMSE': round(t_tr, 4),
                    'Tuned_Val_RMSE': round(t_va, 4),
                    'Best_Baseline_Val': best_base_val,
                    'Best_Baseline_Val_RMSE': round(base_va_info['rmse'], 4),
                    'Best_Tuned_Val': best_tune_val,
                    'Best_Tuned_Val_RMSE': round(tune_va_info['rmse'], 4),
                })

            results[ds_label][alg] = {
                'grid': grid_vals,
                'b_train': b_tr_list,
                'b_val': b_va_list,
                't_train': t_tr_list,
                't_val': t_va_list,
                'best_base_val': best_base_val,
                'best_base_rmse': base_va_info['rmse'],
                'best_tune_val': best_tune_val,
                'best_tune_rmse': tune_va_info['rmse'],
            }

    pd.DataFrame(cache_rows).to_csv(CURVE_CACHE_CSV, index=False)
    print(f"\nSaved curve data table to {CURVE_CACHE_CSV}")
    return results


def _draw_complexity_panel(ax, alg, ds_label, data, compact=True, zoom_only=False):
    spec = COMPLEXITY_GRIDS[alg]
    full_grid = data['grid']

    if zoom_only:
        z_min, z_max = spec['zoom_range']
        indices = [i for i, v in enumerate(full_grid) if z_min <= v <= z_max]
    else:
        indices = list(range(len(full_grid)))

    grid = [full_grid[i] for i in indices]
    b_val_curve = [data['b_val'][i] for i in indices]
    b_tr_curve = [data['b_train'][i] for i in indices]
    t_val_curve = [data['t_val'][i] for i in indices]
    t_tr_curve = [data['t_train'][i] for i in indices]

    x_pos = np.arange(len(grid))
    labels = [str(v) for v in grid]

    # Plot all 4 lines cleanly with ZERO overlapping inset boxes
    ax.plot(x_pos, b_val_curve, linestyle=':', marker='s', markersize=5.5,
            linewidth=1.8, color='#4c9be8', label='Baseline Validation')
    ax.plot(x_pos, b_tr_curve, linestyle=':', marker='o', markersize=5.5,
            linewidth=1.8, color='#f0b840', label='Baseline Train')
    ax.plot(x_pos, t_val_curve, linestyle='-', marker='s', markersize=5.5,
            linewidth=2.1, color='#1b3b6f', label='Tuned Validation')
    ax.plot(x_pos, t_tr_curve, linestyle='-', marker='o', markersize=5.5,
            linewidth=2.1, color='#c85a17', label='Tuned Train')

    b_val = data['best_base_val']
    t_val = data['best_tune_val']

    if b_val in grid:
        b_idx = grid.index(b_val)
        ax.axvline(b_idx, linestyle=':', linewidth=1.4, color='#b56576',
                   label=f"Best Baseline: {b_val} ({data['best_base_rmse']:.4f})")
        ax.scatter([b_idx], [b_val_curve[b_idx]], s=85, color='#b56576', zorder=6)
        ax.annotate(
            f"Base: {data['best_base_rmse']:.4f}",
            (b_idx, b_val_curve[b_idx]),
            textcoords="offset points",
            xytext=(0, 9),
            ha='center',
            fontsize=7.4 if compact else 8.5,
            fontweight='bold',
            color='#8f3d52',
        )

    if t_val in grid:
        t_idx = grid.index(t_val)
        ax.axvline(t_idx, linestyle='-.', linewidth=1.5, color='#2a6f68',
                   label=f"Best Tuned: {t_val} ({data['best_tune_rmse']:.4f})")
        ax.scatter([t_idx], [t_val_curve[t_idx]], marker='*', s=170, color='#2a6f68', zorder=7)
        ax.annotate(
            f"Tuned: {data['best_tune_rmse']:.4f}",
            (t_idx, t_val_curve[t_idx]),
            textcoords="offset points",
            xytext=(0, 9),
            ha='center',
            fontsize=7.4 if compact else 8.5,
            fontweight='bold',
            color='#1d524c',
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=8.5 if compact else 9.5)
    ax.set_xlabel(spec['xlabel'], fontsize=9 if compact else 10)
    ax.set_ylabel('RMSE (lower is better)', fontsize=9 if compact else 10)

    suffix = f" [Zoom: depth {grid[0]}–{grid[-1]}]" if zoom_only else ""
    ax.set_title(f"{spec['title_prefix']} - {ds_label.capitalize()}{suffix}",
                 fontsize=10.5 if compact else 12, fontweight='bold')

    all_y = b_val_curve + b_tr_curve + t_val_curve + t_tr_curve
    y_lo, y_hi = min(all_y), max(all_y)
    pad = max((y_hi - y_lo) * 0.16, 0.01)
    ax.set_ylim(y_lo - pad, y_hi + pad * 1.18)
    if zoom_only:
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))

    ax.grid(True, linestyle='--', alpha=0.55)
    ax.legend(loc='lower left', fontsize=7.3 if compact else 8.5, framealpha=0.92)


def generate_plots(results):
    for ds_label in ['preprocessed', 'scaled']:
        # 1. Full unobstructed 3-panel comparative figure (DT | RF | XGB)
        fig, axes = plt.subplots(1, 3, figsize=(19.0, 5.6))
        for ax, alg in zip(axes, ['DT', 'RF', 'XGB']):
            _draw_complexity_panel(ax, alg, ds_label, results[ds_label][alg],
                                   compact=True, zoom_only=False)

        fig.suptitle(
            f"Model Complexity Curves ({ds_label.capitalize()} Dataset): Baseline (Default) vs Tuned",
            fontsize=13.5,
            fontweight='bold',
            y=1.02,
        )
        plt.tight_layout()
        combined_path = os.path.join(OUTPUT_DIR, f'model_complexity_{ds_label}.png')
        plt.savefig(combined_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved full 3-panel plot to {combined_path}")

        # 2. Separate 3-panel zoom-in figure (optimal depth region)
        fig_z, axes_z = plt.subplots(1, 3, figsize=(19.0, 5.6))
        for ax, alg in zip(axes_z, ['DT', 'RF', 'XGB']):
            _draw_complexity_panel(ax, alg, ds_label, results[ds_label][alg],
                                   compact=True, zoom_only=True)

        fig_z.suptitle(
            f"Model Complexity Curves — Zoomed Optimal Region ({ds_label.capitalize()} Dataset)",
            fontsize=13.5,
            fontweight='bold',
            y=1.02,
        )
        plt.tight_layout()
        zoom_combined_path = os.path.join(OUTPUT_DIR, f'model_complexity_{ds_label}_zoom.png')
        plt.savefig(zoom_combined_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved zoomed 3-panel plot to {zoom_combined_path}")

        # 3. Individual high-resolution plot per algorithm (unobstructed)
        for alg in ['DT', 'RF', 'XGB']:
            fig, ax = plt.subplots(figsize=(8.4, 5.4))
            _draw_complexity_panel(ax, alg, ds_label, results[ds_label][alg],
                                   compact=False, zoom_only=False)
            plt.tight_layout()
            single_path = os.path.join(OUTPUT_DIR, f'{alg.lower()}_complexity_{ds_label}.png')
            plt.savefig(single_path, dpi=300, bbox_inches='tight')
            plt.close()


def main():
    print("=================================================================")
    print("  Model Complexity Analysis: Baseline vs. Tuned (DT / RF / XGB)")
    print(f"  Baseline CSV  : {BASELINE_CSV}")
    print(f"  Tuned CSV     : {TUNED_CSV}")
    print(f"  Output Folder : {OUTPUT_DIR}")
    print("=================================================================")

    baseline_summary = load_latest_csv_summary(BASELINE_CSV)
    tuned_summary = load_latest_csv_summary(TUNED_CSV)

    results = compute_complexity_curves(baseline_summary, tuned_summary)
    generate_plots(results)
    print("\nAll unobstructed Model Complexity plots saved to results\\ModelComplexity\\!")


if __name__ == "__main__":
    main()