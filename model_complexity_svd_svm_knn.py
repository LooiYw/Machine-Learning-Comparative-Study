import argparse
import gc
import os
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_squared_error

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils import get_splits
from models import knn as knn_mod
from models import svm as svm_mod
from models import svd as svd_mod

PLOT_DIR = os.path.join(ROOT_DIR, 'results', 'complexity_curves')
os.makedirs(PLOT_DIR, exist_ok=True)

# Locked tuned configurations from tuning scripts (Option A: applied as-is to both datasets)
TUNED_KNN_CFG = {
    **knn_mod.BASELINE_PARAMS,
    'n_neighbors': 50,
    'weights': 'distance',
    'p': 1,
    'leaf_size': 15,
}

TUNED_SVM_KERNEL = {
    'kernel': 'rbf',
    'n_components': 300,
    'gamma': None,
    'random_state': 42,
}

TUNED_SVM_CFG = {
    **svm_mod.BASELINE_PARAMS,
    'loss': 'squared_epsilon_insensitive',
    'dual': False,
    'C': 1.0,
    'epsilon': 0.1,
    'tol': 1e-6,
    'fit_intercept': True,
    'intercept_scaling': 0.1,
    'max_iter': 25,
}

TUNED_SVD_CFG = {
    **svd_mod.SVD_BASELINE,
    'n_components': 55,
    'n_iter': 2,
    'n_oversamples': 5,
}

TUNED_POLY_CFG = {
    **svd_mod.POLY_DEFAULTS,
    'include_bias': False,
}

TUNED_RIDGE_CFG = {
    **svd_mod.RIDGE_BASELINE,
    'alpha': 20000.0,
    'fit_intercept': True,
    'solver': 'lsqr',
}


def calc_rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, np.clip(y_pred, 1, 5))))


def sample_rows(X, y, n, seed=42):
    if n is None or n >= len(y):
        return X, y
    idx = np.random.default_rng(seed).choice(len(y), size=n, replace=False)
    return (X.iloc[idx] if hasattr(X, 'iloc') else X[idx]), (y.iloc[idx] if hasattr(y, 'iloc') else y[idx])


# Leave-one-out training prediction for KNN (excludes distance-0 self-match for fair comparison)
class NoSelfTrainWrapper:
    def __init__(self, pipeline, y_fit, batch_size=50000):
        self.pipeline = pipeline
        self.y_arr = np.asarray(y_fit)
        self.batch_size = batch_size

    def predict(self, X):
        X_imp = self.pipeline.named_steps['imputer'].transform(X)
        knn = self.pipeline.named_steps['knn']
        n_rows = X_imp.shape[0]
        preds = np.empty(n_rows, dtype=np.float64)
        for start in range(0, n_rows, self.batch_size):
            end = min(start + self.batch_size, n_rows)
            dists, idxs = knn.kneighbors(X_imp[start:end], n_neighbors=knn.n_neighbors + 1)
            dists, idxs = dists[:, 1:], idxs[:, 1:]
            if knn.weights == 'distance':
                w = 1.0 / np.maximum(dists, 1e-12)
                preds[start:end] = np.sum(w * self.y_arr[idxs], axis=1) / np.sum(w, axis=1)
            else:
                preds[start:end] = np.mean(self.y_arr[idxs], axis=1)
        return preds


def compute_complexity_sweep(
    model_title,
    param_values,
    param_labels,
    build_baseline_fn,
    build_tuned_fn,
    X_tr,
    y_tr,
    X_val,
    y_val,
    eval_train_cap=None,
    knn_no_self_train=False,
):
    base_tr, base_val = [], []
    tuned_tr, tuned_val = [], []
    X_tr_eval, y_tr_eval = sample_rows(X_tr, y_tr, eval_train_cap) if eval_train_cap else (X_tr, y_tr)

    print(f"\n--- Model Complexity Sweep: {model_title} ---")
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        for val, lbl in zip(param_values, param_labels):
            m_base = build_baseline_fn(val)
            m_base.fit(X_tr, y_tr)
            base_tr_pred = NoSelfTrainWrapper(m_base, y_tr) if knn_no_self_train else m_base
            b_tr = calc_rmse(y_tr_eval, base_tr_pred.predict(X_tr_eval))
            b_va = calc_rmse(y_val, m_base.predict(X_val))
            del m_base

            m_tuned = build_tuned_fn(val)
            m_tuned.fit(X_tr, y_tr)
            tuned_tr_pred = NoSelfTrainWrapper(m_tuned, y_tr) if knn_no_self_train else m_tuned
            t_tr = calc_rmse(y_tr_eval, tuned_tr_pred.predict(X_tr_eval))
            t_va = calc_rmse(y_val, m_tuned.predict(X_val))
            del m_tuned
            gc.collect()

            base_tr.append(b_tr)
            base_val.append(b_va)
            tuned_tr.append(t_tr)
            tuned_val.append(t_va)
            print(
                f"  param={lbl:>6s} | "
                f"Base Train={b_tr:.4f}, Base Val={b_va:.4f} | "
                f"Tuned Train={t_tr:.4f}, Tuned Val={t_va:.4f}"
            )

    return {
        'title': model_title,
        'labels': param_labels,
        'base_tr': base_tr,
        'base_val': base_val,
        'tuned_tr': tuned_tr,
        'tuned_val': tuned_val,
    }


def draw_complexity_ax(ax, data, x_label, zoom_slice=None, zoom_title=None):
    x = np.arange(len(data['labels']))
    b_tr, b_val = data['base_tr'], data['base_val']
    t_tr, t_val = data['tuned_tr'], data['tuned_val']

    ax.plot(x, b_val, label='Baseline Validation', color='#2E86C1', linestyle=':', marker='s', linewidth=2.0)
    ax.plot(x, b_tr, label='Baseline Train', color='#F39C12', linestyle=':', marker='o', linewidth=1.8)
    ax.plot(x, t_val, label='Tuned Validation', color='#1B4F72', linestyle='-', marker='s', linewidth=2.2)
    ax.plot(x, t_tr, label='Tuned Train', color='#D35400', linestyle='-', marker='o', linewidth=2.0)

    best_b_idx = int(np.argmin(b_val))
    best_t_idx = int(np.argmin(t_val))
    ax.axvline(
        best_b_idx, color='#C0392B', linestyle=':', linewidth=1.3, alpha=0.8,
        label=f"Best Baseline: {data['labels'][best_b_idx]} ({b_val[best_b_idx]:.4f})",
    )
    ax.axvline(
        best_t_idx, color='#1E8449', linestyle='-.', linewidth=1.4, alpha=0.85,
        label=f"Best Tuned: {data['labels'][best_t_idx]} ({t_val[best_t_idx]:.4f})",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(data['labels'])
    ax.set_xlabel(x_label)
    ax.set_ylabel('RMSE (lower is better)')
    ax.set_title(data['title'], fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.55)

    if zoom_slice is not None:
        start_i, end_i = zoom_slice
        all_vals = b_tr + b_val + t_tr + t_val
        y_min, y_max = min(all_vals), max(all_vals)
        y_span = max(y_max - y_min, 0.05)

        is_svd = 'SVD' in data['title']
        is_svm = 'SVM' in data['title']
        ax.set_ylim(y_min - y_span * 0.08, y_max + y_span * (0.52 if is_svd else 0.16))
        ax.legend(loc='upper right' if is_svm else 'upper left', fontsize=7.6, framealpha=0.92)

        if is_svd:
            zoom_rect = [0.46, 0.52, 0.50, 0.42]
        elif is_svm:
            zoom_rect = [0.44, 0.24, 0.52, 0.37]
        else:
            zoom_rect = [0.09, 0.24, 0.52, 0.39]
        axins = ax.inset_axes(zoom_rect)

        xz = x[start_i:end_i]
        axins.plot(xz, b_val[start_i:end_i], color='#2E86C1', linestyle=':', marker='s', linewidth=1.8, markersize=4.5)
        axins.plot(xz, b_tr[start_i:end_i], color='#F39C12', linestyle=':', marker='o', linewidth=1.6, markersize=4.5)
        axins.plot(xz, t_val[start_i:end_i], color='#1B4F72', linestyle='-', marker='s', linewidth=2.0, markersize=4.5)
        axins.plot(xz, t_tr[start_i:end_i], color='#D35400', linestyle='-', marker='o', linewidth=1.8, markersize=4.5)

        if start_i <= best_b_idx < end_i:
            axins.axvline(best_b_idx, color='#C0392B', linestyle=':', linewidth=1.2, alpha=0.8)
        if start_i <= best_t_idx < end_i:
            axins.axvline(best_t_idx, color='#1E8449', linestyle='-.', linewidth=1.3, alpha=0.85)

        z_vals = (
            b_val[start_i:end_i] + b_tr[start_i:end_i]
            + t_val[start_i:end_i] + t_tr[start_i:end_i]
        )
        z_pad = max((max(z_vals) - min(z_vals)) * 0.15, 0.004)
        axins.set_ylim(min(z_vals) - z_pad, max(z_vals) + z_pad)
        axins.set_xticks(xz)
        axins.set_xticklabels(data['labels'][start_i:end_i], fontsize=7.5)
        axins.tick_params(axis='y', labelsize=7.5)
        axins.set_title(zoom_title or 'Zoomed View', fontsize=8.5, pad=3)
        axins.grid(True, linestyle=':', alpha=0.55)
    else:
        ax.legend(loc='best', fontsize=8.0, framealpha=0.92)


def save_single_complexity_plot(data, x_label, out_filename, zoom_slice=None, zoom_title=None):
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    draw_complexity_ax(ax, data, x_label, zoom_slice=zoom_slice, zoom_title=zoom_title)
    plt.tight_layout()
    out_path = os.path.join(PLOT_DIR, out_filename)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot -> {out_path}")


def _cache_path(ds_key):
    return os.path.join(PLOT_DIR, f'.cache_{ds_key}.npz')


def _save_model_cache(ds_key, prefix, data):
    path = _cache_path(ds_key)
    existing = dict(np.load(path, allow_pickle=True)) if os.path.exists(path) else {}
    existing[f'{prefix}_title'] = np.array(data['title'], dtype=object)
    existing[f'{prefix}_labels'] = np.array(data['labels'], dtype=object)
    existing[f'{prefix}_base_tr'] = np.array(data['base_tr'], dtype=np.float64)
    existing[f'{prefix}_base_val'] = np.array(data['base_val'], dtype=np.float64)
    existing[f'{prefix}_tuned_tr'] = np.array(data['tuned_tr'], dtype=np.float64)
    existing[f'{prefix}_tuned_val'] = np.array(data['tuned_val'], dtype=np.float64)
    np.savez(path, **existing)


def _load_model_cache(ds_key, prefix):
    path = _cache_path(ds_key)
    if not os.path.exists(path):
        return None
    npz = np.load(path, allow_pickle=True)
    if f'{prefix}_labels' not in npz:
        return None
    return {
        'title': str(npz[f'{prefix}_title'].item()),
        'labels': [str(v) for v in npz[f'{prefix}_labels'].tolist()],
        'base_tr': npz[f'{prefix}_base_tr'].tolist(),
        'base_val': npz[f'{prefix}_base_val'].tolist(),
        'tuned_tr': npz[f'{prefix}_tuned_tr'].tolist(),
        'tuned_val': npz[f'{prefix}_tuned_val'].tolist(),
    }


def run_for_dataset(ds_key, ds_title, loader, selected_models=('svm', 'svd', 'knn')):
    print(f"\n================ DATASET: {ds_title} ================")
    need_data = any(m in selected_models for m in ('svm', 'svd', 'knn'))
    X_train = y_train = X_val = y_val = None

    if need_data:
        df = loader()
        splits, _ = get_splits(df)
        splits.pop('test', None)
        del df
        gc.collect()
        X_train, y_train = splits['train']
        X_val, y_val = splits['val']

    svm_xlabel = 'Regularization C (simple -> complex)'
    svd_xlabel = 'Number of SVD components (simple -> complex)'
    knn_xlabel = 'Number of neighbours k (simple -> complex)'
    knn_zoom = (0, 6)
    knn_zoom_title = 'Zoom: k = 150 to 15 (RMSE)'
    svm_zoom = (1, 7)
    svm_zoom_title = 'Zoom: C = 1e-4 to 10 (RMSE)'

    # 1. SVM
    if 'svm' in selected_models:
        svm_data = compute_complexity_sweep(
            model_title=f'SVM (LinearSVR) - {ds_title}',
            param_values=[1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0],
            param_labels=['1e-5', '1e-4', '1e-3', '1e-2', '0.1', '1', '10'],
            build_baseline_fn=lambda c: svm_mod.build_model({**svm_mod.BASELINE_PARAMS, 'C': c}),
            build_tuned_fn=lambda c: svm_mod.build_model({**TUNED_SVM_CFG, 'C': c}, TUNED_SVM_KERNEL),
            X_tr=X_train, y_tr=y_train, X_val=X_val, y_val=y_val,
        )
        _save_model_cache(ds_key, 'svm', svm_data)
    else:
        svm_data = _load_model_cache(ds_key, 'svm')

    if svm_data is not None:
        save_single_complexity_plot(
            svm_data, svm_xlabel, f'{ds_key}_svm_complexity_comparison.png',
            zoom_slice=svm_zoom, zoom_title=svm_zoom_title,
        )

    # 2. SVD (up to X_train.shape[1] - 1 = 55 with Poly degree=2)
    if 'svd' in selected_models:
        max_comp = X_train.shape[1] - 1
        print(f"  [SVD] X_train features = {X_train.shape[1]}, sweep max n_components = {max_comp}")
        svd_comp_vals = [c for c in [2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55] if c <= max_comp]
        svd_data = compute_complexity_sweep(
            model_title=f'SVD (TruncatedSVD + Ridge) - {ds_title}',
            param_values=svd_comp_vals,
            param_labels=[str(c) for c in svd_comp_vals],
            build_baseline_fn=lambda n: svd_mod.build_model({**svd_mod.SVD_BASELINE, 'n_components': n}, svd_mod.RIDGE_BASELINE),
            build_tuned_fn=lambda n: svd_mod.build_model({**TUNED_SVD_CFG, 'n_components': n}, TUNED_RIDGE_CFG, TUNED_POLY_CFG),
            X_tr=X_train, y_tr=y_train, X_val=X_val, y_val=y_val,
        )
        _save_model_cache(ds_key, 'svd', svd_data)
    else:
        svd_data = _load_model_cache(ds_key, 'svd')

    if svd_data is not None and ds_key != 'scaled':
        n_svd = len(svd_data['labels'])
        svd_zoom_start = svd_data['labels'].index('30') if '30' in svd_data['labels'] else max(0, n_svd - 6)
        svd_zoom = (svd_zoom_start, n_svd)
        svd_zoom_title = f"Zoom: k = {svd_data['labels'][svd_zoom_start]} to {svd_data['labels'][-1]} (RMSE)"
    else:
        svd_zoom = svd_zoom_title = None

    if svd_data is not None:
        save_single_complexity_plot(
            svd_data, svd_xlabel, f'{ds_key}_svd_complexity_comparison.png',
            zoom_slice=svd_zoom, zoom_title=svd_zoom_title,
        )

    # 3. KNN
    if 'knn' in selected_models:
        X_knn_tr, y_knn_tr = sample_rows(X_train, y_train, 100000)
        X_knn_val, y_knn_val = sample_rows(X_val, y_val, 25000)
        knn_k_vals = [150, 100, 75, 50, 30, 15, 5, 3, 1]
        knn_data = compute_complexity_sweep(
            model_title=f'KNN (KNeighborsRegressor) - {ds_title}',
            param_values=knn_k_vals,
            param_labels=[str(k) for k in knn_k_vals],
            build_baseline_fn=lambda k: knn_mod.build_model({**knn_mod.BASELINE_PARAMS, 'n_neighbors': k}),
            build_tuned_fn=lambda k: knn_mod.build_model({**TUNED_KNN_CFG, 'n_neighbors': k}),
            X_tr=X_knn_tr, y_tr=y_knn_tr, X_val=X_knn_val, y_val=y_knn_val,
            eval_train_cap=20000, knn_no_self_train=True,
        )
        _save_model_cache(ds_key, 'knn', knn_data)
        save_single_complexity_plot(
            knn_data, knn_xlabel, f'{ds_key}_knn_complexity_comparison.png',
            zoom_slice=knn_zoom, zoom_title=knn_zoom_title,
        )
        del X_knn_tr, y_knn_tr, X_knn_val, y_knn_val
    else:
        knn_data = _load_model_cache(ds_key, 'knn')

    # 4. Combined 1x3 figure (uses cached arrays for models not re-swept)
    if all(d is not None for d in (svm_data, svd_data, knn_data)):
        fig, axes = plt.subplots(1, 3, figsize=(20.0, 5.6))
        draw_complexity_ax(axes[0], svm_data, svm_xlabel, zoom_slice=svm_zoom, zoom_title=svm_zoom_title)
        draw_complexity_ax(axes[1], svd_data, svd_xlabel, zoom_slice=svd_zoom, zoom_title=svd_zoom_title)
        draw_complexity_ax(axes[2], knn_data, knn_xlabel, zoom_slice=knn_zoom, zoom_title=knn_zoom_title)
        fig.suptitle(f'Model Complexity Curves ({ds_title}): Baseline (Default) vs Tuned', fontsize=13.5, fontweight='bold')
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        combined_path = os.path.join(PLOT_DIR, f'{ds_key}_all_models_complexity_comparison.png')
        plt.savefig(combined_path, dpi=150)
        plt.close(fig)
        print(f"Saved combined plot -> {combined_path}")
    else:
        print("  [Skipped combined plot] Run once with all 3 models (default) first to build cache.")

    if need_data:
        del splits, X_train, y_train, X_val, y_val
        gc.collect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--models',
        nargs='+',
        default=['svm', 'svd', 'knn'],
        choices=['svm', 'svd', 'knn'],
        help='Models to sweep (default: all)',
    )
    parser.add_argument(
        '--plot-only',
        action='store_true',
        help='Redraw plots from cache without re-running sweeps',
    )
    args = parser.parse_args()
    selected = () if args.plot_only else args.models

    for label, loader in svm_mod.DATASETS:
        upper = label.upper()
        if 'SCALED' in upper:
            ds_key, ds_title = 'scaled', 'Scaled Dataset'
        elif 'PREPROCESSED' in upper:
            ds_key, ds_title = 'preprocessed', 'Preprocessed Dataset'
        else:
            ds_key = label.lower().replace(' ', '_')
            ds_title = label
        run_for_dataset(ds_key, ds_title, loader, selected_models=selected)


if __name__ == '__main__':
    main()