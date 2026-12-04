import csv
import gc
import itertools
import json
import os
import sys
import time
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

from utils import get_splits
from models.knn import build_model, DATASETS, BASELINE_PARAMS

HISTORY_CSV = os.path.join(MODEL_DIR, 'knn_tune_history.csv')

# Proportional split sampling during tuning (25% train fit & eval, 50% val eval)
# With RTX 4050 CUDA active, you can raise these up to 1.0 if desired
TUNE_TRAIN_FRAC = 0.25
VAL_EVAL_FRAC = 0.50

# Stage 1: 2D Grid over n_neighbors and weights
STAGE1_NEIGHBORS = [5, 15, 30, 50, 75, 100, 150]
STAGE1_WEIGHTS = ['uniform', 'distance']

# Stage 2: Sequential refinement
STAGE2_SWEEPS = [
    ('p', [1, 2]),
    ('leaf_size', [15, 30, 50]),
]


# Detect GPU backend (cuML / PyTorch CUDA) with automatic CPU fallback
def setup_gpu():
    try:
        import cuml.accel
        cuml.accel.install()
        return True, "GPU (cuML CUDA acceleration)"
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            return True, f"GPU ({torch.cuda.get_device_name(0)} | PyTorch CUDA)"
    except Exception:
        pass
    return False, "CPU (scikit-learn | no CUDA GPU detected)"


USE_GPU, DEVICE_LABEL = setup_gpu()


# Compute clipped RMSE within the valid 1-5 rating range (uses GPU if available)
def calc_rmse(y_true, y_pred):
    if USE_GPU:
        try:
            import torch
            if torch.cuda.is_available():
                yt = torch.as_tensor(np.array(y_true, copy=True), device='cuda', dtype=torch.float32)
                yp = torch.clamp(torch.as_tensor(np.asarray(y_pred), device='cuda', dtype=torch.float32), 1.0, 5.0)
                return float(torch.sqrt(torch.mean((yt - yp) ** 2)).item())
        except Exception:
            pass
    return float(np.sqrt(mean_squared_error(y_true, np.clip(y_pred, 1, 5))))


# Sample a fraction of rows (0.0 to 1.0) with a fixed seed; returns full split when frac >= 1.0
def sample_frac(X, y, meta_df, frac, seed=42):
    n = max(int(len(y) * frac), 1)
    if frac >= 1.0 or n >= len(y):
        return X, y, meta_df
    idx = np.random.default_rng(seed).choice(len(y), size=n, replace=False)
    X_sub = X.iloc[idx] if hasattr(X, 'iloc') else X[idx]
    y_sub = y.iloc[idx] if hasattr(y, 'iloc') else y[idx]
    meta_sub = meta_df.iloc[idx].reset_index(drop=True) if meta_df is not None else None
    return X_sub, y_sub, meta_sub


# GPU-accelerated KNN predictor (6 GB VRAM-safe batched torch.cdist + topk on CUDA, with CPU fallback)
class GpuKnnPredictor:
    def __init__(self, pipeline, X_fit, y_fit, exclude_self=False):
        self.pipeline = pipeline
        self.y_arr = np.asarray(y_fit, dtype=np.float32)
        self.exclude_self = exclude_self
        self.batch_size = max(64, min(512, 80_000_000 // max(len(self.y_arr), 1)))
        self.use_cuda = False

        if USE_GPU:
            try:
                import torch
                if torch.cuda.is_available() and hasattr(pipeline, 'named_steps') and 'knn' in pipeline.named_steps:
                    X_imp = pipeline.named_steps['imputer'].transform(X_fit) if 'imputer' in pipeline.named_steps else np.asarray(X_fit)
                    self.X_fit_gpu = torch.as_tensor(np.asarray(X_imp, dtype=np.float32), device='cuda')
                    self.y_fit_gpu = torch.as_tensor(self.y_arr, device='cuda')
                    self.use_cuda = True
            except Exception:
                self.use_cuda = False

    def precompute_topk(self, X, k_max, p_norm=2.0):
        if not self.use_cuda:
            return None, None
        try:
            import torch
            X_imp = self.pipeline.named_steps['imputer'].transform(X) if 'imputer' in self.pipeline.named_steps else np.asarray(X)
            X_q = np.asarray(X_imp, dtype=np.float32)
            n_rows = X_q.shape[0]
            k_req = k_max + (1 if self.exclude_self else 0)
            all_d = np.empty((n_rows, k_max), dtype=np.float32)
            all_y = np.empty((n_rows, k_max), dtype=np.float32)

            with torch.no_grad():
                for start in range(0, n_rows, self.batch_size):
                    end = min(start + self.batch_size, n_rows)
                    qb = torch.as_tensor(X_q[start:end], device='cuda')
                    dists = torch.cdist(qb, self.X_fit_gpu, p=float(p_norm))
                    top_d, top_i = torch.topk(dists, k=k_req, largest=False, sorted=True)
                    if self.exclude_self:
                        top_d, top_i = top_d[:, 1:], top_i[:, 1:]
                    all_d[start:end] = top_d.cpu().numpy()
                    all_y[start:end] = self.y_fit_gpu[top_i].cpu().numpy()
            return all_d, all_y
        except RuntimeError:
            self.release()
            return None, None

    def predict(self, X):
        if self.use_cuda:
            try:
                import torch
                knn = self.pipeline.named_steps['knn']
                X_imp = self.pipeline.named_steps['imputer'].transform(X) if 'imputer' in self.pipeline.named_steps else np.asarray(X)
                X_q = np.asarray(X_imp, dtype=np.float32)
                n_rows = X_q.shape[0]
                preds = np.empty(n_rows, dtype=np.float64)
                k_req = knn.n_neighbors + (1 if self.exclude_self else 0)
                p_norm = float(getattr(knn, 'p', 2))

                with torch.no_grad():
                    for start in range(0, n_rows, self.batch_size):
                        end = min(start + self.batch_size, n_rows)
                        qb = torch.as_tensor(X_q[start:end], device='cuda')
                        dists = torch.cdist(qb, self.X_fit_gpu, p=p_norm)
                        top_d, top_i = torch.topk(dists, k=k_req, largest=False, sorted=True)
                        if self.exclude_self:
                            top_d, top_i = top_d[:, 1:], top_i[:, 1:]
                        nb_y = self.y_fit_gpu[top_i]
                        if knn.weights == 'distance':
                            w = 1.0 / torch.clamp(top_d, min=1e-12)
                            out = torch.sum(w * nb_y, dim=1) / torch.sum(w, dim=1)
                        else:
                            out = torch.mean(nb_y, dim=1)
                        preds[start:end] = out.cpu().numpy()
                return preds
            except RuntimeError:
                self.release()

        # CPU fallback
        if not self.exclude_self:
            return self.pipeline.predict(X)
        X_imp = self.pipeline.named_steps['imputer'].transform(X)
        knn = self.pipeline.named_steps['knn']
        n_rows = X_imp.shape[0]
        preds = np.empty(n_rows, dtype=np.float64)
        for start in range(0, n_rows, 50000):
            end = min(start + 50000, n_rows)
            dists, idxs = knn.kneighbors(X_imp[start:end], n_neighbors=knn.n_neighbors + 1)
            dists, idxs = dists[:, 1:], idxs[:, 1:]
            if knn.weights == 'distance':
                w = 1.0 / np.maximum(dists, 1e-12)
                preds[start:end] = np.sum(w * self.y_arr[idxs], axis=1) / np.sum(w, axis=1)
            else:
                preds[start:end] = np.mean(self.y_arr[idxs], axis=1)
        return preds

    def release(self):
        if self.use_cuda:
            import torch
            del self.X_fit_gpu, self.y_fit_gpu
            torch.cuda.empty_cache()
            self.use_cuda = False


# Predict from precomputed top-k neighbor distances and target values
def predict_from_topk(dists, nb_y, k, weights):
    d = dists[:, :k]
    y = nb_y[:, :k]
    if weights == 'distance':
        w = 1.0 / np.maximum(d, 1e-12)
        return np.sum(w * y, axis=1) / np.sum(w, axis=1)
    return np.mean(y, axis=1)


# Log RMSE-only tuning step into the model's history CSV
def log_tune_history(target_path, stage, label, train_rmse, val_rmse, fit_time, cfg):
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    write_header = not os.path.exists(target_path) or os.path.getsize(target_path) == 0
    with open(target_path, 'a', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(['Stage', 'Model', 'Train RMSE', 'Val RMSE', 'Fit Time (s)', 'Parameters'])
        writer.writerow([stage, label, f'{train_rmse:.4f}', f'{val_rmse:.4f}', f'{fit_time:.2f}', json.dumps(cfg)])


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
def save_knn_2d_sensitivity(grid_records, label):
    weights_list = sorted({r['weights'] for r in grid_records})
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    best_overall = min(grid_records, key=lambda r: r['val_rmse'])
    all_vals = []

    for w in weights_list:
        pts = sorted([(r['n_neighbors'], r['val_rmse']) for r in grid_records if r['weights'] == w])
        ks = [p[0] for p in pts]
        rmses = [p[1] for p in pts]
        all_vals.extend(rmses)

        min_idx = int(np.argmin(rmses))
        line, = ax.plot(
            ks,
            rmses,
            marker='o',
            linewidth=1.8,
            label=f'weights={w} (k={ks[min_idx]}, best={rmses[min_idx]:.4f})'
        )
        ax.plot(
            ks[min_idx],
            rmses[min_idx],
            marker='*',
            markersize=13,
            color=line.get_color(),
            markeredgecolor='black',
            markeredgewidth=0.8,
            zorder=5
        )

    ymin, ymax = min(all_vals), max(all_vals)
    span = max(ymax - ymin, 0.002)
    ax.set_ylim(ymin - span * 0.28, ymax + span * 0.20)
    ax.set_xlabel('Number of Neighbors (k)')
    ax.set_ylabel('Validation RMSE (lower is better)')
    ax.set_title(f'KNN Sensitivity: n_neighbors vs weights ({label})\nStars indicate optimal k per weighting scheme')
    ax.legend(loc='upper right', fontsize=8.5, framealpha=0.92)
    ax.grid(True, linestyle='--', alpha=0.6)

    ax.annotate(
        f"Best: weights={best_overall['weights']}\nk={best_overall['n_neighbors']}, RMSE={best_overall['val_rmse']:.4f}",
        xy=(best_overall['n_neighbors'], best_overall['val_rmse']),
        xytext=(-85, -26),
        textcoords='offset points',
        fontsize=8.5,
        fontweight='bold',
        ha='left',
        va='top',
        bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='red', lw=1.2, alpha=0.95),
        arrowprops=dict(arrowstyle='->', color='red', lw=1.1, connectionstyle='arc3,rad=-0.15'),
        zorder=6
    )

    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "knn_2d_sensitivity.png"), dpi=150)
    plt.close(fig)


# Plot Stage 2 parameter results (grouped bars for categorical, two lines for numeric)
def save_stage2_plot(raw_vals, train_rmses, val_rmses, param_name, label):
    is_cat = param_name in {'p', 'metric', 'weights', 'algorithm'} or any(isinstance(v, (str, bool)) for v in raw_vals)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    best_idx = int(np.argmin(val_rmses))

    if is_cat:
        x = np.arange(len(raw_vals))
        w = 0.35
        if param_name == 'p':
            x_labels = ['Manhattan (p=1)' if v == 1 else ('Euclidean (p=2)' if v == 2 else str(v)) for v in raw_vals]
        else:
            x_labels = [str(v) for v in raw_vals]

        b1 = ax.bar(x - w / 2, train_rmses, w, label='Train RMSE', color='#4C72B0')
        b2 = ax.bar(x + w / 2, val_rmses, w, label='Validation RMSE', color='#DD8452')

        for rect in list(b1) + list(b2):
            h = rect.get_height()
            ax.annotate(f'{h:.4f}', xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=8.5)

        all_v = train_rmses + val_rmses
        ymin, ymax = min(all_v), max(all_v)
        pad = max((ymax - ymin) * 0.25, 0.005)
        ax.set_ylim(max(0.0, ymin - pad), ymax + pad)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        ax.set_ylabel('RMSE')
        ax.legend(loc='best', fontsize=8.5)
        ax.grid(True, axis='y', linestyle='--', alpha=0.6)
    else:
        nums = [float(v) for v in raw_vals]
        all_v = train_rmses + val_rmses
        ymin, ymax = min(all_v), max(all_v)
        pad = max((ymax - ymin) * 0.30, 0.004)
        ax.plot(nums, train_rmses, marker='o', linewidth=1.8, color='#4C72B0', label='Train RMSE')
        ax.plot(nums, val_rmses, marker='s', linewidth=1.8, color='#DD8452', label='Validation RMSE')
        ax.plot(nums[best_idx], val_rmses[best_idx], marker='*', linestyle='None', markersize=14,
                color='#D62728', markeredgecolor='black', zorder=5,
                label=f'Best Val={raw_vals[best_idx]} ({val_rmses[best_idx]:.4f})')
        for xv, tr_v, val_v in zip(nums, train_rmses, val_rmses):
            ax.annotate(f'{val_v:.4f}', (xv, val_v), textcoords='offset points', xytext=(0, 7), ha='center', fontsize=8)
            ax.annotate(f'{tr_v:.4f}', (xv, tr_v), textcoords='offset points', xytext=(0, -13), ha='center', fontsize=8)
        ax.set_ylim(max(0.0, ymin - pad), ymax + pad)
        ax.set_ylabel('RMSE (lower is better)')
        ax.legend(loc='best', fontsize=8.5, framealpha=0.92)
        ax.grid(True, linestyle='--', alpha=0.6)

    ax.set_xlabel(param_name)
    ax.set_title(f'KNN: {param_name} Tuning ({label})')
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, f"knn_{param_name}.png"), dpi=150)
    plt.close(fig)


# Plot train vs. validation RMSE across increasing training sizes
def save_learning_curve(best_cfg, X_train, y_train, X_val_tune, y_val_tune, label):
    sizes, train_curve, val_curve = [], [], []
    for frac in (0.2, 0.4, 0.6, 0.8, 1.0):
        X_part, y_part, _ = sample_frac(X_train, y_train, None, frac)
        model = build_model(best_cfg)
        model.fit(X_part, y_part)
        X_eval, y_eval, _ = sample_frac(X_part, y_part, None, TUNE_TRAIN_FRAC)

        tr_pred = GpuKnnPredictor(model, X_part, y_part, exclude_self=True)
        val_pred = GpuKnnPredictor(model, X_part, y_part, exclude_self=False)
        sizes.append(len(y_part))
        train_curve.append(calc_rmse(y_eval, tr_pred.predict(X_eval)))
        val_curve.append(calc_rmse(y_val_tune, val_pred.predict(X_val_tune)))
        tr_pred.release()
        val_pred.release()
        del model
        gc.collect()

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ax.plot(sizes, train_curve, label='Train RMSE', marker='o', linewidth=1.8, color='#4C72B0')
    ax.plot(sizes, val_curve, label='Validation RMSE', marker='s', linewidth=1.8, color='#DD8452')
    ax.set_xlabel('Training Set Size')
    ax.set_ylabel('RMSE (lower is better)')
    ax.set_title(f'KNN: Learning Curve ({label})')
    ax.legend(loc='best', fontsize=8.5, framealpha=0.92)
    ax.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "knn_learning.png"), dpi=150)
    plt.close(fig)


# Run staged tuning (RMSE-only on SCALED train/val), save plots and tuning history CSV only
def tune_knn():
    best_cfg = dict(BASELINE_PARAMS)
    print(f"\n[Device] {DEVICE_LABEL}")

    for label, loader in DATASETS:
        if "SCALED" not in label.upper():
            continue

        print(f"\n=== TUNING {label} (2D GRID + SEQUENTIAL REFINEMENT | RMSE-ONLY) ===")

        df = loader()
        splits, meta = get_splits(df)
        splits.pop('test', None)  # Guarantee test split cannot be accessed during tuning
        meta.pop('test', None)
        del df
        gc.collect()

        X_train, y_train = splits['train']
        X_val, y_val = splits['val']

        X_fit, y_fit, _ = sample_frac(X_train, y_train, meta['train'], TUNE_TRAIN_FRAC)
        X_tr_eval, y_tr_eval = X_fit, y_fit
        X_val_tune, y_val_tune, _ = sample_frac(X_val, y_val, meta['val'], VAL_EVAL_FRAC)
        print(f"Split usage: Train fit & eval = {len(y_fit):,}/{len(y_train):,} ({TUNE_TRAIN_FRAC:.0%}) | Val eval = {len(y_val_tune):,}/{len(y_val):,} ({VAL_EVAL_FRAC:.0%})")

        # Stage 1: 2D Grid over (n_neighbors, weights) — uses GPU top-k caching when CUDA is available
        print("\n--- Stage 1: 2D Grid (n_neighbors x weights) ---")
        grid_records = []
        best_val = float('inf')

        k_max = max(STAGE1_NEIGHBORS)
        p_base = float(BASELINE_PARAMS.get('p', 2))
        cached_tr_d = cached_tr_y = cached_val_d = cached_val_y = None
        base_fit_time = 0.0

        if USE_GPU:
            base_model = build_model({**BASELINE_PARAMS, 'n_neighbors': k_max})
            t0 = time.time()
            base_model.fit(X_fit, y_fit)
            base_fit_time = time.time() - t0
            tr_cache = GpuKnnPredictor(base_model, X_fit, y_fit, exclude_self=True)
            val_cache = GpuKnnPredictor(base_model, X_fit, y_fit, exclude_self=False)
            if tr_cache.use_cuda:
                print(f"  [GPU Cache] Precomputing top-{k_max} neighbors once on CUDA (p={p_base:g})...")
                cached_tr_d, cached_tr_y = tr_cache.precompute_topk(X_tr_eval, k_max, p_norm=p_base)
                cached_val_d, cached_val_y = val_cache.precompute_topk(X_val_tune, k_max, p_norm=p_base)
            tr_cache.release()
            val_cache.release()
            del base_model
            gc.collect()

        for k, w in itertools.product(STAGE1_NEIGHBORS, STAGE1_WEIGHTS):
            full_cfg = {**BASELINE_PARAMS, 'n_neighbors': k, 'weights': w}
            if cached_tr_d is not None and cached_val_d is not None:
                start = time.time()
                train_rmse = calc_rmse(y_tr_eval, predict_from_topk(cached_tr_d, cached_tr_y, k, w))
                val_rmse = calc_rmse(y_val_tune, predict_from_topk(cached_val_d, cached_val_y, k, w))
                fit_time = base_fit_time + (time.time() - start)
            else:
                model = build_model(full_cfg)
                start = time.time()
                model.fit(X_fit, y_fit)
                fit_time = time.time() - start

                tr_pred = GpuKnnPredictor(model, X_fit, y_fit, exclude_self=True)
                val_pred = GpuKnnPredictor(model, X_fit, y_fit, exclude_self=False)
                train_rmse = calc_rmse(y_tr_eval, tr_pred.predict(X_tr_eval))
                val_rmse = calc_rmse(y_val_tune, val_pred.predict(X_val_tune))
                tr_pred.release()
                val_pred.release()
                del model
                gc.collect()

            log_tune_history(HISTORY_CSV, 'Stage1', label, train_rmse, val_rmse, fit_time, full_cfg)
            grid_records.append({
                'dataset': label,
                'n_neighbors': k,
                'weights': w,
                'train_rmse': train_rmse,
                'val_rmse': val_rmse,
                'fit_time_s': fit_time,
            })
            print(f"  [k={k:3d} | weights={w:<8}] | Train RMSE {train_rmse:.4f} | Val RMSE {val_rmse:.4f} | Time {fit_time:6.2f}s")

            if val_rmse < best_val:
                best_val = val_rmse
                best_cfg = dict(full_cfg)

        del cached_tr_d, cached_tr_y, cached_val_d, cached_val_y
        gc.collect()

        save_knn_2d_sensitivity(grid_records, label)
        print(f"  >> Best Stage 1 | k={best_cfg['n_neighbors']} | weights={best_cfg['weights']} | Val RMSE={best_val:.4f}")
        print_leaderboard(f"STAGE 1 LEADERBOARD (VALIDATION ONLY) | {label}", grid_records, sort_by='val_rmse')

        # Stage 2: Sequential refinement — RMSE-only, test split untouched
        for param_name, values in STAGE2_SWEEPS:
            print(f"\n--- Stage 2: Tuning {param_name} ---")
            train_rmses, val_rmses, raw_vals, stage_records = [], [], [], []
            stage_best_val = float('inf')
            stage_best_param = values[0]

            for val in values:
                full_cfg = {**best_cfg, param_name: val}
                model = build_model(full_cfg)
                start = time.time()
                model.fit(X_fit, y_fit)
                fit_time = time.time() - start

                tr_pred = GpuKnnPredictor(model, X_fit, y_fit, exclude_self=True)
                val_pred = GpuKnnPredictor(model, X_fit, y_fit, exclude_self=False)
                train_rmse = calc_rmse(y_tr_eval, tr_pred.predict(X_tr_eval))
                val_rmse = calc_rmse(y_val_tune, val_pred.predict(X_val_tune))
                tr_pred.release()
                val_pred.release()

                log_tune_history(HISTORY_CSV, f'Stage2:{param_name}', label, train_rmse, val_rmse, fit_time, full_cfg)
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
                print(f"  [{param_name:<10} | val={str(val):<6}] | Train RMSE {train_rmse:.4f} | Val RMSE {val_rmse:.4f} | Time {fit_time:6.2f}s")

                if val_rmse < stage_best_val:
                    stage_best_val = val_rmse
                    stage_best_param = val

                del model
                gc.collect()

            best_cfg[param_name] = stage_best_param
            save_stage2_plot(raw_vals, train_rmses, val_rmses, param_name, label)
            print(f"  >> Best {param_name}={stage_best_param} | Val RMSE={stage_best_val:.4f}")
            print_leaderboard(f"STAGE 2 LEADERBOARD: {param_name} (VALIDATION ONLY)", stage_records, sort_by='val_rmse')

        save_learning_curve(best_cfg, X_train, y_train, X_val_tune, y_val_tune, label)
        print(f"\nBest KNN config (locked): {best_cfg}")
        print(f"Saved KNN tuning history to '{HISTORY_CSV}'")
        del splits, meta, X_train, y_train, X_val, y_val, X_fit, y_fit, X_val_tune, y_val_tune, X_tr_eval, y_tr_eval
        gc.collect()


if __name__ == "__main__":
    tune_knn()