"""
Neural Collaborative Filtering (NeuMF) Complexity Comparison & Model Evaluation.

- `main()` runs both Baseline and Tuned NeuMF configurations for a fixed 24 epochs
  across datasets (no early stopping), evaluates across train/val/test splits, and saves:
- `results/model_evaluation_results.csv`     : Full train/val/test metrics & metadata.
- `results/ncf_baseline_vs_tuned_history.csv`: Epoch-by-epoch Train & Val RMSE curves.
- `generate_plots_from_csv()` reads those saved CSV files, prints summary tables,
  and generates both the epoch learning-curve plots and the RMSE vs. `n_parameters`
  complexity comparison plot manually without re-running models.
"""
import copy
import csv
import gc
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from preprocessing import load_ratings_scaled, load_ratings_preprocessed
from utils import NON_FEATURE_COLS, track_resources

SEED = 42
FIXED_EPOCHS = 24
RATING_MIN, RATING_MAX = 1.0, 5.0
RELEVANCE_THRESHOLD = 4.0
TOP_K = 20

LEAKY_COLS = ['user_avg', 'movie_avg']

DATASETS = [
    ('NCF_PREPROCESSED', load_ratings_preprocessed),
    ('NCF_SCALED', load_ratings_scaled),
]

DATASET_DISPLAY_NAMES = {
    'NCF_PREPROCESSED': 'Preprocessed',
    'NCF_SCALED': 'Scaled',
}

RESULTS_DIR = Path(__file__).resolve().parent / "tuning" / "ncf"
EVAL_CSV_PATH = RESULTS_DIR / "model_evaluation_results.csv"
HISTORY_CSV_PATH = RESULTS_DIR / "ncf_baseline_vs_tuned_history.csv"

# =====================================================================
# Model Configurations
# =====================================================================

BASELINE_CONFIG = {
    'name': 'Baseline',
    'embed_dim': 32,
    'mlp_layers': (64, 32, 16),
    'dropout': 0.2,
    'lr': 0.001,
    'weight_decay': 0.00001,
    'batch_size': 1024,
    'optimizer': 'Adam',
    'activation': 'ReLU',
}

TUNED_CONFIG = {
    'name': 'Tuned',
    'embed_dim': 50,
    'mlp_layers': (512, 256, 128, 64),
    'dropout': 0.2,
    'lr': 0.0005,
    'weight_decay': 0.00001,
    'batch_size': 1024,
    'optimizer': 'RMSProp',
    'activation': 'PReLU',
}


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =====================================================================
# Data
# =====================================================================

def prepare_data(df, device, split_names=('train', 'val', 'test')):
    """Maps ids to contiguous indices and builds tensors per requested split."""
    user_index = {u: i for i, u in enumerate(np.sort(df['userId'].unique()))}
    movie_index = {m: i for i, m in enumerate(np.sort(df['movieId'].unique()))}

    feature_cols = [c for c in df.columns
                    if c not in NON_FEATURE_COLS and c not in LEAKY_COLS]
    features = df[feature_cols].fillna(0).to_numpy(dtype=np.float32)

    users = df['userId'].map(user_index).to_numpy(dtype=np.int64)
    movies = df['movieId'].map(movie_index).to_numpy(dtype=np.int64)
    ratings = df['rating'].to_numpy(dtype=np.float32)

    splits = {}
    for name in split_names:
        mask = (df['split'] == name).to_numpy()
        splits[name] = {
            'user': torch.from_numpy(users[mask]).to(device),
            'movie': torch.from_numpy(movies[mask]).to(device),
            'features': torch.from_numpy(features[mask]).to(device),
            'rating': torch.from_numpy(ratings[mask]).to(device),
        }

    info = {
        'n_users': len(user_index),
        'n_movies': len(movie_index),
        'n_features': len(feature_cols),
        'global_mean': float(ratings[(df['split'] == 'train').to_numpy()].mean()),
    }
    print(f"Users: {info['n_users']:,} | Movies: {info['n_movies']:,} | "
          f"Side features: {info['n_features']}")
    return splits, info


# =====================================================================
# Model & Helpers
# =====================================================================

def get_activation(name):
    if name == 'ReLU':
        return nn.ReLU()
    elif name == 'PReLU':
        return nn.PReLU()
    raise ValueError(f"Unsupported activation: {name}")


def get_optimizer(name, parameters, lr, weight_decay):
    if name == 'Adam':
        return torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)
    elif name == 'RMSProp':
        return torch.optim.RMSprop(parameters, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {name}")


class NCF(nn.Module):
    """NeuMF: a GMF branch (element-wise product) + an MLP branch, fused by a linear head."""

    def __init__(self, n_users, n_movies, n_features=0, embed_dim=32,
                 mlp_layers=(64, 32, 16), dropout=0.2, activation='ReLU',
                 global_mean=3.5):
        super().__init__()
        self.n_features = n_features

        self.user_gmf = nn.Embedding(n_users, embed_dim)
        self.movie_gmf = nn.Embedding(n_movies, embed_dim)
        self.user_mlp = nn.Embedding(n_users, embed_dim)
        self.movie_mlp = nn.Embedding(n_movies, embed_dim)

        layers, in_dim = [], 2 * embed_dim + n_features
        for out_dim in mlp_layers:
            layers += [
                nn.Linear(in_dim, out_dim),
                get_activation(activation),
                nn.Dropout(dropout),
            ]
            in_dim = out_dim
        self.mlp = nn.Sequential(*layers)

        self.head = nn.Linear(embed_dim + mlp_layers[-1], 1)
        nn.init.constant_(self.head.bias, global_mean)

        for emb in (self.user_gmf, self.movie_gmf, self.user_mlp, self.movie_mlp):
            nn.init.normal_(emb.weight, std=0.01)

    def forward(self, user, movie, features=None):
        gmf = self.user_gmf(user) * self.movie_gmf(movie)
        mlp_in = [self.user_mlp(user), self.movie_mlp(movie)]
        if self.n_features > 0:
            mlp_in.append(features)
        mlp = self.mlp(torch.cat(mlp_in, dim=1))
        return self.head(torch.cat([gmf, mlp], dim=1)).squeeze(1)


class NCFPredictor:
    def __init__(self, model, data, use_features, batch_size=8192):
        self.model, self.data = model, data
        self.use_features, self.batch_size = use_features, batch_size

    @torch.no_grad()
    def predict(self, X):
        self.model.eval()
        idx_all = torch.as_tensor(np.asarray(X).ravel(), dtype=torch.long,
                                  device=self.data['user'].device)
        out = []
        for s in range(0, len(idx_all), self.batch_size):
            idx = idx_all[s:s + self.batch_size]
            feats = self.data['features'][idx] if self.use_features else None
            out.append(self.model(self.data['user'][idx], self.data['movie'][idx], feats))
        return torch.cat(out).clamp(RATING_MIN, RATING_MAX).cpu().numpy()


# =====================================================================
# Metrics & Training
# =====================================================================

def compute_ranking_metrics(users, y_true, y_pred, k=TOP_K, threshold=RELEVANCE_THRESHOLD):
    """
    Computes macro-averaged Precision@K, Recall@K, and F1@K across users
    with at least one relevant item (y_true >= threshold).
    """
    order = np.argsort(users, kind='mergesort')
    users_s = users[order]
    true_s = y_true[order]
    pred_s = y_pred[order]

    _, start_idx, counts = np.unique(users_s, return_index=True, return_counts=True)

    precisions, recalls, f1s = [], [], []
    for start, count in zip(start_idx, counts):
        u_true = true_s[start:start + count]
        u_pred = pred_s[start:start + count]

        relevant_mask = u_true >= threshold
        n_rel = int(relevant_mask.sum())
        if n_rel == 0:
            continue

        top_idx = np.argsort(-u_pred, kind='mergesort')[:k]
        hits = int(relevant_mask[top_idx].sum())

        p_at_k = hits / min(k, count)
        r_at_k = hits / n_rel
        f1_at_k = (2.0 * p_at_k * r_at_k / (p_at_k + r_at_k)) if (p_at_k + r_at_k) > 0 else 0.0

        precisions.append(p_at_k)
        recalls.append(r_at_k)
        f1s.append(f1_at_k)

    if not precisions:
        return 0.0, 0.0, 0.0
    return float(np.mean(precisions)), float(np.mean(recalls)), float(np.mean(f1s))


def compute_split_metrics(split_data, y_pred):
    """Computes regression, discrete classification accuracy, and top-20 ranking metrics."""
    y_true = split_data['rating'].cpu().numpy()
    users = split_data['user'].cpu().numpy()

    diff = y_pred - y_true
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))

    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    pred_cls = np.clip(np.rint(y_pred), RATING_MIN, RATING_MAX)
    true_cls = np.rint(y_true)
    cls_acc = float(np.mean(pred_cls == true_cls))

    p20, r20, f1_20 = compute_ranking_metrics(users, y_true, y_pred, k=TOP_K, threshold=RELEVANCE_THRESHOLD)

    return {
        'RMSE': round(rmse, 4),
        'MAE': round(mae, 4),
        'R2': round(r2, 4),
        'Classification Accuracy': round(cls_acc, 4),
        'Precision@20': round(p20, 4),
        'Recall@20': round(r20, 4),
        'F1@20': round(f1_20, 4),
    }


def train_and_evaluate_config(config, splits, info, device, use_features=True):
    """
    Trains a configuration for a fixed 24 epochs (no early stopping), restores
    best-epoch weights, and returns (model, train_meta, epoch_history).
    """
    set_seed()
    train, val = splits['train'], splits['val']
    n_train = len(train['rating'])

    best_rmse = float('inf')
    best_epoch = 0
    best_state = None
    epochs_run = 0
    epoch_history = []

    with track_resources(device) as train_res:
        model = NCF(
            n_users=info['n_users'],
            n_movies=info['n_movies'],
            n_features=info['n_features'] if use_features else 0,
            embed_dim=config['embed_dim'],
            mlp_layers=config['mlp_layers'],
            dropout=config['dropout'],
            activation=config['activation'],
            global_mean=info['global_mean'],
        ).to(device)

        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        optimizer = get_optimizer(
            config['optimizer'],
            model.parameters(),
            lr=config['lr'],
            weight_decay=config['weight_decay'],
        )
        loss_fn = nn.MSELoss()
        val_pred_model = NCFPredictor(model, val, use_features)

        for epoch in range(1, FIXED_EPOCHS + 1):
            model.train()
            perm = torch.randperm(n_train, device=device)
            running_loss = 0.0
            batch_size = config['batch_size']

            for start in range(0, n_train, batch_size):
                idx = perm[start:start + batch_size]
                feats = train['features'][idx] if use_features else None
                pred = model(train['user'][idx], train['movie'][idx], feats)
                loss = loss_fn(pred, train['rating'][idx])

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * len(idx)

            epochs_run = epoch
            train_rmse = float((running_loss / n_train) ** 0.5)
            val_preds_np = val_pred_model.predict(np.arange(len(val['rating'])))
            val_p = torch.from_numpy(val_preds_np).to(device)
            val_rmse = float(torch.sqrt(((val_p - val['rating']) ** 2).mean()))

            epoch_history.append({
                'epoch': epoch,
                'train_rmse': train_rmse,
                'val_rmse': val_rmse,
            })

            print(f"[{config['name']}] Epoch {epoch:02d}/{FIXED_EPOCHS:02d} | "
                  f"train RMSE {train_rmse:.4f} | val RMSE {val_rmse:.4f}")

            if val_rmse < best_rmse - 1e-4:
                best_rmse = val_rmse
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)

    del optimizer
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    train_meta = {
        'best_epoch': best_epoch,
        'epochs_run': epochs_run,
        'best_val_rmse': round(best_rmse, 4),
        'n_parameters': n_params,
        'train_time_s': round(float(train_res['time_s']), 2),
        'train_mem_mb': round(float(train_res['mem_mb']), 2),
    }
    print(f"[{config['name']}] Best epoch: {best_epoch}/{epochs_run} (val RMSE {best_rmse:.4f}) | "
          f"Time: {train_meta['train_time_s']}s | Mem: {train_meta['train_mem_mb']}MB")
    return model, train_meta, epoch_history


# =====================================================================
# Main Execution (Model Training, Evaluation & CSV Export Only — No Plots)
# =====================================================================

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dataset_name_map = {
        'NCF_PREPROCESSED': 'preprocessed',
        'NCF_SCALED': 'scaled',
    }

    eval_fieldnames = [
        'Algorithm',
        'Dataset',
        'Model',
        'Split',
        'RMSE',
        'MAE',
        'R2',
        'Classification Accuracy',
        'Precision@20',
        'Recall@20',
        'F1@20',
        'Training Time (s)',
        'Training Memory (MB)',
        'Predict Time (s)',
        'Predict Memory (MB)',
        'Parameters',
    ]

    history_fieldnames = [
        'Dataset_Label',
        'Dataset',
        'Model',
        'Epoch',
        'Train_RMSE',
        'Val_RMSE',
        'Best_Epoch',
    ]

    all_eval_rows = []
    all_history_rows = []
    use_features = True

    for label, loader in DATASETS:
        ds_short = dataset_name_map.get(label, label.lower())
        print(f"\n{'=' * 65}\n=== DATASET: {label} ({ds_short}) ===\n{'=' * 65}")

        df = loader()
        splits, info = prepare_data(df, device, split_names=('train', 'val', 'test'))
        del df
        gc.collect()

        for cfg in (BASELINE_CONFIG, TUNED_CONFIG):
            model_name = cfg['name']
            print(f"\n--- Running {model_name} Configuration ({FIXED_EPOCHS} Epochs) ---")

            model, train_meta, epoch_history = train_and_evaluate_config(
                cfg, splits, info, device, use_features=use_features
            )

            for rec in epoch_history:
                all_history_rows.append({
                    'Dataset_Label': label,
                    'Dataset': ds_short,
                    'Model': model_name,
                    'Epoch': rec['epoch'],
                    'Train_RMSE': round(rec['train_rmse'], 6),
                    'Val_RMSE': round(rec['val_rmse'], 6),
                    'Best_Epoch': train_meta['best_epoch'],
                })

            params_dict = {
                'embed_dim': cfg['embed_dim'],
                'mlp_layers': list(cfg['mlp_layers']),
                'dropout': cfg['dropout'],
                'lr': cfg['lr'],
                'weight_decay': cfg['weight_decay'],
                'batch_size': cfg['batch_size'],
                'optimizer': cfg['optimizer'],
                'activation': cfg['activation'],
                'best_epoch': train_meta['best_epoch'],
                'epochs_run': train_meta['epochs_run'],
                'n_parameters': train_meta['n_parameters'],
                'use_side_features': use_features,
            }
            params_json = json.dumps(params_dict)

            for split_name in ('train', 'val', 'test'):
                split_data = splits[split_name]
                predictor = NCFPredictor(model, split_data, use_features=use_features)
                indices = np.arange(len(split_data['rating']))

                with track_resources(device) as pred_res:
                    preds = predictor.predict(indices)

                metrics = compute_split_metrics(split_data, preds)

                row = {
                    'Algorithm': 'NCF',
                    'Dataset': ds_short,
                    'Model': model_name,
                    'Split': split_name,
                    'RMSE': metrics['RMSE'],
                    'MAE': metrics['MAE'],
                    'R2': metrics['R2'],
                    'Classification Accuracy': metrics['Classification Accuracy'],
                    'Precision@20': metrics['Precision@20'],
                    'Recall@20': metrics['Recall@20'],
                    'F1@20': metrics['F1@20'],
                    'Training Time (s)': train_meta['train_time_s'],
                    'Training Memory (MB)': train_meta['train_mem_mb'],
                    'Predict Time (s)': round(float(pred_res['time_s']), 4),
                    'Predict Memory (MB)': round(float(pred_res['mem_mb']), 2),
                    'Parameters': params_json,
                }
                all_eval_rows.append(row)

                print(
                    f"  [{ds_short} | {model_name:<8} | {split_name:<5}] "
                    f"RMSE={row['RMSE']:.4f} | MAE={row['MAE']:.4f} | R2={row['R2']:.4f} | "
                    f"Acc={row['Classification Accuracy']:.4f} | "
                    f"P@20={row['Precision@20']:.4f} | R@20={row['Recall@20']:.4f} | F1@20={row['F1@20']:.4f} | "
                    f"PredTime={row['Predict Time (s)']}s | PredMem={row['Predict Memory (MB)']}MB"
                )

            del model
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()

        del splits
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    with open(EVAL_CSV_PATH, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=eval_fieldnames)
        writer.writeheader()
        writer.writerows(all_eval_rows)
    print(f"\nSaved model evaluation results to: {EVAL_CSV_PATH}")

    with open(HISTORY_CSV_PATH, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=history_fieldnames)
        writer.writeheader()
        writer.writerows(all_history_rows)
    print(f"Saved epoch-by-epoch training history to: {HISTORY_CSV_PATH}")


# =====================================================================
# Standalone Plotting Functions (Run Manually from Saved CSVs)
# =====================================================================

def _render_plot(b_data, t_data, out_path, dataset_title):
    b_epochs, b_train, b_val, b_opt = b_data[:4]
    t_epochs, t_train, t_val, t_opt = t_data[:4]

    b_min_train, b_min_val = min(b_train), min(b_val)
    t_min_train, t_min_val = min(t_train), min(t_val)

    b_opt_val = b_val[b_epochs.index(b_opt)] if b_opt in b_epochs else b_min_val
    t_opt_val = t_val[t_epochs.index(t_opt)] if t_opt in t_epochs else t_min_val

    plt.figure(figsize=(10, 6))

    dotted_style = (0, (3, 1.65))
    val_color = 'tab:orange'
    soft_red = '#FF6B6B'
    pastel_green = '#77DD77'

    plt.plot(b_epochs, b_train, linestyle=dotted_style, linewidth=3, color='tab:blue',
             label=f'Baseline Train RMSE ({b_min_train:.4f})')
    plt.plot(b_epochs, b_val, linestyle=dotted_style, linewidth=3, color=val_color,
             label=f'Baseline Validation RMSE ({b_opt_val:.4f})')

    plt.plot(t_epochs, t_train, linestyle='-', linewidth=2.2, color='tab:blue',
             label=f'Tuned Train RMSE ({t_min_train:.4f})')
    plt.plot(t_epochs, t_val, linestyle='-', linewidth=2.2, color=val_color,
             label=f'Tuned Validation RMSE ({t_opt_val:.4f})')

    # Baseline optimal point: soft red circle; Tuned optimal point: pastel green star
    plt.scatter([b_opt], [b_opt_val], marker='o', s=55, color=soft_red, zorder=5)
    plt.scatter([t_opt], [t_opt_val], marker='*', s=115, color=pastel_green, zorder=5)

    # Text annotations directly above each optimal validation RMSE marker
    plt.annotate(
        f"Base: {b_opt_val:.4f}",
        xy=(b_opt, b_opt_val),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color="#B84A4A",  # Darker rose-red for crisp readability against white background
        zorder=6,
    )
    plt.annotate(
        f"Tuned: {t_opt_val:.4f}",
        xy=(t_opt, t_opt_val),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color="#3D8B3D",  # Deeper sage-green for crisp readability against white background
        zorder=6,
    )

    plt.axvline(x=b_opt, color=soft_red, linestyle='--', alpha=0.85, linewidth=1.5,
                label=f'Baseline Optimal Epoch ({b_opt}) ({b_opt_val:.4f})')
    plt.axvline(x=t_opt, color=pastel_green, linestyle='-.', alpha=0.9, linewidth=1.8,
                label=f'Tuned Optimal Epoch ({t_opt}) ({t_opt_val:.4f})')

    max_epoch = max(max(b_epochs), max(t_epochs))
    upper_tick = max_epoch if max_epoch % 2 == 0 else max_epoch + 1
    plt.xlim(1, max_epoch)
    plt.xticks(range(2, upper_tick + 1, 2))

    plt.title(f"NCF (NeuMF) Complexity Comparison — {dataset_title}", fontsize=14, fontweight='bold')
    plt.xlabel("Training Epoch", fontsize=12)
    plt.ylabel("RMSE", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend(loc='best', frameon=True)
    plt.tight_layout()

    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved plot to {out_path}")


def save_complexity_plot(baseline_res, tuned_res, dataset_label):
    """Plots RMSE vs. Training Epoch (starting at Epoch 1) and saves to results/."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dataset_title = DATASET_DISPLAY_NAMES.get(dataset_label, dataset_label)
    out_path = RESULTS_DIR / f"ncf_complexity_comparison_{dataset_label.lower()}.png"
    _render_plot(baseline_res, tuned_res, out_path, dataset_title=dataset_title)


def save_rmse_vs_params_plot(
    history_csv_path=HISTORY_CSV_PATH,
    eval_csv_path=EVAL_CSV_PATH,
):
    """
    Reads saved CSV files (`model_evaluation_results.csv` and `ncf_baseline_vs_tuned_history.csv`)
    and generates a two-panel scatter plot of RMSE (Best Validation and Best Train only)
    against `n_parameters` without connecting lines, with outlined markers, non-overlapping
    borderless annotations, and a y-axis upper limit of 0.92.
    """
    if not Path(eval_csv_path).exists():
        raise FileNotFoundError(f"Evaluation CSV not found: {eval_csv_path}")

    with open(eval_csv_path, mode='r', encoding='utf-8') as f:
        eval_rows = list(csv.DictReader(f))

    # Optional fallback lookup from history CSV if needed
    hist_best_map = {}
    if Path(history_csv_path).exists():
        with open(history_csv_path, mode='r', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                key = (r['Dataset'], r['Model'])
                val_rmse = float(r['Val_RMSE'])
                train_rmse = float(r['Train_RMSE'])
                if key not in hist_best_map or val_rmse < hist_best_map[key]['val_rmse']:
                    hist_best_map[key] = {'val_rmse': val_rmse, 'train_rmse': train_rmse}

    # Build summary records per (dataset_short, model_name)
    records_by_ds = {}
    for r in eval_rows:
        ds_short = r['Dataset']
        model_name = r['Model']
        split_name = r['Split']
        if split_name not in ('train', 'val'):
            continue

        params_meta = json.loads(r['Parameters']) if r.get('Parameters') else {}
        n_params = int(params_meta.get('n_parameters', 0))

        ds_bucket = records_by_ds.setdefault(ds_short, {})
        entry = ds_bucket.setdefault(
            model_name,
            {
                'model': model_name,
                'n_params': n_params,
                'best_val_rmse': None,
                'best_train_rmse': None,
            },
        )
        if n_params > 0:
            entry['n_params'] = n_params

        if split_name == 'val':
            entry['best_val_rmse'] = float(r['RMSE'])
        elif split_name == 'train':
            entry['best_train_rmse'] = float(r['RMSE'])

    # Fill any missing values from history CSV if available
    for ds_short, model_dict in records_by_ds.items():
        for model_name, entry in model_dict.items():
            h_fallback = hist_best_map.get((ds_short, model_name), {})
            if entry['best_val_rmse'] is None and 'val_rmse' in h_fallback:
                entry['best_val_rmse'] = h_fallback['val_rmse']
            if entry['best_train_rmse'] is None and 'train_rmse' in h_fallback:
                entry['best_train_rmse'] = h_fallback['train_rmse']

    model_styles = {
        'Baseline': {'color': '#2F90D4', 'marker': 'o'},
        'Tuned': {'color': '#861D1D', 'marker': '*'},
    }

    dataset_order = [
        ds for ds in ('preprocessed', 'scaled')
        if ds in records_by_ds
    ]
    if not dataset_order:
        dataset_order = list(records_by_ds.keys())

    if not dataset_order:
        return

    panel_titles = {
        'preprocessed': 'NCF (PREPROCESSED)',
        'scaled': 'NCF (SCALED)',
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcdefaults()
    fig, axes = plt.subplots(
        1,
        len(dataset_order),
        figsize=(7.2 * len(dataset_order), 5.6),
        sharey=True,
    )
    if len(dataset_order) == 1:
        axes = [axes]

    all_y_vals = []

    for ax, ds_short in zip(axes, dataset_order):
        rows = sorted(
            records_by_ds[ds_short].values(),
            key=lambda d: d['n_params'],
        )
        if not rows:
            continue

        x_params = np.array([d['n_params'] for d in rows], dtype=float)
        val_rmse = np.array([d['best_val_rmse'] for d in rows], dtype=float)
        train_rmse = np.array([d['best_train_rmse'] for d in rows], dtype=float)
        all_y_vals.extend(val_rmse.tolist())
        all_y_vals.extend(train_rmse.tolist())

        # Adaptive horizontal/vertical label placement so Baseline and Tuned never overlap
        close_on_log_x = (
            len(x_params) >= 2
            and (np.log10(max(x_params)) - np.log10(min(x_params))) < 0.35
        )

        for idx, row in enumerate(rows):
            mname = row['model']
            mstyle = model_styles.get(mname, {'color': '#1F77B4', 'marker': 'o'})
            color = mstyle['color']
            marker = mstyle['marker']
            msize = 145 if marker == '*' else 72
            px = float(row['n_params'])

            # Best Validation RMSE (full opacity, dark outline)
            ax.scatter(
                [px],
                [row['best_val_rmse']],
                marker=marker,
                s=msize,
                color=color,
                edgecolors='#1A1A1A',
                linewidths=0.95,
                zorder=5,
            )
            # Best Train RMSE (lighter opacity, dark outline)
            ax.scatter(
                [px],
                [row['best_train_rmse']],
                marker=marker,
                s=msize * 0.72,
                color=color,
                alpha=0.65,
                edgecolors='#1A1A1A',
                linewidths=0.75,
                zorder=3,
            )

            if close_on_log_x:
                if idx == 0:
                    x_off, y_off, ha, va = -12, 2, 'right', 'center'
                else:
                    x_off, y_off, ha, va = 11, -2, 'left', 'center'
            else:
                x_off, y_off, ha, va = 0, 11, 'center', 'bottom'

            ax.annotate(
                f"{mname}\n({int(px):,} params)\nVal: {row['best_val_rmse']:.4f}",
                xy=(px, row['best_val_rmse']),
                xytext=(x_off, y_off),
                textcoords='offset points',
                ha=ha,
                va=va,
                fontsize=8.2,
                fontweight='bold',
                color=color,
                zorder=7,
            )

        ax.set_xscale('log')
        ax.set_xticks(x_params)
        ax.set_xticklabels([f"{int(p):,}" for p in x_params], fontsize=9.0)
        ax.xaxis.set_minor_locator(plt.NullLocator())

        tick_labels = ax.get_xticklabels()
        if close_on_log_x and len(tick_labels) >= 2:
            tick_labels[0].set_ha('right')
            tick_labels[-1].set_ha('left')

        ax.set_xlim(x_params.min() * 0.45, x_params.max() * 3.2)
        ax.set_title(panel_titles.get(ds_short, ds_short.upper()), fontsize=12.0, fontweight='bold')
        ax.set_xlabel("Trainable Parameters (`n_parameters`, log scale)", fontsize=10.5)
        ax.grid(True, linestyle='--', alpha=0.5, color='#CCCCCC')

    y_min = min(all_y_vals) if all_y_vals else 0.75
    y_pad = max((0.92 - y_min) * 0.12, 0.015)
    for ax in axes:
        ax.set_ylim(y_min - y_pad, 0.92)

    axes[0].set_ylabel("RMSE", fontsize=11.0)

    legend_handles = [
        plt.Line2D([0], [0], marker='o', color='w', label='Best Validation RMSE (top)',
                   markerfacecolor='#555555', markeredgecolor='#1A1A1A', markeredgewidth=0.9, markersize=8.5),
        plt.Line2D([0], [0], marker='o', color='w', label='Best Train RMSE (bottom)',
                   markerfacecolor='#555555', markeredgecolor='#1A1A1A', markeredgewidth=0.75, alpha=0.65, markersize=6.8),
    ]
    axes[0].legend(
        handles=legend_handles,
        loc='lower left',
        frameon=True,
        facecolor='white',
        framealpha=0.92,
        fontsize=8.5,
    )

    fig.suptitle(
        "NCF (NeuMF) Complexity Comparison based on Trainable Parameters",
        fontsize=13.5,
        fontweight='bold',
        y=1.02,
    )
    plt.tight_layout()

    out_path = RESULTS_DIR / "ncf_rmse_vs_n_parameters.png"
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved RMSE vs. n_parameters plot to: '{out_path}'")


def generate_plots_from_csv(
    history_csv_path=HISTORY_CSV_PATH,
    eval_csv_path=EVAL_CSV_PATH,
):
    """
    Reads saved CSV files, prints summary tables, and generates the complexity
    comparison plots (epoch learning curves + RMSE vs. n_parameters) without
    re-running model training.
    """
    if not Path(history_csv_path).exists():
        raise FileNotFoundError(f"Training history CSV not found: {history_csv_path}")

    with open(history_csv_path, mode='r', encoding='utf-8') as f:
        history_rows = list(csv.DictReader(f))

    if Path(eval_csv_path).exists():
        print(f"\n=== EVALUATION SUMMARY FROM '{eval_csv_path}' ===")
        with open(eval_csv_path, mode='r', encoding='utf-8') as f:
            eval_rows = list(csv.DictReader(f))
        for r in eval_rows:
            print(
                f"  [{r['Dataset']:<12} | {r['Model']:<8} | {r['Split']:<5}] "
                f"RMSE={r['RMSE']} | MAE={r['MAE']} | R2={r['R2']} | "
                f"Acc={r['Classification Accuracy']} | P@20={r['Precision@20']} | "
                f"R@20={r['Recall@20']} | F1@20={r['F1@20']}"
            )

    dataset_labels = list(dict.fromkeys(r['Dataset_Label'] for r in history_rows))

    for dataset_label in dataset_labels:
        ds_rows = [r for r in history_rows if r['Dataset_Label'] == dataset_label]

        def _extract_model_tuple(model_name):
            m_rows = sorted(
                [r for r in ds_rows if r['Model'] == model_name],
                key=lambda x: int(x['Epoch']),
            )
            epochs = [int(r['Epoch']) for r in m_rows]
            train_rmses = [float(r['Train_RMSE']) for r in m_rows]
            val_rmses = [float(r['Val_RMSE']) for r in m_rows]
            opt_epoch = int(m_rows[0]['Best_Epoch']) if m_rows else 0
            return (epochs, train_rmses, val_rmses, opt_epoch)

        b_res = _extract_model_tuple('Baseline')
        t_res = _extract_model_tuple('Tuned')
        save_complexity_plot(b_res, t_res, dataset_label)

    if Path(eval_csv_path).exists():
        save_rmse_vs_params_plot(history_csv_path=history_csv_path, eval_csv_path=eval_csv_path)


if __name__ == "__main__":
     main()
    # Uncomment below to generate plots manually from CSV after training:
    #generate_plots_from_csv()