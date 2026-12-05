import argparse
import gc
import os
import random
import sys
import time
import tracemalloc
import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import utils
from utils import get_splits, evaluate, save_results
from models.svm import build_model as build_svm, DATASETS as SVM_DATASETS, BASELINE_PARAMS as SVM_BASELINE
from models.svd import build_model as build_svd, DATASETS as SVD_DATASETS, SVD_BASELINE, RIDGE_BASELINE, POLY_DEFAULTS
from models.knn import build_model as build_knn, DATASETS as KNN_DATASETS
from tuning.knn.tune_knn import GpuKnnPredictor

SEED = 42
RESULTS_DIR = os.path.join(ROOT_DIR, 'results')
TUNED_RESULTS_PATH = os.path.join(RESULTS_DIR, 'tuned_model_evaluation_results.csv')


# Lock Python, NumPy, and PyTorch random seeds for reproducible evaluation
def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


# Hardcoded locked hyperparameters from Stage 1 + Stage 2 tuning on SCALED train/val
LOCKED_PARAMS = {
    'SVM': {
        'kernel': {'kernel': 'rbf', 'n_components': 300, 'gamma': None, 'random_state': 42},
        'svr': {
            **SVM_BASELINE,
            'C': 1.0,
            'epsilon': 0.1,
            'tol': 1e-6,
            'loss': 'squared_epsilon_insensitive',
            'fit_intercept': True,
            'intercept_scaling': 0.1,
            'dual': False,
            'max_iter': 25,
        },
    },
    'SVD': {
        'svd': {**SVD_BASELINE, 'n_components': 55, 'n_iter': 2, 'n_oversamples': 5},
        'poly': {**POLY_DEFAULTS, 'include_bias': False},
        'ridge': {**RIDGE_BASELINE, 'alpha': 20000.0, 'fit_intercept': True, 'solver': 'lsqr'},
    },
    'KNN': {
        'n_neighbors': 50,
        'weights': 'distance',
        'algorithm': 'auto',
        'leaf_size': 15,
        'p': 1,
        'metric': 'minkowski',
        'n_jobs': -1,
    },
}


# Append evaluation metrics to a target CSV using utils.save_results
def append_via_save_results(target_path, rows, full_params):
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    orig_file = utils.RESULTS_FILE
    utils.RESULTS_FILE = target_path
    try:
        save_results(rows, full_params)
    finally:
        utils.RESULTS_FILE = orig_file


# Remove any divider rows and keep only the latest 6 rows per model (2 datasets x 3 splits = 18 rows)
def clean_tuned_csv(target_path):
    if not os.path.exists(target_path) or os.path.getsize(target_path) == 0:
        return
    df = pd.read_csv(target_path)
    df = df[~df['Algorithm'].astype(str).str.startswith('#####')]
    df = df.drop_duplicates(subset=['Algorithm', 'Dataset', 'Split'], keep='last')
    df.to_csv(target_path, index=False)


# Fit a locked model on 100% train and evaluate 100% train, val, and test on both PREPROCESSED and SCALED
def evaluate_locked_model(algo_name, datasets, builder, params, use_gpu_knn=False):
    model_rows = []
    for ds_label, ds_loader in datasets:
        set_seed(SEED)
        print(f"\n--- Final Locked Evaluation (Train/Val/Test): {ds_label} ---")
        df = ds_loader()
        splits, meta = get_splits(df)
        del df
        gc.collect()

        X_train, y_train = splits['train']
        if algo_name == 'SVD':
            model = builder(params['svd'], params['ridge'], params.get('poly'))
        elif algo_name == 'SVM' and 'svr' in params:
            model = builder(params['svr'], params.get('kernel'))
        else:
            model = builder(params)

        tracemalloc.start()
        try:
            start = time.time()
            model.fit(X_train, y_train)
            train_time = time.time() - start
            _, peak_mem = tracemalloc.get_traced_memory()
        finally:
            if tracemalloc.is_tracing():
                tracemalloc.stop()

        rows = []
        for split_name in ('train', 'val', 'test'):
            if split_name not in splits:
                continue
            X_s, y_s = splits[split_name]
            assert len(y_s) == len(meta[split_name]), f"{split_name} must use 100% of rows"
            if use_gpu_knn:
                eval_model = GpuKnnPredictor(model, X_train, y_train, exclude_self=(split_name == 'train'))
                res = evaluate(split_name, eval_model, X_s, y_s, meta[split_name])
                eval_model.release()
            else:
                res = evaluate(split_name, model, X_s, y_s, meta[split_name])
            res.update(model=ds_label, train_time_s=train_time, train_mem_mb=peak_mem / 1e6)
            rows.append(res)

        append_via_save_results(TUNED_RESULTS_PATH, rows, params)
        model_rows.extend(rows)
        del model, splits, meta
        gc.collect()

    return model_rows


# Run full 18-row evaluation for all locked models (SVM, SVD, KNN) and save to tuned_model_evaluation_results.csv
def run_all_tests(selected_models=('SVM', 'SVD', 'KNN')):
    set_seed(SEED)
    all_rows = []
    jobs = [
        ('SVM', SVM_DATASETS, build_svm, False),
        ('SVD', SVD_DATASETS, build_svd, False),
        ('KNN', KNN_DATASETS, build_knn, True),
    ]

    for algo_name, datasets, builder, use_gpu_knn in jobs:
        if algo_name not in selected_models:
            continue
        params = LOCKED_PARAMS[algo_name]
        print(f"\n[Locked {algo_name} Params]\n  {params}")
        rows = evaluate_locked_model(algo_name, datasets, builder, params, use_gpu_knn=use_gpu_knn)
        all_rows.extend(rows)

    clean_tuned_csv(TUNED_RESULTS_PATH)

    df_out = pd.DataFrame(all_rows)
    print(f"\n--- FINAL TUNED MODEL EVALUATION SUMMARY ({', '.join(selected_models)}) ---")
    with pd.option_context('display.max_columns', None, 'display.width', 1000, 'display.float_format', '{:.4f}'.format):
        print(df_out.to_string(index=False))
    print(f"\nUpdated '{TUNED_RESULTS_PATH}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--models',
        nargs='+',
        default=['SVM', 'SVD', 'KNN'],
        choices=['SVM', 'SVD', 'KNN'],
        help='Models to evaluate (default: all)',
    )
    args = parser.parse_args()
    run_all_tests(selected_models=args.models)