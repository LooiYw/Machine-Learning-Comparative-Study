import csv
import json
import os
import sys
import time
import tracemalloc
from xgboost import XGBRegressor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _find_project_root(start_dir):
    cur = start_dir
    while True:
        if os.path.exists(os.path.join(cur, 'utils.py')) and os.path.isdir(os.path.join(cur, 'tuning')):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            return start_dir
        cur = parent


ROOT_DIR = _find_project_root(BASE_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import preprocessing
import utils

HISTORY_FILE = os.path.join(ROOT_DIR, 'tuning', 'XGB', 'xgb_tune_history.csv')
if not os.path.exists(HISTORY_FILE) and os.path.exists(os.path.join(BASE_DIR, 'xgb_tune_history.csv')):
    HISTORY_FILE = os.path.join(BASE_DIR, 'xgb_tune_history.csv')

RESULTS_DIR = os.path.join(ROOT_DIR, 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)
utils.RESULTS_FILE = os.path.join(RESULTS_DIR, 'tuned_model_evaluation_results.csv')


def _load_preprocessed():
    for fn_name in ('load_ratings_preprocessed', 'load_preprocessed_ratings', 'load_preprocessed'):
        if hasattr(preprocessing, fn_name):
            return getattr(preprocessing, fn_name)()
    raise AttributeError("Could not find preprocessed data loader in preprocessing.py")


def configure_hardware(params, X_sample, y_sample):
    """Enable NVIDIA CUDA GPU if available; otherwise fall back cleanly to CPU."""
    hw_params = params.copy()
    try:
        probe = XGBRegressor(n_estimators=2, tree_method='hist', device='cuda')
        probe.fit(X_sample, y_sample, verbose=False)
        hw_params['tree_method'] = 'hist'
        hw_params['device'] = 'cuda'
        hw_params.pop('n_jobs', None)
        print("[Hardware] Using NVIDIA GPU (tree_method='hist', device='cuda')")
    except Exception:
        try:
            probe = XGBRegressor(n_estimators=2, tree_method='gpu_hist')
            probe.fit(X_sample, y_sample, verbose=False)
            hw_params['tree_method'] = 'gpu_hist'
            hw_params.pop('n_jobs', None)
            print("[Hardware] Using NVIDIA GPU (tree_method='gpu_hist')")
        except Exception as e:
            hw_params['tree_method'] = 'hist'
            hw_params['n_jobs'] = -1
            print(f"[Hardware] GPU unavailable ({e}); using CPU (tree_method='hist', n_jobs=-1)")
    return hw_params


def load_best_xgb_params():
    if not os.path.exists(HISTORY_FILE):
        raise FileNotFoundError(f"Tuning history not found: {HISTORY_FILE}. Run tune_xgb.py first.")

    with open(HISTORY_FILE, mode='r', encoding='utf-8', newline='') as f:
        all_rows = [row for row in csv.reader(f) if row and row[0] != 'Timestamp']

    latest_ts = all_rows[-1][0]
    latest_rows = [r for r in all_rows if r[0] == latest_ts]

    parsed = []
    for r in latest_rows:
        snap_idx = next((i for i, cell in enumerate(r) if cell.strip().startswith('{')), len(r) - 1)
        val_rmse = float(r[snap_idx - 1]) if len(r) == 7 else float(r[5])
        snap = json.loads(r[snap_idx])
        parsed.append({
            'Stage': int(float(r[1])),
            'Val RMSE': val_rmse,
            'Trees': int(snap.get('best_iteration_trees', snap['n_estimators'])),
            'Snapshot': snap,
        })

    final_stage = max(rec['Stage'] for rec in parsed)
    stage_rows = [rec for rec in parsed if rec['Stage'] == final_stage]

    best_row = min(
        stage_rows,
        key=lambda r: (round(r['Val RMSE'], 4), r['Trees']),
    )
    raw_params = best_row['Snapshot']
    optimal_trees = best_row['Trees']

    valid_keys = set(XGBRegressor().get_params().keys())
    clean = {k: v for k, v in raw_params.items() if k in valid_keys}
    clean['n_estimators'] = optimal_trees
    clean.pop('early_stopping_rounds', None)
    clean.pop('eval_metric', None)
    clean.setdefault('random_state', 42)
    return clean, latest_ts, best_row['Val RMSE']


def test_xgb():
    best_params, run_ts, val_rmse = load_best_xgb_params()

    print("=================================================================")
    print("  Tuned Model Evaluation (Train / Val / Test): XGBoost")
    print(f"  Source  : {HISTORY_FILE} (Run: {run_ts} | Val RMSE: {val_rmse})")
    print("  Selected Best Hyperparameters:")
    print(json.dumps(best_params, indent=4))
    print("=================================================================\n")

    for ds_suffix, loader_fn in [
        ('preprocessed', _load_preprocessed),
        ('scaled', preprocessing.load_ratings_scaled),
    ]:
        model_name = f"XGB_{ds_suffix}"
        print(f"\n--- Evaluating {model_name} across train / val / test ---")
        df = loader_fn()
        splits, meta = utils.get_splits(df)

        X_train, y_train = splits['train']
        X_val, y_val = splits['val']
        X_test, y_test = splits['test']

        hw_params = configure_hardware(best_params, X_train[:200], y_train[:200])

        model = XGBRegressor(**hw_params)
        tracemalloc.start()
        t0 = time.time()
        model.fit(X_train, y_train, verbose=False)
        train_time = time.time() - t0
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        train_mem_mb = peak_mem / 1e6

        rows = []
        for split_name, (X_sp, y_sp) in [
            ('train', (X_train, y_train)),
            ('val', (X_val, y_val)),
            ('test', (X_test, y_test)),
        ]:
            res = utils.evaluate(split_name, model, X_sp, y_sp, meta[split_name])
            res['model'] = model_name
            res['train_time_s'] = train_time
            res['train_mem_mb'] = train_mem_mb
            rows.append(res)

        logged_params = {**hw_params, 'optimal_n_estimators': hw_params['n_estimators']}
        utils.save_results(rows, logged_params)
        print(f"Saved {model_name} (train, val, test) results to {utils.RESULTS_FILE}")


if __name__ == "__main__":
    test_xgb()