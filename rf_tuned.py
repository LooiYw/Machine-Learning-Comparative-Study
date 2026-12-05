import csv
import json
import os
import sys
import time
import tracemalloc
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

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

HISTORY_FILE = os.path.join(ROOT_DIR, 'tuning', 'RF', 'rf_tune_history.csv')
if not os.path.exists(HISTORY_FILE) and os.path.exists(os.path.join(BASE_DIR, 'rf_tune_history.csv')):
    HISTORY_FILE = os.path.join(BASE_DIR, 'rf_tune_history.csv')

RESULTS_DIR = os.path.join(ROOT_DIR, 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)
utils.RESULTS_FILE = os.path.join(RESULTS_DIR, 'tuned_model_evaluation_results.csv')


def _load_preprocessed():
    for fn_name in ('load_ratings_preprocessed', 'load_preprocessed_ratings', 'load_preprocessed'):
        if hasattr(preprocessing, fn_name):
            return getattr(preprocessing, fn_name)()
    raise AttributeError("Could not find preprocessed data loader in preprocessing.py")


def _parsimony_key(param_name, val):
    if param_name in ('max_depth', 'max_features', 'n_estimators'):
        return float(val)
    return -float(val)


def load_best_rf_params():
    if not os.path.exists(HISTORY_FILE):
        raise FileNotFoundError(f"Tuning history not found: {HISTORY_FILE}. Run tune_rf.py first.")

    with open(HISTORY_FILE, mode='r', encoding='utf-8', newline='') as f:
        all_rows = [row for row in csv.reader(f) if row and row[0] != 'Timestamp']

    latest_ts = all_rows[-1][0]
    latest_rows = [r for r in all_rows if r[0] == latest_ts]

    parsed = []
    for r in latest_rows:
        snap_idx = next((i for i, cell in enumerate(r) if cell.strip().startswith('{')), len(r) - 1)
        val_rmse = float(r[snap_idx - 1]) if len(r) == 7 else float(r[5])
        parsed.append({
            'Stage': int(float(r[1])),
            'Parameter': r[2].strip(),
            'Value': r[3].strip(),
            'Val RMSE': val_rmse,
            'Params Snapshot': r[snap_idx],
        })

    final_stage = max(rec['Stage'] for rec in parsed)
    stage_rows = [rec for rec in parsed if rec['Stage'] == final_stage]

    best_row = min(
        stage_rows,
        key=lambda r: (round(r['Val RMSE'], 4), _parsimony_key(r['Parameter'], r['Value'])),
    )
    raw_params = json.loads(best_row['Params Snapshot'])
    valid_keys = set(RandomForestRegressor().get_params().keys())
    clean = {k: v for k, v in raw_params.items() if k in valid_keys}
    clean.setdefault('n_jobs', -1)
    clean.setdefault('random_state', 42)
    return clean, latest_ts, best_row['Val RMSE']


def test_rf():
    best_params, run_ts, val_rmse = load_best_rf_params()

    print("=================================================================")
    print("  Tuned Model Evaluation (Train / Val / Test): Random Forest")
    print(f"  Source  : {HISTORY_FILE} (Run: {run_ts} | Val RMSE: {val_rmse})")
    print("  Selected Best Hyperparameters:")
    print(json.dumps(best_params, indent=4))
    print("=================================================================\n")

    for ds_suffix, loader_fn in [
        ('preprocessed', _load_preprocessed),
        ('scaled', preprocessing.load_ratings_scaled),
    ]:
        model_name = f"RF_{ds_suffix}"
        print(f"\n--- Evaluating {model_name} across train / val / test ---")
        df = loader_fn()
        splits, meta = utils.get_splits(df)

        X_train_raw, y_train = splits['train']
        X_val_raw, y_val = splits['val']
        X_test_raw, y_test = splits['test']

        imputer = SimpleImputer(strategy='mean')
        X_train = imputer.fit_transform(X_train_raw)
        X_val = imputer.transform(X_val_raw)
        X_test = imputer.transform(X_test_raw)

        model = RandomForestRegressor(**best_params)
        tracemalloc.start()
        t0 = time.time()
        model.fit(X_train, y_train)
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

        utils.save_results(rows, best_params)
        print(f"Saved {model_name} (train, val, test) results to {utils.RESULTS_FILE}")


if __name__ == "__main__":
    test_rf()