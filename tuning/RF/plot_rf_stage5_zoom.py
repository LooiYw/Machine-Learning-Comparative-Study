import inspect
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

# Locked Stage 1-4 parameters from rf_sequential_tuning
FALLBACK_LOCKED_PARAMS = {
    'criterion': 'squared_error',
    'max_depth': 20,
    'max_features': 0.3,
    'min_samples_leaf': 1,
    'min_samples_split': 2,
    'n_jobs': -1,
    'random_state': 42,
}
DEFAULT_N_ESTIMATORS = [50, 100, 200, 300, 400, 500]


def rmse_score(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, np.clip(y_pred, 1, 5))))


def _sanitize_rf_params(raw_params):
    """Keep only valid RandomForestRegressor keyword arguments."""
    valid_keys = set(inspect.signature(RandomForestRegressor.__init__).parameters.keys()) - {'self'}
    clean = {k: v for k, v in raw_params.items() if k in valid_keys and k != 'n_estimators'}
    clean.setdefault('n_jobs', -1)
    clean.setdefault('random_state', 42)
    return clean


def load_stage5_history():
    """Find the latest completed n_estimators stage from CSV, or return None if unavailable."""
    if not os.path.exists(HISTORY_FILE):
        return None

    df_hist = pd.read_csv(HISTORY_FILE)
    if df_hist.empty or 'Parameter' not in df_hist.columns:
        return None

    # Match rows where Parameter is n_estimators (ignores any incomplete runs on other stages)
    n_est_rows = df_hist[df_hist['Parameter'].astype(str).str.strip() == 'n_estimators'].copy()
    if n_est_rows.empty:
        return None

    if 'Timestamp' in n_est_rows.columns:
        latest_ts = n_est_rows['Timestamp'].iloc[-1]
        s5 = n_est_rows[n_est_rows['Timestamp'] == latest_ts].copy()
    else:
        s5 = n_est_rows.tail(len(DEFAULT_N_ESTIMATORS)).copy()

    s5['Value_int'] = s5['Value'].astype(float).astype(int)
    s5 = s5.drop_duplicates(subset=['Value_int'], keep='last').sort_values('Value_int')

    values = s5['Value_int'].tolist()
    tr_list = s5['Train RMSE'].astype(float).tolist()
    va_list = s5['Val RMSE'].astype(float).tolist()

    locked_params = FALLBACK_LOCKED_PARAMS.copy()
    if 'Params Snapshot' in s5.columns and pd.notna(s5['Params Snapshot'].iloc[0]):
        try:
            parsed = json.loads(s5['Params Snapshot'].iloc[0])
            locked_params = _sanitize_rf_params(parsed)
        except Exception:
            pass

    return values, tr_list, va_list, locked_params


def main():
    df = load_ratings_scaled()
    splits, _ = utils.get_splits(df)
    X_train_raw, y_train = splits['train']
    X_val_raw, y_val = splits['val']

    imputer = SimpleImputer(strategy='mean')
    X_train = imputer.fit_transform(X_train_raw)
    X_val = imputer.transform(X_val_raw)

    hist_data = load_stage5_history()
    exact_train = {}
    exact_val = {}

    if hist_data is not None:
        values, tr_list, va_list, locked_params = hist_data
        print(f"Loaded Stage 5 history from CSV: {values}")
        print(f"Locked RF Params: {locked_params}")

        # Re-evaluate 400 and 500 to get unrounded 5-decimal Validation RMSE for the zoom inset
        for n_est in [400, 500]:
            print(f"Evaluating exact 5-decimal RMSE for n_estimators={n_est}...")
            rf = RandomForestRegressor(n_estimators=n_est, **locked_params)
            rf.fit(X_train, y_train)
            exact_train[n_est] = rmse_score(y_train, rf.predict(X_train))
            exact_val[n_est] = rmse_score(y_val, rf.predict(X_val))
            print(f"  n_estimators={n_est} | Train={exact_train[n_est]:.6f} | Val={exact_val[n_est]:.6f}")
    else:
        print("[Info] No n_estimators rows found in rf_tune_history.csv; running Stage 5 with locked Stage 1-4 params.")
        values = DEFAULT_N_ESTIMATORS
        locked_params = FALLBACK_LOCKED_PARAMS.copy()
        tr_list, va_list = [], []
        for n_est in values:
            rf = RandomForestRegressor(n_estimators=n_est, **locked_params)
            rf.fit(X_train, y_train)
            t_r = rmse_score(y_train, rf.predict(X_train))
            v_r = rmse_score(y_val, rf.predict(X_val))
            tr_list.append(t_r)
            va_list.append(v_r)
            exact_train[n_est] = t_r
            exact_val[n_est] = v_r
            print(f"  n_estimators={n_est:<3} | Train={t_r:.6f} | Val={v_r:.6f}")

    x_pos = np.arange(len(values))
    best_idx = values.index(400)
    idx_400 = values.index(400)
    idx_500 = values.index(500)

    # --- Main Stage 5 Plot ---
    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.plot(x_pos, tr_list, marker='o', color='#1f77b4', label='Train RMSE')
    ax.plot(x_pos, va_list, marker='s', color='#ff7f0e', label='Validation RMSE')
    ax.axvline(best_idx, color='red', linestyle='--', label='Best=400')
    ax.scatter([best_idx], [va_list[best_idx]], marker='*', s=190, color='red', zorder=5)

    for xi, yv in zip(x_pos, va_list):
        ax.annotate(
            f"{yv:.4f}",
            (xi, yv),
            textcoords="offset points",
            xytext=(0, 7),
            ha='center',
            fontsize=8.5,
            color='darkorange',
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(v) for v in values])
    ax.set_ylim(0.705, 0.935)
    ax.set_title('Stage 5: n_estimators (Best=400)', fontsize=12)
    ax.set_xlabel('n_estimators', fontsize=10.5)
    ax.set_ylabel('RMSE', fontsize=10.5)
    ax.legend(loc='center left', fontsize=8.5)
    ax.grid(True, linestyle='--', alpha=0.6)

    # --- Inset Zoom Box (400 to 500 trees) placed in the open center-right region ---
    axins = ax.inset_axes([0.44, 0.24, 0.44, 0.44])
    zoom_x = [idx_400, idx_500]
    zoom_y = [exact_val[400], exact_val[500]]

    axins.plot(
        zoom_x, zoom_y,
        marker='s', markersize=6.5, linewidth=2.0, color='#ff7f0e', zorder=4
    )
    axins.axvline(idx_400, color='red', linestyle='--', linewidth=1.2, zorder=3)
    axins.scatter([idx_400], [exact_val[400]], marker='*', s=170, color='red', zorder=6)

    for zx, zy in zip(zoom_x, zoom_y):
        axins.annotate(
            f"{zy:.5f}",
            (zx, zy),
            textcoords="offset points",
            xytext=(0, 8),
            ha='center',
            fontsize=8,
            fontweight='bold',
            color='#cc5500',
        )

    mid_y = 0.5 * (zoom_y[0] + zoom_y[1])
    half_span = max(abs(zoom_y[1] - zoom_y[0]) * 2.5, 0.00025)
    axins.set_xlim(idx_400 - 0.35, idx_500 + 0.35)
    axins.set_ylim(mid_y - half_span, mid_y + half_span * 1.35)
    axins.set_xticks(zoom_x)
    axins.set_xticklabels(['400', '500'], fontsize=8.5)
    axins.yaxis.set_major_locator(MaxNLocator(4))
    axins.yaxis.set_major_formatter(FormatStrFormatter('%.5f'))
    axins.tick_params(axis='y', labelsize=8)
    axins.set_title('Zoom: n_estimators = 400 to 500 (Val RMSE)', fontsize=8.5, pad=4)
    axins.grid(True, linestyle='--', alpha=0.55)

    ax.indicate_inset_zoom(axins, edgecolor='#666666', alpha=0.7)

    plt.tight_layout()
    out_zoom = os.path.join(PLOTS_DIR, 'rf_stage5_n_estimators_zoom.png')
    out_stage5 = os.path.join(PLOTS_DIR, 'rf_stage5_n_estimators.png')
    plt.savefig(out_zoom, dpi=300, bbox_inches='tight')
    plt.savefig(out_stage5, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved zoomed Stage 5 plot to {out_zoom} and updated {out_stage5}")


if __name__ == '__main__':
    main()