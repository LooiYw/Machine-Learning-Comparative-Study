import os

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Set to True if you want plot windows to pop up (figures are always saved)
SHOW_PLOTS = False
OUTPUT_DIR = "images"
BASELINE_RESULTS_FILE = os.path.join("results", "model_evaluation_results.csv")
RESULTS_FILE = os.path.join("results", "tuned_model_evaluation_results.csv")

if not SHOW_PLOTS:
    matplotlib.use("Agg")


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def finish_plot(filename):
    plt.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150)
    print(f"Saved plot: {path}")
    if SHOW_PLOTS:
        plt.show()
    plt.close()


# ----------------------------------------------------------------------
# Tuned Model Comparison (reads results/tuned_model_evaluation_results.csv)
# ----------------------------------------------------------------------
QUALITY_METRICS = [
    "RMSE",
    "R2",
    "Classification Accuracy",
    "Precision@20",
    "Recall@20",
    "F1@20",
]

# Performance metrics are split into separate plots because they sit on
# different scales / have different meanings.
PERFORMANCE_PLOTS = {
    "rmse": {
        "metrics": ["RMSE"],
        "title": "RMSE",
    },
    "classification": {
        "metrics": ["Classification Accuracy", "Precision@20", "Recall@20", "F1@20"],
        "title": "Classification / ranking metrics (higher is better)",
    },
    "r2": {
        "metrics": ["R2"],
        "title": "R\u00b2 (higher is better)",
    },
}

# Dataset groups plotted separately.
DATASET_GROUPS = {
    "preprocessed": lambda s: ~s.str.contains("scale", case=False),
    "scaled": lambda s: s.str.contains("scale", case=False),
}

# Fixed model-to-tab20 color mapping matching the reference chart
_TAB20 = plt.get_cmap("tab20")
MODEL_BASE_COLORS = {
    "C-NGE": _TAB20(0),    # Blue
    "NCF": _TAB20(1),      # Light Blue
    "DEEPMF": _TAB20(2),   # Orange
    "SAPR": _TAB20(3),     # Light Orange
    "MTL": _TAB20(4),      # Green
    "DT": _TAB20(5),       # Light Green
    "XGB": _TAB20(6),      # Red
    "RF": _TAB20(7),       # Light Red / Salmon
    "KNN": _TAB20(8),      # Purple
    "SVD": _TAB20(9),      # Light Purple / Lavender
    "SVM": _TAB20(10),     # Brown
}


def _load_model_results(split="test", group=None, filepath=RESULTS_FILE):
    """Loads the tuned results CSV and returns one row per model for the given split
    (and dataset group, if given).

    Appending on every run keeps prior rows, so if a model appears more than once
    only its most recent row is kept.
    """
    if not os.path.exists(filepath):
        print(f"{filepath} not found - run the tuned model scripts first.")
        return None

    df = pd.read_csv(filepath)
    df = df[df["Split"] == split]
    if group is not None:
        df = df[DATASET_GROUPS[group](df["Dataset"].astype(str))]
    if df.empty:
        print(f"No '{split}' rows found for the {group} group in {filepath}.")
        return None

    df = df.drop_duplicates(subset=["Algorithm", "Dataset"], keep="last").copy()
    df["Model"] = df["Algorithm"].astype(str)
    return df.set_index("Model")


def _darken_and_mute(color, darken_factor=0.78, desaturate_factor=0.78):
    """Darkens an RGB(A) color and reduces saturation for a softer, lower-contrast look."""
    r, g, b, a = mcolors.to_rgba(color)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    r = lum + (r - lum) * desaturate_factor
    g = lum + (g - lum) * desaturate_factor
    b = lum + (b - lum) * desaturate_factor
    r *= darken_factor
    g *= darken_factor
    b *= darken_factor
    return (r, g, b, a)


def _get_colors(models):
    """Returns bright tab20 colors matching the reference chart for both (base) and (tuned)."""
    lookup = {k.upper(): v for k, v in MODEL_BASE_COLORS.items()}
    fallback_idx = len(MODEL_BASE_COLORS)
    assigned_bases = {}

    colors = []
    for model in models:
        clean_model = model.replace("(base)", "").replace("(tuned)", "")
        key = clean_model.replace("\n", " ").strip().upper()
        if key in lookup:
            base = lookup[key]
        else:
            if key not in assigned_bases:
                assigned_bases[key] = _TAB20(fallback_idx % 20)
                fallback_idx += 1
            base = assigned_bases[key]

        colors.append(mcolors.to_rgba(base))

    return colors


def _label_bars(ax, bars, fmt="{:.3f}", fontsize=6):
    for bar in bars:
        h = bar.get_height()
        if np.isnan(h):
            continue
        ax.annotate(
            fmt.format(h),
            (bar.get_x() + bar.get_width() / 2, h),
            ha="center",
            va="bottom" if h >= 0 else "top",
            fontsize=fontsize,
            xytext=(0, 2 if h >= 0 else -2),
            textcoords="offset points",
        )


def _plot_performance(df, models, metric_names, title, group, split, filename):
    """Grouped bar chart: metrics on the x-axis, one bar per model."""
    metrics = [m for m in metric_names if m in df.columns]
    if not metrics:
        print(f"[{group}] None of {metric_names} found in results - skipped {filename}.")
        return

    n_models = len(models)
    x = np.arange(len(metrics))
    width = 0.8 / n_models

    colors = _get_colors(models)
    fig, ax = plt.subplots(figsize=(max(6, 2.5 * len(metrics) + 3), 6))
    for i, model in enumerate(models):
        bars = ax.bar(
            x + i * width - 0.4 + width / 2,
            df.loc[model, metrics].astype(float),
            width,
            label=model.replace("\n", " "),
            color=colors[i],
            edgecolor="black",
            linewidth=0.8,
            hatch="///" if model.endswith("(tuned)") else None,
        )
        _label_bars(ax, bars)
    ax.axhline(0, color="#2A2E35", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("R2", "R\u00b2") for m in metrics])
    ax.set_ylabel("Score")
    ax.set_title(f"{title} - {group} data ({split} split)")
    ax.legend(fontsize=8, ncol=2)
    finish_plot(filename)


def _plot_cost(models, cost, group):
    """Horizontal bar charts: one panel per cost metric, models on the y-axis.

    The metrics have different units (seconds vs MB), so each gets its own
    panel with its own x-axis. Models with no value show "n/a".
    """
    cost = cost.astype(float)
    n_models, n_metrics = cost.shape
    labels = [m.replace("\n", " ") for m in models]
    colors = _get_colors(models)
    y = np.arange(n_models)

    fig, axes = plt.subplots(
        1,
        n_metrics,
        sharey=True,
        figsize=(5.5 * n_metrics, max(4, 0.55 * n_models + 2)),
    )
    axes = np.atleast_1d(axes)
    for ax, col in zip(axes, cost.columns):
        vals = cost[col].to_numpy()
        bars = ax.barh(
            y,
            np.nan_to_num(vals),
            color=colors,
            edgecolor="black",
            linewidth=0.8,
        )
        for model_name, bar in zip(models, bars):
            if model_name.endswith("(tuned)"):
                bar.set_hatch("///")
        for yi, v, bar in zip(y, vals, bars):
            if np.isnan(v):
                ax.annotate(
                    "n/a",
                    (0, yi),
                    xytext=(3, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                    color="grey",
                )
            else:
                ax.annotate(
                    f"{v:,.2f}",
                    (bar.get_width(), yi),
                    xytext=(3, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                )
        vmax = np.nanmax(vals) if np.isfinite(vals).any() else 1.0
        ax.set_xlim(0, vmax * 1.18 if vmax > 0 else 1.0)
        ax.set_title(col.replace("\n", " - "), fontsize=10)
        ax.set_xlabel(col.split("\n")[0])

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9)
    axes[0].invert_yaxis()  # first model at the top
    axes[0].set_ylabel("Model")
    fig.suptitle(f"Tuned Model Cost Comparison - {group} data")
    finish_plot(f"tuned_model_comparison_cost_{group}.png")


def _plot_group(group):
    """Draws the performance and cost plots for one dataset group."""
    base_df = _load_model_results("test", group, filepath=BASELINE_RESULTS_FILE)
    tuned_df = _load_model_results("test", group, filepath=RESULTS_FILE)
    base_train_df = _load_model_results("train", group, filepath=BASELINE_RESULTS_FILE)
    tuned_train_df = _load_model_results("train", group, filepath=RESULTS_FILE)

    if base_df is None and tuned_df is None:
        return

    base_models = base_df.index.tolist() if base_df is not None else []
    tuned_models = tuned_df.index.tolist() if tuned_df is not None else []
    ordered_algos = list(dict.fromkeys(base_models + tuned_models))

    rows = []
    train_times = {}
    models = []

    for algo in ordered_algos:
        if base_df is not None and algo in base_df.index:
            m_base = f"{algo}(base)"
            models.append(m_base)
            row = base_df.loc[algo].copy()
            row.name = m_base
            rows.append(row)
            train_times[m_base] = (
                base_train_df.loc[algo, "Training Time (s)"]
                if base_train_df is not None and algo in base_train_df.index
                else np.nan
            )

        if tuned_df is not None and algo in tuned_df.index:
            m_tuned = f"{algo}(tuned)"
            models.append(m_tuned)
            row = tuned_df.loc[algo].copy()
            row.name = m_tuned
            rows.append(row)
            train_times[m_tuned] = (
                tuned_train_df.loc[algo, "Training Time (s)"]
                if tuned_train_df is not None and algo in tuned_train_df.index
                else np.nan
            )

    df = pd.DataFrame(rows)
    split = "test"

    # Training time comes from the train rows only.
    train_time = pd.Series(train_times).reindex(models)
    missing = train_time[train_time.isna()].index.tolist()
    if missing:
        print(
            f"[{group}] No 'train' rows for: "
            + ", ".join(m.replace("\n", " ") for m in missing)
            + " - shown as n/a in the training-time column."
        )

    # --- Performance plots: RMSE, classification metrics, R^2 (separate) ---
    for key, cfg in PERFORMANCE_PLOTS.items():
        _plot_performance(
            df,
            models,
            cfg["metrics"],
            f"Tuned Model Performance - {cfg['title']}",
            group,
            split,
            f"tuned_model_comparison_performance_{key}_{group}.png",
        )

    # --- Cost plot: models (y) x metrics (x) ---
    cost = pd.DataFrame({
        "Training time (s)\n(train split)": train_time,
        "Predict time (s)\n(test split)": df["Predict Time (s)"],
        "Predict memory (MB)\n(test split)": df["Predict Memory (MB)"],
    })
    _plot_cost(models, cost, group)

    summary = df[[m for m in QUALITY_METRICS if m in df.columns]].copy()
    summary["Training Time (s)"] = train_time
    summary["Predict Time (s)"] = df["Predict Time (s)"]
    summary["Predict Memory (MB)"] = df["Predict Memory (MB)"]
    print(f"\n{group.upper()} DATA (TUNED)")
    print(summary.round(4).to_string())


def tuned_model_comparison():
    """
    Produces separate plots for preprocessed and scaled data from
    results/tuned_model_evaluation_results.csv.
    Which split each plotted value comes from:
- performance metrics (RMSE, R2, ...) : test
- training time                       : train
- predict time                        : test
- predict memory                      : test
    Output per group: RMSE, classification and R^2 performance plots,
    plus one cost chart.
    """
    section("TUNED MODEL COMPARISON")
    for group in DATASET_GROUPS:
        _plot_group(group)


def main():
    tuned_model_comparison()


if __name__ == "__main__":
    main()