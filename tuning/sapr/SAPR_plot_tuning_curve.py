# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL = "SAPR"
DEFAULT_DIR = "SAPR_tuning"


def plot_tuned(output, best, dataset, show=True):
    """Per-epoch curves of the best tuned trial. Plotting problems are reported but never raised."""
    try:
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MaxNLocator
    except ImportError:
        print("Skip plot: matplotlib is missing. Install with: python -m pip install matplotlib", flush=True)
        return None
    try:
        path = Path(output) / "epoch_history.csv"
        if best is None or not path.is_file():
            print("Skip plot: no completed trial or no epoch_history.csv.", flush=True)
            return None
        history = pd.read_csv(path)

        def curve(trial_id):
            rows = (history[history["trial"] == trial_id]
                    .drop_duplicates("epoch", keep="last").sort_values("epoch"))
            if rows.empty:
                return None
            return {"epoch": rows["epoch"].to_numpy(dtype=int),
                    "train": rows["train_loss"].to_numpy(dtype=float),
                    "val": rows["val_RMSE"].to_numpy(dtype=float),
                    "best_epoch": int(rows["best_epoch_so_far"].iloc[-1]),
                    "stopped": int(rows["epoch"].iloc[-1])}

        tuned_trial = int(best["best_trial"])
        tuned = curve(tuned_trial)
        if tuned is None:
            print(f"Skip plot: epoch_history.csv has no rows for trial {tuned_trial}.", flush=True)
            return None

        styles = [("Tuned", tuned, {"train": "#1b5aa0", "val": "#d4500f", "ls": "-", "lw": 2.4,
                                    "mark": "#2ca02c", "vline_ls": "-."})]
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
        panels = [(axes[0], "val", "Validation RMSE", "RMSE"),
                  (axes[1], "train", "Training loss (weighted multi-task objective)", "Train loss")]
        for ax, key, panel_title, ylabel in panels:
            for name, c, s in styles:
                ax.plot(c["epoch"], c[key], s["ls"], color=s[key], lw=s["lw"],
                        label=f"{name} {'Val' if key == 'val' else 'Train'}")
                ax.scatter([c["stopped"]], [c[key][-1]], marker="x", s=80, linewidths=2.5,
                           color=s["mark"], zorder=5, label=f"{name} stopped: ep {c['stopped']}")
                ax.axvline(c["best_epoch"], color=s["mark"], ls=s["vline_ls"], lw=1.4, alpha=0.9,
                           label=f"Best {name}: ep {c['best_epoch']}")
                idx = int(np.where(c["epoch"] == c["best_epoch"])[0][0])
                ax.scatter([c["best_epoch"]], [c[key][idx]], s=45, color=s[key],
                           edgecolors="black", zorder=6)
                dx, ha = 6, "left"
                dy, va = (10, "bottom") if key == "val" else (-10, "top")
                ax.annotate(f"{c[key][idx]:.4f}", (c["best_epoch"], c[key][idx]), xytext=(dx, dy),
                            textcoords="offset points", ha=ha, va=va, fontsize=8, fontweight="bold",
                            color=s[key], bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": s[key]})
            ax.set_title(panel_title, fontsize=10.5, fontweight="bold")
            ax.set_xlabel("Training epochs")
            ax.set_ylabel(ylabel)
            ax.set_xlim(left=0)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(True, ls="--", alpha=0.4)
            ax.legend(fontsize=8, loc="best", framealpha=0.9)
        fig.suptitle(f"{MODEL} ({dataset}): Tuned trial {tuned_trial}", fontsize=12, fontweight="bold")
        fig.tight_layout()
        figure_path = Path(output) / f"{MODEL}_{dataset}_tuned_curve.png"
        fig.savefig(figure_path, dpi=150)
        print(f"Curve figure: {figure_path}", flush=True)
        if show:
            try:
                plt.show()
            except Exception as exc:  # e.g. PyCharm SciView + new matplotlib; the png is already saved
                print(f"Figure saved but could not be displayed ({type(exc).__name__}: {exc}). "
                      "Open the png, or run with --no-show.", flush=True)
        plt.close(fig)
        return figure_path
    except Exception as exc:  # plotting must never break a finished tuning run
        print(f"Skip plot: {type(exc).__name__}: {exc}", flush=True)
        return None


def find_best_trial(output):
    """best_trial from best_params.json; otherwise the trial with the lowest val RMSE."""
    best_path = Path(output) / "best_params.json"
    if best_path.is_file():
        return {"best_trial": int(json.loads(best_path.read_text(encoding="utf-8"))["best_trial"])}
    history = pd.read_csv(Path(output) / "epoch_history.csv")
    best_row = history.loc[history["val_RMSE"].idxmin()]
    print("best_params.json not found; using the trial with the lowest val RMSE in epoch_history.csv.", flush=True)
    return {"best_trial": int(best_row["trial"])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=f"Plot the best tuned trial from {MODEL} tuning v3 output")
    parser.add_argument("--output-dir", default=DEFAULT_DIR, help=f"Same value as used for {MODEL}_tuning_v3.py")
    parser.add_argument("--datasets", nargs="+", choices=["preprocessed", "scaled"],
                        default=["preprocessed", "scaled"], help="Default: both")
    parser.add_argument("--trial", type=int, default=None,
                        help="Override the trial number (use with a single --datasets value)")
    parser.add_argument("--no-show", action="store_true", help="Save the png only")
    args = parser.parse_args(argv)
    if args.trial is not None and len(args.datasets) != 1:
        parser.error("--trial needs exactly one --datasets value")
    path = Path(args.output_dir).expanduser()
    root = (path if path.is_absolute() else BASE_DIR / path).resolve()
    found = False
    for dataset in args.datasets:
        output = root / dataset
        if not (output / "epoch_history.csv").is_file():
            print(f"Skip {dataset}: epoch_history.csv not found in {output}", flush=True)
            continue
        found = True
        best = {"best_trial": args.trial} if args.trial is not None else find_best_trial(output)
        plot_tuned(output, best, dataset, show=not args.no_show)
    if not found:
        raise SystemExit(f"No epoch_history.csv found under {root}")


if __name__ == "__main__":
    main()
