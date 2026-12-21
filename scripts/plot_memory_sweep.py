"""
Peak memory against the number of training instances N: one figure per
classifier, one panel per dataset, one line per method.

The script reads the sweeps on N written by measure_memory.py
(memory_sweepN_<config>_<dataset>_<model>.xlsx in results/memory/<config>_<dataset>/).
Every point is the mean over the folds of the cross-validation.

Usage
    python scripts/plot_memory_sweep.py --log-x
    python scripts/plot_memory_sweep.py --root results/memory --metric rss --linear-y

Output: memory_vs_N_<model>[...].png and .pdf in --out (default: --root).
"""

import argparse
import glob
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import ScalarFormatter  # noqa: E402

# labels of the paper
PAPER = {"CoMSI": "Our Approach", "BoCSoR": "BoCSoR", "BoCSoRr*": "BoCSoRr*",
         "SHAP": "SHAP", "SAGE": "SAGE", "DiCE": "DiCE"}
ORDER = ["CoMSI", "BoCSoR", "BoCSoRr*", "SHAP", "SAGE", "DiCE"]
COLOR = {"CoMSI": "#257de0", "BoCSoR": "#4d4d4d", "BoCSoRr*": "#ee7fac",
         "SHAP": "#f47230", "SAGE": "#f2a600", "DiCE": "#6a4ce2"}
DS_NAME = {"BCI_2": "Dataset A", "BCI_SOFTPRO": "Dataset B", "SYNTH_COI": "Synthetic"}
DS_ORDER = ["BCI_2", "BCI_SOFTPRO", "SYNTH_COI"]


def _read_measurements(path):
    sheets = pd.ExcelFile(path).sheet_names
    sheet = "Measurements" if "Measurements" in sheets else sheets[0]
    x = pd.read_excel(path, sheet_name=sheet)
    return x[x["ok"] == True]  # noqa: E712


def load(root):
    """Sweeps on N, averaged over the folds."""
    frames = []
    for d in sorted(glob.glob(os.path.join(root, "*_*"))):
        if not os.path.isdir(d):
            continue
        config, dataset = os.path.basename(d).split("_", 1)
        for f in glob.glob(os.path.join(d, "memory_sweepN_*.xlsx")):
            model = os.path.basename(f)[:-5].split("_")[-1]
            x = _read_measurements(f)
            frames.append(x.assign(dataset=dataset, config=config, model=model))
    if not frames:
        raise SystemExit(f"no sweep on N found in {root}")
    df = pd.concat(frames, ignore_index=True)
    # the requested size identifies the point of the sweep; the actual size can
    # be smaller in a fold whose training set has fewer instances
    if "n_requested" in df:
        df["n_train"] = df["n_requested"].fillna(df["n_train"]).astype(int)
    num = [c for c in ("peak_python_mb", "peak_rss_mb", "seconds") if c in df]
    return df.groupby(["dataset", "config", "model", "method", "n_train"],
                      as_index=False)[num].mean()


def plot_model(df, model, metric, linear_y, out, log_x=False, zoom=None):
    col = {"python": "peak_python_mb", "rss": "peak_rss_mb"}[metric]
    ylab = {"python": "peak allocated memory (MB)",
            "rss": "peak RSS increase (MB)"}[metric]
    d = df[df["model"] == model]
    datasets = [x for x in DS_ORDER if x in set(d["dataset"])] + \
               sorted(set(d["dataset"]) - set(DS_ORDER))
    # on a linear axis SHAP and SAGE squash the other methods towards zero:
    # --zoom adds a second row with the y axis limited to [0, zoom] MB
    nrows = 2 if (linear_y and zoom) else 1
    fig, axes = plt.subplots(nrows, len(datasets),
                             figsize=(5.4 * len(datasets), 4.1 if nrows == 1 else 7.4),
                             sharey="row" if not linear_y else False, squeeze=False,
                             gridspec_kw={"height_ratios": [1, 1.25]} if nrows == 2 else None)
    for (row, col_i), ax in np.ndenumerate(axes):
        ds = datasets[col_i]
        dd = d[d["dataset"] == ds]
        for m in ORDER:
            dm = dd[dd["method"] == m].sort_values("n_train")
            if dm.empty:
                continue
            y = dm[col].to_numpy(float)
            if not linear_y:
                y = np.clip(y, 0.1, None)       # 0 cannot be drawn on a log axis
            ax.plot(dm["n_train"], y, marker="o", ms=4,
                    lw=2.6 if m == "CoMSI" else 1.5, color=COLOR[m],
                    label=PAPER[m], zorder=3 if m == "CoMSI" else 2)
        if not linear_y:
            ax.set_yscale("log")
        elif row == 1:
            ax.set_ylim(0, zoom)
            ax.set_title(f"zoom 0-{zoom:g} MB", fontsize=9, color="#555555")
        else:
            ax.set_ylim(bottom=0)
        if log_x:
            ax.set_xscale("log")
            ax.minorticks_off()
        ns = sorted(dd["n_train"].unique())
        ax.set_xticks(ns)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        if row == nrows - 1:
            ax.set_xlabel("training instances N")
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if row == 0:
            ax.set_title(DS_NAME.get(ds, ds), fontsize=10)
    axes[0][0].set_ylabel(ylab + ("" if linear_y else ", log scale"))
    if nrows == 2:
        axes[1][0].set_ylabel(ylab)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=8)
    fig.suptitle(f"Memory vs training-set size - {model}", fontsize=11)
    fig.tight_layout()
    stem = os.path.join(out, f"memory_vs_N_{model}{'' if metric == 'python' else '_rss'}"
                             f"{'_logx' if log_x else ''}{'_linear' if linear_y else ''}")
    fig.savefig(stem + ".png", dpi=200, bbox_inches="tight")
    fig.savefig(stem + ".pdf", bbox_inches="tight")
    plt.close(fig)
    return stem + ".png"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "results", "memory"))
    p.add_argument("--out", default=None)
    p.add_argument("--metric", choices=["python", "rss"], default="python")
    p.add_argument("--linear-y", action="store_true")
    p.add_argument("--log-x", action="store_true",
                   help="logarithmic N axis (equally spaced points when N doubles)")
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--zoom", type=float, default=None,
                   help="with --linear-y: second row with y between 0 and ZOOM MB")
    a = p.parse_args()
    out = a.out or a.root
    os.makedirs(out, exist_ok=True)
    df = load(a.root)
    models = a.models or sorted(df["model"].unique())
    summary = (df.groupby(["model", "dataset"])["n_train"]
               .agg(lambda s: sorted(set(s))).reset_index())
    print(summary.to_string(index=False))
    for m in models:
        if m not in set(df["model"]):
            print(f"{m}: no sweep on N, skipped")
            continue
        print("->", plot_model(df, m, a.metric, a.linear_y, out, a.log_x, a.zoom))


if __name__ == "__main__":
    main()
