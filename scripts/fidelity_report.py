#!/usr/bin/env python3
"""
Summary of the fidelity tests on the synthetic dataset, for the methods of the
paper: agreement with the expected importance, ROAR and data randomisation
check.

The script reads, for every classifier in <root>,
  <root>/<model>/removal/roar_*.xlsx                 (removal_curves.py --roar-only)
  <root>/<model>/randomisation/randomisation_*.xlsx  (randomisation_check.py)
keeps CoMSI, BoCSoR, BoCSoRr*, SHAP, SAGE and DiCE (plus Random as reference
in ROAR), renames them with the labels of the paper and recomputes the paired
Wilcoxon tests over the folds. Holm correction: ROAR and expected importance
over all the pairs of methods of each classifier, randomisation over the six
methods of each classifier.

Usage
    python scripts/fidelity_report.py <root> [--out <folder>]

<root> is the folder that contains DecisionTree/, MLP/, RandomForest/, SVC/,
for example results/default_SYNTH_COI.
Output: fidelity_<dataset>.xlsx and the figures (png and pdf).
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from removal_curves import PAPER_LABELS, PAPER_COLORS, holm  # noqa: E402

# methods of the paper, in the order of presentation
CODE_NAMES = ["CoMSI", "BoCSoR", "BoCSoRr*", "SHAP", "SAGE", "DiCE"]
ORDER = [PAPER_LABELS[m] for m in CODE_NAMES]          # CoMSI ... DiCE
REF = "Our Approach"
MODELS = ["DecisionTree", "MLP", "RandomForest", "SVC"]
RAND_LABEL = {"labels": "label permutation"}


def _one_file(pattern):
    f = sorted(glob.glob(pattern))
    return f[0] if f else None


def _wil(d, alternative="two-sided"):
    d = pd.Series(d).dropna()
    if len(d) < 6:
        return len(d), np.nan
    if np.allclose(d, 0):
        return len(d), 1.0
    return len(d), wilcoxon(d, zero_method="wilcox", alternative=alternative).pvalue


# ----------------------------------------------------------------------- ROAR
def pairwise_p(piv, methods):
    """Unadjusted two-sided Wilcoxon test between every pair of methods.
    Returns (p, sign): sign -1 = row better (lower AUC), +1 = column better."""
    P = pd.DataFrame(np.nan, index=methods, columns=methods)
    S = pd.DataFrame(0.0, index=methods, columns=methods)
    N = pd.DataFrame(0, index=methods, columns=methods)
    for a in methods:
        for b in methods:
            if a == b or a not in piv or b not in piv:
                continue
            d = (piv[a] - piv[b]).dropna()
            n, pv = _wil(d)
            P.loc[a, b], S.loc[a, b], N.loc[a, b] = pv, np.sign(d.median()), n
    # Holm over all unordered pairs
    iu = [(i, j) for i in range(len(methods)) for j in range(i + 1, len(methods))
          if not pd.isna(P.iat[i, j])]
    PH = P.copy()
    if iu:
        adj = holm(np.array([P.iat[i, j] for i, j in iu]))
        for (i, j), q in zip(iu, adj):
            PH.iat[i, j] = PH.iat[j, i] = q
    return P, S, N, PH


def roar_model(path, model):
    cur = pd.read_excel(path, "ROAR Curves")
    cur = cur[cur.method.isin(CODE_NAMES + ["Random"])].copy()
    cur["method"] = cur.method.map(lambda m: PAPER_LABELS.get(m, m))
    cur.insert(0, "model", model)
    auc = pd.read_excel(path, "ROAR AUC")
    auc = auc[auc.method.isin(CODE_NAMES + ["Random"])].copy()
    auc["method"] = auc.method.map(lambda m: PAPER_LABELS.get(m, m))
    piv = auc.pivot_table(index=["run", "fold"], columns="method",
                          values="roar_auc_bacc")
    rnd = piv["Random"]
    summ, tests = [], []
    for m in ORDER + ["Random"]:
        if m not in piv:
            continue
        v = piv[m]
        summ.append({"model": model, "method": m,
                     "n_folds_valid": int(v.notna().sum()),
                     "auc_mean": v.mean(), "auc_sd": v.std(),
                     "auc_median": v.median(),
                     "gain_vs_random": (rnd - v).mean()})
    # family 1: CoMSI against every other method (lower is better)
    for fam, pairs in [("Our Approach vs method", [(REF, m) for m in ORDER if m != REF]),
                       ("method vs Random", [(m, "Random") for m in ORDER])]:
        rows = []
        for a, b in pairs:
            if a not in piv or b not in piv:
                continue
            d = (piv[a] - piv[b]).dropna()
            n, p = _wil(d)
            rows.append({"model": model, "family": fam, "A": a, "B": b,
                         "n_folds": n, "median_A_minus_B": d.median(),
                         "A_better_in": int((d < 0).sum()), "p": p})
        t = pd.DataFrame(rows)
        tests.append(t)
    P, S, N, PH = pairwise_p(piv, [m for m in ORDER + ["Random"] if m in piv])
    pw = (P.stack(dropna=False).rename("p").to_frame()
          .join(PH.stack(dropna=False).rename("p_holm"))
          .join(S.stack().rename("sign")).join(N.stack().rename("n_folds"))
          .reset_index().rename(columns={"level_0": "A", "level_1": "B"}))
    pw = pw[pw.A != pw.B]
    pw.insert(0, "model", model)
    tests = pd.concat(tests, ignore_index=True)
    tests["p_holm"] = [PH.loc[a, b] for a, b in zip(tests.A, tests.B)]
    return pd.DataFrame(summ), tests, cur, pw


# ------------------------------------------------------------- randomisation
def rand_model(path, model):
    pf = pd.read_excel(path, "Per Fold")
    pf = pf[pf.method.isin(CODE_NAMES)].copy()
    pf["method"] = pf.method.map(PAPER_LABELS)
    mc = pd.read_excel(path, "Model Check").rename(columns={"model": "variant"})
    mc.insert(0, "model", model)
    rows = []
    for (rt, m), g in pf.groupby(["randomisation", "method"]):
        ok = g.dropna(subset=["rho_orig_rand", "rho_gt_orig", "rho_gt_rand"])
        n, p = _wil(ok.rho_gt_orig - ok.rho_gt_rand, alternative="greater")
        rows.append({
            "model": model, "randomisation": rt, "method": m,
            "n_folds": len(g), "n_undefined": len(g) - len(ok),
            "rho_orig_rand_median": ok.rho_orig_rand.median(),
            "rho_orig_rand_q1": ok.rho_orig_rand.quantile(.25),
            "rho_orig_rand_q3": ok.rho_orig_rand.quantile(.75),
            "top5_overlap_mean": g.top5_overlap.mean(),
            "rho_gt_orig_median": ok.rho_gt_orig.median(),
            "rho_gt_rand_median": ok.rho_gt_rand.median(),
            "p_one_sided": p})
    s = pd.DataFrame(rows)
    s["p_holm"] = np.nan
    for _, idx in s.groupby("randomisation").groups.items():
        s.loc[idx, "p_holm"] = holm(s.loc[idx, "p_one_sided"].values)
    s["method"] = pd.Categorical(s.method, ORDER, ordered=True)
    s = s.sort_values(["randomisation", "method"])
    pf.insert(0, "model", model)
    return s, pf, mc


def gt_tests(pf):
    """Agreement with the expected order (original models): medians and two-sided
    Wilcoxon tests between all pairs of methods per classifier, Holm over the pairs."""
    d = pf[pf.randomisation == "labels"]
    summ = (d.groupby(["model", "method"]).rho_gt_orig
            .agg(median="median", n_folds="count").reset_index())
    rows = []
    for mdl, g in d.groupby("model"):
        piv = g.pivot_table(index=["run", "fold"], columns="method", values="rho_gt_orig")
        rr = []
        for i, a in enumerate(ORDER):
            for b in ORDER[i + 1:]:
                if a not in piv or b not in piv:
                    continue
                dd = (piv[a] - piv[b]).dropna()
                n, pv = _wil(dd)
                rr.append({"model": mdl, "A": a, "B": b, "n_folds": n,
                           "A_better_in": int((dd > 0).sum()), "p": pv})
        t = pd.DataFrame(rr)
        t["p_holm"] = holm(t.p.values)
        rows.append(t)
    return summ, pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------- plots
def _style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


def plot_roar(summ, out):
    import matplotlib.pyplot as plt
    models = [m for m in MODELS if m in summ.model.unique()]
    fig, axes = plt.subplots(1, len(models), figsize=(3.1 * len(models), 3.4),
                             sharey=False)
    axes = np.atleast_1d(axes)
    for ax, mdl in zip(axes, models):
        d = summ[summ.model == mdl].set_index("method")
        meths = [m for m in ORDER if m in d.index]
        x = np.arange(len(meths))
        ax.bar(x, d.loc[meths, "auc_mean"], yerr=d.loc[meths, "auc_sd"],
               color=[PAPER_COLORS[m] for m in meths], width=0.7,
               error_kw=dict(lw=0.8, ecolor="#555"))
        ax.axhline(d.loc["Random", "auc_mean"], color="#888", ls="--", lw=1,
                   label="Random")
        ax.set_xticks(x)
        ax.set_xticklabels(meths, rotation=40, ha="right", fontsize=8)
        lo = min(d.auc_mean - d.auc_sd) - 0.01
        ax.set_ylim(lo, d.loc["Random", "auc_mean"] + 0.03)
        ax.set_title(mdl, fontsize=10)
        _style(ax)
    axes[0].set_ylabel("ROAR AUC (balanced accuracy)\nlower = better")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=200)
    plt.close(fig)


def plot_rand(pf, out):
    import matplotlib.pyplot as plt
    combos = [(m, r) for m in MODELS for r in ("labels",)
              if ((pf.model == m) & (pf.randomisation == r)).any()]
    fig, axes = plt.subplots(2, len(combos), figsize=(2.9 * len(combos), 6.2),
                             sharey="row")
    for j, (mdl, rt) in enumerate(combos):
        d = pf[(pf.model == mdl) & (pf.randomisation == rt)]
        meths = [m for m in ORDER if m in d.method.unique()]
        # row 1: rho original vs randomised
        ax = axes[0, j]
        data = [d[d.method == m].rho_orig_rand.dropna().values for m in meths]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=False,
                        medianprops=dict(color="black", lw=1))
        for b, m in zip(bp["boxes"], meths):
            b.set_facecolor(PAPER_COLORS[m]); b.set_alpha(0.85); b.set_linewidth(0.6)
        ax.axhline(0, color="#888", lw=0.8)
        ax.set_title(f"{mdl}\n{RAND_LABEL[rt]}", fontsize=8.5)
        ax.set_xticks(range(1, len(meths) + 1)); ax.set_xticklabels([])
        _style(ax)
        # row 2: rho with the expected order before and after
        ax = axes[1, j]
        for i, m in enumerate(meths):
            g = d[d.method == m]
            a, b = g.rho_gt_orig.median(), g.rho_gt_rand.median()
            ax.plot([i - 0.15, i + 0.15], [a, b], color=PAPER_COLORS[m], lw=1.5)
            ax.scatter([i - 0.15], [a], color=PAPER_COLORS[m], s=28, zorder=3)
            ax.scatter([i + 0.15], [b], facecolor="white",
                       edgecolor=PAPER_COLORS[m], s=28, zorder=3, lw=1.3)
        ax.axhline(0, color="#888", lw=0.8)
        ax.set_xticks(range(len(meths)))
        ax.set_xticklabels(meths, rotation=40, ha="right", fontsize=8)
        _style(ax)
    axes[0, 0].set_ylabel("Spearman ρ\noriginal vs randomised")
    axes[1, 0].set_ylabel("median ρ with expected ordering\n● original   ○ randomised")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=200)
    plt.close(fig)


def _p(p):
    return "n.d." if pd.isna(p) else (f"p={p:.2g}" if p >= 1e-3 else f"p={p:.0e}")


def _pheat(ax, P, S, labels_r, labels_c, title, signed=True, cbar_label=None):
    """Heatmap of p values in the style of a correlation matrix.
    Colour = -log10(p), signed if ``signed`` (blue = row better, red = column better).
    Cells are annotated with p, in bold if p < 0.05; empty diagonal."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm, Normalize
    V = -np.log10(P.astype(float).clip(lower=1e-12))
    if signed:
        V = V * (-S)        # S=-1 (row better) -> positive -> blue
        cmap, norm = plt.get_cmap("RdBu"), TwoSlopeNorm(vcenter=0, vmin=-4, vmax=4)
    else:
        cmap, norm = plt.get_cmap("Blues"), Normalize(vmin=0, vmax=6)
    im = ax.imshow(V.values.astype(float), cmap=cmap, norm=norm, aspect="auto")
    for i in range(V.shape[0]):
        for j in range(V.shape[1]):
            pv = P.iat[i, j]
            if pd.isna(pv):
                ax.text(j, i, "\u2013" if labels_r[i] == labels_c[j] else "n.d.",
                        ha="center", va="center", fontsize=7, color="#999")
                continue
            txt = f"{pv:.2g}" if pv >= 0.01 else (f"{pv:.3f}" if pv >= 0.001 else f"{pv:.0e}")
            dark = abs(norm(V.iat[i, j]) - (0.5 if signed else 0)) > (0.32 if signed else 0.6)
            ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                    fontweight="bold" if pv < 0.05 else "normal",
                    color="white" if dark else "#222")
    ax.set_xticks(range(len(labels_c))); ax.set_xticklabels(labels_c, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels_r))); ax.set_yticklabels(labels_r, fontsize=8)
    ax.set_title(title, fontsize=9)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=7)
    if signed:
        cb.set_ticks([-4, -3, -2, -1.301, 0, 1.301, 2, 3, 4])
        cb.set_ticklabels(["1e-4", "0.001", "0.01", "0.05", "1", "0.05", "0.01", "0.001", "1e-4"])
        cb.set_label(cbar_label or "p  (blue: row better, red: column better)", fontsize=7)
    else:
        cb.set_ticks([0, 1.301, 2, 3, 4, 6])
        cb.set_ticklabels(["1", "0.05", "0.01", "0.001", "1e-4", "1e-6"])
        cb.set_label(cbar_label or "p", fontsize=7)
    return im


def plot_roar_model(cur, summ, pw, model, out):
    """ROAR curves (left), AUC (centre), matrix of pairwise Wilcoxon p values (right)."""
    import matplotlib.pyplot as plt
    c = cur[cur.model == model]
    d = summ[summ.model == model].set_index("method")
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(16.5, 4.6),
                                     gridspec_kw=dict(width_ratios=[1.1, 0.85, 1.1]))
    for m in ORDER + ["Random"]:
        g = c[c.method == m]
        if g.empty:
            continue
        mc = g.assign(frac=g.k / g.F).groupby("frac").bacc.agg(["mean"])
        col = PAPER_COLORS.get(m, "#888888")
        ls = "--" if m == "Random" else "-"
        lw = 2.4 if m == REF else 1.4
        a1.plot(mc.index, mc["mean"], ls, color=col, lw=lw, label=m,
                zorder=3 if m == REF else 2)
    a1.set_xlabel("fraction of features removed and retrained")
    a1.set_ylabel("balanced accuracy (test)")
    a1.set_title(f"{model} \u2013 ROAR curves (mean over 25 folds)", fontsize=10)
    a1.legend(fontsize=8, ncol=2)
    meths = [m for m in ORDER if m in d.index]
    x = np.arange(len(meths))
    a2.bar(x, d.loc[meths, "auc_mean"], yerr=d.loc[meths, "auc_sd"],
           color=[PAPER_COLORS[m] for m in meths], width=0.68,
           error_kw=dict(lw=0.8, ecolor="#555"))
    a2.axhline(d.loc["Random", "auc_mean"], color="#888", ls="--", lw=1)
    a2.text(len(meths) - 0.5, d.loc["Random", "auc_mean"], " Random",
            va="bottom", ha="right", fontsize=8, color="#666")
    lo = (d.loc[meths, "auc_mean"] - d.loc[meths, "auc_sd"]).min() - 0.01
    hi = max((d.loc[meths, "auc_mean"] + d.loc[meths, "auc_sd"]).max(), d.loc["Random", "auc_mean"]) + 0.01
    a2.set_ylim(lo, hi)
    a2.set_xticks(x); a2.set_xticklabels(meths, rotation=40, ha="right", fontsize=8.5)
    a2.set_ylabel("ROAR AUC (lower = better)")
    a2.set_title("AUC (mean \u00b1 s.d.)", fontsize=10)
    _style(a2)
    g = pw[pw.model == model]
    labs = [m for m in ORDER + ["Random"] if m in set(g.A)]
    P = g.pivot(index="A", columns="B", values="p_holm").reindex(index=labs, columns=labs)
    S = g.pivot(index="A", columns="B", values="sign").reindex(index=labs, columns=labs).fillna(0)
    _pheat(a3, P, S, labs, labs,
           "Pairwise Wilcoxon p (two-sided, Holm-adjusted)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=200)
    plt.close(fig)


def plot_roar_curves_all(cur, out):
    """Figure of the paper: mean ROAR curves, one panel per classifier."""
    import matplotlib.pyplot as plt
    models = [m for m in MODELS if m in cur.model.unique()]
    fig, axes = plt.subplots(1, len(models), figsize=(3.4 * len(models), 3.3))
    for ax, mdl in zip(np.atleast_1d(axes), models):
        c = cur[cur.model == mdl]
        for m in ORDER + ["Random"]:
            g = c[c.method == m]
            if g.empty:
                continue
            mc = g.assign(frac=g.k / g.F).groupby("frac").bacc.mean()
            ax.plot(mc.index, mc.values, "--" if m == "Random" else "-",
                    color=PAPER_COLORS.get(m, "#888888"),
                    lw=2.2 if m == REF else 1.3, label=m, zorder=3 if m == REF else 2)
        ax.set_title(mdl, fontsize=10)
        ax.set_xlabel("fraction of features removed")
    np.atleast_1d(axes)[0].set_ylabel("balanced accuracy (test)")
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    ncol = len(l) if len(models) >= 3 else 4
    fig.legend(h, l, loc="lower center", ncol=ncol, fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, 0.08 if ncol == len(l) else 0.15, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=200)
    plt.close(fig)


def plot_rand_pheatmap(summ, out):
    """One-sided Wilcoxon p values (decrease of the agreement with the expected
    order): rows = methods, columns = classifier x randomisation."""
    import matplotlib.pyplot as plt
    cols = [(m, r) for m in MODELS for r in ("labels",)
            if ((summ.model == m) & (summ.randomisation == r)).any()]
    short = {"labels": "labels"}
    clab = [f"{m}\n{short[r]}" for m, r in cols]
    P = pd.DataFrame(index=ORDER, columns=clab, dtype=float)
    for (m, r), cl in zip(cols, clab):
        sm = summ[(summ.model == m) & (summ.randomisation == r)].set_index("method")
        for meth in ORDER:
            P.loc[meth, cl] = sm.loc[meth, "p_holm"] if meth in sm.index else np.nan
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    _pheat(ax, P, None, ORDER, clab,
           "Randomisation: one-sided Wilcoxon p, agreement with expected ordering "
           "original > randomised (Holm-adjusted)", signed=False,
           cbar_label="p (darker = stronger decrease)")
    ax.set_xticklabels(clab, rotation=0, ha="center", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=200)
    plt.close(fig)


def plot_rand_model(pf, summ, model, out):
    """For every randomisation of the classifier: boxplot of rho orig-rand (top),
    rho with the expected order before/after (bottom)."""
    import matplotlib.pyplot as plt
    rts = [r for r in ("labels",)
           if ((pf.model == model) & (pf.randomisation == r)).any()]
    fig, axes = plt.subplots(2, len(rts), figsize=(4.6 * len(rts) + 0.6, 6.4),
                             sharey="row", squeeze=False)
    for j, rt in enumerate(rts):
        d = pf[(pf.model == model) & (pf.randomisation == rt)]
        sm = summ[(summ.model == model) & (summ.randomisation == rt)].set_index("method")
        meths = [m for m in ORDER if m in d.method.unique()]
        ax = axes[0, j]
        data = [d[d.method == m].rho_orig_rand.dropna().values for m in meths]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=False,
                        medianprops=dict(color="black", lw=1))
        for b, m in zip(bp["boxes"], meths):
            b.set_facecolor(PAPER_COLORS[m]); b.set_alpha(0.85); b.set_linewidth(0.6)
        for i, m in enumerate(meths):
            nv = len(data[i])
            if nv < 25:
                ax.text(i + 1, 0.97, f"n={nv}", transform=ax.get_xaxis_transform(),
                        ha="center", va="top", fontsize=7, color="#555")
        ax.axhline(0, color="#888", lw=0.8)
        ax.set_title(RAND_LABEL[rt], fontsize=9.5)
        ax.set_xticks(range(1, len(meths) + 1)); ax.set_xticklabels([])
        _style(ax)
        ax = axes[1, j]
        for i, m in enumerate(meths):
            g = d[d.method == m].dropna(subset=["rho_gt_orig", "rho_gt_rand"])
            a, b = g.rho_gt_orig.median(), g.rho_gt_rand.median()
            col = PAPER_COLORS[m]
            ax.plot([i - 0.15, i + 0.15], [a, b], color=col, lw=1.5)
            ax.scatter([i - 0.15], [a], color=col, s=30, zorder=3)
            ax.scatter([i + 0.15], [b], facecolor="white", edgecolor=col, s=30,
                       zorder=3, lw=1.3)
        ax.axhline(0, color="#888", lw=0.8)
        ax.set_ylim(-0.6, 0.9)
        ax.set_xticks(range(len(meths)))
        ax.set_xticklabels(meths, rotation=30, ha="right", fontsize=8.5)
        _style(ax)
    axes[0, 0].set_ylabel("Spearman ρ\noriginal vs randomised")
    axes[1, 0].set_ylabel("median ρ with expected ordering\n● original   ○ randomised")
    fig.suptitle(f"{model} – randomisation checks (25 folds)",
                 fontsize=10.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------------ main
def run(root, out_dir=None, dataset="SYNTH_COI"):
    out_dir = out_dir or os.path.join(root, "paper")
    os.makedirs(out_dir, exist_ok=True)
    rs, rt, rc, rp, ss, pfs, mcs = [], [], [], [], [], [], []
    for mdl in MODELS:
        f = _one_file(os.path.join(root, mdl, "removal", "roar_*.xlsx"))
        if f:
            a, b, c, d = roar_model(f, mdl); rs.append(a); rt.append(b); rc.append(c); rp.append(d)
        f = _one_file(os.path.join(root, mdl, "randomisation", "randomisation_*.xlsx"))
        if f:
            a, b, c = rand_model(f, mdl); ss.append(a); pfs.append(b); mcs.append(c)
    if not rs:
        raise SystemExit(f"no removal/roar_*.xlsx found under {root}/<model>/; "
                         "run removal_curves.py --roar-only first")
    roar_s, roar_t, roar_c, roar_p = pd.concat(rs), pd.concat(rt), pd.concat(rc), pd.concat(rp)
    rand_s, rand_pf, rand_mc = pd.concat(ss), pd.concat(pfs), pd.concat(mcs)
    xlsx = os.path.join(out_dir, f"fidelity_{dataset}.xlsx")
    with pd.ExcelWriter(xlsx) as w:
        roar_s.to_excel(w, sheet_name="ROAR Summary", index=False)
        roar_t.to_excel(w, sheet_name="ROAR Tests", index=False)
        roar_c.to_excel(w, sheet_name="ROAR Curves", index=False)
        roar_p.to_excel(w, sheet_name="ROAR Pairwise p", index=False)
        rand_s.to_excel(w, sheet_name="Randomisation Summary", index=False)
        rand_mc.to_excel(w, sheet_name="Randomised Models", index=False)
        rand_pf.to_excel(w, sheet_name="Randomisation Per Fold", index=False)
        gs, gt = gt_tests(rand_pf)
        gs.to_excel(w, sheet_name="GT Summary", index=False)
        gt.to_excel(w, sheet_name="GT Tests", index=False)
        pd.DataFrame({"paper": ORDER, "code": CODE_NAMES}).to_excel(w, sheet_name="Methods", index=False)
    plot_roar(roar_s, os.path.join(out_dir, f"paper_roar_{dataset}"))
    plot_rand(rand_pf, os.path.join(out_dir, f"paper_randomisation_{dataset}"))
    plot_rand_pheatmap(rand_s, os.path.join(out_dir, f"paper_randomisation_pvalues_{dataset}"))
    plot_roar_curves_all(roar_c, os.path.join(out_dir, f"paper_roar_curves_{dataset}"))
    for mdl in roar_s.model.unique():
        plot_roar_model(roar_c, roar_s, roar_p, mdl,
                        os.path.join(out_dir, f"paper_roar_{dataset}_{mdl}"))
    for mdl in rand_s.model.unique():
        plot_rand_model(rand_pf, rand_s, mdl,
                        os.path.join(out_dir, f"paper_randomisation_{dataset}_{mdl}"))
    print("written", xlsx)
    return roar_s, roar_t, rand_s, rand_mc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out")
    ap.add_argument("--dataset", default="SYNTH_COI")
    a = ap.parse_args()
    run(a.root, a.out, a.dataset)
