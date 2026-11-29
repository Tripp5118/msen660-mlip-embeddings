"""Figures and tables from results/lc_*.csv.

  fig1_learning_curves  test MAE vs. training-set size, RF, per task (mean over folds x seeds; band = s.e. over folds)
  fig2_full_data        full-data MAE relative to Magpie, both regressors, per task
  fig3_mass_ablation    full-data MAE with/without atomic-mass statistics (RF)
  fig4_ratio            MAE(embedding) / MAE(Magpie) vs. training-set size (RF)
  table_full_data.csv/.tex  full-data MAE (mean +- sd over folds), with Matbench's published RF-SCM/Magpie and Dummy
Run: uv run python scripts/figures.py
"""
import pathlib
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from reference import MATBENCH as _REF  # noqa: E402
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

TASKS = {"matbench_jdft2d": ("Exfoliation energy", "meV/atom"), "matbench_phonons": ("Highest phonon DOS peak", "cm$^{-1}$"),
         "matbench_dielectric": ("Refractive index", "dimensionless"), "matbench_log_kvrh": ("log$_{10}$ bulk modulus", "log$_{10}$ GPa")}
MATBENCH = {t: (v[0], v[2]) for t, v in _REF.items()}  # (RF-SCM/Magpie MAE, Dummy MAE), see scripts/reference.py
# Categorical slots in fixed order (validated: dataviz validate_palette.js, light mode). Hand-built dashed, MLIP solid.
STYLE = {"magpie": ("Magpie", "#257de0", "--", "s"), "magpie_struct": ("Magpie + structure", "#f47230", "--", "D"),
         "mace": ("MACE", "#00b894", "-", "o"), "chgnet": ("CHGNet", "#f2a600", "-", "^"),
         "orb": ("ORB", "#ee7fac", "-", "v"), "m3gnet": ("M3GNet", "#008a17", "-", "P")}
INK, GRID = "#333333", "#e3e3e3"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 300})

df = pd.concat([pd.read_csv(f) for f in sorted((ROOT / "results").glob("lc_*.csv"))])
tasks = [t for t in TASKS if t in set(df.task)]
df["full"] = df.n == df.groupby(["task", "fold"]).n.transform("max")


def curve(d):
    """mean over seeds within fold, then mean and standard error over the 5 folds"""
    g = d.groupby(["n", "fold"]).mae.mean().groupby("n")
    return g.mean(), g.std() / np.sqrt(g.count())


def ticks(ax, logy=True):
    from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter, ScalarFormatter
    ax.xaxis.set_major_locator(FixedLocator([50, 100, 200, 400, 800, 1600, 3200, 6400]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    if logy:
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 3.0, 5.0, 7.0)))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", labelrotation=45)


def size_axis(d):
    """full-size rows have slightly different n per fold; plot them at the mean full n"""
    d = d.copy()
    d.loc[d.full, "n"] = int(d[d.full].n.mean())
    return d


# ---------------------------------------------------------------------------- fig 1
fig, axes = plt.subplots(1, len(tasks), figsize=(7.0, 2.6), constrained_layout=True)
for ax, t in zip(np.atleast_1d(axes), tasks):
    d = size_axis(df[(df.task == t) & (df.regressor == "rf")])
    for f, (lab, c, ls, mk) in STYLE.items():
        m, s = curve(d[d.features == f])
        ax.plot(m.index, m, ls=ls, color=c, lw=1.5, marker=mk, ms=3.5, label=lab)
        ax.fill_between(m.index, m - s, m + s, color=c, alpha=0.12, lw=0)
    ax.axhline(MATBENCH[t][1], color="#9c9c9c", lw=1, ls=":")
    ax.set_xscale("log"), ax.set_yscale("log")
    ticks(ax)
    ax.set_title(TASKS[t][0], color=INK)
    ax.set_xlabel("training structures")
ax0 = np.atleast_1d(axes)[0]
ax0.set_ylabel("test MAE (task units)")
fig.legend(*ax0.get_legend_handles_labels(), loc="outside upper center", ncol=6, fontsize=7, handlelength=2.6)
fig.savefig(FIG / "fig1_learning_curves.png"), fig.savefig(FIG / "fig1_learning_curves.pdf")

# ---------------------------------------------------------------------------- fig 2
full = df[df.full]
tab = full.groupby(["task", "regressor", "features", "fold"]).mae.mean().groupby(["task", "regressor", "features"])
mean, sd = tab.mean(), tab.std()
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True, constrained_layout=True)
order = list(STYLE)
for ax, reg in zip(axes, ("rf", "ridge")):
    for k, t in enumerate(tasks):
        base = mean[t, "rf", "magpie"]
        for j, f in enumerate(order):
            lab, c, _, mk = STYLE[f]
            y = mean[t, reg, f] / base
            ax.plot(k + (j - 2.5) * 0.12, y, marker=mk, color=c, ms=5, ls="none", label=lab if k == 0 else None)
    ax.axhline(1, color=INK, lw=0.8)
    ax.set_xticks(range(len(tasks)), [{"matbench_jdft2d": "Exfoliation\nenergy", "matbench_phonons": "Phonon\nDOS peak", "matbench_dielectric": "Refractive\nindex", "matbench_log_kvrh": "log$_{10}$ bulk\nmodulus"}[t] for t in tasks])
    ax.set_title({"rf": "Random forest", "ridge": "Ridge (standardized)"}[reg], color=INK)
axes[0].set_ylabel("full-data MAE / MAE(Magpie, RF)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=6, fontsize=7)
fig.savefig(FIG / "fig2_full_data.png"), fig.savefig(FIG / "fig2_full_data.pdf")

# ---------------------------------------------------------------------------- fig 3 mass ablation
abl = [("magpie", "Magpie"), ("magpie_nomass", "Magpie without mass"),
       ("magpie_noZmass", "Magpie without mass or atomic number"), ("mace", "MACE"), ("mace+mass", "MACE + mass"),
       ("orb", "ORB"), ("orb+mass", "ORB + mass")]
abl = [(f, l) for f, l in abl if all((t, "rf", f) in mean.index for t in tasks)]
if abl:
    # horizontal bars: the full feature-set names fit on one shared y axis
    fig, axes = plt.subplots(1, len(tasks), figsize=(7.0, 2.4), sharey=True, constrained_layout=True)
    colors = {"magpie": "#257de0", "magpie_nomass": "#84b9f3", "magpie_noZmass": "#b6d5f8", "mace": "#00b894",
              "mace+mass": "#00b894", "orb": "#ee7fac", "orb+mass": "#ee7fac"}
    pos = np.arange(len(abl))[::-1]
    for ax, t in zip(np.atleast_1d(axes), tasks):
        xs = [mean[t, "rf", f] for f, _ in abl]
        es = [sd[t, "rf", f] for f, _ in abl]
        bars = ax.barh(pos, xs, xerr=es, height=0.72, color=[colors[f] for f, _ in abl],
                       edgecolor="white", linewidth=1, error_kw={"lw": 0.8, "ecolor": INK})
        for b, (f, _) in zip(bars, abl):
            if f.endswith("+mass"):
                b.set_hatch("////")
        ax.set_title(TASKS[t][0], color=INK, fontsize=7.5)
        ax.set_xlabel(f"MAE ({TASKS[t][1]})", fontsize=7)
        ax.grid(axis="y", visible=False)
    np.atleast_1d(axes)[0].set_yticks(pos, [l for _, l in abl], fontsize=6.5)
    fig.savefig(FIG / "fig3_mass_ablation.png"), fig.savefig(FIG / "fig3_mass_ablation.pdf")

# ---------------------------------------------------------------------------- fig 4 ratio vs size
fig, axes = plt.subplots(1, len(tasks), figsize=(7.0, 2.2), sharey=True, constrained_layout=True)
for ax, t in zip(np.atleast_1d(axes), tasks):
    d = size_axis(df[(df.task == t) & (df.regressor == "rf")])
    b, _ = curve(d[d.features == "magpie"])
    for f in ("mace", "chgnet", "orb", "m3gnet"):
        lab, c, ls, mk = STYLE[f]
        m, _ = curve(d[d.features == f])
        ax.plot(m.index, m / b, ls=ls, color=c, lw=1.5, marker=mk, ms=3.5, label=lab)
    ax.axhline(1, color=INK, lw=0.8)
    ax.set_xscale("log")
    ticks(ax, logy=False)
    ax.set_title(TASKS[t][0], color=INK)
    ax.set_xlabel("training structures")
np.atleast_1d(axes)[0].set_ylabel("MAE / MAE(Magpie)")
fig.legend(*np.atleast_1d(axes)[0].get_legend_handles_labels(), loc="outside upper center", ncol=4, fontsize=7)
fig.savefig(FIG / "fig4_ratio.png"), fig.savefig(FIG / "fig4_ratio.pdf")

# ---------------------------------------------------------------------------- table
rows = []
for t in tasks:
    for reg in ("rf", "ridge"):
        for f in mean[t, reg].index:
            rows.append({"task": t, "regressor": reg, "features": f, "mae_mean": mean[t, reg, f], "mae_sd": sd[t, reg, f]})
    rows.append({"task": t, "regressor": "rf", "features": "Matbench RF-SCM/Magpie (published)", "mae_mean": MATBENCH[t][0]})
    rows.append({"task": t, "regressor": "-", "features": "Matbench Dummy (published)", "mae_mean": MATBENCH[t][1]})
tab = pd.DataFrame(rows)
tab.to_csv(FIG / "table_full_data.csv", index=False)

# LaTeX table for the paper: full-data MAE, mean +- s.e. over folds, RF and ridge; best per task/regressor in bold
NAMES = {"magpie": "Magpie", "magpie_struct": "Magpie + structure", "mace": "MACE", "chgnet": "CHGNet", "orb": "ORB",
         "m3gnet": "M3GNet", "mace+magpie": "MACE + Magpie"}
SHORT = {"matbench_jdft2d": "Exfoliation energy", "matbench_phonons": "Phonon DOS peak",
         "matbench_dielectric": "Refractive index", "matbench_log_kvrh": "log$_{10}$ bulk modulus"}
digits = {"matbench_jdft2d": 1, "matbench_phonons": 1, "matbench_dielectric": 3, "matbench_log_kvrh": 4}
se = sd / np.sqrt(5)
lines = [r"\begin{tabular}{l" + "rr" * len(tasks) + "}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{SHORT[t]}}}" for t in tasks) + r" \\",
         " ".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(tasks))),
         "Features & " + " & ".join("RF & ridge" for _ in tasks) + r" \\", r"\midrule"]
for f, name in NAMES.items():
    if f == "mace+magpie":
        lines.append(r"\midrule")
    cells = []
    for t in tasks:
        for reg in ("rf", "ridge"):
            best = min(mean[t, reg][list(NAMES)].values)
            v = f"{mean[t, reg, f]:.{digits[t]}f}" + r"{\scriptsize$\pm$" + f"{se[t, reg, f]:.{digits[t]}f}" + "}"
            cells.append(rf"\textbf{{{v}}}" if mean[t, reg, f] == best else v)
    lines.append(f"{name} & " + " & ".join(cells) + r" \\")
lines += [r"\midrule",
          "Matbench RF-SCM/Magpie (published) & " + " & ".join(f"{MATBENCH[t][0]:.{digits[t]}f} & " for t in tasks) + r" \\",
          "Matbench Dummy (published) & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{MATBENCH[t][1]:.{digits[t]}f}}}" for t in tasks) + r" \\",
          r"\bottomrule", r"\end{tabular}"]
(FIG / "table_full_data.tex").write_text("\n".join(lines) + "\n")
print(tab.pivot_table(index=["features"], columns=["task", "regressor"], values="mae_mean").round(3).to_string())
