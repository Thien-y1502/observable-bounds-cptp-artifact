"""Generate V2 Fig 4: Normalized signed cubic response difference DeltaR/eps^3 (IEEE STIX)."""

import csv
import shutil
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

KIT_DIR = Path(r"<LOCAL_WORKSPACE_REDACTED>")
sys.path.insert(0, str(KIT_DIR))
import q1_figure_kit as qk  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parents[2]
SRC_CSV = PAPER_DIR / "experiments" / "cubic_scaling_sweep.csv"
OUT_DIR = Path(__file__).resolve().parent
LOCAL_CSV = OUT_DIR / "plot_data.csv"
shutil.copy2(SRC_CSV, LOCAL_CSV)

rows = list(csv.DictReader(LOCAL_CSV.open("r", encoding="utf-8")))
eps = np.array([float(r["eps"]) for r in rows])
norm_val = np.array([float(r["delta_R_over_eps3"]) for r in rows])
asym = float(rows[0]["analytic_coeff"])

preset = qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.8)
fig, ax = plt.subplots(figsize=(preset["width_1col"] * 1.18, 3.05), constrained_layout=True)

ax.plot(eps, norm_val, color=qk.OI["blue"], marker="o", linestyle="-", label=r"Recorded $\Delta R(\varepsilon)/\varepsilon^3$")
ax.axhline(asym, color=qk.OI["orange"], linestyle="--", linewidth=1.7, label=r"Analytic $2d_0\mathrm{Tr}[O\mathcal{C}(\rho)] = -0.099016$")

qk.style_axes(ax, grid="major")
ax.set_xlim(0.0, 0.53)
ax.set_ylim(-0.104, -0.042)
ax.set_xlabel(r"Joint path scaling parameter $\varepsilon$")
ax.set_ylabel(r"Normalized response $\Delta R(\varepsilon)/\varepsilon^3$")
ax.set_title(r"Cubic Leading Coefficient Convergence ($d = \pm d_0$)")
qk.place_top_legend(fig, ncol=1, y=1.01, fontsize=8.6)

qk.add_clean_lateral_callout(
    ax,
    xy=(0.02, norm_val[-1]),
    xytext=(0.18, -0.056),
    text=r"$-0.098244$ at $\varepsilon=0.02$" + "\n" + r"($0.78\%$ preasymptotic gap)",
    color=qk.OI["blue"],
    side="right",
    ha="center",
    shrinkB=6.0,
    fontsize=8.6,
    bold=False,
)

qk.export_figure(
    fig,
    OUT_DIR,
    "fig4",
    overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig4.pdf",
    source_csvs=[LOCAL_CSV],
    preset="ieee_journal",
    dpi=600,
    notes="V2 Fig 4 normalized cubic response difference from frozen Table III",
)
print("Generated 16_J53 fig4 cleanly.")
