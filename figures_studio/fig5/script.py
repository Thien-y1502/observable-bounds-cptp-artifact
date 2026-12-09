"""Generate V2 Fig 5 (NEW): Third-order word differences and channel diagnostics summary (Tables II-IV)."""

import csv
import math
import shutil
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

KIT_DIR = Path(r"<LOCAL_WORKSPACE_REDACTED>")
sys.path.insert(0, str(KIT_DIR))
import q1_figure_kit as qk  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parents[2]
SRC_CUBIC = PAPER_DIR / "experiments" / "cubic_scaling_sweep.csv"
SRC_DIAG = PAPER_DIR / "experiments" / "channel_diagnostics.csv"
OUT_DIR = Path(__file__).resolve().parent
LOCAL_CSV = OUT_DIR / "plot_data.csv"
shutil.copy2(SRC_CUBIC, LOCAL_CSV)

cubic_rows = list(csv.DictReader(SRC_CUBIC.open("r", encoding="utf-8")))
diag_rows = list(csv.DictReader(SRC_DIAG.open("r", encoding="utf-8")))

eps = np.array([float(r["eps"]) for r in cubic_rows])
abs_dR = np.array([float(r["abs_delta_R"]) for r in cubic_rows])
asym_abs = np.array([float(r["analytic_asymptote_abs"]) for r in cubic_rows])
minimax_lb = np.array([float(r["minimax_lb_abs"]) for r in cubic_rows])

preset = qk.apply_style("ieee_journal", base_font=9.6, title_font=10.0, tick_font=9.0, legend_font=8.6)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(preset["width_2col"], 3.35), gridspec_kw={"width_ratios": [1.22, 1.0]}, constrained_layout=True)

# Panel (a): Table II 3rd-order operator word coefficients + Table IV/Sec. VIII-C channel eigenvalues
labels_a = [
    r"$\mathcal{L}^2\mathcal{A}$" + "\n(Table II)",
    r"$\mathcal{L}\mathcal{A}\mathcal{L}$" + "\n(Table II)",
    r"$\mathcal{A}\mathcal{L}^2$" + "\n(Table II)",
    r"$\lambda_{\min}(J)$" + "\n(Table IV)",
    r"$\lambda_{\min}^{\mathrm{CCP}}$" + "\n(Sec. VIII-C)",
]
d0 = 1.0 / (8.0 * math.sqrt(3.0))
min_choi_08 = float(diag_rows[0]["value"])
min_ccp = float(diag_rows[4]["value"])
vals_a = np.array([-2.0 * d0, 4.0 * d0, -2.0 * d0, min_choi_08, min_ccp])
cols_a = [qk.OI["blue"], qk.OI["green"], qk.OI["blue"], qk.OI["purple"], qk.OI["orange"]]

x_pos = np.arange(len(labels_a))
bars = ax1.bar(x_pos, vals_a, width=0.56, color=cols_a, edgecolor="#1E293B", linewidth=0.7)
ax1.axhline(0.0, color="#334155", linewidth=0.9)
qk.style_axes(ax1, grid="major")
ax1.set_xticks(x_pos)
ax1.set_xticklabels(labels_a, fontsize=8.8)
ax1.set_ylim(-0.66, 0.42)
ax1.set_ylabel(r"Signed word weight / eigenvalue")
ax1.set_title(r"(a) Third-Order Word Weights & Channel Diagnostics")

for rect, val in zip(bars, vals_a):
    va = "bottom" if val >= 0 else "top"
    dy = 0.015 if val >= 0 else -0.018
    ax1.text(rect.get_x() + rect.get_width() / 2.0, val + dy, f"{val:+.3f}", ha="center", va=va, fontsize=8.8, fontweight="bold", color="#1E293B")

qk.add_clean_lateral_callout(
    ax1,
    xy=(3.72, min_ccp),
    xytext=(2.95, -0.49),
    text=r"$49/50$ logs nonnegative;" + "\n" + r"factorwise CPTP intact",
    color=qk.OI["orange"],
    side="left",
    shrinkB=4.0,
    fontsize=8.6,
    bold=False,
)

# Panel (b): Log-log |Delta R(eps)| vs analytic cubic law, minimax lower bound, and commuting null floor
ax2.loglog(eps, abs_dR, marker="o", linestyle="-", color=qk.OI["blue"], label=r"Observed $|\Delta R(\varepsilon)|$")
ax2.loglog(eps, asym_abs, linestyle="--", color=qk.OI["orange"], label=r"Leading $2d_0\eta\varepsilon^3$")
ax2.loglog(eps, minimax_lb, linestyle="-.", color=qk.OI["green"], label=r"Minimax $d_0\eta\varepsilon^3/2$")
comm_floor = float(diag_rows[3]["value"])
ax2.axhline(comm_floor, linestyle=":", color=qk.OI["slate"], linewidth=1.6, label=r"Commuting ($\leq 5.5\times 10^{-16}$)")

qk.style_axes(ax2, grid="major")
ax2.set_xlim(0.016, 0.62)
ax2.set_ylim(1.0e-17, 1.0e0)
ax2.set_xticks([0.02, 0.05, 0.10, 0.20, 0.50])
ax2.set_xticklabels(["0.02", "0.05", "0.10", "0.20", "0.50"])
ax2.xaxis.set_minor_formatter(NullFormatter())
ax2.set_xlabel(r"Path scaling parameter $\varepsilon$")
ax2.set_ylabel(r"Magnitude $|\Delta R(\varepsilon)|$ / residual")
ax2.set_title(r"(b) Cubic Scaling vs. Commuting Null Floor")
qk.place_panel_top_legend(ax2, ncol=2, fontsize=8.0, title_above=False)

qk.add_clean_lateral_callout(
    ax2,
    xy=(0.022, minimax_lb[-1]),
    xytext=(0.15, 1.5e-11),
    text=r"9+ orders above" + "\n" + r"commuting roundoff",
    color=qk.OI["blue"],
    side="right",
    ha="center",
    shrinkB=6.5,
    fontsize=8.6,
    bold=False,
)

qk.export_figure(
    fig,
    OUT_DIR,
    "fig5",
    overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig5.pdf",
    source_csvs=[LOCAL_CSV, SRC_DIAG],
    preset="ieee_journal",
    dpi=600,
    notes="V2 Fig 5 (NEW) 3rd-order operator differences and channel diagnostics from frozen Tables II-IV",
)
print("Generated 16_J53 fig5 cleanly.")
