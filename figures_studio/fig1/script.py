"""Generate V2 Fig 1: Matched second-level control histories (fixes boundary-kick x-axis collision)."""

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
SRC_CSV = PAPER_DIR / "experiments" / "matched_paths.csv"
OUT_DIR = Path(__file__).resolve().parent
LOCAL_CSV = OUT_DIR / "plot_data.csv"
shutil.copy2(SRC_CSV, LOCAL_CSV)

rows = list(csv.DictReader(LOCAL_CSV.open("r", encoding="utf-8")))
t = np.array([float(r["t"]) for r in rows])
cp = np.array([float(r["c_plus"]) for r in rows])
cm = np.array([float(r["c_minus"]) for r in rows])

preset = qk.apply_style("ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.8)
fig, ax = plt.subplots(figsize=(preset["width_1col"] * 1.18, 3.15), constrained_layout=True)

ax.axhline(0.0, color="#94A3B8", linewidth=0.9, zorder=1)
# Show boundary unitary kicks at t=0 and t=1 as dotted vertical segments cleanly
ax.plot([0.0, 0.0], [0.0, cp[0]], linestyle=":", linewidth=1.2, color=qk.OI["blue"], alpha=0.8)
ax.plot([1.0, 1.0], [cp[-1], 0.0], linestyle=":", linewidth=1.2, color=qk.OI["blue"], alpha=0.8)
ax.plot([0.0, 0.0], [0.0, cm[0]], linestyle=":", linewidth=1.2, color=qk.OI["orange"], alpha=0.8)
ax.plot([1.0, 1.0], [cm[-1], 0.0], linestyle=":", linewidth=1.2, color=qk.OI["orange"], alpha=0.8)

ax.plot(t, cp, color=qk.OI["blue"], linestyle="-", linewidth=2.0, label=r"$c_+(t)$ ($d = +d_0$, positive covariance)")
ax.plot(t, cm, color=qk.OI["orange"], linestyle="--", linewidth=2.0, label=r"$c_-(t)$ ($d = -d_0$, negative covariance)")
ax.scatter([0.0, 0.5, 1.0], [cp[0], cp[100], cp[-1]], color=qk.OI["blue"], s=34, zorder=5)
ax.scatter([0.0, 0.5, 1.0], [cm[0], cm[100], cm[-1]], color=qk.OI["orange"], marker="s", s=34, zorder=5)

qk.style_axes(ax, grid="major")
ax.set_xlim(-0.07, 1.07)
ax.set_ylim(-1.48, 1.38)
ax.set_xticks([0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0])
ax.set_xlabel(r"Physical-time coordinate $t \in [0, 1]$")
ax.set_ylabel(r"Cumulative control $c_s(t)$")
ax.set_title(r"Matched Second-Level Histories ($q=0,\; M=1/4,\; d=\pm d_0$)")
qk.place_top_legend(fig, ncol=1, y=1.01, fontsize=8.6)

# Clean straight callouts placed strictly in empty whitespace (clear of c_+(t) and axis spines)
qk.add_clean_lateral_callout(
    ax,
    xy=(0.0, cp[0]),
    xytext=(0.48, -1.06),
    text=r"Instantaneous boundary kick" + "\n" + r"$v_{1,s} = (0, c_{0,s})$ at $t=0$",
    color=qk.OI["blue"],
    side="right",
    ha="center",
    shrinkB=6.0,
    fontsize=8.6,
    bold=False,
)
qk.add_clean_lateral_callout(
    ax,
    xy=(0.5, 0.75),
    xytext=(0.24, 1.08),
    text=r"Symmetric tent peak" + "\n" + r"$c_m = 3/4$ at $t = 1/2$",
    color=qk.OI["slate"],
    side="left",
    ha="center",
    shrinkB=6.0,
    fontsize=8.6,
    bold=False,
)

qk.export_figure(
    fig,
    OUT_DIR,
    "fig1",
    overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig1.pdf",
    source_csvs=[LOCAL_CSV],
    preset="ieee_journal",
    dpi=600,
    notes="V2 Fig 1 matched cumulative controls (fixes boundary-kick label collision with x-axis)",
)
print("Generated 16_J53 fig1 cleanly.")
