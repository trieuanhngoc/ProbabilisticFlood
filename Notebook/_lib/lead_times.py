from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.collections import PolyCollection, LineCollection
from matplotlib.colors import Normalize, TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory
STATIONS = ('CA-YenThuong', 'CA-SonDiem', 'CA-HoaDuyet')
PLOT_EVENTS = ('E009_20101018',)
LEADS = (3, 6, 9, 12, 15, 18)
METRICS = ('nse', 'kge_2009', 'signed_peak_error_percent', 'rmse_m3_s')
METRIC_LABELS = ('NSE (-)', 'KGE (-)', 'Peak error (%)', 'RMSE (m³ s⁻¹)')
AXIS_LIMITS = ((-2, 1), (0, 1), (0, 150), (0, 1500))
AXIS_TICKS = ((-2, -1, 0, 1), (0, 0.25, 0.5, 0.75, 1), (0, 50, 100, 150), (0, 500, 1000, 1500))
BOX_FACE_COLOR = '#8EA5B6'
BOX_EDGE_COLOR = '#5F7584'
reader = SimpleNamespace(NAMES={'CA-YenThuong': 'Yen Thuong', 'CA-SonDiem': 'Son Diem', 'CA-HoaDuyet': 'Hoa Duyet'})
def draw_figure(path, summary, dpi=400):
    lookup = {(r["event"], r["station"], r["lead_hours"], r["metric"]): r for r in summary["records"]}
    style = {"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
             "axes.labelsize": 11, "xtick.labelsize": 8.5, "ytick.labelsize": 9,
             "axes.edgecolor": "#746E67", "axes.linewidth": 0.7,
             "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"}
    with plt.rc_context(style):
        fig, axes = plt.subplots(4, 3, figsize=(12.8, 8.6), sharey="row")
        fig.subplots_adjust(left=0.077, right=0.99, top=0.90, bottom=0.075, hspace=0.47, wspace=0.13)
        ticks = np.arange(1, 7)
        for row, (metric, label) in enumerate(zip(METRICS, METRIC_LABELS, strict=True)):
            for col, station in enumerate(STATIONS):
                ax = axes[row, col]
                for event in PLOT_EVENTS:
                    stats = []
                    for lead in LEADS:
                        record = lookup[event, station, lead, metric]
                        stats.append({"med": record["median"], "q1": record["q1"], "q3": record["q3"],
                                      "whislo": record["whisker_low"], "whishi": record["whisker_high"],
                                      "fliers": record["outliers"]})
                    color = BOX_EDGE_COLOR
                    ax.bxp(stats, positions=np.arange(1, 7), widths=0.55,
                           patch_artist=True, manage_ticks=False, showfliers=True,
                           boxprops={"facecolor": BOX_FACE_COLOR, "edgecolor": color, "linewidth": 0.8, "alpha": 0.78},
                           whiskerprops={"color": color, "linewidth": 0.85},
                           capprops={"color": color, "linewidth": 0.85},
                           medianprops={"color": "#35342F", "linewidth": 1.0},
                           flierprops={"marker": ".", "markersize": 2.2, "markeredgewidth": 0,
                                       "markerfacecolor": color, "alpha": 0.5})
                ax.axhline(0 if metric == "signed_peak_error_percent" else 1 if row < 2 else 0,
                           color="#A9A29A", lw=0.6, alpha=0.65, zorder=0)
                ax.set_xlim(0.3, 6.7)
                ax.set_ylim(*AXIS_LIMITS[row])
                ax.set_yticks(AXIS_TICKS[row])
                ax.set_xticks(ticks, [str(lead) for lead in LEADS])
                ax.tick_params(axis="x", length=2.5, pad=3)
                ax.grid(axis="y", color="#D7D2CB", linewidth=0.45, alpha=0.48)
                ax.set_axisbelow(True)
                ax.spines[["right", "top"]].set_visible(False)
                ax.set_title(f"{chr(97 + row * 3 + col)}  {reader.NAMES[station]}", loc="left", pad=7)
                if col == 0:
                    ax.set_ylabel(label)
        fig.text(0.54, 0.02, "Forecast lead time (h)", ha="center", fontsize=11)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.07)
        plt.close(fig)
