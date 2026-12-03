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
SIZES = [5, 10, *range(20, 101, 10)]
STATIONS = [("CA-YenThuong", "Yen Thuong"), ("CA-SonDiem", "Son Diem"), ("CA-HoaDuyet", "Hoa Duyet")]
TEXT = "#393632"

def draw_figure(history, data, destination, mark_selected=False):
    selected = data.loc[data.event.eq("E009_20101018")]
    selected_epoch = int(history.loc[history.validation_nll_standardized_log_runoff.idxmin(), "epoch"])
    style = {
        "font.family": "Arial", "font.sans-serif": ["Arial"], "font.size": 11,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "axes.titlesize": 12, "axes.labelsize": 12,
        "xtick.labelsize": 10, "ytick.labelsize": 10,
        "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT,
        "ytick.color": TEXT, "axes.edgecolor": "#9B938A", "axes.linewidth": .7,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    }
    with plt.rc_context(style):
        figure, (a, b) = plt.subplots(1, 2, figsize=(8, 3.8))
        figure.subplots_adjust(left=.095, right=.98, top=.865, bottom=.20, wspace=.39)
        training = history.training_nll_standardized_log_runoff.to_numpy(float)
        validation = history.validation_nll_standardized_log_runoff.to_numpy(float)
        epochs = history.epoch.to_numpy(int)
        a.plot(epochs, training, color="#48413B", marker="o", ms=2.6, lw=1.4, label="Training")
        a.plot(epochs, validation, color="#BC6044", marker="s", ms=2.6, lw=1.4, label="Validation")
        if mark_selected:
            a.axvline(selected_epoch, color="#A89D90", lw=.8, ls=":", zorder=1)
        a.legend(loc="best", frameon=True, facecolor="white", edgecolor="none",
                 framealpha=.94, fontsize=10)
        a.set_xlabel("Epoch")
        a.set_ylabel("Negative log-likelihood")
        a.set_title("a  Training and validation", loc="left", pad=10)
        a.set_xticks([1, 10, 20, 30])
        a.set_xlim(.5, 30.7)
        low, high = min(training.min(), validation.min()), max(training.max(), validation.max())
        span = max(float(high - low), .001)
        a.set_ylim(low - .11 * span, high + .15 * span)
        colors = ["#BC6044", "#5A8A80", "#527B98"]
        maximum = 0.
        plotted = []
        for (station, name), color in zip(STATIONS, colors, strict=True):
            group = selected.loc[selected.station.eq(station)].sort_values("ensemble_size")
            np.testing.assert_array_equal(group.ensemble_size, SIZES)
            average = group.width90_mean_m3_s.to_numpy(float)
            b.plot(group.ensemble_size.to_numpy(int), average, color=color, lw=1.8, label=name)
            maximum = max(maximum, float(average.max()))
            plotted.extend(group[["event", "station", "station_name", "ensemble_size",
                                  "native_n", "width90_mean_m3_s"]].to_dict("records"))
        b.set_title("b  Forecast uncertainty", loc="left", pad=10)
        b.set_xlabel("Ensemble size")
        b.set_ylabel("UR (m$^3$ s$^{-1}$)")
        b.set_xticks([5, 20, 40, 60, 80, 100])
        b.set_xlim(2, 103)
        b.set_ylim(0, maximum * 1.12)
        b.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))
        b.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none",
                 framealpha=.94, fontsize=10, handlelength=2.0)
        for axis in (a, b):
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", color="#D7D1C8", alpha=.35, lw=.5)
            axis.set_axisbelow(True)
            axis.tick_params(length=3.1, width=.7)
        if len(b.lines) != 3 or b.collections:
            raise RuntimeError("Panel b must contain exactly three unshaded station lines.")
        figure.savefig(destination, dpi=400, bbox_inches="tight", pad_inches=.06,
                       pil_kwargs={"quality": 95, "subsampling": 0})
        plt.close(figure)
