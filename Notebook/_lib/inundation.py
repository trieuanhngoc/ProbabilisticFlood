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
from . import calibration
WET_THRESHOLD_M = 0.05
ensemble = SimpleNamespace(BAND_COLOR='#D8AE83')
def draw_figure(hydrograph, metrics, spatial, polygons, boundary, station, destination, dpi=400):
    style = {"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
             "axes.labelsize": 10, "axes.edgecolor": "#77766E", "axes.linewidth": 0.65,
             "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"}
    with plt.rc_context(style):
        figure, axes = plt.subplots(1, 3, figsize=(12.8, 4.8))
        figure.subplots_adjust(left=0.06, right=0.985, top=0.86, bottom=0.22, wspace=0.30)
        a, b, c = axes
        a.plot(hydrograph.datetime_local, hydrograph.ensemble_mean_H_m, color=calibration.FIT_COLOR,
               lw=1.5, ls=(0, (4, 1.7)), zorder=3)
        a.plot(hydrograph.datetime_local, hydrograph.observed_H_gauge_m, color=calibration.OBS_COLOR,
               lw=1, marker="o", ms=1.9, markeredgewidth=0, zorder=4)
        a.set_title("a Event 2010/10/18", loc="left", y=1 / 0.72, pad=9)
        a.set_ylabel("Water level (m)")
        start, end = hydrograph.datetime_local.min(), hydrograph.datetime_local.max()
        a.set_xlim(start, end)
        low = float(hydrograph[["observed_H_gauge_m", "sample_p05_H_m"]].min().min())
        high = float(hydrograph[["observed_H_gauge_m", "sample_p95_H_m"]].max().max())
        a.set_ylim(min(0, low - 0.15), high + 0.32 * (high - low))
        a.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        a.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#D4CEC5", alpha=0.4, lw=0.45)
        a.tick_params(labelsize=9)
        a.text(0.035, 0.96, f"NSE = {metrics['nse']:.3f}    KGE = {metrics['kge_2009']:.3f}\n"
               f"Peak error = {metrics['signed_peak_error_percent']:+.1f}%    RMSE = {metrics['rmse_m']:.2f} m",
               transform=a.transAxes, va="top", fontsize=8.5, linespacing=1.35,
               bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1.8})
        inset = a.inset_axes([0, 1.10, 1, 0.28])
        inset.sharex(a)
        width = (hydrograph.sample_p95_H_m - hydrograph.sample_p05_H_m) * 100
        inset.fill_between(hydrograph.datetime_local, 0, width,
                           facecolor=ensemble.BAND_COLOR, alpha=0.48, linewidth=0)
        inset.plot(hydrograph.datetime_local, width, color=ensemble.BAND_COLOR, lw=0.7)
        inset.set_xlim(start, end)
        inset.set_ylim(0, float(width.max()) * 1.4)
        from matplotlib.ticker import MaxNLocator
        inset.yaxis.set_major_locator(MaxNLocator(nbins=3))
        inset.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        inset.tick_params(axis="x", labelbottom=False, length=2)
        inset.tick_params(axis="y", labelsize=7.5, length=2)
        inset.set_ylabel("UR (cm)", fontsize=8, labelpad=3)
        inset.grid(axis="y", color="#CFC5B8", alpha=0.35, lw=0.35)
        for spine in inset.spines.values():
            spine.set_color("#AFA79B")
            spine.set_linewidth(0.5)

        geometry = {"polygons": polygons, "boundary": boundary}
        wet = spatial.p95_maximum_depth_m.to_numpy() >= WET_THRESHOLD_M
        fields = [(b, "mean_member_maximum_depth_m", "YlGnBu", 5.0, "Maximum depth (m)", "b"),
                  (c, "maximum_depth_interval_width_cm", "YlOrRd", 50.0, "UR (cm)", "c")]
        for axis, field, cmap, upper, label, title in fields:
            axis.add_collection(PolyCollection(polygons, facecolors="#EFEEE9", edgecolors="none", rasterized=True))
            selected_polygons = [polygon for polygon, selected in zip(polygons, wet, strict=True) if selected]
            colors = PolyCollection(selected_polygons, array=spatial.loc[wet, field].to_numpy(),
                                    cmap=cmap, norm=Normalize(vmin=0, vmax=upper), edgecolors="none", rasterized=True, zorder=2)
            axis.add_collection(colors)
            calibration.map_axes(axis, geometry)
            axis.set_title(title, loc="left", pad=9)
            if axis is c:
                axis.set_ylabel("")
            sx, sy = station.easting_m / 1000, station.northing_m / 1000
            axis.scatter(sx, sy, marker="*", s=42, facecolors="white", edgecolors="#343C38", lw=0.6, zorder=7)
            colorbar_axis = axis.inset_axes([0, -0.24, 1, 0.045])
            colorbar = figure.colorbar(colors, cax=colorbar_axis, orientation="horizontal", extend="max")
            colorbar.set_label(label, fontsize=9)
            colorbar.ax.tick_params(labelsize=8)
        # Match the hydrograph's plot height to the two projected map panels.
        apos, bpos = a.get_position(), b.get_position()
        a.set_position([apos.x0, bpos.y0, apos.width, bpos.height * 0.72])
        handles = [Line2D([], [], color=calibration.OBS_COLOR, marker="o", ms=2.5, lw=1, label="Observation"),
                   Line2D([], [], color=calibration.FIT_COLOR, lw=1.5, ls=(0, (4, 1.7)), label="100-member mean")]
        a.legend(handles=handles, loc="lower right", frameon=False, fontsize=8.2,
                 handlelength=2.1, borderaxespad=0.65, labelspacing=0.4)
        figure.savefig(destination, dpi=dpi, bbox_inches="tight", pad_inches=0.06,
                       **({'pil_kwargs': {'quality': 95, 'subsampling': 0}} if Path(destination).suffix.lower() == '.jpg' else {}))
        plt.close(figure)
