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
REGION_COLORS = ('#155E9B', '#7255A3', '#B84C85', '#91C4E8', '#BAADD1', '#E2B2C5')
REGION_LABELS = ('River 1', 'River 2', 'River 3', 'Land 1', 'Land 2', 'Land 3')
FIT_COLOR = '#BC6248'
OBS_COLOR = '#393D3B'
HYDROGRAPH_EVENTS = ('E023_20201030', 'E033_20250930')
def map_axes(axis, data):
    xy = np.concatenate(data["polygons"])
    axis.add_collection(LineCollection(data["boundary"], colors="#66655F", linewidths=0.4, zorder=3))
    axis.set_xlim(xy[:, 0].min() - 1.5, xy[:, 0].max() + 1.5)
    axis.set_ylim(xy[:, 1].min() - 1.5, xy[:, 1].max() + 1.5)
    axis.set_aspect("equal")
    axis.set_anchor("N")
    axis.set_xlabel("Easting (km), UTM 48N", fontsize=9)
    axis.set_ylabel("Northing (km)", fontsize=9)
    axis.tick_params(labelsize=8.5)
    axis.grid(color="#C9C8C1", linewidth=0.35, alpha=0.3)
    axis.set_axisbelow(True)

def draw_figure(data, destination, dpi=400):
    style = {"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
             "axes.labelsize": 10, "axes.edgecolor": "#77766E", "axes.linewidth": 0.65,
             "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"}
    with plt.rc_context(style):
        figure = plt.figure(figsize=(12.8, 7.1))
        grid = figure.add_gridspec(2, 6, height_ratios=[1.6, 1.0],
                                  left=0.07, right=0.975, bottom=0.08, top=0.95,
                                  hspace=0.50, wspace=0.85)
        a = figure.add_subplot(grid[0, :2])
        b = figure.add_subplot(grid[0, 2:4])
        c = figure.add_subplot(grid[0, 4:])
        d = figure.add_subplot(grid[1, :3])
        e = figure.add_subplot(grid[1, 3:], sharey=d)
        b_factor = figure.add_axes(b.get_position())
        regions = data["calibrated"].reg_IDX.to_numpy(int)
        a.add_collection(PolyCollection(data["polygons"], facecolors=[REGION_COLORS[r - 1] for r in regions],
                                        edgecolors="none", rasterized=True))
        map_axes(a, data)
        sx, sy = data["station"].easting_m / 1000, data["station"].northing_m / 1000
        a.scatter(sx, sy, marker="*", s=80, facecolors="#F6D66E", edgecolors="#202A28", linewidths=0.8, zorder=8)
        a.annotate("Cho Trang", (sx, sy), xytext=(11, -17), textcoords="offset points", fontsize=10,
                   zorder=9, arrowprops={"arrowstyle": "-", "color": "#30352F", "lw": 0.65},
                   bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.0})
        a.set_title("a", loc="left", pad=9)
        handles = [Patch(facecolor=color, label=label) for color, label in zip(REGION_COLORS, REGION_LABELS, strict=True)]
        a.legend(handles=[handles[i] for i in [0, 3, 1, 4, 2, 5]], ncol=3,
                 loc="upper center", bbox_to_anchor=(0.5, -0.20), frameon=False, fontsize=8,
                 handlelength=1.15, columnspacing=0.9, labelspacing=0.35)

        p = data["parameters"]
        bed_kind = data.get('bed_parameter_name', 'River bathymetry factor')
        for axis, kind in ((b, "Manning n"), (b_factor, bed_kind)):
            parameters = p.loc[p.parameter_name.eq(kind)].reset_index(drop=True)
            x = np.arange(len(parameters))
            for index in x:
                axis.plot([index, index], [parameters.default.iloc[index], parameters.calibrated.iloc[index]],
                          color="#ADAAA3", lw=1.1, zorder=1)
            axis.scatter(x, parameters.default, s=32, facecolors="white", edgecolors="#696C68",
                         linewidths=0.9, zorder=3, label="Default")
            axis.scatter(x, parameters.calibrated, s=33, color=FIT_COLOR, edgecolors="white",
                         linewidths=0.45, zorder=4, label="Calibrated")
            for index, value in enumerate(parameters.calibrated):
                # Place each label beyond the fitted endpoint, opposite the
                # default point and connector, without entering adjacent columns.
                above = value >= parameters.default.iloc[index]
                offset_label = kind == 'River bed offset (m)'
                axis.annotate(f"{value:.4f}" if kind == "Manning n" else f"{value:.3f}",
                              (index, value), xytext=(8, 0) if offset_label else (0, 7 if above else -7), textcoords="offset points",
                              ha='left' if offset_label else 'center',
                              va='center' if offset_label else ('bottom' if above else 'top'), fontsize=8,
                              color=FIT_COLOR, zorder=5)
            labels = [value.split("_")[-1] for value in parameters.parameter]
            axis.set_xticks(x, labels)
            axis.set_xlim(-0.55, len(parameters) - 0.45)
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", color="#D8D4CE", alpha=0.4, lw=0.45)
            axis.tick_params(labelsize=8.5)
        b.set_ylim(0.047, 0.068)
        b.set_yticks([0.050, 0.055, 0.060, 0.065])
        if bed_kind == 'River bed offset (m)':
            b.set_ylim(-.025, .14)
            b.set_yticks([.015, .04, .065, .09])
        b.set_ylabel("Manning $n$\n(s m$^{-1/3}$)", fontsize=9)
        b.set_title("b", loc="left", pad=9)
        b.legend(loc="upper right", frameon=False, fontsize=8, ncol=2, columnspacing=0.8,
                 handletextpad=0.35, borderaxespad=0.1)
        b_factor.set_ylim(0.90, 1.10)
        b_factor.set_yticks([0.90, 1.00, 1.10])
        b_factor.set_ylabel("Bathymetry\nfactor (-)", fontsize=9)
        if bed_kind == 'River bed offset (m)':
            b_factor.set_ylim(-7, 7)
            b_factor.set_yticks([-5, 0, 5])
            b_factor.set_ylabel('River bed\noffset (m)', fontsize=9)

        c.add_collection(PolyCollection(data["polygons"], facecolors="#F0EFEB", edgecolors="none", rasterized=True))
        river = data["calibrated"].river_zone.eq(2).to_numpy()
        bed_limit = data.get('bed_color_limit_m', .5)
        norm = TwoSlopeNorm(vmin=-bed_limit, vcenter=0, vmax=bed_limit)
        changed = PolyCollection([polygon for polygon, selected in zip(data["polygons"], river, strict=True) if selected],
                                 array=data["delta"][river], cmap="RdBu_r", norm=norm,
                                 edgecolors="none", rasterized=True, zorder=2)
        c.add_collection(changed)
        map_axes(c, data)
        c.set_ylabel("")
        c.set_title("c", loc="left", pad=9)
        colorbar_axis = c.inset_axes([0, -0.25, 1, 0.045])
        colorbar = figure.colorbar(changed, cax=colorbar_axis, orientation="horizontal", extend="both")
        colorbar.set_label("Calibrated − default elevation (m)", fontsize=8.7)
        colorbar.set_ticks(np.linspace(-bed_limit, bed_limit, 5))
        colorbar.ax.tick_params(labelsize=8)
        # Split panel b into two stacked physical-value plots. Keep their
        # combined envelope aligned with the active map rectangles.
        parameter_position, map_position = b.get_position(), a.get_position()
        b.set_position([parameter_position.x0, map_position.y0 + map_position.height * 0.48,
                        parameter_position.width, map_position.height * 0.52])
        b_factor.set_position([parameter_position.x0, map_position.y0,
                               parameter_position.width, map_position.height * 0.29])

        for axis, event, letter in zip([d, e], HYDROGRAPH_EVENTS, ["d", "e"], strict=True):
            run = data["runs"][event]
            frame, metrics = run["plotted"], run["metrics"]
            axis.plot(frame.datetime_local, frame.observed_H_gauge_m, color=OBS_COLOR, lw=1.0,
                      marker="o", markersize=2.0, markeredgewidth=0, label="Observation", zorder=4)
            axis.plot(frame.datetime_local, frame.simulated_H_gauge_m, color=FIT_COLOR,
                      lw=1.6, ls=(0, (4, 1.7)), label="Calibrated", zorder=3)
            axis.text(0.018, 0.95, f"NSE = {metrics['nse']:.3f}    KGE = {metrics['kge_2009']:.3f}\n"
                      f"Peak error = {metrics['signed_peak_error_percent']:+.1f}%    RMSE = {metrics['rmse_m']:.2f} m",
                      transform=axis.transAxes, va="top", fontsize=10, linespacing=1.45,
                      bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 2.5})
            axis.set_title(f"{letter} Event {pd.Timestamp(event.split('_')[1]).strftime('%Y/%m/%d')}",
                           loc="left", pad=8)
            axis.set_ylabel("Water level (m)")
            axis.set_xlim(frame.datetime_local.min(), frame.datetime_local.max())
            low = float(frame[["observed_H_gauge_m", "simulated_H_gauge_m"]].min().min())
            high = float(frame[["observed_H_gauge_m", "simulated_H_gauge_m"]].max().max())
            axis.set_ylim(min(0, low - 0.1), high * 1.35)
            axis.xaxis.set_major_locator(mdates.DayLocator(interval=1))
            axis.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", color="#D4CEC5", alpha=0.4, lw=0.45)
        d.legend(loc="lower right", bbox_to_anchor=(1, 1.02), ncol=2, frameon=False, fontsize=9.2)
        figure.savefig(destination, dpi=dpi, bbox_inches="tight", pad_inches=0.06,
                       **({'pil_kwargs': {'quality': 95, 'subsampling': 0}} if Path(destination).suffix.lower() == '.jpg' else {}))
        plt.close(figure)
