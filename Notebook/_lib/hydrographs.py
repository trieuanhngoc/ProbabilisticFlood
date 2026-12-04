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
STATIONS = ['CA-YenThuong', 'CA-SonDiem', 'CA-HoaDuyet']
PLOT_EVENTS = ('E009_20101018',)
SPINUP_HOURS = 72
reader = SimpleNamespace(STYLE={'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.labelsize': 9.5, 'axes.titlesize': 10, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'text.color': '#34312E', 'axes.labelcolor': '#34312E', 'axes.edgecolor': '#867D73', 'axes.linewidth': 0.6, 'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white'}, NAMES={'CA-YenThuong': 'Yen Thuong', 'CA-SonDiem': 'Son Diem', 'CA-HoaDuyet': 'Hoa Duyet'}, BAND_COLOR='#E5BFA9', FORECAST_COLOR='#BD633F', OBS_COLOR='#3C3935')
def retained_bounds(event: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Use days 4-10 of the cataloged event, not its peak-date label."""
    start, end = event_bounds(event)
    if end - start != pd.Timedelta(10, unit="D"):
        raise ValueError("Expected a ten-day event before removing its first 72 hours.")
    return start + pd.Timedelta(SPINUP_HOURS, unit="h"), end

def draw_figure(path: Path, frame: pd.DataFrame, metrics: pd.DataFrame,
                events: list[dict], dpi: int = 600) -> Path:
    """Show E009 only, with one station per panel and sampled bands."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(reader.STYLE):
        figure, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), sharex="row", squeeze=False)
        figure.subplots_adjust(left=0.077, right=0.985, bottom=0.14, top=0.82, wspace=0.20)
        for row, event_id in enumerate(PLOT_EVENTS):
            event = next(item for item in events if item["event_id"] == event_id)
            start, end = retained_bounds(event)
            grid = pd.date_range(start + pd.Timedelta(1, unit="h"), end, freq="3h", inclusive="left")
            for column, station in enumerate(STATIONS):
                axis = axes[row, column]
                source = frame.loc[frame.event.eq(event_id) & frame.station.eq(station)
                                   & frame.lead_hours.eq(3) & frame.in_test_event].copy()
                if source.valid_datetime_local.duplicated().any() or not source.valid_datetime_local.isin(grid).all():
                    raise ValueError("Hydrograph valid times must be unique and follow the prepared three-hour grid.")
                data = source.set_index("valid_datetime_local").reindex(grid)
                axis.fill_between(grid, data.p05_m3_s.to_numpy(float), data.p95_m3_s.to_numpy(float),
                                  facecolor=reader.BAND_COLOR, alpha=0.45, edgecolor="none", zorder=1)
                axis.plot(grid, data.ensemble_mean_m3_s, color=reader.FORECAST_COLOR,
                          lw=1.3, linestyle=(0, (4.2, 1.5)), zorder=3)
                observed = data.observed_m3_s.where(data.native_observation.eq(True))
                axis.plot(grid, observed, color=reader.OBS_COLOR, lw=0.9, marker="o",
                          ms=2, markeredgewidth=0, zorder=4)
                score = metrics.loc[metrics.event.eq(event_id) & metrics.station.eq(station)].iloc[0]
                axis.text(0.035, 0.965,
                          f"NSE = {score.nse:.3f}   KGE = {score.kge_2009:.3f}\n"
                          f"RMSE = {score.rmse_m3_s:.1f} m³ s⁻¹   "
                          f"Peak error = {score.signed_peak_error_percent:+.1f}%",
                          transform=axis.transAxes, ha="left", va="top", fontsize=8.3,
                          linespacing=1.35, zorder=7,
                          bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.91, "pad": 2.6})
                axis.set_title(f"{chr(ord('a') + row * 3 + column)}  {reader.NAMES[station]}",
                               loc="left", pad=7, fontweight="medium")
                axis.set_xlim(start, end)
                axis.xaxis.set_major_locator(mdates.DayLocator(interval=2))
                axis.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
                axis.grid(axis="y", color="#C7BFB5", lw=0.45, alpha=0.22)
                axis.spines[["top", "right"]].set_visible(False)
                axis.tick_params(axis="x", labelbottom=True)
                if column == 0:
                    axis.set_ylabel("Streamflow (m³ s⁻¹)")
        for column, station in enumerate(STATIONS):
            displayed = frame.loc[frame.event.isin(PLOT_EVENTS) & frame.station.eq(station)
                                  & frame.lead_hours.eq(3) & frame.in_test_event]
            maximum = float(np.nanmax(displayed[["p95_m3_s", "ensemble_mean_m3_s", "observed_m3_s"]].to_numpy(float)))
            # Reserve a shallow header for the two-line northwest score box.
            # Cropping to day 4 moves some flood peaks underneath that box.
            axes[0, column].set_ylim(0, maximum * 1.28)
        handles = [Line2D([], [], color=reader.OBS_COLOR, marker="o", ms=3, lw=1, label="Observation"),
                   Line2D([], [], color=reader.FORECAST_COLOR, linestyle=(0, (4.2, 1.5)),
                          lw=1.3, label="100-member mean"),
                   Patch(facecolor=reader.BAND_COLOR, alpha=0.45, edgecolor="none", label="90% prediction interval")]
        figure.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.985, 0.993),
                      ncol=3, frameon=False, fontsize=8.5, columnspacing=1.9, handlelength=2.4)
        figure.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.055)
        plt.close(figure)
    return path


def event_bounds(event: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    return (pd.Timestamp(event.get("start_local", event.get("event_start_local"))),
            pd.Timestamp(event.get("end_local", event.get("event_end_local_exclusive"))))
