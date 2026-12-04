from pathlib import Path
import math
import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator
from pyproj import Geod
STATIONS = ['CA-YenThuong', 'CA-SonDiem', 'CA-HoaDuyet']
NAMES = {'CA-YenThuong': 'Yen Thuong', 'CA-SonDiem': 'Son Diem', 'CA-HoaDuyet': 'Hoa Duyet'}
FILL = {'CA-YenThuong': '#D1E4F0', 'CA-SonDiem': '#F3D7B4', 'CA-HoaDuyet': '#D4E4C6'}
EDGE = {'CA-YenThuong': '#397D9E', 'CA-SonDiem': '#B16A24', 'CA-HoaDuyet': '#5C8E4D'}
EXTENT = (103.1, 106.22, 17.72, 20.7)
RIVER_COLOR = '#176BA0'

def draw_figure(root, destination):
    folder = Path(root) / "Results/FigureData/watersheds"
    basins = gpd.read_file(folder / "basins.geojson").set_index("station_id")
    static = pd.read_csv(folder / "stations.csv").set_index("station_id")
    countries = gpd.read_file(folder / "countries.geojson")
    river_frames = [gpd.read_file(folder / (station + "_rivers.geojson")) for station in STATIONS]
    geod = Geod(ellps="WGS84")
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.labelsize": 10.5, "axes.titlesize": 12,
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    }):
        figure, ax = plt.subplots(figsize=(7.0, 7.2))
        ax.set_facecolor("#EDF4F7")
        countries.plot(ax=ax, color="#F7F6F2", edgecolor="#C5CBC9", linewidth=0.6, zorder=0)
        vietnam = countries[countries.ADMIN.eq("Vietnam")].geometry.union_all()
        laos = countries[countries.ADMIN.eq("Laos")].geometry.union_all()
        shared_border = vietnam.boundary.intersection(laos.boundary)

        for station in STATIONS:
            gpd.GeoSeries([basins.loc[station].geometry], crs=4326).plot(
                ax=ax, color=FILL[station], edgecolor=EDGE[station], linewidth=1.05, zorder=2,
            )
        if not shared_border.is_empty:
            gpd.GeoSeries([shared_border], crs=4326).plot(
                ax=ax, color="#858B8B", linewidth=0.8, linestyle=(0, (4, 3)), zorder=3,
            )
        for rivers in river_frames:
            widths = 0.30 + 0.18 * pd.to_numeric(rivers.sorder).to_numpy()
            rivers.plot(ax=ax, color="white", linewidth=widths + 0.5, alpha=0.75, zorder=4)
            rivers.plot(ax=ax, color=RIVER_COLOR, linewidth=widths, zorder=5)

        label_offsets = {
            "CA-YenThuong": ((18, 14), "left", "bottom"),
            "CA-SonDiem": ((-21, 0), "right", "center"),
            "CA-HoaDuyet": ((18, -13), "left", "top"),
        }
        for station in STATIONS:
            row = static.loc[station]
            xy = (float(row.longitude), float(row.latitude))
            ax.scatter(*xy, s=43, color="#202A31", edgecolor="white", linewidth=1.0, zorder=8)
            offset, ha, va = label_offsets[station]
            ax.annotate(
                NAMES[station], xy, xytext=offset, textcoords="offset points",
                fontsize=10.5, fontweight="medium", ha=ha, va=va, zorder=9,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.94, "pad": 1.7},
                arrowprops={"arrowstyle": "-", "color": "#46515A", "lw": 0.65,
                            "shrinkA": 2, "shrinkB": 5},
            )

        handles = [Patch(facecolor=FILL[station], edgecolor=EDGE[station],
                         label=f"{NAMES[station]} watershed") for station in STATIONS]
        handles.extend([
            Line2D([], [], color=RIVER_COLOR, linewidth=1.0, label="River network"),
            Line2D([], [], marker="o", color="#202A31", markeredgecolor="white",
                   linestyle="none", markersize=6, label="Streamflow station"),
            Line2D([], [], color="#858B8B", linestyle=(0, (4, 3)), linewidth=0.8,
                   label="National boundary"),
        ])
        ax.legend(handles=handles, loc="upper right", fontsize=9.1, framealpha=0.97,
                  edgecolor="#D7DDDD", borderpad=0.75, labelspacing=0.55,
                  handlelength=2.0, handletextpad=0.6)
        ax.annotate(
            "N", xy=(0.055, 0.945), xytext=(0.055, 0.86),
            xycoords="axes fraction", textcoords="axes fraction",
            ha="center", va="center", fontsize=11, fontweight="bold", zorder=10,
            arrowprops={"arrowstyle": "-|>", "color": "#202A31", "lw": 1.1},
        )
        # Geodesic bar, with equal 25 km divisions at the map's southern latitude.
        scale = [geod.fwd(103.27, 17.93, 90, length)[:2] for length in (0, 25_000, 50_000)]
        for index in range(2):
            ax.plot([scale[index][0], scale[index + 1][0]], [scale[index][1], scale[index + 1][1]],
                    color="#25313A", linewidth=2.5 if index == 0 else 1.3, zorder=8)
        for x, y in scale:
            ax.plot([x, x], [y - 0.016, y + 0.016], color="#25313A", lw=0.9, zorder=8)
        ax.text((scale[0][0] + scale[-1][0]) / 2, 18.0, "50 km", ha="center", fontsize=9.5)

        west, east, south, north = EXTENT
        ax.set_xlim(west, east)
        ax.set_ylim(south, north)
        ax.set_aspect(1 / math.cos(math.radians((south + north) / 2)))
        ax.set_axisbelow(True)
        ax.grid(color="#D5DCDF", linewidth=0.5, alpha=0.65)
        ax.xaxis.set_major_locator(MultipleLocator(0.5))
        ax.yaxis.set_major_locator(MultipleLocator(0.5))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}°E"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}°N"))
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        for spine in ax.spines.values():
            spine.set_color("#8E999E")
            spine.set_linewidth(0.7)
        figure.subplots_adjust(left=0.12, right=0.975, bottom=0.10, top=0.985)
        figure.savefig(destination, dpi=600, facecolor="white", bbox_inches="tight", pad_inches=.035)
        plt.close(figure)
