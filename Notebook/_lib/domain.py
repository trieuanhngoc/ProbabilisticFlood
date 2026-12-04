from __future__ import annotations

import argparse

from pathlib import Path

import geopandas as gpd

import matplotlib.pyplot as plt

from matplotlib.collections import LineCollection, PolyCollection

from matplotlib.colors import BoundaryNorm, ListedColormap

from matplotlib.patches import Patch, Rectangle

from matplotlib.ticker import FuncFormatter

import numpy as np

import pandas as pd

from pyproj import CRS, Transformer

import rasterio

from rasterio.features import geometry_mask

from rasterio.mask import mask as raster_mask

from shapely.geometry import LineString, Point, mapping

from shapely.ops import nearest_points, polygonize, transform as transform_geometry

MESH_CRS = CRS.from_epsg(32648)

WGS84 = CRS.from_epsg(4326)

DISPLAY_INTERNAL_STATIONS = ("Cho Trang",)

def select_display_stations(stations: pd.DataFrame) -> pd.DataFrame:
    """Limit paper-map markers without changing the available station dataset."""
    selected = stations.loc[
        stations["station_name_english"].isin(DISPLAY_INTERNAL_STATIONS)
    ].copy()
    if sorted(selected["station_name_english"].tolist()) != sorted(
        DISPLAY_INTERNAL_STATIONS
    ):
        raise ValueError("The paper map requires exactly one Cho Trang station record.")
    return selected

def read_ascii_mesh(path: Path) -> dict[str, object]:
    """Read the triangular ASCII mesh format used by the Step 4 and Step 5 files."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    header = lines[0].split(maxsplit=1)
    n_nodes = int(header[0])
    projection_wkt = header[1] if len(header) > 1 else ""

    node_ids = np.empty(n_nodes, dtype=np.int64)
    xyz = np.empty((n_nodes, 3), dtype=np.float64)
    node_codes = np.empty(n_nodes, dtype=np.int64)
    for row, line in enumerate(lines[1 : 1 + n_nodes]):
        values = line.split()
        node_ids[row] = int(values[0])
        xyz[row] = [float(values[1]), float(values[2]), float(values[3])]
        node_codes[row] = int(values[4])

    element_header_index = 1 + n_nodes
    element_header = lines[element_header_index].split()
    n_elements, nodes_per_element, element_type = map(int, element_header[:3])
    if nodes_per_element != 3:
        raise ValueError("The final mesh must contain three-node triangles")

    element_ids = np.empty(n_elements, dtype=np.int64)
    element_node_ids = np.empty((n_elements, 3), dtype=np.int64)
    for row, line in enumerate(
        lines[element_header_index + 1 : element_header_index + 1 + n_elements]
    ):
        values = line.split()
        element_ids[row] = int(values[0])
        element_node_ids[row] = [int(value) for value in values[1:4]]

    if not np.array_equal(node_ids, np.arange(1, n_nodes + 1)):
        raise ValueError("Mesh node IDs must be sequential and 1-based")
    if not np.array_equal(element_ids, np.arange(1, n_elements + 1)):
        raise ValueError("Mesh element IDs must be sequential and 1-based")

    id_to_index = {int(node_id): index for index, node_id in enumerate(node_ids)}
    triangles = np.asarray(
        [
            [id_to_index[int(node_id)] for node_id in element]
            for element in element_node_ids
        ],
        dtype=np.int64,
    )
    return {
        "xyz": xyz,
        "node_codes": node_codes,
        "triangles": triangles,
        "element_type": element_type,
        "projection_wkt": projection_wkt,
    }

def unique_edges_with_counts(triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    edges = np.sort(
        np.vstack(
            (
                triangles[:, [0, 1]],
                triangles[:, [1, 2]],
                triangles[:, [2, 0]],
            )
        ),
        axis=1,
    )
    return np.unique(edges, axis=0, return_counts=True)

def mesh_domain(xy: np.ndarray, boundary_edges: np.ndarray):
    polygons = list(polygonize(LineString(xy[edge]) for edge in boundary_edges))
    if len(polygons) != 1:
        raise ValueError(
            f"Expected one filled Step 5 domain with no holes, found {len(polygons)} polygons"
        )
    domain = polygons[0]
    if len(domain.interiors) != 0:
        raise ValueError("The final conditioned mesh still contains an interior hole")
    return domain

def element_zones(
    cell_path: Path,
    mapping_path: Path,
    n_elements: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Map the conditioning zone table onto final Step 5 element order."""
    cells = pd.read_csv(cell_path)
    if "river_zone" not in cells:
        raise ValueError(f"Missing river_zone in {cell_path}")

    id_candidates = (
        "new_step5_element_id",
        "step5_element_id",
        "element_id",
    )
    id_column = next((name for name in id_candidates if name in cells), None)
    if id_column is not None:
        element_ids = pd.to_numeric(cells[id_column], errors="raise").to_numpy(
            dtype=int
        )
    elif "old_step4_element_id" in cells and mapping_path.exists():
        mapping_table = pd.read_csv(mapping_path)
        retained_map = mapping_table.loc[
            mapping_table["retained"].astype(bool),
            ["old_step4_element_id", "new_step5_element_id"],
        ].copy()
        joined = cells.merge(
            retained_map,
            on="old_step4_element_id",
            how="left",
            validate="one_to_one",
        )
        if joined["new_step5_element_id"].isna().any():
            raise ValueError(
                "Some conditioned cells do not map to the final Step 5 mesh"
            )
        cells = joined
        element_ids = joined["new_step5_element_id"].to_numpy(dtype=int)
    elif len(cells) == n_elements:
        element_ids = np.arange(1, n_elements + 1, dtype=int)
    else:
        raise ValueError("Could not map the river conditioning table to mesh elements")

    if len(np.unique(element_ids)) != len(element_ids):
        raise ValueError("The river conditioning table contains duplicate element IDs")
    if np.any((element_ids < 1) | (element_ids > n_elements)):
        raise ValueError(
            "The river conditioning table contains an out-of-range element ID"
        )

    raw_zone = cells["river_zone"]
    if pd.api.types.is_numeric_dtype(raw_zone):
        zone_values = raw_zone.fillna(0).to_numpy(dtype=np.int8)
    else:
        zone_lookup = {
            "unchanged": 0,
            "outside": 0,
            "transition": 1,
            "transition ring": 1,
            "ring": 1,
            "core": 2,
            "river core": 2,
        }
        normalized = raw_zone.fillna("unchanged").astype(str).str.strip().str.lower()
        unknown = sorted(set(normalized) - set(zone_lookup))
        if unknown:
            raise ValueError(f"Unknown river_zone values: {unknown}")
        zone_values = normalized.map(zone_lookup).to_numpy(dtype=np.int8)

    if not set(np.unique(zone_values)).issubset({0, 1, 2}):
        raise ValueError("river_zone must use 0 unchanged, 1 transition, and 2 core")
    zones = np.zeros(n_elements, dtype=np.int8)
    zones[element_ids - 1] = zone_values
    return zones, cells

def plot_polygon(ax, geometry, **kwargs) -> None:
    if geometry.is_empty:
        return
    geometries = [geometry] if geometry.geom_type == "Polygon" else list(geometry.geoms)
    for polygon in geometries:
        x, y = polygon.exterior.xy
        ax.fill(x, y, **kwargs)

def plot_lines(ax, geometry, **kwargs) -> None:
    if geometry.is_empty:
        return
    if geometry.geom_type == "LineString":
        x, y = geometry.xy
        ax.plot(x, y, **kwargs)
        return
    for part in geometry.geoms:
        plot_lines(ax, part, **kwargs)

def make_figure(project_root: Path, show: bool = False, *, layout: str = 'horizontal',
                destination: Path | None = None) -> dict[str, object]:
    """Draw legacy Step 5 or the larger Step 16 layout from the same inputs."""
    if layout not in ('horizontal', 'step16'):
        raise ValueError(f'Unknown domain-figure layout: {layout}')
    data_dir = Path(project_root) / "Results/FigureData/domain"
    paper_dir = Path(project_root) / "Figures"

    mesh_path = data_dir / "Mesh_3_filled_YenThuong_domain_river_conditioned.mesh"
    raster_path = (
        data_dir / "YenThuong_domain_elevation_river_conditioned_EPSG32648_30m.tif"
    )
    cell_path = data_dir / "Step_5_river_conditioned_cells.csv"
    mapping_path = data_dir / "Step_5_element_id_mapping.csv"
    network_path = data_dir / "Step_5_retained_river_network.geojson"
    boundary_path = data_dir / "Step_5_boundary_condition_locations.csv"
    station_path = data_dir / "Step_5_internal_station_locations.csv"

    required_paths = (
        mesh_path,
        raster_path,
        cell_path,
        mapping_path,
        network_path,
        boundary_path,
        station_path,
    )
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Final figure inputs are missing:\n"
            + "\n".join(f"  {path}" for path in missing)
        )

    mesh = read_ascii_mesh(mesh_path)
    mesh_crs = CRS.from_wkt(str(mesh["projection_wkt"]))
    if mesh_crs.to_epsg() != MESH_CRS.to_epsg():
        raise ValueError(f"Expected EPSG:32648 mesh, found {mesh_crs}")
    xyz = np.asarray(mesh["xyz"])
    triangles = np.asarray(mesh["triangles"])
    xy = xyz[:, :2]
    edges, edge_counts = unique_edges_with_counts(triangles)
    if np.any(edge_counts > 2):
        raise ValueError("The final conditioned mesh contains a nonmanifold edge")
    boundary_edges = edges[edge_counts == 1]
    domain = mesh_domain(xy, boundary_edges)

    zones, conditioned_cells = element_zones(cell_path, mapping_path, len(triangles))
    core_indices = np.flatnonzero(zones == 2)
    ring_indices = np.flatnonzero(zones == 1)
    if len(core_indices) == 0:
        raise ValueError("The final cell table contains no river-core cells")

    with rasterio.open(raster_path) as source:
        if source.crs != mesh_crs:
            raise ValueError(
                f"Raster CRS {source.crs} does not match mesh CRS {mesh_crs}"
            )
        raster, raster_transform = raster_mask(
            source,
            [mapping(domain)],
            crop=True,
            all_touched=True,
            filled=True,
            nodata=source.nodata,
        )
        nodata = source.nodata

    raster_values = raster[0]
    raster_valid = np.isfinite(raster_values)
    if nodata is not None:
        raster_valid &= ~np.isclose(raster_values, nodata)
    center_mask = geometry_mask(
        [mapping(domain)],
        out_shape=raster_values.shape,
        transform=raster_transform,
        invert=True,
        all_touched=False,
    )
    missing_inside = center_mask & ~raster_valid
    if np.count_nonzero(missing_inside):
        raise ValueError(
            f"The final elevation raster has {np.count_nonzero(missing_inside):,} "
            "nodata centers inside the mesh domain"
        )
    display_elevation = np.ma.masked_where(~(center_mask & raster_valid), raster_values)

    river_network = gpd.read_file(network_path).to_crs(mesh_crs)
    river_union = river_network.geometry.union_all()
    boundary_locations = pd.read_csv(boundary_path)
    available_internal_stations = pd.read_csv(station_path)
    internal_stations = select_display_stations(available_internal_stations)

    domain_minx, domain_miny, domain_maxx, domain_maxy = domain.bounds
    figure_margin_m = 5_000.0
    figure_extent = (
        domain_minx - figure_margin_m,
        domain_maxx + figure_margin_m,
        domain_miny - figure_margin_m,
        domain_maxy + figure_margin_m,
    )

    elevation_levels = np.asarray(
        [-15.0, -10.0, -5.0, 0.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 650.0]
    )
    elevation_colors = [
        "#081d58",
        "#253494",
        "#225ea8",
        "#1d91c0",
        "#41b6c4",
        "#7fcdbb",
        "#c7e9b4",
        "#ffffb2",
        "#fecc5c",
        "#fd8d3c",
        "#8c2d04",
    ]
    elevation_cmap = ListedColormap(elevation_colors, name="conditioned_elevation")
    elevation_cmap.set_bad((0.0, 0.0, 0.0, 0.0))
    elevation_norm = BoundaryNorm(elevation_levels, elevation_cmap.N, clip=True)

    raster_left = raster_transform.c
    raster_top = raster_transform.f
    raster_right = raster_left + raster_transform.a * raster.shape[2]
    raster_bottom = raster_top + raster_transform.e * raster.shape[1]

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.size": 11.0,
            "axes.titlesize": 14.0,
            "axes.labelsize": 12.0,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.5,
            "legend.fontsize": 10.0,
        }
    )
    if layout == 'step16':
        plt.rcParams.update({'font.family': 'Arial', 'font.sans-serif': ['Arial'],
                             'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
                             'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold'})
        fig = plt.figure(figsize=(8.3, 11.7))
        grid = fig.add_gridspec(2, 2, height_ratios=[2.1, 1],
                               left=.09, right=.97, top=.965, bottom=.12,
                               hspace=.20, wspace=.22)
        ax_elevation = fig.add_subplot(grid[0, :])
        ax_mesh = fig.add_subplot(grid[1, 0])
        ax_boundary = fig.add_subplot(grid[1, 1])
        axes = [ax_elevation, ax_mesh, ax_boundary]
    else:
        fig, axes = plt.subplots(1, 3, figsize=(19.4, 7.1), sharex=True,
                                  sharey=True, constrained_layout=False)
        ax_elevation, ax_mesh, ax_boundary = axes
        fig.subplots_adjust(left=0.055, right=0.825, bottom=0.12, top=0.94, wspace=0.10)
    for ax in axes:
        ax.set_facecolor("#e5e7eb")

    elevation_image = ax_elevation.imshow(
        display_elevation,
        extent=[raster_left, raster_right, raster_bottom, raster_top],
        origin="upper",
        cmap=elevation_cmap,
        norm=elevation_norm,
        interpolation="nearest",
        zorder=1,
    )
    river_network.plot(
        ax=ax_elevation,
        color="#0c4a6e",
        linewidth=0.52,
        alpha=0.72,
        zorder=3,
    )
    plot_polygon(
        ax_elevation,
        domain,
        facecolor="none",
        edgecolor="#111827",
        linewidth=1.0,
        zorder=4,
    )
    ax_elevation.set_title("(a) Elevation domain", loc="left", fontweight="bold")
    if layout == 'step16':
        ax_elevation.set_title('a', loc='left', fontweight='bold')

    regional_countries, vietnam, islands = load_regional_context(project_root)
    to_wgs84 = Transformer.from_crs(mesh_crs, WGS84, always_xy=True)
    regional_domain = transform_geometry(to_wgs84.transform, domain)
    # Keep the locator inside panel (a), above and east of the mapped domain.
    regional_ax = ax_elevation.inset_axes([0.745, 0.695, 0.245, 0.280])
    regional_ax.set_in_layout(False)
    regional_ax.set_facecolor("#edf6fa")
    regional_countries.plot(
        ax=regional_ax,
        facecolor="#e5e1d8",
        edgecolor="#111827",
        linewidth=0.25,
        zorder=1,
    )
    vietnam.plot(
        ax=regional_ax,
        facecolor="#d8d2c5",
        edgecolor="#111827",
        linewidth=0.30,
        zorder=2,
    )
    for island_data in islands.values():
        island_data.boundary.plot(
            ax=regional_ax,
            color="#6f6b62",
            linewidth=0.30,
            alpha=0.85,
            zorder=3,
        )
    plot_polygon(
        regional_ax,
        regional_domain,
        facecolor="#dc2626",
        edgecolor="white",
        linewidth=0.55,
        alpha=0.95,
        zorder=5,
    )
    regional_centroid = regional_domain.centroid
    regional_ax.scatter(
        regional_centroid.x,
        regional_centroid.y,
        s=17,
        color="#dc2626",
        edgecolor="white",
        linewidth=0.55,
        zorder=7,
    )
    regional_minx, regional_miny, regional_maxx, regional_maxy = regional_domain.bounds
    padding_deg = 0.35
    regional_ax.add_patch(
        Rectangle(
            (regional_minx - padding_deg, regional_miny - padding_deg),
            regional_maxx - regional_minx + 2 * padding_deg,
            regional_maxy - regional_miny + 2 * padding_deg,
            fill=False,
            edgecolor="#111827",
            linewidth=1.1,
            zorder=6,
        )
    )
    regional_ax.set_xlim(92.0, 118.0)
    regional_ax.set_ylim(3.0, 25.0)
    regional_ax.set_aspect("equal", adjustable="box")
    regional_ax.set_xticks([])
    regional_ax.set_yticks([])
    regional_ax.grid(False)
    # Keep neighboring country polygons for context, but suppress their labels.
    regional_ax.text(
        108.1,
        14.0,
        "Vietnam",
        fontsize=8.0,
        color="#5f5a52",
        ha="center",
        va="center",
        zorder=8,
    )
    for label, x, y in (
        ("Paracel\nIslands", 114.5, 16.1),
        ("Spratly\nIslands", 114.2, 5.7),
    ):
        regional_ax.text(
            x,
            y,
            label,
            fontsize=8.0,
            color="#6f6b62",
            ha="center",
            va="center",
            zorder=8,
        )
    for spine in regional_ax.spines.values():
        spine.set_color("#111827")
        spine.set_linewidth(0.8)
    if layout == 'step16':
        for text in regional_ax.texts:
            text.set_fontsize(9.5)

    plot_polygon(
        ax_mesh,
        domain,
        facecolor="#fff7ed",
        edgecolor="none",
        alpha=1.0,
        zorder=0,
    )
    if len(ring_indices):
        ax_mesh.add_collection(
            PolyCollection(
                xy[triangles[ring_indices]],
                facecolors="#67e8f9",
                edgecolors="none",
                alpha=0.36,
                rasterized=True,
                zorder=1,
            )
        )
    ax_mesh.add_collection(
        PolyCollection(
            xy[triangles[core_indices]],
            facecolors="#2563eb",
            edgecolors="none",
            alpha=0.54,
            rasterized=True,
            zorder=1.2,
        )
    )
    ax_mesh.add_collection(
        LineCollection(
            xy[edges],
            colors="#475569",
            linewidths=0.16,
            alpha=0.70,
            rasterized=True,
            zorder=2,
        )
    )
    ax_mesh.add_collection(
        LineCollection(
            xy[boundary_edges],
            colors="#111827",
            linewidths=0.85,
            zorder=4,
        )
    )
    ax_mesh.text(
        0.03,
        0.03,
        f"{len(triangles):,} triangles\n{len(xyz):,} nodes",
        transform=ax_mesh.transAxes,
        ha="left",
        va="bottom",
        fontsize=11.0,
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": "white",
            "alpha": 0.9,
            "edgecolor": "#9ca3af",
        },
        zorder=8,
    )
    corridor_handles = []
    if len(ring_indices):
        corridor_handles.append(
            Patch(
                facecolor="#67e8f9",
                alpha=0.55,
                edgecolor="none",
                label=f"Transition ring ({len(ring_indices):,})",
            )
        )
    corridor_handles.append(
        Patch(
            facecolor="#2563eb",
            alpha=0.65,
            edgecolor="none",
            label=f"River core ({len(core_indices):,})",
        )
    )
    ax_mesh.legend(
        handles=corridor_handles,
        loc="upper right",
        fontsize=9.5,
        frameon=True,
        framealpha=0.92,
        borderpad=0.45,
    )
    ax_mesh.set_title("(b) Triangular mesh", loc="left", fontweight="bold")
    if layout == 'step16':
        ax_mesh.get_legend().remove()
        ax_mesh.set_title('b', loc='left', fontweight='bold', fontsize=12)

    plot_polygon(
        ax_boundary,
        domain,
        facecolor="#f8fafc",
        edgecolor="none",
        alpha=1.0,
        zorder=0,
    )
    river_network.plot(
        ax=ax_boundary,
        color="#0284c7",
        linewidth=1.25,
        alpha=0.95,
        zorder=2,
        label="River network",
    )
    cua_hoi = boundary_locations.loc[boundary_locations["boundary_name"].eq("Cua Hoi")]
    if len(cua_hoi) == 1:
        marker = Point(
            float(cua_hoi.iloc[0]["easting_m"]),
            float(cua_hoi.iloc[0]["northing_m"]),
        )
        network_point, _ = nearest_points(river_union, marker)
        if network_point.distance(marker) > 1.0:
            ax_boundary.plot(
                [network_point.x, marker.x],
                [network_point.y, marker.y],
                color="#0284c7",
                linewidth=1.1,
                linestyle="--",
                zorder=2,
            )
    ax_boundary.add_collection(
        LineCollection(
            xy[boundary_edges],
            colors="#374151",
            linewidths=1.2,
            zorder=4,
            label="Domain boundary",
        )
    )

    upstream_q = boundary_locations.loc[
        boundary_locations["direction"].eq("upstream")
        & boundary_locations["variable"].eq("Q")
    ]
    downstream_h = boundary_locations.loc[
        boundary_locations["direction"].eq("downstream")
        & boundary_locations["variable"].eq("H")
    ]
    ax_boundary.scatter(
        upstream_q["easting_m"],
        upstream_q["northing_m"],
        marker="^",
        s=82,
        color="#ea580c",
        edgecolor="white",
        linewidth=0.9,
        zorder=11,
        label="Upstream Q boundary",
    )
    ax_boundary.scatter(
        downstream_h["easting_m"],
        downstream_h["northing_m"],
        marker="v",
        s=82,
        color="#7c3aed",
        edgecolor="white",
        linewidth=0.9,
        zorder=11,
        label="Downstream H boundary",
    )
    ax_boundary.scatter(
        internal_stations["easting_m"],
        internal_stations["northing_m"],
        marker="o",
        s=48,
        color="#facc15",
        edgecolor="#111827",
        linewidth=0.8,
        zorder=10,
        label="Internal station",
    )

    boundary_label_style = {
        "Yen Thuong": ((-18, -22), "right", "top"),
        "Son Diem": ((18, 16), "left", "bottom"),
        "Hoa Duyet": ((18, 18), "left", "bottom"),
        "Cua Hoi": ((18, 14), "left", "bottom"),
        "Cua Sot": ((-18, 18), "right", "bottom"),
    }
    if layout == 'step16':
        boundary_label_style.update({'Yen Thuong': ((4, 12), 'left', 'bottom'),
                                     'Cua Hoi': ((-10, 10), 'right', 'bottom')})
    for record in boundary_locations.itertuples(index=False):
        offset, horizontal, vertical = boundary_label_style[record.boundary_name]
        ax_boundary.annotate(
            f"{record.boundary_name} ({record.variable})",
            (float(record.easting_m), float(record.northing_m)),
            xytext=offset,
            textcoords="offset points",
            fontsize=10.5,
            color="#111827",
            ha=horizontal,
            va=vertical,
            arrowprops={
                "arrowstyle": "-",
                "color": "#4b5563",
                "linewidth": 0.65,
                "shrinkA": 2,
                "shrinkB": 5,
            },
            bbox={
                "boxstyle": "round,pad=0.15",
                "facecolor": "white",
                "alpha": 0.84,
                "edgecolor": "none",
            },
            zorder=13,
        )

    internal_label_style = {
        "Cho Trang": ((18, 18), "left", "bottom"),
    }
    for record in internal_stations.itertuples(index=False):
        name = record.station_name_english
        offset, horizontal, vertical = internal_label_style[name]
        ax_boundary.annotate(
            f"{name} ({record.variables})",
            (float(record.easting_m), float(record.northing_m)),
            xytext=offset,
            textcoords="offset points",
            fontsize=10.2,
            color="#1f2937",
            ha=horizontal,
            va=vertical,
            arrowprops={
                "arrowstyle": "-",
                "color": "#6b7280",
                "linewidth": 0.6,
                "shrinkA": 2,
                "shrinkB": 4,
            },
            bbox={
                "boxstyle": "round,pad=0.12",
                "facecolor": "white",
                "alpha": 0.78,
                "edgecolor": "none",
            },
            zorder=12,
        )

    ax_boundary.annotate(
        "N",
        xy=(0.94, 0.73),
        xytext=(0.94, 0.62),
        xycoords="axes fraction",
        ha="center",
        va="center",
        fontsize=14.0,
        fontweight="bold",
        arrowprops={"arrowstyle": "-|>", "color": "#111827", "linewidth": 1.2},
        zorder=15,
    )
    scale_x0 = figure_extent[0] + 3_000.0
    scale_y0 = figure_extent[2] + 2_100.0
    ax_boundary.plot(
        [scale_x0, scale_x0 + 10_000.0],
        [scale_y0, scale_y0],
        color="#111827",
        linewidth=2.2,
        solid_capstyle="butt",
        zorder=14,
    )
    ax_boundary.vlines(
        [scale_x0, scale_x0 + 10_000.0],
        scale_y0 - 350.0,
        scale_y0 + 350.0,
        color="#111827",
        linewidth=1.0,
        zorder=14,
    )
    ax_boundary.text(
        scale_x0 + 5_000.0,
        scale_y0 + 700.0,
        "10 km",
        ha="center",
        va="bottom",
        fontsize=10.5,
        zorder=14,
    )
    if layout == 'step16':
        handles, labels = ax_boundary.get_legend_handles_labels()
        displayed = [(handle, label) for handle, label in zip(handles, labels)
                     if label != 'Internal station']
        ax_boundary.legend([entry[0] for entry in displayed], [entry[1] for entry in displayed],
                           loc='upper right', bbox_to_anchor=(1, -.18), borderaxespad=0,
                           fontsize=10, frameon=False, handlelength=2.1, labelspacing=.4)
        ax_boundary.set_title('c', loc='left', fontweight='bold', fontsize=12)
    else:
        ax_boundary.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0),
                           borderaxespad=0.0, fontsize=10.0, frameon=True,
                           framealpha=0.94, borderpad=0.5, handlelength=2.5)
        ax_boundary.set_title("(c) Boundary conditions and stations", loc="left", fontweight="bold")

    km_formatter = FuncFormatter(lambda value, position: f"{value / 1000:.0f}")
    for axis_index, ax in enumerate(axes):
        ax.set_xlim(figure_extent[0], figure_extent[1])
        ax.set_ylim(figure_extent[2], figure_extent[3])
        ax.set_aspect("equal", adjustable="box")
        ax.xaxis.set_major_formatter(km_formatter)
        ax.yaxis.set_major_formatter(km_formatter)
        ax.set_xlabel("Easting (km)", fontsize=12.0)
        ax.set_ylabel("Northing (km)" if axis_index == 0 or (layout == 'step16' and axis_index == 1) else "", fontsize=12.0)
        ax.tick_params(axis="both", labelsize=10.5)
        ax.grid(True, color="#cbd5e1", linewidth=0.45, alpha=0.65)

    colorbar_axis = ax_elevation.inset_axes([0.08, 0.025, 0.84, 0.034])
    colorbar_axis.set_in_layout(False)
    elevation_colorbar = fig.colorbar(
        elevation_image,
        cax=colorbar_axis,
        orientation="horizontal",
        ticks=elevation_levels,
    )
    elevation_colorbar.ax.set_title("Elevation (m)", fontsize=10.5, pad=2)
    elevation_colorbar.ax.tick_params(labelsize=8.5, pad=1, length=2.5)
    if layout == 'step16':
        elevation_colorbar.ax.set_title('Elevation (m)', fontsize=11.5, pad=3)
        elevation_colorbar.ax.tick_params(labelsize=9.5)
        ax_boundary.tick_params(labelleft=False)

    output_paths = (
        paper_dir / "Step_5_whole_new_domain_figure.png",
        paper_dir / "Step_5_whole_new_domain_figure.pdf",
        paper_dir / "Step_5_whole_new_domain_figure_river_conditioned.png",
        paper_dir / "Step_5_whole_new_domain_figure_river_conditioned.pdf",
    )
    if destination is not None:
        output_paths = (Path(destination),)
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
    for output_path in output_paths:
        save_options = {"bbox_inches": "tight", "facecolor": "white"}
        if output_path.suffix.lower() == ".png":
            save_options["dpi"] = 300
        if output_path.suffix.lower() in ('.jpg', '.jpeg'):
            save_options.update(dpi=400, pil_kwargs={'quality': 95, 'subsampling': 0})
        fig.savefig(output_path, **save_options)
        if output_path.stat().st_size == 0:
            raise ValueError(f"Empty figure output: {output_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    bed_column = next(
        (
            name
            for name in ("conditioned_bed_m", "bed", "bed_m")
            if name in conditioned_cells
        ),
        None,
    )
    bed_min = (
        float(pd.to_numeric(conditioned_cells[bed_column], errors="coerce").min())
        if bed_column is not None
        else float(np.nanmin(xyz[:, 2]))
    )
    return {
        "mesh": mesh_path,
        "raster": raster_path,
        "cell_table": cell_path,
        "nodes": len(xyz),
        "triangles": len(triangles),
        "transition_cells": len(ring_indices),
        "core_cells": len(core_indices),
        "minimum_conditioned_bed_m": bed_min,
        "minimum_raster_elevation_m": float(np.nanmin(raster_values[raster_valid])),
        "displayed_internal_stations": internal_stations[
            "station_name_english"
        ].tolist(),
        "available_internal_stations": available_internal_stations[
            "station_name_english"
        ].tolist(),
        "outputs": output_paths,
        "layout": layout,
    }

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="Flooding_HaTinh project root. Detected automatically when omitted.",
    )
    parser.add_argument("--show", action="store_true", help="Display the figure window")
    return parser.parse_args()

def load_regional_context(project_root):
    folder = Path(project_root) / "Results/FigureData/domain"
    countries = gpd.read_file(folder / "countries.geojson")
    vietnam = countries.loc[countries.country_label.eq("Vietnam")]
    islands = {name: gpd.read_file(folder / filename) for name, filename in [
        ("Paracel Islands", "paracel_islands.geojson"),
        ("Spratly Islands", "spratly_islands.geojson")]}
    return countries, vietnam, islands
