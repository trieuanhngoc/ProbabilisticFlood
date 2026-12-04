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
from .calibration import map_axes
EVENTS = ("E023", "E033")
DATES = {"E023": "2020/10/30", "E033": "2025/09/30"}
def draw_figure(data, destination, dpi=350):
    style = {'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.labelsize': 10,
             'axes.titlesize': 11, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
             'savefig.facecolor': 'white'}
    with plt.rc_context(style):
        figure = plt.figure(figsize=(14, 12), facecolor='white')
        grid = figure.add_gridspec(3, 3, width_ratios=[1.1, 1, 1], hspace=.42, wspace=.34)
        axis = figure.add_subplot(grid[:2, 0])
        axis.add_collection(PolyCollection(data['polygons'], facecolors='#F3F2EE', edgecolors='none'))
        map_axes(axis, data)
        axis.set_title('a', loc='left', fontweight='bold')
        offsets = [(0, 9), (4, 10), (-32, -17), (12, -10), (-35, 23), (20, -13), (5, -16)]
        for reach, offset in zip(data['reaches'], offsets):
            for line in reach['lines']:
                xy = np.asarray(line.coords) / 1000
                axis.plot(xy[:, 0], xy[:, 1], color=reach['color'], lw=2.3, zorder=4)
            point = max(reach['lines'], key=lambda line: line.length).interpolate(.52, normalized=True)
            axis.annotate(reach['reach_id'], (point.x / 1000, point.y / 1000),
                          xytext=offset, textcoords='offset points', fontsize=9.5,
                          color=reach['color'], weight='bold', zorder=6,
                          bbox=dict(fc='white', ec='none', pad=1.5, alpha=.9),
                          arrowprops=dict(arrowstyle='-', color=reach['color'], lw=.65))
        axis.annotate('N', xy=(.94, .95), xytext=(.94, .85), xycoords='axes fraction',
                      ha='center', va='center', weight='bold', arrowprops=dict(arrowstyle='-|>', color='#444444'))
        handles = [Line2D([0], [0], color=r['color'], lw=2.5, label=f"{r['reach_id']}: {r['title']}") for r in data['reaches']]
        axis.legend(handles=handles, loc='upper left', bbox_to_anchor=(0, -.14), frameon=False, fontsize=9, borderaxespad=0)
        slots = [(0, 1), (0, 2), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]
        max_residual = max(float(data['profiles'][f'{event}_residual_m'].abs().max()) for event in EVENTS)
        residual_limit = max(1., float(np.ceil(max_residual)) + 1.)
        for index, (reach, slot) in enumerate(zip(data['reaches'], slots)):
            panel = grid[slot].subgridspec(2, 1, height_ratios=[2.5, 1], hspace=.08)
            ax = figure.add_subplot(panel[0])
            residual = figure.add_subplot(panel[1], sharex=ax)
            p = reach['profile']
            x = p.distance_km.to_numpy()
            baseline, = ax.plot(x, p.default_solver_bed_m, color='#44413D', lw=1.5, label='Baseline bed')
            first, = ax.plot(x, p.E023_bed_m, color='#BF654B', lw=1.6, ls=(0, (6, 3)),
                             label=f"Calibrated bed ({DATES['E023']})")
            second, = ax.plot(x, p.E033_bed_m, color='#487F9B', lw=1.25, ls=':',
                              label=f"Calibrated bed ({DATES['E033']})")
            ax.set_title(f"{chr(98+index)}  {reach['reach_id']} ({reach['title']})", loc='left', fontweight='bold')
            ax.tick_params(axis='x', labelbottom=False)
            ax.set_ylabel('Bed elevation (m)')
            ax.set_xlim(0, float(x.max()) * 1.015)
            ax.margins(y=.18)
            residual.plot(x, p.E023_residual_m, color='#BF654B', lw=1.5, ls=(0, (6, 3)))
            residual.plot(x, p.E033_residual_m, color='#487F9B', lw=1.25, ls=':')
            residual.axhline(0, color='#777777', lw=.65, zorder=0)
            residual.set_ylim(-residual_limit, residual_limit)
            residual.set_yticks([-5, 0, 5])
            residual.set_ylabel(r'$\Delta$ bed (m)', fontsize=9)
            residual.set_xlabel('Distance (km)')
            residual.tick_params(labelsize=8)
            for item in [ax, residual]:
                item.grid(color='#DDDDDD', lw=.45, alpha=.65)
                item.spines[['top', 'right']].set_visible(False)
                item.set_axisbelow(True)
        figure.legend(handles=[baseline, first, second], loc='upper center', bbox_to_anchor=(.60, .995),
                      ncol=3, frameon=False, fontsize=9.5, handlelength=2.5, columnspacing=1.4)
        figure.subplots_adjust(top=.925, bottom=.08, left=.065, right=.985)
        figure.savefig(destination, dpi=dpi, bbox_inches='tight', pad_inches=.08,
                       pil_kwargs={'quality': 95, 'subsampling': 0})
        plt.close(figure)
