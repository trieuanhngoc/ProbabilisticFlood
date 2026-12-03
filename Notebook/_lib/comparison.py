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
DPL_COLOR, SCE_COLOR = "#BB6047", "#497D98"
def shuffle_lines(axis, phases, labels=False):
    for _, phase in phases.iloc[1:].iterrows():
        axis.axvline(float(phase['min']) - .5, color='#8B8B8B', lw=.8, ls=(0, (4, 3)), alpha=.75, zorder=0)
    if labels:
        transform = blended_transform_factory(axis.transData, axis.transAxes)
        for _, phase in phases.iterrows():
            label = 'Initial\npopulation' if phase.shuffle == 0 else f'Shuffle {int(phase.shuffle)}'
            axis.text((phase['min'] + phase['max'])/2, 1.025, label, transform=transform,
                      ha='center', va='bottom', fontsize=9.5, color='#5D5D5D', clip_on=False)

def draw_objective_figure(data, destination):
    """Standalone panel a, retaining MSE rather than transforming to RMSE."""
    with plt.rc_context({'font.family': 'Arial', 'font.sans-serif': ['Arial'], 'font.size': 12,
                         'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
                         'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold',
                         'axes.titlesize': 13, 'axes.labelsize': 12,
                         'xtick.labelsize': 10.5, 'ytick.labelsize': 10.5,
                         'figure.facecolor': 'white', 'axes.facecolor': 'white'}):
        fig, axis = plt.subplots(figsize=(7.2, 4.6))
        fig.subplots_adjust(left=.12, right=.98, top=.82, bottom=.14)
        handles = []
        for method, color in [('DPL', DPL_COLOR), ('SCE-UA', SCE_COLOR)]:
            raw, best = data['runs'][method]['history'], data['runs'][method]['incumbent']
            axis.scatter(raw.evaluation, raw.loss_m2, s=8, color=color, alpha=.22, linewidth=0, zorder=1)
            line, = axis.step(best.evaluation, best.loss_m2, where='post', lw=1.9, color=color,
                label='dPL' if method == 'DPL' else 'SCE-UA', zorder=4)
            axis.plot(best.evaluation.iloc[-1], best.loss_m2.iloc[-1], 'o', color=color, ms=4, zorder=5)
            handles.append(line)
        axis.set_ylabel('MSE (m$^2$)')
        axis.set_xlabel('Evaluation')
        axis.set_xlim(1, int(data['runs']['SCE-UA']['history'].evaluation.max()) + 2)
        axis.set_xticks([1, 100, 200, 300, 339])
        axis.set_ylim(.2, 2.45)
        axis.grid(axis='y', alpha=.22, lw=.5)
        axis.spines[['top', 'right']].set_visible(False)
        shuffle_lines(axis, data['phases'], labels=True)
        fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.985, .995),
                   ncol=2, frameon=False, fontsize=11)
        zoom = axis.inset_axes([.55, .48, .42, .43])
        for method, color in [('DPL', DPL_COLOR), ('SCE-UA', SCE_COLOR)]:
            best = data['runs'][method]['incumbent']
            early = best.loc[best.evaluation.le(20)]
            zoom.step(early.evaluation, early.loss_m2, where='post', color=color, lw=1.4)
        zoom.set_xlim(1, 20)
        zoom.set_xticks([1, 10, 20])
        zoom.set_ylim(.35, 1.55)
        zoom.set_yticks([.5, 1., 1.5])
        zoom.set_title('First 20 evaluations', fontsize=10, pad=4)
        zoom.tick_params(labelsize=9.5)
        zoom.grid(alpha=.2, lw=.4)
        fig.savefig(destination, dpi=350, bbox_inches='tight', pad_inches=.08,
                    pil_kwargs={'quality':95, 'subsampling':0})
        plt.close(fig)
