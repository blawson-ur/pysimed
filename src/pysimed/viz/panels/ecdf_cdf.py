''' EcdfPanel: the empirical cdf of the variates over the population cdf'''
from __future__ import annotations

from typing import Any

import numpy as np
from matplotlib.axes import Axes

from pysimed.viz.panels._axes_util import clip_to_range, decorate
from pysimed.viz.panels.base import Panel


class EcdfPanel(Panel):
    ''' Population cdf (thick grey, dashed black) with the ecdf in color

    Expects a state with: i, x, grid_x, grid_cdf, from_x, to_x, min_q,
    max_q, has_variates, sample_color and population_color.
    '''

    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = None

    ############################################################################
    def draw(self, ax: Axes, state: Any) -> None:
        ''' Draw the cdf and, when there are variates, their ecdf

        Parameters:
            ax:    the Axes for this panel
            state: the inversion state
        '''
        decorate(ax, state, 'F(x)', 1.0)
        if not state.has_variates:
            ax.plot(state.grid_x, state.grid_cdf, color='black',
                    linewidth=2, solid_capstyle='butt')
            return
        ax.plot(state.grid_x, state.grid_cdf, color='grey', linewidth=8,
                zorder=1, solid_capstyle='butt')
        ax.plot(state.grid_x, state.grid_cdf, color='black', linewidth=1,
                linestyle='--', zorder=2)
        xs = np.sort(state.x[:state.i])
        ys = np.arange(1, len(xs) + 1) / len(xs)
        xs = np.clip(xs, state.from_x, state.to_x)  # keep steps going right
        steps = ax.plot(np.r_[state.from_x, xs, state.to_x],
                        np.r_[0, ys, 1.0], drawstyle='steps-post',
                        color=state.sample_color, linewidth=3, zorder=3,
                        solid_capstyle='butt')
        clip_to_range(ax, state, *steps)
