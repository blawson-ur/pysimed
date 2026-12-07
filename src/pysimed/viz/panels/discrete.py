''' Panels for discrete distributions: step cdf with inversions, pmf, ecdf'''
from __future__ import annotations

import math
from typing import Any, cast

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.colors import to_rgba

from pysimed.viz.panels._axes_util import (clip_to_range,
                                           continuation_dots, decorate,
                                           place_mapping_text)
from pysimed.viz.panels.base import Panel
from pysimed.viz.panels.cdf_inversion import (draw_dots, layout_cex,
                                              point_size)

STACK_PT: float = 3.4       # points between stacked variate dots (as in R)
MAX_IN_STACK: int = 18      # R squeezes a stack taller than this many dots


################################################################################
def draw_step_cdf(ax:     Axes,
                  state:  Any,
                  color:  Any,
                  width:  float,
                  dashed: bool = False,
                  zorder: float = 3
                 ) -> None:
    ''' Draw the population cdf as steps, with stubs out to the axis ends

    Parameters:
        ax:     the Axes
        state:  a DiscreteState
        color:  line color
        width:  line width in points
        dashed: draw a dashed line
        zorder: drawing order
    '''
    x = np.r_[state.axis_lo, state.xs, state.axis_hi]
    y = np.r_[state.from_y, state.cdf_vals, state.to_y]
    ax.plot(x, y, drawstyle='steps-post', color=color, linewidth=width,
            linestyle='--' if dashed else '-', zorder=zorder,
            solid_capstyle='butt')


################################################################################
def stack_ranks(x: Any) -> np.ndarray:
    ''' Position of each variate in the stack of equal values (1 = bottom)

    Parameters:
        x: the variates, in the order generated
    Returns:
        for each variate, how many equal values came up to and including it
        (array of int)
    '''
    seen: dict[int, int] = {}
    ranks = np.zeros(len(x), dtype=int)
    for j, v in enumerate(x):
        seen[v] = seen.get(v, 0) + 1
        ranks[j] = seen[v]
    return ranks


class DiscreteCdfPanel(Panel):
    ''' Step cdf with dashed inversion lines; variates stacked under the axis

    Expects a DiscreteState (see variates/_discrete.py).
    '''

    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = None

    ############################################################################
    def draw(self, ax: Axes, state: Any) -> None:
        ''' Draw the cdf and the inversions shown at this step

        Parameters:
            ax:    the Axes for this panel
            state: the discrete state
        '''
        n, i = len(state.u), state.i
        lwd = max(2, round(math.log10(max(n, 1))))
        u_x = state.axis_lo - 0.02 * (state.axis_hi - state.axis_lo)
        size = point_size(n, state.n_plots)
        fill = to_rgba(state.sample_color, 0.5 if n < 150 else 0.35)
        edge = state.sample_color if n < 150 else fill
        decorate(ax, state, 'F(x)', 1.0)

        # stacked variate dots: R spaces them by the height of an "x" (about
        # 3.4 points) and squeezes a stack that would exceed 18 dots
        figure = cast(Figure, ax.figure)
        axes_pt = ax.get_position().height * figure.get_figheight() * 72
        offset = STACK_PT * layout_cex(state.n_plots) * 1.08 / axes_pt
        if state.max_count > MAX_IN_STACK:
            offset *= MAX_IN_STACK / state.max_count
        ranks = stack_ranks(state.x[:i])
        inside = (state.x[:i] >= state.from_x) & (state.x[:i] <= state.to_x)

        def dots(xv: Any, yv: Any, color: Any, outline: Any) -> None:
            ''' Draw points (never clipped, so they can sit under the axis)

            Parameters:
                xv:      x positions
                yv:      y positions
                color:   fill
                outline: edge color
            '''
            draw_dots(ax, xv, yv, size, color, outline)

        def invert(y: float, xv: int, rank: int, color: Any, outline: Any,
                   line: Any, width: float) -> None:
            ''' Draw one inversion: u dot, dashed lines, stacked variate dot

            Parameters:
                y:       the u value
                xv:      the variate
                rank:    place of the variate dot in its stack (0 for none)
                color:   fill of the dots
                outline: edge of the dots
                line:    color of the dashed lines
                width:   width of the dashed lines
            '''
            dash = dict(linestyle='--', linewidth=width, color=line,
                        clip_on=False, zorder=2)
            dots([u_x], [y], color, outline)
            if state.from_x <= xv <= state.to_x:
                ax.plot([u_x, xv], [y, y], **dash)
                # the vertical stops at the bottom of the step's riser
                ax.plot([xv, xv], [0, float(state.cdf(xv - 1))], **dash)
                if rank:
                    dots([xv], [-offset * (rank - 1)], color, outline)
            elif xv > state.to_x:
                ax.plot([u_x, state.axis_hi], [y, y], **dash)
            else:
                ax.plot([u_x, state.axis_lo], [y, y], **dash)

        first = 0
        if i >= state.max_inv_plotted:      # too many lines: show quartiles
            grey, grey_edge = to_rgba('#7F7F7F', 0.5 if n < 150 else 0.35), \
                '#7F7F7F'
            for q in np.quantile(state.u[:i], [0, 0.25, 0.5, 0.75, 1]):
                invert(q, int(state.ppf(q)), 0, grey, grey_edge, grey_edge,
                       1.5)
            before = slice(0, i - 1)          # the earlier points, no lines
            dots(np.full(i - 1, u_x), state.u[before], fill, edge)
            keep = inside[before]
            dots(state.x[before][keep],
                 -offset * (ranks[before][keep] - 1), fill, edge)
            first = i - 1
        for j in range(first, i):
            invert(state.u[j], int(state.x[j]), int(ranks[j]), fill, edge,
                   fill, 1)

        if n == 1:
            u = float(state.u[0])
            place_mapping_text(ax, state, f'{round(u, 3):g} \u2192 '
                               f'{int(state.x[0])}', u, float(state.x[0]),
                               lambda v: float(state.cdf(math.floor(v))))
        draw_step_cdf(ax, state, state.population_color, lwd)
        ax.text(u_x, max(state.u) + 0.045, 'u', ha='center', va='bottom',
                clip_on=False, fontsize=10)


class PmfPanel(Panel):
    ''' Population pmf (grey spikes, black dots) with the sample's spikes

    Expects a DiscreteState (see variates/_discrete.py).
    '''

    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = None

    ############################################################################
    def draw(self, ax: Axes, state: Any) -> None:
        ''' Draw the population pmf and, with variates, their relative counts

        Parameters:
            ax:    the Axes for this panel
            state: the discrete state
        '''
        top = state.pmf_ymax
        decorate(ax, state, 'f(x)', top)
        ax.vlines(state.xs, 0, state.pmf_vals, colors=state.population_color,
                  linewidth=1, zorder=1)
        if state.has_variates and state.i > 0:
            values, counts = np.unique(state.x[:state.i], return_counts=True)
            for xv, count in zip(values, counts):
                if not state.from_x <= xv <= state.to_x:
                    continue
                prob = count / state.i
                cut = prob > top        # R stops short and marks "..." above
                ax.vlines([xv], 0, 0.95 * top if cut else prob,
                          colors=state.sample_color, linewidth=3,
                          capstyle='round', zorder=2)
                if cut:
                    continuation_dots(ax, xv, 0.95 * top, state.sample_color,
                                      top)
        ax.scatter(state.xs, state.pmf_vals, s=12, color='black', zorder=4,
                   clip_on=False)


class DiscreteEcdfPanel(Panel):
    ''' Population cdf (thick grey, dashed black) with the ecdf in color

    Expects a DiscreteState (see variates/_discrete.py).
    '''

    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = None

    ############################################################################
    def draw(self, ax: Axes, state: Any) -> None:
        ''' Draw the cdf and, when there are variates, their ecdf

        Parameters:
            ax:    the Axes for this panel
            state: the discrete state
        '''
        decorate(ax, state, 'F(x)', 1.0)
        if not state.has_variates:
            draw_step_cdf(ax, state, 'black', 2)
            return
        draw_step_cdf(ax, state, state.population_color, 8, zorder=1)
        draw_step_cdf(ax, state, 'black', 1, dashed=True, zorder=2)
        knots = np.sort(state.x[:state.i])
        levels = np.arange(1, len(knots) + 1) / len(knots)
        # knots outside the plotted range are pulled to its edges (the
        # clipping hides them), so the steps always move to the right
        x = np.r_[state.from_x, np.clip(knots, state.from_x, state.axis_hi),
                  state.axis_hi]
        y = np.r_[0, levels, levels[-1]]
        steps = ax.plot(x, y, drawstyle='steps-post',
                        color=state.sample_color, linewidth=3, zorder=3,
                        solid_capstyle='butt')
        clip_to_range(ax, state, *steps)
