''' CdfInversionPanel: the cdf with dashed inversion lines from each u'''
from __future__ import annotations

import math
from typing import Any, cast

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.colors import to_rgba
from matplotlib.patches import Rectangle

from pysimed.viz.panels._axes_util import decorate, place_mapping_text
from pysimed.viz.panels.base import Panel

STACK_IN: float = 0.474   # height of the variates under the axis, in inches
                          # (one plot; as in R it shrinks when plots share
                          # the window)


################################################################################
def layout_cex(n_plots: int) -> float:
    ''' Size factor R applies when plots are stacked (par mfrow)

    Parameters:
        n_plots: the number of plots stacked in the window
    Returns:
        1 for one plot, 0.83 for two, and 0.66 for three (float)
    '''
    return {1: 1.0, 2: 0.83}.get(n_plots, 0.66)


################################################################################
def point_size(n: int, n_plots: int = 1) -> float:
    ''' Marker area for the inversion points

    The points shrink as the number of u values grows, and as more plots
    share the window, as in R.

    Parameters:
        n:       the number of u values
        n_plots: the number of plots stacked in the window
    Returns:
        the scatter marker area in points squared (float)
    '''
    cex = 0.8 if n <= 50 else 0.8 - math.log10(n / 10) / 10
    return (7.5 * cex * layout_cex(n_plots)) ** 2


################################################################################
def draw_dots(ax:      Axes,
              x:       Any,
              y:       Any,
              size:    float,
              fill:    Any,
              outline: Any
             ) -> None:
    ''' Draw inversion points the way R does: a small translucent solid dot
    inside a hollow thin-lined circle, so what lies beneath still shows

    Parameters:
        ax:      the Axes (the points are never clipped)
        x:       x positions
        y:       y positions
        size:    marker area of the outline circle in points squared
        fill:    color of the solid dot (with its transparency)
        outline: color of the circle
    '''
    ax.scatter(x, y, s=size * 4 / 9, facecolor=fill, edgecolor='none',
               zorder=4, clip_on=False)
    ax.scatter(x, y, s=size, facecolor='none', edgecolor=outline,
               linewidths=0.75, zorder=4, clip_on=False)


class CdfInversionPanel(Panel):
    ''' Population cdf, with u values on the left and variates on the axis

    Expects a state with: i, u, x, ppf, grid_x, grid_cdf, from_x, to_x,
    min_q, max_q, hist_edges, hist_density, max_inv_plotted, sample_color,
    population_color and n_plots.
    '''

    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = None

    ############################################################################
    def draw(self, ax: Axes, state: Any) -> None:
        ''' Draw the cdf and the inversions shown at this step

        Parameters:
            ax:    the Axes for this panel
            state: the inversion state
        '''
        n, i = len(state.u), state.i
        lwd = max(2, round(math.log10(max(n, 1))))
        u_x = state.axis_lo - 0.02 * (state.axis_hi - state.axis_lo)
        size = point_size(n, state.n_plots)
        alpha = 0.5 * max(0.5, 1 - n / (n + 1000))
        fill = to_rgba(state.sample_color, alpha)
        decorate(ax, state, 'F(x)', 1.0)

        def invert(y: float, x: float, color: Any, edge: Any,
                   line: Any, width: float) -> None:
            ''' Draw one inversion: u point, dashed lines, variate point

            Parameters:
                y:     the u value
                x:     the variate
                color: fill of the points
                edge:  outline of the points
                line:  color of the dashed lines
                width: width of the dashed lines
            '''
            dash = dict(linestyle='--', linewidth=width, color=line,
                        clip_on=False, zorder=2)
            draw_dots(ax, [u_x], [y], size, color, edge)
            if state.min_q <= y <= state.max_q:
                ax.plot([u_x, x], [y, y], **dash)
                ax.plot([x, x], [y, 0], **dash)
                draw_dots(ax, [x], [0], size, color, edge)
            elif y > state.max_q:
                ax.plot([u_x, state.to_x], [y, y], **dash)
            else:
                ax.plot([u_x, state.from_x], [y, y], **dash)

        if i >= state.max_inv_plotted:      # too many lines: show quartiles
            grey = to_rgba('#7F7F7F', 0.5 if n < 150 else 0.35)
            for q in np.quantile(state.u[:i], [0, 0.25, 0.5, 0.75, 1]):
                invert(q, float(state.ppf(q)), grey, '#7F7F7F', '#7F7F7F', 1.5)
            # every u gets a dot at the left; a variate gets one on the axis
            # only if its u is inside the plotted quantiles (as for a single
            # inversion), so none appear beyond the dotted limits
            u_j, x_j = state.u[:i], state.x[:i]
            inside = (u_j >= state.min_q) & (u_j <= state.max_q)
            draw_dots(ax, np.full(i, u_x), u_j, size, fill,
                      state.sample_color)
            draw_dots(ax, x_j[inside], np.zeros(int(inside.sum())), size,
                      fill, state.sample_color)
            first = i - 1
        else:
            first = 0
        for j in range(first, i):
            invert(state.u[j], state.x[j], fill, state.sample_color, fill, 1)

        if n == 1:
            u, x = float(state.u[0]), float(state.x[0])
            place_mapping_text(
                ax, state, f'{round(u, 3):g} \u2192 {round(x, 3):g}', u, x,
                lambda v: np.interp(v, state.grid_x, state.grid_cdf))
        ax.plot(state.grid_x, state.grid_cdf, color=state.population_color,
                linewidth=lwd, zorder=3, solid_capstyle='butt')
        ax.text(u_x, max(state.u) + 0.045, 'u', ha='center', va='bottom',
                clip_on=False, fontsize=10)
        self._under_axis(ax, state, fill, n)

    ############################################################################
    @staticmethod
    def _under_axis(ax: Axes, state: Any, fill: Any, n: int) -> None:
        ''' Draw the upside-down histogram of the variates below the axis

        Parameters:
            ax:    the Axes
            state: the inversion state
            fill:  the translucent sample color
            n:     the number of u values
        '''
        if n <= 1 or state.hist_edges is None:
            return
        edges, dens = state.hist_edges, state.hist_density
        figure = cast(Figure, ax.figure)
        axes_in = ax.get_position().height * figure.get_figheight()
        stack = STACK_IN * layout_cex(state.n_plots) / axes_in  # of the axes
        for lo, hi, d in zip(edges[:-1], edges[1:], dens):
            lo, hi = max(lo, state.from_x), min(hi, state.to_x)
            if d == 0 or hi <= lo:
                continue
            h = stack * d / dens.max()
            ax.add_patch(Rectangle(
                (lo, -h), hi - lo, h, facecolor=fill, edgecolor='none',
                clip_on=False, transform=ax.get_xaxis_transform(),
                zorder=1))
