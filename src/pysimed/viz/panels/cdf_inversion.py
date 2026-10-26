''' CdfInversionPanel: the cdf with dashed inversion lines from each u'''
from __future__ import annotations

import math
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from matplotlib.patches import Rectangle

from pysimed.viz.panels._axes_util import decorate
from pysimed.viz.panels.base import Panel

STACK: float = 0.14       # height of the histogram under the axis (fraction)


def point_size(n: int) -> float:
    ''' Marker area for the inversion points, shrinking as n grows

    Parameters:
        n: the number of u values
    Returns:
        the scatter marker area in points squared (float)
    '''
    cex = 0.8 if n <= 50 else 0.8 - math.log10(n / 10) / 10
    return (7.5 * cex) ** 2


class CdfInversionPanel(Panel):
    ''' Population cdf, with u values on the left and variates on the axis

    Expects a state with: i, u, x, ppf, grid_x, grid_cdf, from_x, to_x,
    min_q, max_q, hist_edges, hist_density, max_inv_plotted, sample_color
    and population_color.
    '''

    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = (0, 1)

    def draw(self, ax: Axes, state: Any) -> None:
        ''' Draw the cdf and the inversions shown at this step

        Parameters:
            ax:    the Axes for this panel
            state: the inversion state
        '''
        n, i = len(state.u), state.i
        lwd = max(2, round(math.log10(max(n, 1))))
        u_x = state.from_x - 0.02 * (state.to_x - state.from_x)
        size = point_size(n)
        alpha = 0.5 * max(0.5, 1 - n / (n + 1000))
        fill = to_rgba(state.sample_color, alpha)
        decorate(ax, state, 'F(x)', 1.0, STACK if n > 1 else 0.0)
        ax.set_ylim(0, 1)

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
            dot = dict(s=size, facecolor=color, edgecolor=edge, zorder=4,
                       clip_on=False)
            ax.scatter([u_x], [y], **dot)
            if state.min_q <= y <= state.max_q:
                ax.plot([u_x, x], [y, y], **dash)
                ax.plot([x, x], [y, 0], **dash)
                ax.scatter([x], [0], **dot)
            elif y > state.max_q:
                ax.plot([u_x, state.to_x], [y, y], **dash)
            else:
                ax.plot([u_x, state.from_x], [y, y], **dash)

        if i >= state.max_inv_plotted:      # too many lines: show quartiles
            grey = to_rgba('#7F7F7F', 0.5 if n < 150 else 0.35)
            for q in np.quantile(state.u[:i], [0, 0.25, 0.5, 0.75, 1]):
                invert(q, float(state.ppf(q)), grey, '#7F7F7F', '#7F7F7F', 1.5)
            for j in range(i):
                ax.scatter([u_x, state.x[j]], [state.u[j], 0], s=size,
                           facecolor=fill, edgecolor=state.sample_color,
                           zorder=4, clip_on=False)
            first = i - 1
        else:
            first = 0
        for j in range(first, i):
            invert(state.u[j], state.x[j], fill, state.sample_color, fill, 1)

        if n == 1:
            ax.text(0.75 * (state.from_x + state.to_x), 0.1,
                    f'{state.u[0]:.3f} → {state.x[0]:.3f}',
                    color=state.sample_color, fontsize=10, ha='center')
        ax.plot(state.grid_x, state.grid_cdf, color=state.population_color,
                linewidth=lwd, zorder=3, solid_capstyle='butt')
        ax.text(u_x, max(state.u) + 0.045, 'u', ha='center', va='bottom',
                clip_on=False, fontsize=10)
        self._under_axis(ax, state, fill, n)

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
        top = -0.03
        for lo, hi, d in zip(edges[:-1], edges[1:], dens):
            lo, hi = max(lo, state.from_x), min(hi, state.to_x)
            if d == 0 or hi <= lo:
                continue
            h = STACK * d / dens.max()
            ax.add_patch(Rectangle(
                (lo, top - h), hi - lo, h, facecolor=fill, edgecolor='none',
                clip_on=False, transform=ax.get_xaxis_transform(),
                zorder=1))
