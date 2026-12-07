''' The plots of iNHPP: the intensity function, the inversion of the unit-rate
event times across the cumulative intensity function, and the realizations
against it'''
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb, to_rgba
from matplotlib.patches import Rectangle

from pysimed.utils._rcompat import axis_ticks
from pysimed.viz.panels._axes_util import PAD
from pysimed.viz.panels.base import Panel
from pysimed.viz.panels.cdf_inversion import draw_dots, point_size


@dataclass
class NhppData:
    ''' What is fixed for the whole run

    Parameters:
        pwl:              the intensity function (variates._pwl.PwlIntensity)
        Es:               the unit-rate event times, one array per realization
        Ts:               the event times, one array per realization
        N:                the number of events in each realization
        t_grid:           times at which the cumulative intensity function
                          is drawn
        cif_grid:         the cumulative intensity function at t_grid
        if_ymax:          top of the intensity function plot
        inv_ymax:         top of the inversion plot
        real_ymax:        top of the realization plot
        sample_color:     color of the generated event times
        population_color: color of the intensity functions
        previous_colors:  colors of the earlier realizations
        max_inv_plotted:  inversions drawn before switching to quartiles
        stepping:         whether the run steps (the latest inversion is then
                          labeled)
        n_plots:          how many plots share the window
    '''
    pwl:              Any
    Es:               list[np.ndarray]
    Ts:               list[np.ndarray]
    N:                list[int]
    t_grid:           np.ndarray
    cif_grid:         np.ndarray
    if_ymax:          float
    inv_ymax:         float
    real_ymax:        float
    sample_color:     str
    population_color: str
    previous_colors:  list[str]
    max_inv_plotted:  int
    stepping:         bool
    n_plots:          int


@dataclass
class NhppState:
    ''' One step: the jth event of realization r

    Parameters:
        data: what is fixed for the run
        r:    the realization (0-based)
        j:    how many of its events are shown
    '''
    data: NhppData
    r:    int
    j:    int


################################################################################
def aesthetics(data: NhppData, q: int, color: Any) -> tuple[Any, float]:
    ''' The fill (with its transparency) and size of the dots for one
    realization; both depend on how many events it has

    Parameters:
        data:  the run's data
        q:     the realization (0-based)
        color: the color of its dots
    Returns:
        the translucent fill color and the dot size (tuple)
    '''
    n = data.N[q]
    alpha = 0.5 * max(0.5, 1 - n / (n + 1000))
    return to_rgba(color, alpha), point_size(n, data.n_plots)


################################################################################
def _decorate(ax:     Axes,
              data:   NhppData,
              ylabel: str,
              y_max:  float
             ) -> None:
    ''' Draw the axes as R's iNHPP does: the plot region extends 4% beyond the
    limits, the horizontal axis line runs exactly from the first to the last
    time, and the vertical axis line runs through its ticks

    Parameters:
        ax:     the Axes
        data:   the run's data
        ylabel: the label of the vertical axis (mathtext)
        y_max:  the top of the vertical axis
    '''
    lo, hi = float(data.pwl.x[0]), float(data.pwl.x[-1])
    span = hi - lo
    ax.set_xlim(lo - PAD * span, hi + PAD * span)
    ax.set_ylim(-PAD * y_max, (1 + PAD) * y_max)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    xticks = axis_ticks(lo - PAD * span, hi + PAD * span)
    tol = 1e-8 * span
    xticks = xticks[(xticks >= lo - tol) & (xticks <= hi + tol)]
    yticks = axis_ticks(-PAD * y_max, (1 + PAD) * y_max)
    ax.spines['bottom'].set_bounds(lo, hi)
    ax.spines['left'].set_bounds(float(yticks[0]), float(yticks[-1]))
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xlabel('t', fontsize=10, labelpad=2)
    ax.set_ylabel(ylabel, fontsize=10, labelpad=4)
    ax.tick_params(labelsize=9)
    ax.xaxis.set_zorder(10)
    ax.yaxis.set_zorder(10)


################################################################################
def _text_size(ax: Axes, text: Any) -> tuple[float, float]:
    ''' The width and height of a text artist, in data units

    Parameters:
        ax:   the Axes (its limits must be set)
        text: the text artist
    Returns:
        (width, height) (tuple)
    '''
    (x0, y0), (x1, y1) = ax.transData.inverted().transform(
        text.get_window_extent().get_points())
    return x1 - x0, y1 - y0


class IntensityPanel(Panel):
    ''' The intensity function, with the first j event times of the current
    realization along the horizontal axis'''

    xlim = None
    ylim = None

    ############################################################################
    def draw(self, ax: Axes, state: NhppState) -> None:
        ''' Draw the plot at one step

        Parameters:
            ax:    the Axes for this panel
            state: the step (NhppState)
        '''
        d, r, j = state.data, state.r, state.j
        _decorate(ax, d, r'$\lambda(t)$', d.if_ymax)
        ax.plot(d.pwl.x, d.pwl.y, linewidth=2, color=d.population_color,
                zorder=2, clip_on=False)
        ax.scatter(d.pwl.x, d.pwl.y, s=14, color='black', zorder=3,
                   clip_on=False)
        if j > 0:
            fill, size = aesthetics(d, r, d.sample_color)
            draw_dots(ax, d.Ts[r][:j], np.zeros(j), size, fill,
                      d.sample_color)


class InversionPanel(Panel):
    ''' The cumulative intensity function, with the inversion of the first j
    unit-rate event times of the current realization'''

    xlim = None
    ylim = None

    ############################################################################
    def draw(self, ax: Axes, state: NhppState) -> None:
        ''' Draw the plot at one step

        Parameters:
            ax:    the Axes for this panel
            state: the step (NhppState)
        '''
        d, r, j = state.data, state.r, state.j
        _decorate(ax, d, r'$\Lambda(t)$', d.inv_ymax)
        lo, hi = float(d.pwl.x[0]), float(d.pwl.x[-1])
        u_x = lo - 0.02 * (hi - lo)         # where the E points sit
        ax.plot(d.t_grid, d.cif_grid, linewidth=2, color=d.population_color,
                zorder=3, solid_capstyle='butt')
        if j > 0:
            self._inversions(ax, d, r, j, u_x, lo, hi)
        # the CIF again, a little darker, over the dashed inversion lines
        darker = tuple(0.9 * c for c in to_rgb(d.population_color))
        ax.plot(d.t_grid, d.cif_grid, linewidth=2, color=darker, zorder=3.5,
                solid_capstyle='butt')
        if j > 0:       # label the E values, above the topmost E point
            ax.text(u_x, float(d.Es[r][:j].max()), 'E', ha='center',
                    va='bottom', fontsize=10, clip_on=False, zorder=6)

    ############################################################################
    @staticmethod
    def _inversions(ax:  Axes,
                    d:   NhppData,
                    r:   int,
                    j:   int,
                    u_x: float,
                    lo:  float,
                    hi:  float
                   ) -> None:
        ''' Draw the points and dashed lines of the first j inversions

        Parameters:
            ax:  the Axes
            d:   the run's data
            r:   the realization (0-based)
            j:   how many events are shown
            u_x: where the unit-rate event times (E) are drawn
            lo:  the first time
            hi:  the last time
        '''
        fill, size = aesthetics(d, r, d.sample_color)
        E, T = d.Es[r][:j], d.Ts[r][:j]
        draw_dots(ax, np.full(j, u_x), E, size, fill, d.sample_color)
        draw_dots(ax, T, np.zeros(j), size, fill, d.sample_color)

        def dashed(es: Any, ts: Any, color: Any, width: float) -> None:
            ''' Dashed segments from E across to the CIF, then down

            Parameters:
                es:    values of E
                ts:    the times they map to
                color: color of the lines
                width: line width
            '''
            ax.hlines(es, u_x, ts, linestyles='dashed', colors=[color],
                      linewidth=width, zorder=2, clip_on=False)
            ax.vlines(ts, 0, es, linestyles='dashed', colors=[color],
                      linewidth=width, zorder=2, clip_on=False)

        if j <= d.max_inv_plotted:
            dashed(E, T, fill, 1)
        else:       # too many to draw: the quartiles, then the latest
            qE = np.quantile(E, [0, 0.25, 0.5, 0.75, 1])
            dashed(qE, d.pwl.LambdaInv(qE), '#7F7F7F', 1.5)
            dashed(E[-1:], T[-1:], fill, 1)

        if d.stepping:
            InversionPanel._label(ax, d, float(E[-1]), float(T[-1]), hi)

    ############################################################################
    @staticmethod
    def _label(ax: Axes, d: NhppData, e: float, t: float, hi: float) -> None:
        ''' Label the latest inversion "E -> t", centered over its dropped
        line (kept within the plot and clear of the "E" on the left), just
        above the CIF across the label's whole width, on a white background;
        it may extend into the margin above the plot

        Parameters:
            ax: the Axes
            d:  the run's data
            e:  the latest E
            t:  the time it maps to
            hi: the last time
        '''
        size = 10 if d.n_plots < 3 else 8.5
        label = f'{round(e, 3):g} → {round(t, 3):g}'
        text = ax.text(0, 0, label, fontsize=size, ha='center', va='bottom',
                       color=d.sample_color, clip_on=False, zorder=7)
        e_mark = ax.text(0, 0, 'E', fontsize=10)
        e_width = _text_size(ax, e_mark)[0]
        e_mark.remove()
        width, height = _text_size(ax, text)
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        half = width / 2
        pad_x, pad_y = 0.01 * (x1 - x0), 0.005 * (y1 - y0)
        left_lim = x0 + e_width + 2 * pad_x + half
        xc = min(max(t, left_lim), x1 - half - pad_x)
        yb = max(float(d.pwl.Lambda(min(xc + half + pad_x, hi))),
                 e + 0.06 * (y1 - y0)) + 0.02 * (y1 - y0)
        text.set_position((xc, yb))
        ax.add_patch(Rectangle(
            (xc - half - pad_x, yb - pad_y), width + 2 * pad_x,
            height + 2 * pad_y, facecolor='white', edgecolor='none',
            clip_on=False, zorder=6))


class RealizationPanel(Panel):
    ''' The stair-step realizations against the cumulative intensity
    function; the earlier realizations are complete and the current one has
    its first j events'''

    xlim = None
    ylim = None

    ############################################################################
    def draw(self, ax: Axes, state: NhppState) -> None:
        ''' Draw the plot at one step

        Parameters:
            ax:    the Axes for this panel
            state: the step (NhppState)
        '''
        d, r, j = state.data, state.r, state.j
        _decorate(ax, d, r'$\Lambda(t), N(t)$', d.real_ymax)
        lo, hi = float(d.pwl.x[0]), float(d.pwl.x[-1])
        # the CIF, wide in the population color with dashed black over top
        ax.plot(d.t_grid, d.cif_grid, linewidth=8, color=d.population_color,
                zorder=1, solid_capstyle='butt')
        ax.plot(d.t_grid, d.cif_grid, linewidth=1, color='black',
                linestyle='dashed', zorder=1.5)

        def stair(q: int, jj: int, color: Any, width: float) -> None:
            ''' A stair step through the first jj events of realization q,
            extended to the right end of the axis if it is complete

            Parameters:
                q:     the realization (0-based)
                jj:    how many events
                color: color of the line
                width: line width
            '''
            xs = [lo] + list(d.Ts[q][:jj])
            ys = list(range(jj + 1))
            if jj == d.N[q]:
                xs.append(hi)
                ys.append(jj)
            ax.plot(xs, ys, drawstyle='steps-post', linewidth=width,
                    color=color, zorder=3, clip_on=False)

        # earlier realizations are thinner, each in its own color, with its
        # event times as dots along the horizontal axis in that color
        for q in range(r):
            color = d.previous_colors[q]
            stair(q, d.N[q], color, 2)
            if d.N[q] > 0:
                fill, size = aesthetics(d, q, color)
                draw_dots(ax, d.Ts[q], np.zeros(d.N[q]), size, fill, color)
        # the current realization is thick and in the sample color
        stair(r, j, d.sample_color, 3)
        if j > 0:
            fill, size = aesthetics(d, r, d.sample_color)
            draw_dots(ax, d.Ts[r][:j], np.zeros(j), size, fill,
                      d.sample_color)
