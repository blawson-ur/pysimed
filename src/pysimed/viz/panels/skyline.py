''' SkylinePanel: the number in the system, the queue and the server over
time, as R's defaultPlotSkyline draws it'''
from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from pysimed.utils._rcompat import r_pretty
from pysimed.viz.panels._axes_util import trim_ticks
from pysimed.viz.panels.base import Panel

# line colors and widths, as in R's simcolors$sky
COLORS: tuple[str, str, str] = ('black', 'magenta', 'paleturquoise')
WIDTHS: tuple[float, float, float] = (1.25, 1.0, 0.75)
NAMES:  tuple[str, str, str] = ('System', 'Queue', 'Server')

# R's plot region extends 4% of the data's range beyond the data on each side;
# the axes are drawn inside it (R's axis(line = -1) and axis(line = -2), a line
# being 0.2 inch), here with the vertical axis a little left of the data so the
# lines do not run into it
PAD:         float = 0.04
X_AXIS_AT:   float = 0.4         # inches above the bottom of the region
ZERO_ABOVE: float = 0.17         # inches from the horizontal axis up to y = 0
Y_AXIS_AT:   float = 0.14        # inches right of the left of the region


class SkylineState(Protocol):
    ''' Attributes SkylinePanel reads from a state (a multiple-server queue
    also has nums_in_queue and nums_in_server, which it uses if present)'''
    times:          Sequence[float]
    nums_in_system: Sequence[int]
    n_times:        int
    end_of_sim:     bool


class SkylinePanel(Panel):
    ''' Step functions of the number in system, queue and server, with each
    one's average so far as a dashed line

    Parameters:
        rect:       the panel's rectangle on a Scene's canvas
        show:       whether to draw the system, queue and server
        max_events: how many of the most recent events to show (all of them
                    at the end of the simulation)
        title:      title above the plot
        font_scale: factor for the legend, axis and title text
        title_pad:  points between the plot and the title
        tick_scale: factor for the axis numbers alone (on top of font_scale)
        numbers_left: canvas x (hundredths of an inch from the window's left
                    edge) at which the numbers on the vertical axis begin;
                    the data starts to the right of the axis, so the curves
                    keep clear of it (None: R's placement, the axis a little
                    left of the data)
        axis_label: a label for the horizontal axis, placed just beyond its
                    right end (None for none)
        theme:      colors and font sizes
    '''

    xlim:   tuple[float, float] | None = None
    ylim:   tuple[float, float] | None = None
    border: bool = False

    ############################################################################
    def __init__(self,
                 rect:       tuple[float, float, float, float] | None = None,
                 *,
                 show:       tuple[bool, bool, bool] = (True, True, True),
                 max_events: int = 15,
                 title:      str | None = None,
                 font_scale: float = 1.0,
                 title_pad:  float = 14,
                 tick_scale: float = 1.0,
                 axis_label: str | None = None,
                 numbers_left: float | None = None,
                 **kwargs:   object
                ) -> None:
        if rect is not None:           # the panel is given R's data area; its
            x0, x1, y0, y1 = rect      # Axes is R's whole plot region, which
            w, h = (x1 - x0) * PAD, (y1 - y0) * PAD       # reaches PAD beyond
            rect = (x0 - w, x1 + w, y0 - h, y1 + h)
        super().__init__(rect, title=None, **kwargs)        # type: ignore
        self.show:       tuple[bool, bool, bool] = show
        self.max_events: int = max_events
        self.heading:    str | None = title
        self.font_scale: float = font_scale
        self.title_pad:  float = title_pad
        self.tick_scale: float = tick_scale
        self.axis_label: str | None = axis_label
        self.numbers_left: float | None = numbers_left

    ############################################################################
    def draw(self, ax: Axes, state: SkylineState) -> None:
        ''' Draw the skyline of the recent events (all of them at the end)

        Parameters:
            ax:    the Axes for this panel
            state: an object with times, nums_in_system, n_times (how many of
                   them the simulation has recorded so far) and end_of_sim
        '''
        from pysimed.stats import meanTPS
        n = state.n_times
        times = list(state.times[:n])
        in_sys = [int(v) for v in state.nums_in_system[:n]]
        # a multiple-server queue gives its own series for the queue and for
        # the servers; for one server they follow from the number in system
        in_queue = getattr(state, 'nums_in_queue', None)
        in_server = getattr(state, 'nums_in_server', None)
        series = (in_sys,
                  [int(v) for v in in_queue[:n]] if in_queue is not None
                  else [max(0, v - 1) for v in in_sys],       # in the queue
                  [int(v) for v in in_server[:n]] if in_server is not None
                  else [1 if v > 0 else 0 for v in in_sys])   # in the server
        lo = 0 if state.end_of_sim else max(n - 1 - self.max_events, 0)
        t_sub = times[lo:]
        sub = [s[lo:] for s in series]

        means = [0.0, 0.0, 0.0]
        if n > 1:
            means = [meanTPS(times, s) for s in series]
        x_range = (t_sub[0], t_sub[-1])
        top = max(sub[0])
        y_range = (-0.3 * top, max(1.5 * top, 1.25 * max(means)))
        if y_range[1] <= y_range[0]:              # nothing yet to show
            y_range = (-0.3, max(1.5, *means))
        if x_range[1] <= x_range[0]:
            x_range = (x_range[0], x_range[0] + 0.8)

        x_span, y_span = x_range[1] - x_range[0], y_range[1] - y_range[0]
        ax.set_xlim(x_range[0] - PAD * x_span, x_range[1] + PAD * x_span)
        # R's lower limit (-0.3 times the largest recent value) lets y = 0
        # drift down onto the horizontal axis, which sits at a fixed height,
        # whenever the averages stretch the range; here y = 0 always stays
        # ZERO_ABOVE inches above the axis
        assert self.rect is not None
        height = (self.rect[3] - self.rect[2]) / 100            # inches
        zero = (X_AXIS_AT + ZERO_ABOVE) / height                # axes fraction
        y_hi = y_range[1] + PAD * y_span
        ax.set_ylim(-zero / (1 - zero) * y_hi, y_hi)
        for k, s in enumerate(sub):
            if self.show[k]:
                ax.step(t_sub, s, where='post', color=COLORS[k],
                        linewidth=WIDTHS[k], zorder=3)
                if n > 1:
                    ax.plot(x_range, [means[k]] * 2, color=COLORS[k],
                            linestyle='--', linewidth=1.0, zorder=2)
        self._legend(ax)
        if self.heading:
            ax.set_title(self.heading, fontweight='bold',
                         pad=self.title_pad,
                         fontsize=(self.theme.font_small + 1)
                         * self.font_scale)
        self._axes(ax, x_range, max(top, *means))

    ############################################################################
    def _legend(self, ax: Axes) -> None:
        ''' A boxed legend across the top of the plot: each series shown, and
        the average

        Parameters:
            ax: the Axes
        '''
        handles = [Line2D([], [], color=COLORS[k], linewidth=1.0)
                   for k in range(3) if self.show[k]]
        names = [NAMES[k] for k in range(3) if self.show[k]]
        handles.append(Line2D([], [], color='black', linestyle='--',
                              linewidth=1.0))
        names.append('Avg')
        ax.legend(handles, names, loc='upper center', ncol=len(names),
                  fontsize=(self.theme.font_small - 1) * self.font_scale,
                  edgecolor='black', fancybox=False, framealpha=1,
                  borderpad=0.6, handlelength=3 * self.font_scale ** 0.5,
                  columnspacing=1.8 * self.font_scale)

    ############################################################################
    def _place_axis(self,
                    ax:      Axes,
                    x_range: tuple[float, float],
                    y_ticks: list[float]
                   ) -> float:
        ''' Put the vertical axis where its numbers begin at numbers_left, and
        start the data a little to the right of it (the data still ends where
        it does, so the curves stop in line with the queue picture's border)

        Parameters:
            ax:      the Axes
            x_range: the times shown
            y_ticks: the numbers on the vertical axis
        Returns:
            the axis's place, as a fraction of the Axes's width (float)
        '''
        from matplotlib.font_manager import FontProperties
        from matplotlib.textpath import TextToPath
        assert self.rect is not None and self.numbers_left is not None
        left, right = self.rect[0], self.rect[1]       # the whole region
        pad = (right - left) * PAD / (1 + 2 * PAD)     # R's 4% beyond the data
        data_right = right - pad
        # the numbers' width, plus the tick and the space between (matplotlib's
        # 3.5 points each)
        size = ((self.theme.font_small - 1) * self.font_scale
                * self.tick_scale)
        width_pt = max(TextToPath().get_text_width_height_descent(
            f'{v:g}', FontProperties(size=size), False)[0] for v in y_ticks)
        axis_x = self.numbers_left + (width_pt + 7.0) / 72 * 100
        data_left = axis_x + Y_AXIS_AT * 100 - 0.0     # clear of the axis
        scale = (x_range[1] - x_range[0]) / (data_right - data_left)
        ax.set_xlim(x_range[0] - (data_left - left) * scale,
                    x_range[1] + (right - data_right) * scale)
        return float((axis_x - left) / (right - left))

    ############################################################################
    def _axes(self,
              ax:      Axes,
              x_range: tuple[float, float],
              y_top:   float
             ) -> None:
        ''' The two axes, drawn apart from the plot with ticks only where
        R's pretty() puts them

        Parameters:
            ax:      the Axes
            x_range: the times shown
            y_top:   the largest value to label on the vertical axis
        '''
        assert self.rect is not None
        x0, x1, y0, y1 = self.rect                 # hundredths of an inch
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        y_ticks: list[float] = [float(v) for v in
                                range(int(np.floor(y_top)) + 1)]
        if y_ticks[-1] > 5:
            y_ticks = [float(v) for v in r_pretty(0, y_ticks[-1])]
        if len(y_ticks) < 2:                 # nothing plotted yet: R's 0 to 1
            y_ticks = [0.0, 1.0]
        y_col = Y_AXIS_AT * 100 / (x1 - x0)         # axes fraction
        if self.numbers_left is not None:
            y_col = self._place_axis(ax, x_range, y_ticks)
        lo, hi = ax.get_xlim()
        # a last tick beyond the data is left off (as in ssqvis)
        pretty, _ = trim_ticks([float(v) for v in r_pretty(*x_range)],
                               x_range[1])
        # the axis line begins at the vertical axis, except that while 0 is
        # still on the axis (even once the times have begun to shift) it
        # begins at 0: no line left of 0. The extra shows only when 0 is gone.
        # A time (and its tick) left of where the line begins is not drawn
        start = lo + y_col * (hi - lo)
        if 0.0 in pretty and start <= 0.0 <= hi:
            start = 0.0
        x_ticks = [v for v in pretty if start <= v <= hi]
        ax.set_xticks(x_ticks)
        ax.set_yticks(y_ticks)
        ax.spines['bottom'].set_position(('axes', X_AXIS_AT * 100 / (y1 - y0)))
        ax.spines['left'].set_position(('axes', y_col))
        # the horizontal axis runs from the vertical one to where the curves
        # stop (the right edge of the data, in line with the border of the
        # queue picture above), so it is the same length in every frame
        # whatever the ticks that happen to fall in it
        end = x_range[1]
        ax.spines['bottom'].set_bounds(start, end)
        if self.axis_label:
            ax.annotate(self.axis_label, xy=(end, X_AXIS_AT * 100 / (y1 - y0)),
                        xycoords=('data', 'axes fraction'), xytext=(4, 0),
                        textcoords='offset points', ha='left', va='center',
                        annotation_clip=False,
                        fontsize=(self.theme.font_small + 1) * self.font_scale)
        ax.spines['left'].set_bounds(0, max(y_ticks))
        ax.set_xticklabels([f'{v:g}' for v in x_ticks])
        ax.tick_params(labelsize=(self.theme.font_small - 1)
                       * self.font_scale * self.tick_scale)
