''' SsqvisPanel: the window of R's ssqvis, except for the skyline

R's ssqvis draws the whole window on a canvas of 200 by 200 units, in
regions (the top pane with the calendar and the inversion of a U(0,1), the
queue, the statistics tables), each region with its own 0 to 200 coordinates.
This panel does the same on one Axes: a Region maps a region's coordinates to
the canvas, and the drawing follows R's code.
'''
from __future__ import annotations

import math
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

from pysimed.utils._rcompat import r_pretty
from pysimed.viz import primitives as P
from pysimed.viz.panels._axes_util import trim_ticks
from pysimed.viz.panels.base import Panel

# R's regions of the window: (xmin, xmax, ymin, ymax) on the 200 x 200 canvas
CALENDAR_PLOT: tuple[float, float, float, float] = (10, 190, 135, 190)
QUEUE_PLOT:    tuple[float, float, float, float] = (10, 190, 88, 130)
SKYLINE_PLOT:  tuple[float, float, float, float] = (20, 114, 22, 74)
# the two cards of the bottom pane: the left one starts under the left of the
# queue's panel and the right one ends under its right, with a gap between
SKYLINE_BG:    tuple[float, float, float, float] = (10, 123, 14, 85)
STATS_BG:      tuple[float, float, float, float] = (127, 190, 14, 85)
UP_ARROW_PLOT: tuple[float, float, float, float] = (65, 70, 126, 136)
UP_ARROW_X = 67.5      # where R draws the arrow up from the clock

CAL_W, CAL_H = CALENDAR_PLOT[1] - CALENDAR_PLOT[0], \
    CALENDAR_PLOT[3] - CALENDAR_PLOT[2]


################################################################################
def _add(region: tuple[float, float, float, float],
         shift:  tuple[float, float, float, float]
        ) -> tuple[float, float, float, float]:
    ''' R's "plot range + c(...)"

    Parameters:
        region: a region
        shift:  what to add to each of its four numbers
    Returns:
        the shifted region (tuple)
    '''
    return (region[0] + shift[0], region[1] + shift[1],
            region[2] + shift[2], region[3] + shift[3])


CHYRON = _add(CALENDAR_PLOT, (0, 0, CAL_H - 6, 0))
# the calendar, plot and boxes are moved left by LEFT so that the gaps beside
# the calendar and beside the U boxes are the same size
LEFT = 2.86
# (the calendar's top is level with the top of the "No Active Generation"
# rectangle, which is what the -7.87 is for)
BOX1 = _add(CALENDAR_PLOT,
            (0.01 * CAL_W - LEFT, -0.75 * CAL_W - LEFT, 0, -7.87))
BOX2 = _add(CALENDAR_PLOT, (0.25 * CAL_W - LEFT, -0.24 * CAL_W - LEFT, 0, -5))
BOX3 = _add(CALENDAR_PLOT, (0.76 * CAL_W - LEFT, -0.01 * CAL_W - LEFT, 0, -9))
BOX2_PLOT = _add(BOX2, (10, -5, 20, -10))
BOX2_TIME = _add(BOX2, (10, -5, 10, 0))
BOX2_TIME = (BOX2_TIME[0], BOX2_TIME[1], BOX2_TIME[2], BOX2_TIME[2] + 10)
# the two tables, stacked with a gap, and the same white space (about 21
# pixels) between them and the card's border on every side
TPS_STATS: tuple[float, float, float, float] = (132, 185, 52.45, 79.4)
BOO_STATS: tuple[float, float, float, float] = (132, 185, 21.55, 48.45)

# colors, as in R's simcolors
ARRIVAL_COLOR = '#98F5FF'          # cadetblue1
SERVICE_COLOR = '#FFA500'          # orange1
U_COLOR = '#FF83FA'                # orchid1
JOB_COLOR = '#383838'              # grey22
BUSY_COLOR = '#7FFF00'             # chartreuse
PENDING_COLOR = '#FFA500'          # orange
IDLE_COLOR = 'red'
PROGRESS_BACK = '#A9A9A9'          # darkgrey
PROGRESS_FILL = '#262626'          # grey15
BACKGROUND = '#F2F2F2'             # rgb(0.95, 0.95, 0.95)
HEADER_COLOR = '#838B8B'           # lightsteelblue4
TABLE_HEAD = '#D3D3D3'             # lightgrey

# a region's text size, as R's: a "size" of n is worth 0.66 n points on the 5.5
# inch window R opens; the default font here is wider than R's, so a little
# less
POINTS_PER_SIZE = 0.55
SERVER_HALF = 19.8     # half the server's width, in the queue's local units
ARRIVAL_MID = 14      # the arrival box's half-width and middle, in local units
FITS = 16.0           # characters of r/a text (as tex) that fit at full size
LABEL = 1.4           # the r, a, s and c labels, larger still
BIG = 1.25            # the middle pane's text, larger than the rest
R_WIDTH = 5.5         # inches, R's window


################################################################################
def fmt(x: float | None) -> str:
    ''' R's pround for a number to display: a whole number as it is, others
    rounded to three places; infinity as "Inf" and a missing value as "-"

    Parameters:
        x: the number
    Returns:
        the text (str)
    '''
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return '-'
    if math.isinf(x):
        return 'Inf'
    if x == math.floor(x):
        return str(int(x))
    return f'{round(x, 3):.3f}'


# The panes are drawn in other proportions than R's 5.5 by 6 inch window gives
# them (ours is wider): R's y values are stretched piecewise, each (from, to,
# factor) below stretching the R units from..to by factor, and the canvas is
# Y_TOTAL units high, not 200. The top pane is then about 750 by 240 pixels and
# the queue 750 by 180, as in R's window; the empty bottom margin is trimmed
STRETCH: tuple[tuple[float, float, float], ...] = (
    (0, 18, 0.5), (18, 88, 1.0), (88, 130, 1.16), (130, 135, 1.0),
    (135, 190, 1.16), (190, 200, 1.0))


################################################################################
def stretch(y: float) -> float:
    ''' R's y on the canvas, with the panes stretched

    Parameters:
        y: a y value on R's 200 by 200 canvas
    Returns:
        the y on ours (float)
    '''
    total = 0.0
    for low, high, factor in STRETCH:
        total += (min(y, high) - low) * factor if y > low else 0.0
    return total


Y_TOTAL: float = stretch(200)


class Region:
    ''' One of R's regions: maps its own 0 to 200 coordinates to the canvas

    Parameters:
        dims: (xmin, xmax, ymin, ymax) of the region on the canvas
    '''

    ############################################################################
    def __init__(self, dims: tuple[float, float, float, float]) -> None:
        self.x0, self.x1, y0, y1 = dims
        self.y0, self.y1 = stretch(y0), stretch(y1)
        self.sx = (self.x1 - self.x0) / 200
        self.sy = (self.y1 - self.y0) / 200

    ############################################################################
    def x(self, lx: float) -> float:
        ''' Canvas x of a local x'''
        return self.x0 + lx * self.sx

    ############################################################################
    def y(self, ly: float) -> float:
        ''' Canvas y of a local y'''
        return self.y0 + ly * self.sy

    ############################################################################
    def plot(self,
             xlim: tuple[float, float],
             ylim: tuple[float, float]
            ) -> tuple[Any, Any]:
        ''' The coordinates of a plot filling the region, as R's plot() has
        them (the limits padded by 4%)

        Parameters:
            xlim: the horizontal data limits
            ylim: the vertical data limits
        Returns:
            functions taking a data x (or y) to the canvas (tuple)
        '''
        dx, dy = xlim[1] - xlim[0], ylim[1] - ylim[0]
        return (lambda v: self.x0 + (self.x1 - self.x0)
                * (v - xlim[0] + 0.04 * dx) / (1.08 * dx),
                lambda v: self.y0 + (self.y1 - self.y0)
                * (v - ylim[0] + 0.04 * dy) / (1.08 * dy))


class SsqvisPanel(Panel):
    ''' The window of ssqvis except the skyline's plot

    Parameters:
        rect:       the panel's rectangle on the Scene's canvas
        title:      the title over the window, or None
        font_scale: how much larger than R's 5.5-inch window this one is
        width_in:   the window's width in inches (the server keeps R's width)
    '''

    xlim:   tuple[float, float] | None = (0, 200)
    ylim:   tuple[float, float] | None = (0, Y_TOTAL)
    border: bool = False

    ############################################################################
    def __init__(self,
                 rect:       tuple[float, float, float, float],
                 *,
                 title:      str | None,
                 font_scale: float,
                 width_in:   float = R_WIDTH
                ) -> None:
        super().__init__(rect, title=None)
        self.width_in:   float = width_in
        self.heading:    str | None = title
        self.font_scale: float = font_scale

    ############################################################################
    @property
    def pt(self) -> float:
        ''' Points in one unit of R's text "size" (float)'''
        return POINTS_PER_SIZE * self.font_scale

    ############################################################################
    def _per_cm(self) -> tuple[float, float]:
        ''' Canvas units in a centimeter of the printed window (R's arrow
        heads are sized in centimeters)

        Returns:
            (x units, y units) (tuple)
        '''
        assert self.rect is not None
        x0, x1, y0, y1 = self.rect
        return (200 / ((x1 - x0) / 100 * 2.54),
                Y_TOTAL / ((y1 - y0) / 100 * 2.54))

    ############################################################################
    def _box(self,
             ax:     Axes,
             reg:    Region,
             text:   str,
             mw:     float,
             mh:     float,
             hw:     float,
             hh:     float | None = None,
             *,
             size:   float = 15,
             color:  str = 'black',
             bg:     str | None = None,
             weight: str = 'normal',
             style:  str = 'normal',
             tyd:    float = 0.0,
             va:     str = 'center'
            ) -> None:
        ''' R's TextBox: text in a (possibly filled) box, in a region's
        coordinates

        Parameters:
            ax:     the Axes
            reg:    the region
            text:   the text
            mw:     x of the middle of the box
            mh:     y of the middle of the box
            hw:     half the box's width
            hh:     half the box's height (default hw)
            size:   R's font size
            color:  text color
            bg:     the box's background, or None for text alone
            weight: font weight
            style:  font style
            tyd:    how far to move the text up, in half-heights
            va:     the text's vertical alignment
        '''
        hh = hw if hh is None else hh
        mw = max(min(mw, 200 - hw), hw)           # R keeps the box inside
        mh = max(min(mh, 200 - hh), hh)
        P.text_box(ax, text, reg.x(mw), reg.y(mh + hh * tyd), hw * reg.sx,
                   hh * reg.sy, bg=bg, color=color, size=size * self.pt,
                   limit=None, va=va, weight=weight, style=style)
        if tyd and bg is not None:              # the box itself stays put
            pass

    ############################################################################
    def _filled(self,
                ax:     Axes,
                reg:    Region,
                dims:   tuple[float, float, float, float],
                color:  str | None,
                edge:   str | None = None
               ) -> None:
        ''' A rectangle in a region's coordinates

        Parameters:
            ax:    the Axes
            reg:   the region
            dims:  (xmin, xmax, ymin, ymax) in the region's coordinates
            color: fill color, or None
            edge:  edge color, or None
        '''
        ax.add_patch(Rectangle(
            (reg.x(dims[0]), reg.y(dims[2])), (dims[1] - dims[0]) * reg.sx,
            (dims[3] - dims[2]) * reg.sy, facecolor=color or 'none',
            edgecolor=edge or 'none', linewidth=1.5, zorder=1,
            clip_on=False))

    ############################################################################
    def _point(self,
               ax:    Axes,
               x:     float,
               y:     float,
               color: str
              ) -> None:
        ''' R's DrawPoint: a filled circle with a black outline

        Parameters:
            ax:    the Axes
            x:     canvas x
            y:     canvas y
            color: fill color
        '''
        ax.scatter([x], [y], s=(5.2 * self.font_scale) ** 2, color=color,
                   edgecolors='black', linewidths=0.8, zorder=6,
                   clip_on=False)

    ############################################################################
    def _arrow(self,
               ax:  Axes,
               reg: Region,
               x0:  float,
               y0:  float,
               x1:  float,
               y1:  float,
               zorder: float | None = None,
               x:   float | None = None
              ) -> None:
        ''' R's Arrows, in a region's coordinates

        Parameters:
            ax:  the Axes
            reg: the region
            x0:  x of the start
            y0:  y of the start
            x1:  x of the end
            y1:  y of the end
            zorder: drawing order (None: the default)
            x:      if given, the canvas x of a vertical arrow (instead of
                    x0 and x1)
        '''
        xs = (reg.x(x0), reg.x(x1)) if x is None else (x, x)
        P.arrow(ax, xs[0], reg.y(y0), xs[1], reg.y(y1),
                per_cm=self._per_cm(), zorder=zorder)

    ############################################################################
    def draw(self, ax: Axes, state: Any) -> None:
        ''' Draw the window as of one pause

        Parameters:
            ax:    the Axes for this panel (canvas coordinates 0 to 200)
            state: the VisFrame
        '''
        P.blank_axes(ax, ylim=(0, Y_TOTAL))
        if self.heading:
            # centered between the top of the window and the banner
            ax.text(100, (Y_TOTAL + stretch(190)) / 2, self.heading,
                    ha='center', va='center',
                    fontsize=0.975 * 12 * self.font_scale)
        self._top(ax, state)
        self._queue(ax, state.queue, self._time_x())
        self._skyline_card(ax)
        self._stats(ax, state)

    # -- the top pane --------------------------------------------------------
    ############################################################################
    def _top(self, ax: Axes, f: Any) -> None:
        ''' The chyron, the calendar, the inversion plot and the timeline

        Parameters:
            ax: the Axes
            f:  the VisFrame
        '''
        whole = Region(CALENDAR_PLOT)
        self._filled(ax, whole, (0, 200, 0, 200), BACKGROUND, BACKGROUND)
        chy = Region(CHYRON)
        self._box(ax, chy, f.chyron, 100, 100, 100, 100, bg='#363636',
                  color='white', weight='bold', size=11.5)
        self._calendar(ax, f)
        top = 0.0
        if f.idf is None:
            reg = Region(_add(BOX2_PLOT, (-10, 10, -6, 6)))
            self._filled(ax, reg, (0, 200, 0, 200), None, 'grey')
            self._box(ax, reg, 'No Active \nGeneration', 100, 100, 100, 100,
                      size=15)
        else:
            top = self._idf(ax, f.idf)
            self._boxes(ax, f)
        self._timeline(ax, f.timeline, top)

    ############################################################################
    def _calendar(self, ax: Axes, f: Any) -> None:
        ''' The calendar box and the new calendar time under it

        Parameters:
            ax: the Axes
            f:  the VisFrame
        '''
        reg = Region(BOX1)
        cal = f.calendar
        arr = 'yellow' if cal.highlight[0] else ARRIVAL_COLOR
        svc = 'yellow' if cal.highlight[1] else SERVICE_COLOR
        self._box(ax, reg, '', 100, 110, 75, 75, bg='white')
        self._box(ax, reg, 'Calendar', 100, 180, 75, 15, color='white',
                  bg=HEADER_COLOR, size=15)
        if cal.encircle[0]:
            self._box(ax, reg, '', 100, 120, 67.5, 20, bg='blue')
        if cal.encircle[1]:
            self._box(ax, reg, '', 100, 60, 67.5, 20, bg='blue')
        self._box(ax, reg, 'Next Arrival', 100, 150, 100, 10, size=12)
        self._box(ax, reg, 'Next Completion', 100, 88, 100, 10, size=12)
        self._box(ax, reg, f'a = {fmt(cal.arrival)}', 100, 120, 60, 15,
                  bg=arr, size=12)
        self._box(ax, reg, f'c = {fmt(cal.completion)}', 100, 60, 60, 15,
                  bg=svc, size=12)
        if f.tease is not None:
            self._box(ax, reg, f.tease, 100, 20, 60, 15, bg='yellow', size=12)

    ############################################################################
    def _boxes(self, ax: Axes, f: Any) -> None:
        ''' The boxes at the right showing the U(0,1), the variate generated
        and the new calendar time

        Parameters:
            ax: the Axes
            f:  the VisFrame
        '''
        reg = Region(BOX3)
        if not math.isnan(f.box_u):
            self._box(ax, reg, 'U(0,1)', 125, 175, 75, 20, bg=U_COLOR,
                      size=12, tyd=0.3)
            self._box(ax, reg, fmt(f.box_u), 125, 155, 37.5, 15, bg='white',
                      size=12)
            self._arrow(ax, reg, 50, 175, 15, 163)
        if f.box_new is not None:
            title, value = f.box_new
            self._box(ax, reg, title, 125, 110, 75, 20, size=12, tyd=0.3,
                      bg=ARRIVAL_COLOR if title.endswith('r') else
                      SERVICE_COLOR)
            self._box(ax, reg, fmt(value), 125, 90, 37.5, 15, bg='white',
                      size=12)
            self._arrow(ax, reg, 0, 110, 35, 110)
        if f.box_when is not None:
            title, text = f.box_when
            self._box(ax, reg, title, 125, 38, 75, 20, bg='yellow', size=12,
                      tyd=0.3)
            self._box(ax, reg, text, 125, 18, 56.25, 15, bg='white', size=12)
            self._arrow(ax, reg, 70, 96, 70, 66, zorder=3.5)

    ############################################################################
    def _time_x(self) -> float:
        ''' Canvas x of the leftmost time on the timeline

        Returns:
            the x (float)
        '''
        return self._plot_x(Region(BOX2_TIME), 0.0, 1.0)[0](0.0)

    ############################################################################
    def _dot(self) -> tuple[float, float]:
        ''' The radius of one of the dots, in canvas units

        Returns:
            (x units, y units) (tuple)
        '''
        assert self.rect is not None
        radius = (5.2 * self.font_scale / 2 + 0.4) * 100 / 72     # hundredths
        return (radius / ((self.rect[1] - self.rect[0]) / 200),
                radius / ((self.rect[3] - self.rect[2]) / Y_TOTAL))

    ############################################################################
    def _plot_x(self,
                reg: Region,
                lo:  float,
                hi:  float
               ) -> tuple[Any, float]:
        ''' The horizontal axis of the cdf (and the timeline under it): R's
        plot() limits, but with room between the vertical axis and the
        variate 0 for the U(0,1) dot to sit beside the axis, not on it

        Parameters:
            reg: the plot's region
            lo:  the smallest data x
            hi:  the largest data x
        Returns:
            a function taking a data x to the canvas, and the canvas x of
            the vertical axis (tuple)
        '''
        fx0, _ = reg.plot((lo, hi), (0, 1))
        left, right = fx0(lo), fx0(hi)
        room = 2 * self._dot()[0] + 1.5
        return (lambda v: left + room + (v - lo) / (hi - lo)
                * (right - left - room)), left

    ############################################################################
    @staticmethod
    def _trim(ticks: list[float], hi: float) -> tuple[list[float], float]:
        ''' Leave off a last tick beyond the plotted range, but let the axis
        run most of the way out to it

        Parameters:
            ticks: the ticks, in data units
            hi:    the largest data x plotted
        Returns:
            the ticks to draw and the data x where the axis line ends (tuple)
        '''
        return trim_ticks(ticks, hi)

    ############################################################################
    def _axis_bottom(self,
                     ax:     Axes,
                     fx:     Any,
                     y:      float,
                     ticks:  list[float],
                     labels: list[str],
                     line:   bool = True,
                     end:    float | None = None
                    ) -> None:
        ''' A horizontal axis with ticks pointing down and labels below

        Parameters:
            ax:     the Axes
            fx:     data x to canvas x
            y:      canvas y of the axis
            ticks:  data x of the ticks
            labels: their labels
            line:   draw the axis line too
            end:    data x where the axis line ends (default: the last tick)
        '''
        inch_y = 200 / ((self.rect[3] - self.rect[2]) / 100)    # type: ignore
        tick = 0.1 * self.font_scale * inch_y / 1.0 * 0.5
        if line and ticks:
            ax.plot([fx(ticks[0]), fx(ticks[-1] if end is None else end)],
                    [y, y], color='black',
                    linewidth=0.8, zorder=5, clip_on=False)
        for t, label in zip(ticks, labels):
            ax.plot([fx(t)] * 2, [y, y - tick], color='black',
                    linewidth=0.8, zorder=5, clip_on=False)
            ax.text(fx(t), y - tick * 1.3, label, ha='center', va='top',
                    fontsize=0.825 * 12 * self.font_scale * 0.7, zorder=5)

    ############################################################################
    def _idf(self, ax: Axes, idf: Any) -> float:
        ''' The cdf of the interarrival or service time with the u inverted

        Parameters:
            ax:  the Axes
            idf: the Idf
        Returns:
            the canvas y of the cdf's horizontal axis (float)
        '''
        under = Region(_add(BOX2_PLOT, (-16, 16, -8, 8)))
        self._filled(ax, under, (0, 200, 0, 200), BACKGROUND, BACKGROUND)
        what = 'Interarrival' if idf.is_arrival else 'Service'
        self._box(ax, Region(_add(BOX2, (-2, 2, 0, 0))),
                  f'{what} CDF: {idf.title}', 100, 180, 100, 10, size=12,
                  weight='bold')
        time_max = idf.gx_range[1]
        gy = (-0.05, 1.0) if idf.u > 0.1 else (-0.2, 1.0)
        reg = Region(BOX2_PLOT)
        _, fy = reg.plot((idf.gx_range[0], idf.gx_range[1]), gy)
        fx, left = self._plot_x(reg, min(0.0, idf.gx_range[0]),
                                idf.gx_range[1])
        color = ARRIVAL_COLOR if idf.is_arrival else SERVICE_COLOR
        # the axes
        ticks, end = self._trim([float(v) for v in r_pretty(0, time_max)],
                                time_max)
        self._axis_bottom(ax, fx, fy(gy[0]), ticks,
                          [f'{v:g}' for v in ticks], end=end)
        ax.text(fx(end) + 1.8, fy(gy[0]),
                'r' if idf.is_arrival else 's', ha='left', va='center',
                fontsize=0.825 * 12 * self.font_scale * 0.7)
        yt = [0, 0.25, 0.5, 0.75, 1]
        ax.plot([left] * 2, [fy(0), fy(1)], color='black',
                linewidth=0.8, zorder=5)
        for v in yt:
            ax.plot([left, left - 2], [fy(v)] * 2, color='black',
                    linewidth=0.8, zorder=5)
            ax.text(left - 3, fy(v), f'{v:.2f}', ha='right',
                    va='center', fontsize=0.825 * 12 * self.font_scale * 0.7)
        # the dashed inversion lines, then the points, then the curve
        x = idf.x
        if not math.isnan(x):
            dash: dict[str, Any] = dict(color='red', linestyle='--',
                                        linewidth=0.8, zorder=3)
            rx, ry = self._dot()
            ax.plot([left + 2 * rx + 1.2, fx(min(x, time_max))],
                    [fy(idf.u)] * 2, **dash)
            if x < time_max:
                ax.plot([fx(x)] * 2, [fy(gy[0]) + 2 * ry + 1.2, fy(idf.u)],
                        **dash)
        rx, ry = self._dot()
        self._point(ax, left + rx + 0.4, fy(idf.u), U_COLOR)
        if not math.isnan(x) and x < time_max:
            self._point(ax, fx(x), fy(gy[0]) + ry + 0.4, color)
        curve = np.asarray(idf.curve_x, float)
        ys = np.linspace(0, 1, len(curve))
        ok = np.isfinite(curve)
        line, = ax.plot([fx(v) for v in curve[ok]], [fy(v) for v in ys[ok]],
                        color=color, linewidth=1.5, zorder=4)
        line.set_clip_path(Rectangle((reg.x0, reg.y0), reg.x1 - reg.x0,
                                     reg.y1 - reg.y0,
                                     transform=ax.transData))
        return fy(gy[0])

    ############################################################################
    def _timeline(self, ax: Axes, tl: Any, top: float) -> None:
        ''' The timeline under the inversion plot

        Parameters:
            ax: the Axes
            tl: the Timeline
            top: canvas y where the dashed line up to the cdf stops (the cdf's
                 horizontal axis)
        '''
        under = Region(_add(BOX2_TIME, (-5, 11, -6.5, -6.5)))
        self._filled(ax, under, (0, 200, 0, 200), None, None)
        max_x = tl.time + tl.max_time
        reg = Region(BOX2_TIME)
        _, fy = reg.plot((tl.time, max_x), (0, 1))
        fx, _ = self._plot_x(reg, tl.time, max_x)
        pts, end = self._trim([float(v) for v in r_pretty(0, tl.max_time)],
                              tl.max_time)
        self._axis_bottom(ax, fx, fy(0), [tl.time + v for v in pts],
                          [fmt(tl.time + v) for v in pts],
                          end=tl.time + end)

        clamp = False

        def limit(v: float) -> float:
            ''' R keeps a time inside the timeline, marking it with "..."'''
            nonlocal clamp
            if v > max_x:
                clamp = True
                return max_x
            return v

        # (the old times are, in order, the arrival's and the completion's)
        olds = [(limit(v), (ARRIVAL_COLOR, SERVICE_COLOR)[k])
                for k, v in enumerate(tl.old_times)
                if not math.isnan(v) and v != math.inf]
        new = tl.new_time
        if not math.isnan(new) and new != math.inf:
            new = limit(new)
        elif new == math.inf:
            new = math.nan
        arr = tl.arrival if not math.isnan(tl.arrival) \
            and tl.arrival != math.inf else math.nan
        cmp = tl.completion if not math.isnan(tl.completion) \
            and tl.completion != math.inf else math.nan
        arr = limit(arr) if not math.isnan(arr) else arr
        cmp = limit(cmp) if not math.isnan(cmp) else cmp
        if tl.inversion_line and not math.isnan(new):
            ax.plot([fx(new)] * 2, [fy(0), top], color='red',
                    linestyle='--', linewidth=0.8, zorder=3)
        if clamp:
            ax.text(fx(tl.time + tl.max_time * 0.95), fy(0.1), '...',
                    ha='center', va='center', fontsize=9 * self.font_scale)
        y = fy(0) + self._dot()[1] + 0.4        # just above the axis
        for v, color in olds:
            self._point(ax, fx(v), y, color)
        if not math.isnan(arr):
            self._point(ax, fx(arr), y, ARRIVAL_COLOR)
        if not math.isnan(cmp):
            self._point(ax, fx(cmp), y, SERVICE_COLOR)
        if not math.isnan(new):
            self._point(ax, fx(new), y,
                        ARRIVAL_COLOR if tl.new_is_arrival else SERVICE_COLOR)
        ax.text(fx(end + tl.time) + 1.8, fy(0), 'time',
                ha='left', va='center',
                fontsize=0.825 * 12 * self.font_scale * 0.7)

    # -- the queue -----------------------------------------------------------
    ############################################################################
    @staticmethod
    def _job_half_width(job: int) -> float:
        ''' Half the width of a job's box (R's 6, or 2 per digit, as measured
        for our window): the same for every job until the number has 4 digits

        Parameters:
            job: the job's number
        Returns:
            the half-width in region units (float)
        '''
        return max(6.4, 2 * len(str(job)))

    ############################################################################
    def _job(self,
             ax:   Axes,
             reg:  Region,
             job:  int,
             mw:   float,
             mh:   float
            ) -> None:
        ''' A job: its number, white on a dark box

        Parameters:
            ax:  the Axes
            reg: the region
            job: the job's number
            mw:  x of the middle of the box
            mh:  y of the middle of the box
        '''
        self._box(ax, reg, str(job), mw, mh, self._job_half_width(job), 18,
                  color='white', bg=JOB_COLOR, size=10 * BIG * 1.15,
                  va='center_baseline')

    ############################################################################
    def _queue(self, ax: Axes, q: Any, x_up: float) -> None:
        ''' The queue, the server and the progress bar

        Parameters:
            ax: the Axes
            q:  the QueueVals
            x_up: canvas x of the leftmost time on the timeline, which the
                  arrow up from the clock points at
        '''
        reg = Region(QUEUE_PLOT)
        self._filled(ax, reg, (0, 200, 0, 200), 'white', 'grey')
        ids = q.ids_in_system
        self._box(ax, reg, f'System Clock: t = {fmt(q.time)}',
                  45 + (x_up - UP_ARROW_X) / reg.sx, 170, 25,
                  size=13 * BIG)
        for y, y1 in ((73, 80), (127, 120)):
            P.polyline(ax, [(reg.x(34), reg.y(y)), (reg.x(132), reg.y(y)),
                            (reg.x(132), reg.y(y1))], lw=1.5)

        # the server
        job = ids[0] if ids else 0
        color = BUSY_COLOR
        svc = ('s' if False else '')
        idle = not ids
        if idle:
            color, svc_text, cmp_text = IDLE_COLOR, 'idle', ''
        else:
            def ltr(letter: str, value: float) -> str:
                ''' "s1 = 0.449", "s1 = ..." (R shows "..." until known)'''
                tex = rf'${letter}_{{{job}}}$ = '
                if math.isnan(value):
                    return tex + '···'
                return tex + ('∞' if value <= 0 else fmt(value))
            svc_text, cmp_text = ltr('s', q.service), ltr('c', q.completion)
            if math.isnan(q.service) or math.isnan(q.completion):
                color = PENDING_COLOR
        # about 150 by 90 pixels on a window as wide as R's, 750 pixels (the
        # rounded ends add rx to each side of the half-width)
        rx = 5 * R_WIDTH / self.width_in
        P.roundrect(ax, reg.x(154), reg.y(100), (SERVER_HALF - rx) * reg.sx,
                    50 * reg.sy, rx * reg.sx, color=color)
        self._box(ax, reg, svc_text, 154, 130, 20, size=9 * BIG * LABEL)
        self._box(ax, reg, cmp_text, 154, 65, 20, size=9 * BIG * LABEL)
        if ids:
            self._job(ax, reg, job, 154, 100)

        # the arrival box and the paths
        self._box(ax, reg, '', ARRIVAL_MID, 100, ARRIVAL_MID, 50,
                  bg=ARRIVAL_COLOR)
        self._arrow(ax, reg, 19, 100, 33, 100, zorder=3.5)   # over the box
        self._arrow(ax, reg, 174, 100, 194, 100)
        nxt = q.id_next_to_enter
        if nxt > 0:
            self._job(ax, reg, nxt, ARRIVAL_MID - 2, 100)
            tex = lambda letter, v: rf'${letter}_{{{nxt}}}$ = ' + (     # noqa
                '···' if math.isnan(v) else fmt(v))
            # (the same size for r and a, smaller only when the longer of
            # the two would overflow the box: "a_51 = 47.244" does not fit
            # at the size of "a_3 = 2.101")
            long = max(len(tex('r', q.interarrival)),
                       len(tex('a', q.arrival)))
            size = BIG * 1.2 * 9 * min(1.0, FITS / long)
            self._box(ax, reg, tex('r', q.interarrival), ARRIVAL_MID, 131,
                      ARRIVAL_MID,
                      size=size)
            self._box(ax, reg, tex('a', q.arrival), ARRIVAL_MID, 65,
                      ARRIVAL_MID, size=size)
        if q.id_just_served > 0:
            self._job(ax, reg, q.id_just_served, 182, 100)

        # the progress bar
        mid = 17.0                 # the bar's bottom is just inside the border
        top, bottom = mid + 16.5, mid - 16.5
        self._filled(ax, reg, (0, 200, bottom, top), PROGRESS_BACK, 'black')
        self._filled(ax, reg, (0, 200 * q.progress, bottom, top),
                     PROGRESS_FILL, 'black')
        self._box(ax, reg, f'{round(q.progress * 100)}% Completed', 100, mid,
                  100, 16.5, color='white', size=11 * BIG)

        # the jobs waiting
        if len(ids) > 1:
            last = ids[-1]
            # R takes one slot away at each power of ten (10, 100, ...), and
            # so changes the spacing of the whole queue as 10 arrives, though
            # the boxes have not changed. The number of slots here follows the
            # width of the newest job's (the widest) box: 7 for the usual
            # box, fewer once the box widens
            slots = max(3, round(100 / (2 * self._job_half_width(last) + 1.5)))

            def es(n: int) -> float:
                return 138 - 100 * (n - 1) / slots

            for i in range(2, min(slots, len(ids)) + 1):
                if i == slots - 1 and len(ids) > slots:
                    ax.scatter([reg.x(es(slots - 1) + d) for d in (-3, 0, 3)],
                               [reg.y(100)] * 3, s=3, color='black', zorder=5)
                elif i == slots:
                    self._job(ax, reg, last, es(i), 100)
                else:
                    self._job(ax, reg, ids[i - 1], es(i), 100)

        # the arrow up to the timeline
        up = Region(_add(UP_ARROW_PLOT, (0, 0, 3, 3)))
        self._arrow(ax, up, 100, 0, 100, 150, x=x_up)

    # -- the skyline's card and the statistics tables -------------------------
    ############################################################################
    def _skyline_card(self, ax: Axes) -> None:
        ''' The white card behind the skyline

        Parameters:
            ax: the Axes
        '''
        reg = Region(SKYLINE_BG)
        self._filled(ax, reg, (0, 200, 0, 200), 'white', 'grey')

    ############################################################################
    def _stats(self, ax: Axes, f: Any) -> None:
        ''' The two statistics tables

        Parameters:
            ax: the Axes
            f:  the VisFrame
        '''
        self._filled(ax, Region(STATS_BG), (0, 200, 0, 200), None, 'grey')
        s = f.stats
        hot = f.stats_changed
        tw = [35, 55, 55, 55]
        th = [35, 40, 40, 40, 40]
        tmw = [tw[0] / 2] + [sum(tw[:i]) + tw[i] / 2 for i in range(1, 4)]
        tmh = [200 - (th[0] / 2)] + [200 - (sum(th[:i]) + th[i] / 2)
                                     for i in range(1, 5)]

        def column(reg: Region, col: int, texts: list[str],
                   bg: str, italic_first: bool = False) -> None:
            ''' R's DrawCol'''
            for i, text in enumerate(texts, start=1):
                head = col == 1 or i == 1
                self._box(ax, reg, text, tmw[col - 1], tmh[i], tw[col - 1] / 2,
                          th[i] / 2, bg=TABLE_HEAD if head else bg, size=12,
                          style='italic' if (text == 'i') else 'normal')

        def triple(v: tuple[float, float, float] | None) -> list[str]:
            return ['-'] * 3 if v is None else [fmt(x) for x in v]

        reg = Region(TPS_STATS)
        self._box(ax, reg, 'Time-Averaged Statistics', 100, 200, 100, 17,
                  bg='#363636', color='white', size=12)
        column(reg, 1, ['', '@t', 'avg', 'sd'], 'white')
        for c, (name, vals, k) in enumerate((
                ('n(t)', s.in_system, 0), ('q(t)', s.in_queue, 1),
                ('x(t)', s.in_server, 2)), start=2):
            column(reg, c, [name] + triple(vals),
                   'yellow' if hot[k] else 'white')

        reg = Region(BOO_STATS)
        self._box(ax, reg, f'Observed Statistics (n = {s.n})', 100, 200, 100,
                  17, bg='#363636', color='white', size=12)
        column(reg, 1, ['', 'i', 'avg', 'sd'], 'white')
        for c, (name, vals, k) in enumerate((
                ('wait', s.wait, 3), ('service', s.service, 4),
                ('sojourn', s.sojourn, 5)), start=2):
            column(reg, c, [name] + triple(vals),
                   'yellow' if hot[k] else 'white')
