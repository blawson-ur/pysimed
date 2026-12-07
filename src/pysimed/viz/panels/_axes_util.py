''' Axes decoration shared by the inversion panels'''
from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal, cast

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


PAD: float = 0.04      # R extends the plot region 4% beyond the data limits


################################################################################
def trim_ticks(ticks: list[float], hi: float) -> tuple[list[float], float]:
    ''' Leave off a last tick beyond the plotted range, but let the axis run
    most of the way out to it

    Parameters:
        ticks: the ticks, in data units
        hi:    the largest data value plotted
    Returns:
        the ticks to draw and the data value where the axis line ends (tuple)
    '''
    if len(ticks) > 2 and ticks[-1] > hi:
        return ticks[:-1], ticks[-2] + 0.8 * (ticks[-1] - ticks[-2])
    return ticks, ticks[-1]


################################################################################
def decorate(ax:     Axes,
             state:  Any,
             ylabel: str,
             y_max:  float
            ) -> None:
    ''' Draw the axes the way the R inversion plots do

    As in R, the plot region extends 4% past the axis limits on every side,
    so the vertical axis sits left of the u points and the horizontal axis
    sits just below y = 0. The axis lines span only the plotted ranges, and
    dotted lines mark the limits when the quantile limits cut the
    distribution.

    Parameters:
        ax:     the Axes to decorate
        state:  an object with axis_lo, axis_hi, x_ticks, min_q and max_q
        ylabel: the label for the vertical axis
        y_max:  the top of the vertical axis
    '''
    lo, hi = state.axis_lo, state.axis_hi
    span = hi - lo
    ax.set_xlim(lo - PAD * span, hi + PAD * span)
    ax.set_ylim(-PAD * y_max, (1 + PAD) * y_max)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_bounds(lo, hi)
    ax.spines['left'].set_bounds(0, y_max)
    ax.set_xticks(state.x_ticks)
    ax.set_xlabel('x', fontsize=10, labelpad=2)
    ax.set_ylabel(ylabel, fontsize=10, labelpad=4)
    ax.tick_params(labelsize=9)
    # R draws the axes after the points, so tick labels stay legible on top
    # of the (translucent) variate dots stacked below the horizontal axis
    ax.xaxis.set_zorder(10)
    ax.yaxis.set_zorder(10)
    dotted: dict[str, Any] = dict(color='black', linestyle=':', linewidth=1,
                                  clip_on=False)
    if state.max_q < 1:
        ax.plot([hi] * 2, [0, y_max], **dotted)
    if state.min_q > 0:
        ax.plot([lo] * 2, [0, y_max], **dotted)


################################################################################
def clip_to_range(ax:       Axes,
                  state:    Any,
                  *artists: Any,
                  ymin:     float | None = None,
                  ymax:     float | None = None
                 ) -> None:
    ''' Clip artists to the plotted range, as R's clip(fromX, toX, ...) does

    Values beyond the plotting quantiles still exist, but are not drawn in
    the padding between the plotted range and the edge of the plot region.
    Vertically the box is the plot's y range unless ymin or ymax is given.

    Parameters:
        ax:      the Axes the artists are on
        state:   an object with axis_lo and axis_hi
        artists: the lines or patches to clip
        ymin:    lowest y that may be drawn (default: bottom of the plot)
        ymax:    highest y that may be drawn (default: top of the plot)
    '''
    ylo, yhi = ax.get_ylim()
    ylo = ylo if ymin is None else ymin
    yhi = yhi if ymax is None else ymax
    box = Rectangle((state.axis_lo, ylo), state.axis_hi - state.axis_lo,
                    yhi - ylo,
                    transform=ax.transData)
    for artist in artists:
        artist.set_clip_path(box)


################################################################################
def continuation_dots(ax:    Axes,
                      x:     float,
                      y:     float,
                      color: Any,
                      top:   float,
                      gap:   float = 9.0
                     ) -> None:
    ''' Three dots stacked above a cut-off bar or spike: it goes on upward

    R writes a rotated "...", which sits a little off to one side of its
    anchor (the dots are at the text's baseline, not its middle). Markers are
    centered exactly on x.

    Parameters:
        ax:    the Axes
        x:     the x position of the bar or spike
        y:     where the bar or spike was cut off
        color: the dots' color
        top:   the top of the plot, in data units (it sets the scale of the
               vertical axis, which runs from -4% to 104% of it)
        gap:   points between the cut-off and the first dot
    '''
    figure = cast(Figure, ax.figure)
    axes_pt = ax.get_position().height * figure.get_figheight() * 72
    per_pt = (1 + 2 * PAD) * top / axes_pt        # data units in one point
    ys = y + per_pt * (gap + 3.6 * np.arange(3))
    ax.scatter([x] * 3, ys, s=4, color=color, alpha=0.85, linewidths=0,
               zorder=5, clip_on=False)


################################################################################
def place_mapping_text(ax:     Axes,
                       state:  Any,
                       label:  str,
                       u:      float,
                       x:      float,
                       cdf_at: Callable[[float], float]
                      ) -> None:
    ''' Write the "u -> x" text of a single inversion where it crosses no line

    The text is tried centered near the top of the plot, then centered just
    above the horizontal axis, then beside the dropped vertical line (right of
    it, then left), then at positions across the bottom and the top; the
    first place that the cdf, the horizontal dashed line (at u) and the
    dropped line (at x) all miss is used. The cdf never decreases, so it
    crosses a horizontal band of the plot only if it is below the band's top at
    the text's left end and above its bottom at the right end.

    Parameters:
        ax:     the Axes
        state:  an object with axis_lo, axis_hi and sample_color
        label:  the text
        u:      the u value
        x:      the variate
        cdf_at: the population cdf, as a function of x
    '''
    lo, hi = state.axis_lo, state.axis_hi
    gap = 0.015 * (hi - lo)
    text = ax.text(0, 0, label, color=state.sample_color, fontsize=10,
                   ha='left', va='bottom')
    (x0, y0), (x1, y1) = ax.transData.inverted().transform(
        text.get_window_extent().get_points())
    w, h = x1 - x0, y1 - y0
    pad = 0.02
    top, bottom = 0.97 - h, 0.03                # lower edges of the two rows
    line_end = min(max(x, lo), hi)           # right end of the horizontal line

    def clear(left: float, low: float) -> bool:
        ''' Whether text with this lower left corner touches no line

        Parameters:
            left: left edge of the text
            low:  bottom edge of the text
        Returns:
            True if the cdf and both dashed lines miss it (bool)
        '''
        right, high = left + w, low + h
        if left < lo or right > hi:
            return False
        if cdf_at(right) >= low - pad and cdf_at(left) <= high + pad:
            return False                        # the cdf runs through it
        if low - pad <= u <= high + pad and left - gap <= line_end:
            return False                        # the horizontal line does
        return not (left - gap <= x <= right + gap and low - pad <= u)

    middle = (lo + hi) / 2 - w / 2
    candidates = [(middle, top), (middle, bottom),
                  (x + 2 * gap, bottom), (x - 2 * gap - w, bottom)]
    for row in (bottom, top):
        candidates += [(left, row) for left in np.linspace(lo, hi - w, 25)]
    left, low = next((c for c in candidates if clear(*c)), candidates[2])
    text.set_position((left, low))
