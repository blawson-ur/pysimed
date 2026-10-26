''' Axes decoration shared by the inversion panels'''
from __future__ import annotations

from typing import Any

from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

from pysimed._rcompat import axis_ticks

PAD: float = 0.04      # R extends the plot region 4% beyond the data limits


################################################################################
def decorate(ax:     Axes,
             state:  Any,
             ylabel: str,
             y_max:  float
            ) -> None:
    ''' Draw the axes the way the R inversion plots do

    As in R, the plot region extends 4% past the limits on every side, so the
    vertical axis sits left of the u points and the horizontal axis sits just
    below y = 0. Ticks are limited to the plotted quantile range, the axis
    lines span only the plotted ranges, and dotted lines mark the quantile
    limits when they cut the distribution.

    Parameters:
        ax:     the Axes to decorate
        state:  an object with from_x, to_x, min_q and max_q
        ylabel: the label for the vertical axis
        y_max:  the top of the vertical axis
    '''
    span = state.to_x - state.from_x
    ax.set_xlim(state.from_x - PAD * span, state.to_x + PAD * span)
    ax.set_ylim(-PAD * y_max, (1 + PAD) * y_max)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_bounds(state.from_x, state.to_x)
    ax.spines['left'].set_bounds(0, y_max)
    ax.set_xticks(axis_ticks(state.from_x, state.to_x))
    ax.set_xlabel('x', fontsize=10, labelpad=2)
    ax.set_ylabel(ylabel, fontsize=10, labelpad=4)
    ax.tick_params(labelsize=9)
    dotted = dict(color='black', linestyle=':', linewidth=1, clip_on=False)
    if state.max_q < 1:
        ax.plot([state.to_x] * 2, [0, y_max], **dotted)
    if state.min_q > 0:
        ax.plot([state.from_x] * 2, [0, y_max], **dotted)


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
        state:   an object with from_x and to_x
        artists: the lines or patches to clip
        ymin:    lowest y that may be drawn (default: bottom of the plot)
        ymax:    highest y that may be drawn (default: top of the plot)
    '''
    ylo, yhi = ax.get_ylim()
    ylo = ylo if ymin is None else ymin
    yhi = yhi if ymax is None else ymax
    box = Rectangle((state.from_x, ylo), state.to_x - state.from_x, yhi - ylo,
                    transform=ax.transData)
    for artist in artists:
        artist.set_clip_path(box)
