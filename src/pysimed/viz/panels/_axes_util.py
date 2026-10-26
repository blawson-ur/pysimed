''' Axes decoration shared by the inversion panels'''
from __future__ import annotations

from typing import Any

from matplotlib.axes import Axes

from pysimed._rcompat import axis_ticks


def decorate(ax:     Axes,
             state:  Any,
             ylabel: str,
             y_max:  float,
             y_pad:  float = 0.0
            ) -> None:
    ''' Draw the axes the way the R inversion plots do

    Ticks are limited to the plotted quantile range, the bottom axis line
    spans only that range, and dotted lines mark the quantile limits when
    they cut the distribution.

    Parameters:
        ax:     the Axes to decorate
        state:  an object with from_x, to_x, min_q and max_q
        ylabel: the label for the vertical axis
        y_max:  the top of the vertical axis
        y_pad:  extra room below the axis for a stack drawn under it, as a
                fraction of the axes height
    '''
    ax.set_xlim(state.from_x, state.to_x)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_bounds(state.from_x, state.to_x)
    ax.spines['left'].set_bounds(0, y_max)
    ax.set_xticks(axis_ticks(state.from_x, state.to_x))
    ax.set_xlabel('x', fontsize=10, labelpad=2)
    ax.set_ylabel(ylabel, fontsize=10, labelpad=4)
    ax.tick_params(labelsize=9, axis='x', pad=3 + 60 * y_pad)
    ax.tick_params(labelsize=9, axis='y')
    dotted = dict(color='black', linestyle=':', linewidth=1, clip_on=False)
    if state.max_q < 1:
        ax.plot([state.to_x] * 2, [0, y_max], **dotted)
    if state.min_q > 0:
        ax.plot([state.from_x] * 2, [0, y_max], **dotted)
