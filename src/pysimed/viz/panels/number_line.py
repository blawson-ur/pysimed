''' NumberLinePanel: points accumulating along [0, 1]'''
from __future__ import annotations

from typing import Protocol

from matplotlib.axes import Axes

from pysimed.viz.panels.base import Panel


class NumberLineState(Protocol):
    ''' Attributes NumberLinePanel reads from a state'''
    plotted:      list[int]
    where:        int
    xn:           int
    m:            int
    newest_color: str


class NumberLinePanel(Panel):
    ''' A line from 0 to 1 with tick labels; values float above it as dots'''

    xlim:  tuple[float, float] = (0, 1)
    ylim:  tuple[float, float] = (-1, 1)
    DOT_Y: float = 0.35  # dots float just above the line at y=0

    ############################################################################
    def draw(self, ax: Axes, state: NumberLineState) -> None:
        ''' Draw all dots up to the current one, the newest in its own color

        Parameters:
            ax:    the Axes for this panel
            state: an object with plotted, where, xn, m and newest_color; where
                   is the inclusive index in plotted of the newest value
        '''
        th = self.theme
        done = state.plotted[: state.where + 1]
        size = 60 if len(state.plotted) >= 100 else 90
        ax.scatter([v / state.m for v in done], [self.DOT_Y] * len(done),
                   s=size, facecolor=th.point, edgecolor='black', zorder=2)
        ax.scatter([state.xn / state.m], [self.DOT_Y], s=110,
                   facecolor=state.newest_color, edgecolor='black', zorder=3)
        for side in ('left', 'right', 'top'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_position(('data', 0))  # line the dots sit on
        ax.set_yticks([])
        ax.set_xticks([k / 10 for k in range(11)])
        ax.tick_params(axis='x', labelsize=th.font_small - 2)
