''' HistPdfPanel: histogram of the variates under the population pdf'''
from __future__ import annotations

from typing import Any

from matplotlib.axes import Axes

from pysimed.viz.panels._axes_util import (clip_to_range,
                                           continuation_dots, decorate)
from pysimed.viz.panels.base import Panel


class HistPdfPanel(Panel):
    ''' Density histogram of the variates so far, with the population pdf

    Expects a state with: pdf_x, pdf_y, pdf_ymax, from_x, to_x, min_q,
    max_q, hist_edges, hist_density, sample_color and population_color.
    '''

    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = None

    ############################################################################
    def draw(self, ax: Axes, state: Any) -> None:
        ''' Draw the histogram (if any variates) and the pdf curve

        Parameters:
            ax:    the Axes for this panel
            state: the inversion state
        '''
        top = state.pdf_ymax
        decorate(ax, state, 'f(x)', top)
        if state.hist_edges is not None:
            edges, dens = state.hist_edges, state.hist_density
            bars = ax.bar(edges[:-1], dens, width=edges[1:] - edges[:-1],
                          align='edge', facecolor=state.sample_color,
                          edgecolor='black', linewidth=0.6, zorder=2)
            # as in R, bars are cut off at the top of the plot; a cut-off bar
            # gets "..." above it (next) to show that it continues upward
            clip_to_range(ax, state, *bars.patches, ymin=-0.02 * top, ymax=top)
            for lo, hi, d in zip(edges[:-1], edges[1:], dens):
                if d > top:           # bar cut off: dots show it goes on
                    lo, hi = max(lo, state.from_x), min(hi, state.to_x)
                    if hi > lo:
                        # closer than for a pmf spike, so the dots read as
                        # belonging to this bar, not the histogram above
                        continuation_dots(ax, (lo + hi) / 2, top,
                                          state.sample_color, top, gap=4.5)
        ax.plot(state.pdf_x, state.pdf_y, color=state.population_color,
                linewidth=2, zorder=3)
