''' GridScene: panels stacked vertically as real data plots'''
from __future__ import annotations

from collections.abc import Sequence
from typing import cast

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Text

from pysimed.viz.panels.base import Panel
from pysimed.viz.scene import BaseScene
from pysimed.viz.theme import DEFAULT_THEME, Theme


class GridScene(BaseScene):
    ''' Stack panels top to bottom; the plots stretch with the window

    Room is left below the lowest plot for the Player's status line and
    key legend. If axes are supplied, the panels draw into them and no
    layout, resizing or scaling is done (R's respectLayout).

    Parameters:
        panels:       the panels to show, top to bottom
        figsize:      (width, height) in inches at scale 1
        min_scale:    smallest allowed window size, as a fraction of figsize
        title:        optional figure title
        subtitle:     optional smaller line under the title
        theme:        colors and font sizes
        fig:          an existing figure to draw into; a new one if None
        axes:         one Axes per panel, supplied by the caller
        controls:     leave room below the plots for a Player's legend
        gap:          space between plots, in inches; default GAP
        extra_bottom: more room below the last plot, in inches
        extra_top:    more room above the first plot, in inches
    '''

    # distances in inches (at scale 1), so spacing does not stretch when the
    # figure's size depends on how many plots it holds
    TOP:          float = 0.69    # above the first plot (room for the header)
    BOTTOM:       float = 1.26    # below the last plot, with controls
    BOTTOM_PLAIN: float = 0.54    # ... when no controls are shown
    GAP:          float = 0.57    # between plots
    HEADER_SIZE:  float = 11.5    # the title and subtitle share one size
    HEADER_PAD:   float = 0.072   # between the first plot and its header
    HEADER_GAP:   float = 0.204   # from the subtitle to the title
    LEFT:         float = 0.15    # figure fractions
    RIGHT:        float = 0.965
    STATUS_IN:    float = 0.42
    FOOTER_IN:    float = 0.18
    COUNTER_IN:   float = 0.048

    ############################################################################
    def __init__(self,
                 panels:       Sequence[Panel],
                 *,
                 figsize:      tuple[float, float] = (5, 6),
                 min_scale:    float = 0.6,
                 title:        str | None = None,
                 subtitle:     str | None = None,
                 theme:        Theme = DEFAULT_THEME,
                 fig:          Figure | None = None,
                 axes:         Sequence[Axes] | None = None,
                 controls:     bool = True,
                 gap:          float | None = None,
                 extra_bottom: float = 0.0,
                 extra_top:    float = 0.0
                ) -> None:
        if axes is not None:
            if len(axes) < len(panels):
                raise ValueError(f'{len(panels)} plots requested but only '
                                 f'{len(axes)} axes supplied')
            fig = cast(Figure, axes[0].figure)
        super().__init__(panels, figsize, min_scale, theme, fig,
                         managed=axes is None)
        self._bottom:          float = (self.BOTTOM if controls
                                        else self.BOTTOM_PLAIN) + extra_bottom
        self._gap:             float = self.GAP if gap is None else gap
        self._top:             float = self.TOP + extra_top
        self._title_artist:    Text | None = None
        self._subtitle_artist: Text | None = None
        if axes is None:
            self._axes = [self.fig.add_axes((0, 0, 1, 1))
                          for _ in self.panels]
        else:
            self._axes = list(axes[:len(self.panels)])
        if title or subtitle:
            self.set_title(title or '', subtitle)
        self._connect()

    ############################################################################
    def _scalable_texts(self) -> list[Text]:
        ''' The title and subtitle, which belong to the figure'''
        return [t for t in (self._title_artist, self._subtitle_artist)
                if t is not None]

    ############################################################################
    def _layout(self) -> None:
        ''' Divide the window into equal rows below the title'''
        n = len(self._axes)
        if n == 0:
            return
        top = 1 - self.inches(self._top)
        gap = self.inches(self._gap)
        h = (top - self.inches(self._bottom) - (n - 1) * gap) / n
        for k, ax in enumerate(self._axes):
            y0 = top - (k + 1) * h - k * gap
            ax.set_position((self.LEFT, y0, self.RIGHT - self.LEFT, h))
        self._place_title()
        self._scale_text()

    ############################################################################
    def _place_title(self) -> None:
        ''' Put the subtitle just above the first plot, the title above it'''
        y = 1 - self.inches(self._top) + self.inches(self.HEADER_PAD)
        if self._subtitle_artist is not None:
            self._subtitle_artist.set_position((0.5, y))
            y += self.inches(self.HEADER_GAP)
        if self._title_artist is not None:
            self._title_artist.set_position((0.5, y))

    ############################################################################
    def set_title(self, text: str, subtitle: str | None = None) -> None:
        ''' Set or replace the bold title (and optional subtitle)

        Parameters:
            text:     the title (mathtext allowed)
            subtitle: a line of the same size between the title and the plot
        '''
        for t in (self._title_artist, self._subtitle_artist):
            if t is not None:
                t.remove()
        self._title_artist = self._subtitle_artist = None
        if not self.managed:      # caller's layout: title on the first axes
            self._axes[0].set_title(text, fontweight='bold',
                                    fontsize=self.theme.title_size - 1)
            return
        if subtitle:
            self._subtitle_artist = self.fig.text(
                0.5, 0, subtitle, ha='center', va='bottom',
                fontweight='bold', fontsize=self.HEADER_SIZE)
        self._title_artist = self.fig.text(
            0.5, 0, text, ha='center', va='bottom', fontweight='bold',
            fontsize=self.HEADER_SIZE)
        self._place_title()
        self._scale_text()
