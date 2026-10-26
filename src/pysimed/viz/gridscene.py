''' GridScene: panels stacked vertically as real data plots'''
from __future__ import annotations

from collections.abc import Sequence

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
        panels:    the panels to show, top to bottom
        figsize:   (width, height) in inches at scale 1
        min_scale: smallest allowed window size, as a fraction of figsize
        title:     optional figure title
        subtitle:  optional smaller line under the title
        theme:     colors and font sizes
        fig:       an existing figure to draw into; a new one if None
        axes:      one Axes per panel, supplied by the caller
        controls:  leave room below the plots for a Player's legend
    '''

    TOP:    float = 0.885    # top edge of the first plot (figure fraction)
    HEADER_SIZE: float = 11.5    # the title and subtitle share one size
    HEADER_PAD:  float = 0.012   # space between the first plot and its header
    HEADER_GAP:  float = 0.034   # distance from the subtitle to the title
    BOTTOM: float = 0.21     # bottom edge of the last plot (with controls)
    BOTTOM_PLAIN: float = 0.09   # ... when no controls are shown
    GAP:    float = 0.095    # vertical gap between plots
    LEFT:   float = 0.15
    RIGHT:  float = 0.965

    def __init__(self,
                 panels:    Sequence[Panel],
                 *,
                 figsize:   tuple[float, float] = (5, 6),
                 min_scale: float = 0.6,
                 title:     str | None = None,
                 subtitle:  str | None = None,
                 theme:     Theme = DEFAULT_THEME,
                 fig:       Figure | None = None,
                 axes:      Sequence[Axes] | None = None,
                 controls:  bool = True
                ) -> None:
        if axes is not None:
            if len(axes) < len(panels):
                raise ValueError(f'{len(panels)} plots requested but only '
                                 f'{len(axes)} axes supplied')
            fig = axes[0].figure
        super().__init__(panels, figsize, min_scale, theme, fig,
                         managed=axes is None)
        self._bottom:          float = self.BOTTOM if controls \
            else self.BOTTOM_PLAIN
        self._title_artist:    Text | None = None
        self._subtitle_artist: Text | None = None
        if axes is None:
            self._axes = [self.fig.add_axes([0, 0, 1, 1])
                          for _ in self.panels]
        else:
            self._axes = list(axes[:len(self.panels)])
        if title or subtitle:
            self.set_title(title or '', subtitle)
        self._connect()

    def _scalable_texts(self) -> list[Text]:
        ''' The title and subtitle, which belong to the figure'''
        return [t for t in (self._title_artist, self._subtitle_artist)
                if t is not None]

    def _layout(self) -> None:
        ''' Divide the window into equal rows below the title'''
        n = len(self._axes)
        if n == 0:
            return
        h = (self.TOP - self._bottom - (n - 1) * self.GAP) / n
        for k, ax in enumerate(self._axes):
            y0 = self.TOP - (k + 1) * h - k * self.GAP
            ax.set_position([self.LEFT, y0, self.RIGHT - self.LEFT, h])
        self._scale_text()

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
        y = self.TOP + self.HEADER_PAD
        if subtitle:
            self._subtitle_artist = self.fig.text(
                0.5, y, subtitle, ha='center', va='bottom',
                fontweight='bold', fontsize=self.HEADER_SIZE)
            y += self.HEADER_GAP
        self._title_artist = self.fig.text(
            0.5, y, text, ha='center', va='bottom', fontweight='bold',
            fontsize=self.HEADER_SIZE)
        self._scale_text()
