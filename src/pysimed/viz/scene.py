''' Scenes: a figure holding Panels, with shared resize and scaling logic

BaseScene owns the figure, window-size handling and text/line scaling.
Scene lays panels out on a fixed-aspect abstract canvas (e.g., Lehmer);
GridScene (gridscene.py) stacks real data plots that fill the window.
'''
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.backend_bases import Event
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.text import Text

from pysimed.viz.panels.base import Panel
from pysimed.viz.theme import DEFAULT_THEME, Theme


class BaseScene:
    ''' Figure, resize handling, and scaling of text/markers/lines

    All text, markers and line widths scale with the window, and the window
    cannot shrink below min_scale times figsize (the size at which every
    label still fits its box). Subclasses create the axes and implement
    _layout() and set_title().

    Parameters:
        panels:    the panels to show
        figsize:   (width, height) in inches at scale 1
        min_scale: smallest allowed window size, as a fraction of figsize
        theme:     colors and font sizes
        fig:       an existing figure to draw into; a new one if None
        managed:   False when the caller supplied the axes, in which case
                   no layout, resizing or scaling is done
    '''

    # where a Player puts its status line, key legend and corner counter, in
    # inches above (or, for the counter, below) the edge of the figure
    STATUS_IN:  float = 0.35
    FOOTER_IN:  float = 0.15
    COUNTER_IN: float = 0.04

    ############################################################################
    def __init__(self,
                 panels:    Sequence[Panel],
                 figsize:   tuple[float, float],
                 min_scale: float,
                 theme:     Theme,
                 fig:       Figure | None,
                 managed:   bool = True
                ) -> None:
        self.panels:    list[Panel] = list(panels)
        self.theme:     Theme = theme
        self.base_size: tuple[float, float] = figsize
        self.min_scale: float = min_scale
        self.managed:   bool = managed
        self.fig:       Figure = fig if fig is not None \
            else plt.figure(figsize=figsize)
        self._resizing: bool = False
        self._axes:     list[Axes] = []

    ############################################################################
    def _connect(self) -> None:
        ''' Hook up window-size handling once the subclass has its axes'''
        if self.managed:
            self._set_min_window_size()
            self.fig.canvas.mpl_connect('resize_event', self._on_resize)
            self._layout()

    # -- sizing --------------------------------------------------------
    ############################################################################
    @property
    def scale(self) -> float:
        ''' Current window size relative to figsize (float)'''
        if not self.managed:
            return 1.0
        fw, fh = self.fig.get_size_inches()
        bw, bh = self.base_size
        return min(fw / bw, fh / bh)

    ############################################################################
    def inches(self, value: float) -> float:
        ''' A length in the figure's design inches, as a fraction of its height

        Lengths grow with the window the way text does, so spacing keeps its
        proportion to the text.

        Parameters:
            value: the length in inches at scale 1
        Returns:
            the length as a fraction of the figure height (float)
        '''
        return value * self.scale / self.fig.get_figheight()

    ############################################################################
    @property
    def axes(self) -> list[Axes]:
        ''' The panels' Axes, in panel order (list of Axes)'''
        return list(self._axes)

    ############################################################################
    def _layout(self) -> None:
        ''' Position the axes for the current window (subclass hook)'''
        raise NotImplementedError

    ############################################################################
    def _scalable_texts(self) -> list[Text]:
        ''' Text artists that live outside any axes (subclass hook)'''
        return []

    ############################################################################
    def _scalable_axes(self) -> list[Axes]:
        ''' Axes whose contents are scaled with the window'''
        return list(self._axes)

    ############################################################################
    def _scale_text(self) -> None:
        ''' Scale fonts, markers and line widths to the current window'''
        if not self.managed:
            return
        s = self.scale
        for t in self._scalable_texts():
            self._scale_font(t, s)
        for ax in self._scalable_axes():
            labels = [ax.xaxis.label, ax.yaxis.label, ax.title]
            for t in list(ax.texts) + ax.get_xticklabels() \
                    + ax.get_yticklabels() + labels:
                self._scale_font(t, s)
            ax.tick_params(length=3.5 * s)
            collections: list[Any] = list(ax.collections)
            for c in collections:      # scatter markers (size is in pt^2) and
                base = getattr(c, '_pysimed_base', None)   # line collections
                if base is None:
                    sizes = c.get_sizes().copy() if hasattr(c, 'get_sizes') \
                        else None
                    base = (sizes, c.get_linewidths().copy())
                    setattr(c, '_pysimed_base', base)
                if base[0] is not None:
                    c.set_sizes(base[0] * s * s)
                c.set_linewidths(base[1] * s)
            artists: list[Any] = list(ax.lines) + list(ax.patches)
            for a in artists:
                base = getattr(a, '_pysimed_base', None)
                if base is None:
                    base = a.get_linewidth()
                    setattr(a, '_pysimed_base', base)
                a.set_linewidth(base * s)

    ############################################################################
    @staticmethod
    def _scale_font(t: Text, s: float) -> None:
        ''' Scale one text artist from its remembered base size

        Parameters:
            t: the text artist
            s: the current window scale
        '''
        base = getattr(t, '_pysimed_base_size', None)
        if base is None:
            base = cast(float, t.get_fontsize())
            setattr(t, '_pysimed_base_size', base)
        t.set_fontsize(base * s)

    ############################################################################
    def _set_min_window_size(self) -> None:
        ''' Ask the GUI toolkit for a minimum window size (best effort)'''
        try:
            dpi = self.fig.dpi
            w = int(self.base_size[0] * self.min_scale * dpi)
            h = int(self.base_size[1] * self.min_scale * dpi)
            window: Any = getattr(self.fig.canvas.manager, 'window', None)
            if hasattr(window, 'setMinimumSize'):      # Qt
                window.setMinimumSize(w, h)
            elif hasattr(window, 'minsize'):           # Tk
                window.minsize(w, h)
        except Exception:
            pass

    ############################################################################
    def _on_resize(self, _event: Event) -> None:
        ''' Re-layout after a window resize, enforcing the minimum size

        Parameters:
            _event: the matplotlib resize event (unused)
        '''
        if self._resizing:
            return
        fw, fh = self.fig.get_size_inches()
        minw = self.base_size[0] * self.min_scale
        minh = self.base_size[1] * self.min_scale
        if fw < minw or fh < minh:   # backends without a native minimum
            self._resizing = True
            try:
                self.fig.set_size_inches(max(fw, minw), max(fh, minh),
                                         forward=True)
            finally:
                self._resizing = False
        self._layout()
        self.fig.canvas.draw_idle()

    # -- drawing -------------------------------------------------------
    ############################################################################
    def set_title(self, text: str) -> None:
        ''' Set or replace the figure title (subclass hook)

        Parameters:
            text: the title (mathtext allowed)
        '''
        raise NotImplementedError

    ############################################################################
    def render(self, state: Any) -> None:
        ''' Redraw every panel for one state

        Parameters:
            state: the object each panel reads its attributes from
        '''
        for panel, ax in zip(self.panels, self._axes):
            ax.clear()
            if panel.xlim is not None:
                ax.set_xlim(*panel.xlim)
            if panel.ylim is not None:
                ax.set_ylim(*panel.ylim)
            ax.patch.set_alpha(0)
            panel.draw(ax, state)
        self._scale_text()
        self.fig.canvas.draw_idle()

    ############################################################################
    def is_open(self) -> bool:
        ''' Report whether the window is still open

        Returns:
            True if the figure has not been closed (bool)
        '''
        return plt.fignum_exists(self.fig.number)

    ############################################################################
    def close(self) -> None:
        ''' Close the window'''
        plt.close(self.fig)


class Scene(BaseScene):
    ''' Lay out panels on a fixed-aspect canvas of abstract units

    The canvas keeps the aspect ratio of figsize and is centered in the
    window, so shapes stay undistorted when the window is resized.

    Parameters:
        panels:    the panels to show, each with its own rect on the canvas
        canvas:    (width, height) of the abstract canvas
        figsize:   (width, height) in inches at scale 1
        min_scale: smallest allowed window size, as a fraction of figsize
        title:     optional figure title
        theme:     colors and font sizes
        fig:       an existing figure to draw into; a new one if None
    '''

    ############################################################################
    def __init__(self,
                 panels:    Sequence[Panel],
                 *,
                 canvas:    tuple[float, float] = (200, 200),
                 figsize:   tuple[float, float] = (7, 5),
                 min_scale: float = 0.6,
                 title:     str | None = None,
                 theme:     Theme = DEFAULT_THEME,
                 fig:       Figure | None = None
                ) -> None:
        super().__init__(panels, figsize, min_scale, theme, fig)
        self.canvas: tuple[float, float] = canvas
        cw, ch = canvas

        bg = self.fig.add_axes((0, 0, 1, 1), zorder=0)
        bg.set_xlim(0, cw)
        bg.set_ylim(0, ch)
        bg.set_axis_off()
        self._bg: Axes = bg
        self._title_artist: Text | None = None
        if title:
            self.set_title(title)

        for p in self.panels:
            assert p.rect is not None
            x0, x1, y0, y1 = p.rect
            if p.border:  # background card extends slightly past the panel
                bg.add_patch(Rectangle((x0 - 5, y0), (x1 - x0) + 10,
                                       (y1 - y0) + 12,
                                       facecolor=theme.border_face,
                                       edgecolor=theme.border_edge))
            if p.title:
                bg.text((x0 + x1) / 2, y1 + 2, p.title, ha='center',
                        va='bottom', fontsize=theme.font_small + 1)
            ax = self.fig.add_axes((0, 0, 1, 1), zorder=1)
            ax.patch.set_alpha(0)
            self._axes.append(ax)
        self._connect()

    ############################################################################
    def _scalable_axes(self) -> list[Axes]:
        ''' The background axes (titles, cards) plus the panel axes'''
        return [self._bg] + self._axes

    ############################################################################
    def _layout(self) -> None:
        ''' Place the canvas (fixed aspect, centered) and scale all text'''
        fw, fh = self.fig.get_size_inches()
        s = self.scale
        wf = self.base_size[0] * s / fw
        hf = self.base_size[1] * s / fh
        ox, oy = (1 - wf) / 2, (1 - hf) / 2
        cw, ch = self.canvas
        self._bg.set_position((ox, oy, wf, hf))
        for p, ax in zip(self.panels, self._axes):
            assert p.rect is not None
            x0, x1, y0, y1 = p.rect
            ax.set_position((ox + wf * x0 / cw, oy + hf * y0 / ch,
                             wf * (x1 - x0) / cw, hf * (y1 - y0) / ch))
        self._scale_text()

    ############################################################################
    def set_title(self, text: str) -> None:
        ''' Set or replace the bold figure title

        Parameters:
            text: the title (mathtext allowed)
        '''
        if self._title_artist is not None:
            self._title_artist.remove()
        cw, ch = self.canvas
        self._title_artist = self._bg.text(
            cw / 2, ch - 3, text, ha='center', va='top',
            fontweight='bold', fontsize=self.theme.title_size)
        self._scale_text()
