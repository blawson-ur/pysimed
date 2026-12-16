''' Smoke tests for rendering, the interactive menu, and window resizing'''
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import pytest
from matplotlib.backend_bases import ResizeEvent
from matplotlib.figure import Figure

import pysimed.viz.player as pl
from pysimed import lehmer


def _resize(fig: Figure, w: float, h: float) -> None:
    ''' Resize a figure and deliver the resize event

    Parameters:
        fig: the figure to resize
        w:   new width in inches
        h:   new height in inches
    '''
    fig.set_size_inches(w, h)
    ResizeEvent('resize_event', fig.canvas)._process()


@pytest.mark.parametrize('args', [
    dict(a=13, m=31, seed=1), dict(a=8, m=31, seed=24),
    dict(a=12, m=20, seed=7), dict(a=4, m=6, seed=1),
    dict(a=3, m=101, seed=2), dict(a=5, m=211, seed=7),
])
def test_final_frame_renders(args: dict[str, int], tmp_path: Path) -> None:
    ''' The final frame renders and saves for small, large and degenerate cases

    Parameters:
        args:     lehmer keyword arguments a, m and seed
        tmp_path: pytest temporary directory for the saved image
    '''
    out = lehmer(**args, plotDelay=0)
    assert out
    plt.gcf().savefig(tmp_path / 'f.png')
    plt.close('all')


def test_interactive_keys_quit(monkeypatch: pytest.MonkeyPatch) -> None:
    ''' Two ENTERs then q stops after 3 steps

    Parameters:
        monkeypatch: pytest fixture used to inject scripted keys
    '''
    orig = pl.Player.__init__

    def patched(self: pl.Player, *a: Any, **kw: Any) -> None:
        ''' Player.__init__ with scripted keys instead of a window

        Parameters:
            self: the Player being built
            a:    positional arguments for Player.__init__
            kw:   keyword arguments for Player.__init__
        '''
        orig(self, *a, **kw, key_source=['enter', 'enter', 'q'])

    monkeypatch.setattr(pl.Player, '__init__', patched)
    assert len(lehmer(plotDelay=-1)) == 3
    plt.close('all')


def test_interactive_back_jump_end(monkeypatch: pytest.MonkeyPatch) -> None:
    ''' Back-stepping, jumping and e behave as documented

    Parameters:
        monkeypatch: pytest fixture used to inject scripted keys
    '''
    orig = pl.Player.__init__
    seen: list[pl.Player] = []

    def patched(self: pl.Player, *a: Any, **kw: Any) -> None:
        ''' Player.__init__ with scripted keys instead of a window

        Parameters:
            self: the Player being built
            a:    positional arguments for Player.__init__
            kw:   keyword arguments for Player.__init__
        '''
        orig(self, *a, **kw, key_source=['enter', 'enter', 'left', 'j', '7',
                                         'enter', 'e', 'q'])
        seen.append(self)

    monkeypatch.setattr(pl.Player, '__init__', patched)
    out = lehmer(plotDelay=-1)
    assert seen[0].i == 30 and len(out) == 30     # e -> end of the period
    plt.close('all')


def _unfit_boxes(fig: Figure) -> list[str]:
    ''' Find texts that overflow the filled box they are centered in

    Parameters:
        fig: the figure to inspect
    Returns:
        the overflowing texts (list of str)
    '''
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bad: list[str] = []
    for ax in fig.axes:
        for t in ax.texts:
            cx, cy = t.get_position()
            x, y = ax.transData.transform((cx, cy))
            tb = t.get_window_extent(r)
            for p in ax.patches:
                bb = p.get_window_extent(r)
                inside = bb.x0 <= x <= bb.x1 and bb.y0 <= y <= bb.y1
                if inside and p.get_clip_on() is False:
                    if tb.width > bb.width + 1 or tb.height > bb.height + 1:
                        bad.append(t.get_text())
    return bad


@pytest.mark.parametrize('scale', [1.0, 0.6])
def test_text_fits_boxes_at_min_size(scale: float) -> None:
    ''' Labels stay inside their boxes at full and minimum window size

    Parameters:
        scale: window size as a fraction of the default 7x5 inches
    '''
    lehmer(5, 211, 7, plotDelay=0, numSteps=60)
    fig = plt.gcf()
    _resize(fig, 7 * scale, 5 * scale)
    assert _unfit_boxes(fig) == []
    plt.close('all')


def test_min_size_enforced_and_aspect_kept() -> None:
    ''' A window dragged too small snaps back to the minimum size'''
    lehmer(plotDelay=0, numSteps=5)
    fig = plt.gcf()
    _resize(fig, 2, 1)
    w, h = fig.get_size_inches()
    assert w >= 7 * 0.6 - 1e-6 and h >= 5 * 0.6 - 1e-6
    plt.close('all')


def test_markers_scale_with_window() -> None:
    ''' Dot area follows the square of the window scale'''
    lehmer(plotDelay=0, numSteps=5)
    fig = plt.gcf()
    coll = fig.axes[-1].collections[0]
    full = coll.get_sizes()[0]
    _resize(fig, 7 * 0.6, 5 * 0.6)
    assert coll.get_sizes()[0] == pytest.approx(full * 0.36)
    plt.close('all')


def test_interactive_steps_are_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    ''' An unbounded interactive run cannot jump past 10000 steps

    Parameters:
        monkeypatch: pytest fixture used to inject scripted keys
    '''
    orig = pl.Player.__init__
    seen: list[pl.Player] = []

    def patched(self: pl.Player, *a: Any, **kw: Any) -> None:
        ''' Player.__init__ with scripted keys instead of a window

        Parameters:
            self: the Player being built
            a:    positional arguments for Player.__init__
            kw:   keyword arguments for Player.__init__
        '''
        orig(self, *a, **kw, key_source=['j', '9', '9', '9', '9', '9',
                                         'enter', 'q'])
        seen.append(self)

    monkeypatch.setattr(pl.Player, '__init__', patched)
    out = lehmer(plotDelay=-1)
    assert seen[0].i == 1 and len(out) == 1       # the jump was refused
    plt.close('all')


################################################################################
def test_lehmer_has_no_step_counter(monkeypatch: pytest.MonkeyPatch) -> None:
    ''' lehmer shows its step in the equation, so no corner counter'''
    orig = pl.Player.__init__
    seen: list[pl.Player] = []

    def patched(self: pl.Player, *a: Any, **kw: Any) -> None:
        ''' Player.__init__ with scripted keys instead of a window

        Parameters:
            self: the Player being built
            a:    positional arguments for Player.__init__
            kw:   keyword arguments for Player.__init__
        '''
        orig(self, *a, **kw, key_source=['enter', 'enter'])
        seen.append(self)

    monkeypatch.setattr(pl.Player, '__init__', patched)
    lehmer(plotDelay=-1)
    assert seen[0].i == 3 and seen[0]._counter.get_text() == ''
    plt.close('all')


################################################################################
def test_own_artists_stay_at_or_below_zorder_5() -> None:
    ''' The README and the i* docs tell users to draw with a zorder above 5
    to be on top; that holds only while the plots' own artists stay at 5 or
    below'''
    import matplotlib.axis

    import pysimed
    for vals in (pysimed.inorm([0.1, 0.5, 0.9], 10, 2, show=7),
                 pysimed.ibinom([0.1, 0.5, 0.9], size=7, prob=0.4, show=7)):
        for ax in (vals.ax_cdf, vals.ax_pdf, vals.ax_ecdf):
            # the axis lines themselves are set to 10 on purpose, to stay on
            # top; they are not plotted lines
            assert max(a.get_zorder() for a in ax.get_children()
                       if not isinstance(a, matplotlib.axis.Axis)) <= 5


################################################################################
def test_nhpp_artists_stay_below_zorder_10() -> None:
    ''' The README tells users that zorder=10 puts their lines on top of
    any of pysimed's plotted lines and points, iNHPP's included'''
    import matplotlib.axis

    import pysimed
    res = pysimed.iNHPP(seed=8675309, plotDelay=0)
    for ax in (res.ax_if, res.ax_inversion, res.ax_realization):
        if ax is not None:
            assert max(a.get_zorder() for a in ax.get_children()
                       if not isinstance(a, matplotlib.axis.Axis)) < 10
