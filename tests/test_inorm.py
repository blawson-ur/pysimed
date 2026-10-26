''' Tests for inorm and the inversion engine behind the i* functions'''
from __future__ import annotations

from typing import Any

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import pytest
from matplotlib.backend_bases import ResizeEvent
from scipy.stats import norm

import pysimed.viz.player as pl
from pysimed import inorm

U: list[float] = [0.12, 0.5, 0.93, 0.31, 0.77, 0.05, 0.64]


@pytest.fixture(autouse=True)
def close_figures() -> Any:
    ''' Close every figure a test opens'''
    yield
    plt.close('all')


def test_values_match_scipy() -> None:
    ''' The variates are the normal quantiles of u'''
    out = inorm(U, 10, 2, plot=False)
    assert out == pytest.approx(list(norm.ppf(U, 10, 2)))
    assert out.fig is None and isinstance(out, list)


def test_scalar_u_and_default_draw() -> None:
    ''' A scalar u works, and omitting u draws one uniform'''
    assert inorm(0.5, 3, 1, plot=False) == pytest.approx([3.0])
    assert len(inorm(mean=3, sd=1, plot=False)) == 1


def test_default_plot_has_three_axes() -> None:
    ''' All three plots show by default, titled for the distribution'''
    out = inorm(U, 10, 2)
    assert out.ax_cdf and out.ax_pdf and out.ax_ecdf
    assert 'Normal' in out.scene._title_artist.get_text()


@pytest.mark.parametrize('kwargs, shown', [
    (dict(show=5), (True, False, True)),
    (dict(show=[0, 1, 0]), (False, True, False)),
    (dict(showPDF=False), (True, False, True)),
    (dict(showCDF=False, showECDF=False), (False, True, False)),
])
def test_which_plots_show(kwargs: dict[str, Any],
                          shown: tuple[bool, bool, bool]) -> None:
    ''' show and the show_ flags select the plots

    Parameters:
        kwargs: the show-related arguments
        shown:  whether the cdf, pdf and ecdf axes should exist
    '''
    out = inorm(U, 10, 2, **kwargs)
    assert (out.ax_cdf is not None, out.ax_pdf is not None,
            out.ax_ecdf is not None) == shown


def test_population_only() -> None:
    ''' u = None shows the population plots and returns no variates'''
    out = inorm(None, 3, 1)
    assert list(out) == [] and out.ax_pdf is not None
    assert out.ax_ecdf is not None and out.ax_cdf is None


def test_many_values_use_quartile_lines() -> None:
    ''' Past maxInvPlotted the cdf plot switches to quartile lines'''
    u = [(k + 0.5) / 80 for k in range(80)]
    out = inorm(u, 0, 1, show=4, maxInvPlotted=20)
    dashed = [ln for ln in out.ax_cdf.lines if ln.get_linestyle() == '--']
    assert 0 < len(dashed) <= 2 * 6 + 2 * 5   # 5 quartiles + the latest


def test_draw_on_returned_axes() -> None:
    ''' Users can annotate the plots in data coordinates (the ks example)'''
    out = inorm(U, 10, 2, showECDF=True)
    before = len(out.ax_ecdf.lines)
    for x in (9.5, 10.0, 10.5):
        y = norm.cdf(x, 10, 2)
        out.ax_ecdf.plot([x, x], [y, y + 0.1], color='darkgreen')
    assert len(out.ax_ecdf.lines) == before + 3
    out.fig.canvas.draw()


def test_caller_supplied_axes() -> None:
    ''' axes= draws into the caller's layout (R's respectLayout)'''
    fig, axs = plt.subplots(1, 3)
    out = inorm(U, 10, 2, axes=list(axs))
    assert (out.ax_cdf, out.ax_pdf, out.ax_ecdf) == tuple(axs)
    assert axs[0].lines and axs[1].patches and axs[2].lines
    with pytest.raises(ValueError, match='only 2 axes'):
        inorm(U, 10, 2, axes=list(axs[:2]))


def test_interactive_keys_return_values_so_far(
        monkeypatch: pytest.MonkeyPatch) -> None:
    ''' Quitting early returns only the variates reached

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
    out = inorm(U, 10, 2, plotDelay=-1)
    assert out == pytest.approx(list(norm.ppf(U[:3], 10, 2)))


@pytest.mark.parametrize('kwargs, match', [
    (dict(u=[0.5, 1.2]), '0 < u < 1'),
    (dict(sd=0), "'sd' must be positive"),
    (dict(sd='a'), "'sd'"),
    (dict(mean=None), "'mean'"),
    (dict(minPlotQuantile=0.9, maxPlotQuantile=0.1), 'less than'),
    (dict(minPlotQuantile=0), "'minPlotQuantile'"),
    (dict(maxPlotQuantile=1), "'maxPlotQuantile'"),
    (dict(maxInvPlotted=2), "'maxInvPlotted'"),
    (dict(plotDelay=-2), "'plotDelay'"),
    (dict(sampleColor='notacolor', plot=True), "'sampleColor'"),
    (dict(show=9), "'show'"),
    (dict(plot='yes'), "'plot'"),
])
def test_validation(kwargs: dict[str, Any], match: str) -> None:
    ''' Bad arguments raise informative errors

    Parameters:
        kwargs: the arguments to override
        match:  text expected in the error message
    '''
    args: dict[str, Any] = dict(u=U, mean=0, sd=1, plot=False)
    args.update(kwargs)
    with pytest.raises((ValueError, TypeError), match=match):
        inorm(**args)


def test_warns_when_nothing_to_show() -> None:
    ''' All plots off warns and still returns the variates'''
    with pytest.warns(UserWarning, match='all False'):
        out = inorm(U, 0, 1, show=0)
    assert len(out) == len(U)


def test_gridscene_resizes_with_minimum() -> None:
    ''' The stacked plots rescale, and the window cannot get too small'''
    out = inorm(U, 10, 2, plotDelay=-1, show=7) if False else inorm(U, 10, 2)
    fig = out.fig
    label = out.ax_cdf.yaxis.label
    full = label.get_fontsize()
    fig.set_size_inches(5 * 0.6, 6 * 0.6)
    ResizeEvent('resize_event', fig.canvas)._process()
    assert label.get_fontsize() == pytest.approx(full * 0.6)
    fig.set_size_inches(1, 1)
    ResizeEvent('resize_event', fig.canvas)._process()
    assert fig.get_size_inches()[0] >= 5 * 0.6 - 1e-6


################################################################################
def test_default_u_comes_from_the_package_generator() -> None:
    ''' Omitting u draws vunif(1) on stream 0, so it follows set_seed'''
    from pysimed import set_seed, vunif
    set_seed(5)
    u = vunif(1)
    set_seed(5)
    out = inorm(mean=3, sd=2, plot=False)
    assert out == pytest.approx([norm.ppf(u, 3, 2)])
    set_seed(5)
    assert inorm(mean=3, sd=2, plot=False) == out
