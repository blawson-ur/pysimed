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
from pysimed.viz.panels.cdf_inversion import point_size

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
    bw, bh = out.scene.base_size
    fig.set_size_inches(bw * 0.6, bh * 0.6)
    ResizeEvent('resize_event', fig.canvas)._process()
    assert label.get_fontsize() == pytest.approx(full * 0.6)
    fig.set_size_inches(1, 1)
    ResizeEvent('resize_event', fig.canvas)._process()
    assert fig.get_size_inches()[0] >= bw * 0.6 - 1e-6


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


################################################################################
def test_title_and_subtitle_share_a_size_and_sit_together() -> None:
    ''' Both header lines are bold, the same size, and one line apart'''
    out = inorm(U, 10, 2)
    title, sub = out.scene._title_artist, out.scene._subtitle_artist
    assert title.get_fontsize() == sub.get_fontsize()
    assert title.get_fontweight() == sub.get_fontweight() == 'bold'
    gap = title.get_position()[1] - sub.get_position()[1]
    assert 0 < gap < 0.05                         # close, not far apart
    assert title.get_position()[1] < 0.96         # and not jammed at the top


################################################################################
def test_dots_shrink_when_plots_share_the_window() -> None:
    ''' R shrinks points by 0.83 for two stacked plots and 0.66 for three'''
    one, two, three = (point_size(10, k) for k in (1, 2, 3))
    assert one > two > three
    assert (two / one) ** 0.5 == pytest.approx(0.83)
    assert (three / one) ** 0.5 == pytest.approx(0.66)
    assert point_size(10) == one                  # one plot is the default
    out = inorm(U, 10, 2)                         # three plots
    sizes = out.ax_cdf.collections[0].get_sizes()
    assert sizes[0] < one


################################################################################
def test_plot_region_is_padded_like_r() -> None:
    ''' The region extends 4% past the limits; the y axis is left of dots'''
    lo, hi = norm.ppf([0.01, 0.99], 10, 2)
    span = hi - lo
    for ax in inorm(U, 10, 2).fig.axes:
        assert ax.get_xlim() == pytest.approx((lo - 0.04 * span,
                                               hi + 0.04 * span))
        assert ax.spines['bottom'].get_bounds() == pytest.approx((lo, hi))
    out = inorm(U, 10, 2, show=4)
    assert out.ax_cdf.get_ylim() == pytest.approx((-0.04, 1.04))
    assert out.ax_cdf.spines['left'].get_bounds() == pytest.approx((0, 1))
    u_x = lo - 0.02 * span                        # where the u points sit
    xs = {round(float(x), 9) for c in out.ax_cdf.collections
          for x in c.get_offsets()[:, 0]}
    assert round(u_x, 9) in xs                    # dots are inside the axes
    assert out.ax_cdf.get_xlim()[0] < u_x < lo    # ... right of the y axis


################################################################################
def test_dotted_limits_show_at_both_quantiles() -> None:
    ''' Dotted verticals mark the plotted quantile limits, as in R'''
    lo, hi = norm.ppf([0.01, 0.99], 10, 2)
    ax = inorm(U, 10, 2, show=4).ax_cdf
    dotted = [ln.get_xdata()[0] for ln in ax.lines
              if ln.get_linestyle() == ':']
    assert sorted(dotted) == pytest.approx([lo, hi])
    ax = inorm(U, 10, 2, show=4, minPlotQuantile=0.0001, maxPlotQuantile=0.5
               ).ax_cdf
    assert len([ln for ln in ax.lines if ln.get_linestyle() == ':']) == 2


################################################################################
def test_tick_labels_stay_close_and_the_histogram_hangs_behind_them() -> None:
    ''' The labels keep a small gap; the variates hang from the axis'''
    ax = inorm(U, 10, 2, show=4).ax_cdf
    assert ax.xaxis.get_major_ticks()[0].get_pad() < 6
    bars = [p for p in ax.patches if p.get_facecolor()[3] < 1]
    assert bars and all(p.get_y() < 0 and p.get_y() + p.get_height() == 0
                        for p in bars)         # top at the axis, then down
    assert all(p.get_zorder() < ax.xaxis.get_ticklabels()[0].get_zorder()
               for p in bars)                     # drawn behind the labels


################################################################################
def test_values_beyond_the_plotted_range_are_clipped() -> None:
    ''' A variate past the quantile limit does not draw in the padding'''
    out = inorm(U + [0.9995, 0.0002], 10, 2)      # two u beyond 0.99 / 0.01
    out.fig.canvas.draw()
    lo, hi = norm.ppf([0.01, 0.99], 10, 2)
    for ax in (out.ax_pdf, out.ax_ecdf):
        spans = []
        for artist in list(ax.lines) + list(ax.patches):
            box = artist.get_clip_box()
            if box is not None:
                x0, x1 = ax.transData.inverted().transform(
                    [[box.x0, 0], [box.x1, 0]])[:, 0]
                spans.append((round(float(x0), 6), round(float(x1), 6)))
        assert (round(float(lo), 6), round(float(hi), 6)) in spans


################################################################################
@pytest.mark.parametrize('count', [10, 60])      # single lines, and quartiles
def test_variate_dots_stay_inside_the_plotted_limits(count: int) -> None:
    ''' No dot appears on the axis beyond the dotted quantile limits'''
    from pysimed import set_seed, vunif
    lo, hi = norm.ppf([0.01, 0.99], 10, 2)
    set_seed(12345)
    u = vunif(count - 2) + [0.0005, 0.9995]      # two beyond the limits
    out = inorm(u, 10, 2, show=4, maxInvPlotted=50)
    on_axis = [x for c in out.ax_cdf.collections
               for x, y in c.get_offsets() if abs(y) < 1e-12]
    assert on_axis                                # the in-range ones show
    assert all(lo - 1e-9 <= x <= hi + 1e-9 for x in on_axis)
    left_dots = [y for c in out.ax_cdf.collections
                 for x, y in c.get_offsets() if x < lo - 0.015 * (hi - lo)]
    assert len(left_dots) >= count                # every u keeps its dot


################################################################################
def test_a_tall_bar_is_cut_off_at_the_top_with_dots(
        monkeypatch: pytest.MonkeyPatch) -> None:
    ''' At step 1 one variate gives a bar taller than the pdf plot: clip it

    The plot's height comes from all the variates, so while stepping a
    young histogram can be taller; R cuts the bar off and adds "..." above.

    Parameters:
        monkeypatch: pytest fixture used to stop after the first step
    '''
    from pysimed import set_seed, vunif
    orig = pl.Player.__init__
    monkeypatch.setattr(pl.Player, '__init__', lambda self, *a, **kw:
                        orig(self, *a, **kw, key_source=['q']))
    set_seed(12345)
    out = inorm(vunif(10), 0, 1, show=6, plotDelay=-1)
    ax = out.ax_pdf
    out.fig.canvas.draw()
    top = ax.get_ylim()[1] / 1.04                 # the plot's top (pdfYMax)
    tall = [b for b in ax.patches if b.get_height() > top]
    assert len(tall) == 1                         # one variate: one tall bar
    box = tall[0].get_clip_box()
    y1 = ax.transData.inverted().transform([[0, box.y1]])[0, 1]
    assert y1 == pytest.approx(top)               # but is cut off at the top
    dots = [c for c in ax.collections if len(c.get_offsets()) == 3]
    assert len(dots) == 1                         # three continuation dots
    xs, ys = dots[0].get_offsets()[:, 0], dots[0].get_offsets()[:, 1]
    centre = tall[0].get_x() + tall[0].get_width() / 2
    assert xs.tolist() == [centre] * 3            # exactly over the bar
    assert ys[0] > top and ys[0] < ys[1] < ys[2]  # stacked above its cut-off
    assert out.ax_cdf is not ax                   # and a different pane


################################################################################
def test_the_docs_decorator_fills_every_placeholder() -> None:
    ''' help(inorm) shows the shared parameters and the examples'''
    import pysimed
    doc = pysimed.inorm.__doc__
    assert '{' not in doc.replace('{k+1}', '')    # nothing left unfilled
    for name in ('minPlotQuantile', 'showCDF', 'showPDF', 'showECDF',
                 'maxInvPlotted', 'plotDelay', 'axes'):
        assert f'{name}:' in doc
    examples = doc[doc.index('Examples:'):]
    assert examples.count('>>> ') > 15
    assert 'inorm(vunif(10), 10, 2, show=7)' in examples
    assert doctest_skips(examples) == 2           # the two that wait for keys


################################################################################
def doctest_skips(text: str) -> int:
    ''' Count the examples marked to be skipped by the doctest run

    Parameters:
        text: a docstring
    Returns:
        how many lines carry "doctest: +SKIP" (int)
    '''
    return text.count('doctest: +SKIP')


################################################################################
def test_inversion_result_has_a_public_home() -> None:
    ''' The class users receive is pysimed.InversionResult'''
    import pickle

    import pysimed
    from pysimed import InversionResult
    out = inorm(U, 10, 2, plot=False)
    assert isinstance(out, InversionResult) and isinstance(out, list)
    assert type(out) is pysimed.InversionResult
    assert type(out).__module__ == 'pysimed'
    assert str(type(out)) == "<class 'pysimed.InversionResult'>"
    clone = pickle.loads(pickle.dumps(out))       # pickles by its public name
    assert type(clone) is InversionResult and list(clone) == list(out)
    assert clone.fig is None and clone.ax_cdf is None


################################################################################
def test_every_public_class_is_published_at_the_top() -> None:
    ''' Classes in __all__ were marked @public, so they show as pysimed.X'''
    import inspect

    import pysimed
    classes = [getattr(pysimed, name) for name in pysimed.__all__
               if inspect.isclass(getattr(pysimed, name))]
    assert classes                                # (InversionResult, so far)
    for cls in classes:
        assert cls.__module__ == 'pysimed', cls
        assert getattr(pysimed, cls.__name__) is cls


################################################################################
def test_the_ks_example_draws_where_the_biggest_gap_is() -> None:
    ''' The documented overlay sits at the ecdf-cdf gap, wherever it falls'''
    import numpy as np
    from scipy.stats import kstest

    import pysimed
    from pysimed import set_seed, vunif
    for seed in (54321, 1, 2, 3):                 # the gap moves with the data
        set_seed(seed)
        vals = inorm(vunif(10), 10, 2, showECDF=True)
        ks = kstest(vals, norm(10, 2).cdf)
        # the gap found by hand from the steps of the ecdf
        xs, n = np.sort(vals), len(vals)
        cdf = norm.cdf(xs, 10, 2)
        above, below = np.arange(1, n + 1) / n - cdf, cdf - np.arange(n) / n
        best = above.argmax() if above.max() >= below.max() else below.argmax()
        assert ks.statistic_location == pytest.approx(xs[best])
        before = len(vals.ax_ecdf.collections)
        D = ks.statistic_sign * ks.statistic
        x = ks.statistic_location + np.arange(-0.5, 0.51, 0.1)
        y = norm.cdf(x, 10, 2)
        drawn = vals.ax_ecdf.vlines(x, y, y + D, color='darkgreen',
                                    linewidth=2, clip_on=False)
        assert len(vals.ax_ecdf.collections) == before + 1
        segs = np.array(drawn.get_segments())
        assert segs[:, 0, 0].mean() == pytest.approx(ks.statistic_location)
        assert np.allclose(segs[:, 1, 1] - segs[:, 0, 1], D)
        plt.close('all')
    doc = pysimed.inorm.__doc__
    assert 'statistic_location' in doc and 'ax_cdf.axhline' in doc


################################################################################
def test_window_starts_larger_the_more_plots_it_holds() -> None:
    ''' One plot keeps 5 x 6 inches; two and three plots open larger'''
    sizes = {k: tuple(inorm(U, 10, 2, show=code).fig.get_size_inches())
             for k, code in ((1, 4), (2, 5), (3, 7))}
    for k, expected in {1: (5, 6), 2: (5.4, 7), 3: (5.8, 8)}.items():
        assert sizes[k] == pytest.approx(expected)
    assert sizes[1][1] < sizes[2][1] < sizes[3][1]
    two = inorm(None, 10, 2)                      # population only: 2 plots
    assert tuple(two.fig.get_size_inches()) == pytest.approx(sizes[2])
    fig, axs = plt.subplots(1, 3, figsize=(9, 3))
    inorm(U, 10, 2, axes=list(axs))               # the caller's own figure
    assert tuple(fig.get_size_inches()) == pytest.approx((9, 3))


################################################################################
def test_spacing_stays_the_same_in_inches_at_every_size() -> None:
    ''' Margins, header and gaps do not stretch with the larger windows'''
    for code in (4, 5, 7):
        out = inorm(U, 10, 2, show=code)
        w, h = out.fig.get_size_inches()
        pos = [ax.get_position() for ax in out.scene.axes]
        assert (1 - pos[0].y1) * h == pytest.approx(0.69)       # above the top
        sub, title = out.scene._subtitle_artist, out.scene._title_artist
        assert (title.get_position()[1] - sub.get_position()[1]) * h == \
            pytest.approx(0.204)                                 # header gap
        assert pos[-1].y0 * h == pytest.approx(0.54)   # below (no legend)
        for upper, lower in zip(pos[:-1], pos[1:]):
            assert (upper.y0 - lower.y1) * h == pytest.approx(0.57)
    sizes = [(w, h) for w, h in [(5, 6), (5.4, 7), (5.8, 8)]]
    heights = [((1 - 0.69 / h) - 0.54 / h - (n - 1) * 0.57 / h) / n * h
               for n, (w, h) in zip((1, 2, 3), sizes)]
    assert heights[0] > heights[1] > heights[2] > 1.5      # inches per plot


################################################################################
def test_legend_and_status_keep_their_height_in_inches(
        monkeypatch: pytest.MonkeyPatch) -> None:
    ''' The key legend and status line sit the same distance from the edge

    Parameters:
        monkeypatch: pytest fixture used to inject scripted keys
    '''
    seen: list[pl.Player] = []
    orig = pl.Player.__init__

    def patched(self: pl.Player, *a: Any, **kw: Any) -> None:
        ''' Player.__init__ with scripted keys instead of a window

        Parameters:
            self: the Player being built
            a:    positional arguments for Player.__init__
            kw:   keyword arguments for Player.__init__
        '''
        orig(self, *a, **kw, key_source=['enter'])
        seen.append(self)

    monkeypatch.setattr(pl.Player, '__init__', patched)
    for code in (4, 7):
        inorm(U, 10, 2, show=code, plotDelay=-1)
    for player in seen:
        h = player.scene.fig.get_figheight()
        assert player._footer[0][0].get_position()[1] * h == \
            pytest.approx(0.18)
        assert player._status.get_position()[1] * h == pytest.approx(0.42)
        assert (1 - player._counter.get_position()[1]) * h == \
            pytest.approx(0.048)
    assert seen[0].scene.fig.get_figheight() == 6
    assert seen[1].scene.fig.get_figheight() == 8
