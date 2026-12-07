''' Tests for ibinom and the discrete inversion engine'''
from __future__ import annotations

from typing import Any

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.stats import binom

import pysimed.viz.player as pl
from pysimed import InversionResult, ibinom
from pysimed.variates._distributions import binom_distribution
from pysimed.viz.gridscene import GridScene

U10: list[float] = [0.12, 0.5, 0.93, 0.31, 0.77, 0.05, 0.64, 0.4, 0.88, 0.22]
U120: list[float] = np.random.default_rng(1).uniform(size=120).tolist()


@pytest.fixture(autouse=True)
def close_figures() -> Any:
    ''' Close every figure a test opens'''
    yield
    plt.close('all')


################################################################################
def test_variates_match_r_qbinom() -> None:
    ''' Reference values from R: qbinom(u, size, prob) for these u'''
    assert ibinom(U10, 7, 0.4, plot=False) == [1, 3, 5, 2, 4, 1, 3, 2, 4, 2]
    assert ibinom(U10, 40, 0.3, plot=False) == [9, 12, 16, 11, 14, 7, 13, 11,
                                                15, 10]


################################################################################
def test_values_are_integers_and_match_scipy() -> None:
    ''' The variates are Python ints from scipy's quantile function'''
    out = ibinom(U120, 12, 0.35, plot=False)
    assert isinstance(out, InversionResult) and out.fig is None
    assert all(type(v) is int for v in out)
    assert out == binom.ppf(U120, 12, 0.35).astype(int).tolist()


################################################################################
@pytest.mark.parametrize('size, prob, expected', [
    (3, 0.0, [0, 0, 0, 0, 3]),                # from R's qbinom
    (3, 0.5, [0, 1, 1, 2, 3]),
    (3, 1.0, [0, 3, 3, 3, 3]),
])
def test_quantile_function_has_rs_values_at_0_and_1(
        size: int, prob: float, expected: list[float]) -> None:
    ''' qbinom(0) is 0 in R though scipy says -1; both ends are R's

    Parameters:
        size:     number of trials
        prob:     probability of success
        expected: what R's qbinom gives for the quantiles 0, .25, .5, .75, 1
    '''
    ppf = binom_distribution(size, prob).ppf
    assert ppf([0, 0.25, 0.5, 0.75, 1]).tolist() == expected


################################################################################
def test_default_u_follows_the_seed() -> None:
    ''' Omitting u draws vunif(1), so it is reproducible after set_seed'''
    from pysimed import set_seed, vunif
    set_seed(5)
    u = vunif(1)
    set_seed(5)
    assert ibinom(size=10, prob=0.3, plot=False) == \
        binom.ppf([u], 10, 0.3).astype(int).tolist()


################################################################################
@pytest.mark.parametrize('kwargs, error, match', [
    (dict(prob=0.4), TypeError, "missing required argument: 'size'"),
    (dict(size=7), TypeError, "missing required argument: 'prob'"),
    (dict(size=0, prob=0.4), ValueError, "'size' must be positive"),
    (dict(size=-3, prob=0.4), ValueError, "'size' must be positive"),
    (dict(size=7.5, prob=0.4), ValueError, 'positive integer value'),
    (dict(size='7', prob=0.4), TypeError, "'size'"),
    (dict(size=7, prob=1.2), ValueError, "'prob' must be"),
    (dict(size=7, prob=-0.1), ValueError, "'prob' must be"),
    (dict(size=7, prob=0.4, u=[0.5, 1.5]), ValueError, '0 < u < 1'),
    (dict(size=7, prob=0.4, minPlotQuantile=0.9, maxPlotQuantile=0.1),
     ValueError, 'less than'),
    (dict(size=7, prob=0.4, maxPlotQuantile=1.5), ValueError,
     "'maxPlotQuantile'"),
    (dict(size=7, prob=0.4, show=9), ValueError, "'show'"),
    (dict(size=7, prob=0.4, maxInvPlotted=2), ValueError, "'maxInvPlotted'"),
])
def test_validation(kwargs: dict[str, Any], error: type[Exception],
                    match: str) -> None:
    ''' Bad or missing arguments raise informative errors

    Parameters:
        kwargs: the arguments (plot is off)
        error:  the exception expected
        match:  text expected in its message
    '''
    kwargs.setdefault('u', U10)
    with pytest.raises(error, match=match):
        ibinom(plot=False, **kwargs)


################################################################################
def test_size_may_be_a_whole_float_or_numpy_integer() -> None:
    ''' R accepts any numeric whole number for size'''
    assert ibinom(U10, 7.0, 0.4, plot=False) == ibinom(U10, 7, 0.4, plot=False)
    assert ibinom(U10, np.int64(7), 0.4, plot=False)[:2] == [1, 3]


################################################################################
def test_default_plot_has_three_axes_and_a_title() -> None:
    ''' All three plots show, titled for the distribution'''
    out = ibinom(U10, 7, 0.4)
    assert out.ax_cdf and out.ax_pdf and out.ax_ecdf
    assert out.scene._title_artist.get_text() == 'Binomial (n = 7, p = 0.4)'
    assert out.scene._subtitle_artist.get_text() == 'random variate generation'


################################################################################
@pytest.mark.parametrize('kwargs, shown', [
    (dict(show=5), (True, False, True)),
    (dict(show=[0, 1, 0]), (False, True, False)),
    (dict(showPMF=False), (True, False, True)),
    (dict(showCDF=False, showECDF=False), (False, True, False)),
])
def test_which_plots_show(kwargs: dict[str, Any],
                          shown: tuple[bool, bool, bool]) -> None:
    ''' show and the show flags choose the plots

    Parameters:
        kwargs: the show-related arguments
        shown:  whether the cdf, pmf and ecdf axes should exist
    '''
    out = ibinom(U10, 7, 0.4, **kwargs)
    assert (out.ax_cdf is not None, out.ax_pdf is not None,
            out.ax_ecdf is not None) == shown


################################################################################
def test_population_only() -> None:
    ''' u = None shows the pmf and the cdf (through the ecdf plot)'''
    out = ibinom(None, 7, 0.4)
    assert list(out) == [] and out.ax_cdf is None
    assert out.ax_pdf is not None and out.ax_ecdf is not None


################################################################################
def test_caller_supplied_axes() -> None:
    ''' axes= draws into the caller's own layout'''
    fig, axs = plt.subplots(1, 3)
    out = ibinom(U10, 7, 0.4, axes=list(axs))
    assert (out.ax_cdf, out.ax_pdf, out.ax_ecdf) == tuple(axs)
    assert axs[0].lines and axs[1].collections and axs[2].lines


################################################################################
def test_axis_limits_and_padding_follow_r() -> None:
    ''' The whole support gives no 2% stub; the plot region adds 4%'''
    out = ibinom(U10, 7, 0.4, show=4)
    lo, hi = out.ax_cdf.get_xlim()
    assert (lo, hi) == pytest.approx((-0.28, 7.28))      # 0..7 plus 4%
    assert out.ax_cdf.get_ylim() == pytest.approx((-0.04, 1.04))
    assert list(out.ax_cdf.get_xticks()) == list(range(8))   # integer ticks
    assert not [ln for ln in out.ax_cdf.lines if ln.get_linestyle() == ':']


################################################################################
def test_limits_that_cut_the_support_pad_2_percent_and_show_dotted_lines(
) -> None:
    ''' qbinom limits 6..18: the axis runs 2% past them, dotted at its ends'''
    out = ibinom(U10, 40, 0.3, show=4, minPlotQuantile=0.02,
                 maxPlotQuantile=0.98)
    dotted = sorted(ln.get_xdata()[0] for ln in out.ax_cdf.lines
                    if ln.get_linestyle() == ':')
    assert dotted == pytest.approx([6 - 0.02 * 12, 18 + 0.02 * 12])
    span = 12.48 * 0.04
    assert out.ax_cdf.get_xlim() == pytest.approx((5.76 - span,
                                                   18.24 + span))


################################################################################
def test_inversion_lines_stop_at_the_bottom_of_the_riser() -> None:
    ''' The dashed vertical goes from 0 to F(x - 1), as in R'''
    out = ibinom([0.5], 7, 0.4, show=4)       # u = 0.5 maps to x = 3
    dashed = [(ln.get_xdata().tolist(), ln.get_ydata().tolist())
              for ln in out.ax_cdf.lines if ln.get_linestyle() == '--']
    assert any(xd == [3, 3] and yd == pytest.approx([0, binom.cdf(2, 7, 0.4)])
               for xd, yd in dashed)
    assert any(yd == [0.5, 0.5] and xd[1] == 3 for xd, yd in dashed)


################################################################################
def test_equal_variates_stack_downward_from_the_axis() -> None:
    ''' Three variates of 3 sit at y = 0, -d, -2d on the axis'''
    out = ibinom([0.5, 0.55, 0.6], 7, 0.4, show=4)
    ys = sorted((float(y) for c in out.ax_cdf.collections
                 if len(c.get_facecolor()) == 0      # the outline circles
                 for x, y in c.get_offsets() if x == 3 and y <= 1e-12),
                reverse=True)
    assert len(ys) == 3 and ys[0] == 0
    assert ys[0] - ys[1] == pytest.approx(ys[1] - ys[2]) and ys[1] < 0


################################################################################
def test_no_variate_dots_beyond_the_plotted_limits() -> None:
    ''' A u whose variate is past a limit gets only its horizontal line'''
    out = ibinom([0.0005, 0.5, 0.9995], 40, 0.3, show=4,
                 minPlotQuantile=0.02, maxPlotQuantile=0.98)
    on_axis = [float(x) for c in out.ax_cdf.collections
               for x, y in c.get_offsets() if y <= 1e-12 and x > 0]
    assert on_axis and all(6 <= x <= 18 for x in on_axis)
    ends = {round(float(ln.get_xdata()[-1]), 2)
            for ln in out.ax_cdf.lines if ln.get_linestyle() == '--'}
    assert {5.76, 18.24} <= ends              # the two cut-off lines end at
    #                                           the ends of the axis


################################################################################
def test_many_values_show_quartile_lines() -> None:
    ''' From maxInvPlotted on, five grey quartile lines replace the lines'''
    out = ibinom(U120, 7, 0.4, show=4)
    grey = [ln for ln in out.ax_cdf.lines if ln.get_linestyle() == '--'
            and ln.get_color() == '#7F7F7F']
    assert len(grey) == 10                    # 5 quartiles, 2 lines each
    few = ibinom(U10, 7, 0.4, show=4)
    assert not [ln for ln in few.ax_cdf.lines
                if ln.get_linestyle() == '--' and ln.get_color() == '#7F7F7F']


################################################################################
def test_pmf_spikes_show_relative_frequencies() -> None:
    ''' Red spikes are counts / n; the population is grey spikes with dots'''
    out = ibinom(U10, 7, 0.4, show=2)       # variates 1 3 5 2 4 1 3 2 4 2
    red = [c for c in out.ax_pdf.collections
           if c.get_linewidths()[0] == pytest.approx(3.0)]
    spikes = [c.get_segments()[0] for c in red]
    heights = {float(a[0]): float(b[1]) for a, b in spikes}  # x -> height
    assert heights == pytest.approx({1: 0.2, 2: 0.3, 3: 0.2, 4: 0.2, 5: 0.1})
    dots = [c for c in out.ax_pdf.collections if len(c.get_offsets()) == 8]
    assert dots and list(dots[0].get_offsets()[:, 1]) == pytest.approx(
        binom.pmf(range(8), 7, 0.4))


################################################################################
def test_a_spike_taller_than_the_plot_is_cut_with_dots() -> None:
    ''' One variate's spike (1.0) exceeds the plot's top: stop short'''
    out = ibinom([0.5], 7, 0.4, show=2)
    top = out.ax_pdf.get_ylim()[1] / 1.04
    dots = [c for c in out.ax_pdf.collections if len(c.get_offsets()) == 3]
    assert len(dots) == 1                         # three continuation dots
    xs, ys = dots[0].get_offsets()[:, 0], dots[0].get_offsets()[:, 1]
    assert xs.tolist() == [3, 3, 3]               # exactly over the spike
    assert ys[0] > 0.95 * top and ys[0] < ys[1] < ys[2]   # stacked upward
    spike = [c for c in out.ax_pdf.collections
             if c.get_linewidths()[0] == pytest.approx(3.0)][0]
    assert spike.get_segments()[0][1][1] == pytest.approx(0.95 * top)
    assert top == pytest.approx(1.5 * binom.pmf(range(8), 7, 0.4).max())


################################################################################
def test_stacks_get_room() -> None:
    ''' Tall stacks under the cdf widen the gap (or the bottom margin)'''
    tall = ibinom(U120, 7, 0.4).scene               # cdf is not the last plot
    assert tall._gap > GridScene.GAP
    plain = ibinom(U10, 7, 0.4).scene               # few variates stack little
    assert plain._gap == pytest.approx(GridScene.GAP)
    lone = ibinom(U120, 7, 0.4, show=4).scene       # cdf is the last plot
    assert lone._bottom > GridScene.BOTTOM_PLAIN
    assert ibinom(U10, 7, 0.4, show=2).scene._bottom == pytest.approx(
        GridScene.BOTTOM_PLAIN)


################################################################################
def test_stepping_shows_u_and_integer_x(monkeypatch: pytest.MonkeyPatch
                                       ) -> None:
    ''' The status line gives u and the integer variate at each step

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
        orig(self, *a, **kw, key_source=['enter', 'enter'])
        seen.append(self)

    monkeypatch.setattr(pl.Player, '__init__', patched)
    out = ibinom(U10, 7, 0.4, plotDelay=-1)
    assert seen[0].i == 3 and out == [1, 3, 5]
    assert seen[0]._status.get_text() == ''          # finished: nothing extra
    assert seen[0]._status_text() == 'step 3 of 10   u = 0.930 → x = 5'
    assert seen[0]._counter.get_text() == '3/10'


################################################################################
def test_exports_and_docs() -> None:
    ''' ibinom is public, documented with the shared text and examples'''
    import pysimed
    assert 'ibinom' in pysimed.__all__ and pysimed.ibinom is ibinom
    doc = ibinom.__doc__
    assert '{' not in doc
    for name in ('minPlotQuantile', 'showPMF', 'showECDF', 'size', 'prob',
                 'maxInvPlotted', 'axes'):
        assert f'{name}:' in doc
    assert 'ibinom(vunif(10), 10, 0.3, showPMF=True)' in doc
    assert doc.count('doctest: +SKIP') == 2


################################################################################
def test_ibinom_windows_start_larger_with_more_plots() -> None:
    ''' The same sizes as for the continuous functions'''
    sizes = [tuple(ibinom(U10, 7, 0.4, show=code).fig.get_size_inches())
             for code in (4, 5, 7)]
    for size, expected in zip(sizes, [(5, 6), (5.4, 7), (5.8, 8)]):
        assert size == pytest.approx(expected)
