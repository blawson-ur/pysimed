''' Tests for the continuous i* functions (all but inorm, which has its own)'''
from __future__ import annotations

from typing import Any

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import pytest

import pysimed

U: list[float] = [0.01, 0.2, 0.5, 0.77, 0.99]

# function, arguments, R's quantiles at U (R 2.1.0), the plot title
CASES: list[tuple[str, dict[str, Any], list[float], str]] = [
    ('ibeta', dict(shape1=3, shape2=1),
     [0.215443469, 0.584803548, 0.793700526, 0.916565645, 0.996655493],
     'Beta ($\\alpha$ = 3, $\\beta$ = 1)'),
    ('ibeta', dict(shape1=3, shape2=1, ncp=2),
     [0.274394551, 0.655882582, 0.837795728, 0.936250825, 0.997489783],
     'Beta ($\\alpha$ = 3, $\\beta$ = 1, $\\Delta$ = 2)'),
    ('icauchy', dict(location=3, scale=1),
     [-28.820516, 1.62361808, 3.0, 4.13427735, 34.820516],
     'Cauchy ($x_0$ = 3, $\\gamma$ = 1)'),
    ('ichisq', dict(df=3),
     [0.114831802, 1.00517401, 2.36597388, 4.3087186, 11.3448667],
     'Chi-Squared (n = 3)'),
    ('ichisq', dict(df=3, ncp=2),
     [0.221918791, 1.84996758, 4.13751512, 7.17236614, 17.1624571],
     'Chi-Squared (n = 3, $\\lambda$ = 2)'),
    ('iexp', dict(rate=3),
     [0.00335011195, 0.0743811838, 0.23104906, 0.48989199, 1.53505673],
     'Exponential ($\\lambda$ = 3)'),
    ('ifd', dict(df1=5, df2=5),
     [0.0911824671, 0.448930039, 1.0, 2.01600304, 10.9670207],
     'F ($n_1$ = 5, $n_2$ = 5)'),
    ('ifd', dict(df1=1, df2=2, ncp=10),
     [0.587895057, 4.94613959, 13.9683246, 40.1804554, 1092.58188],
     'F ($n_1$ = 1, $n_2$ = 2, $\\lambda$ = 10)'),
    ('igamma', dict(shape=5, scale=3),
     [3.83731824, 9.26861888, 14.0127266, 19.3320386, 34.8138767],
     'Gamma (k = 5, $\\theta$ = 3)'),
    ('ilnorm', dict(meanlog=5, sdlog=0.5),
     [46.3780396, 97.4353794, 148.413159, 214.739019, 474.933093],
     'Lognormal ($\\mu$ = 5, $\\sigma$ = 0.5)'),
    ('ilogis', dict(location=5, scale=0.5),
     [2.70244007, 4.30685282, 5.0, 5.6041556, 7.29755993],
     'Logistic ($\\mu$ = 5, s = 0.5)'),
    ('it', dict(df=4),
     [-3.74694739, -0.940964577, 0.0, 0.816596072, 3.74694739],
     "Student's t ($\\nu$ = 4)"),
    ('it', dict(df=5, ncp=10),
     [5.43612799, 8.14832945, 10.7018395, 14.1230726, 30.5401221],
     "Student's t ($\\nu$ = 5, $\\mu$ = 10)"),
    ('iunif', dict(min=-10, max=10),
     [-9.8, -6.0, 0.0, 5.4, 9.8],
     'Uniform (a = -10, b = 10)'),
    ('iweibull', dict(shape=2, scale=0.5),
     [0.0501256817, 0.236190364, 0.416277306, 0.606150965, 1.07298301],
     'Weibull (k = 2, $\\lambda$ = 0.5)'),
]


@pytest.fixture(autouse=True)
def close_figures() -> Any:
    ''' Close every figure a test opens'''
    yield
    plt.close('all')


@pytest.mark.parametrize('name, args, expected, title', CASES)
def test_variates_match_r(name: str, args: dict[str, Any],
                          expected: list[float], title: str) -> None:
    ''' The variates are R's quantiles of u'''
    out = getattr(pysimed, name)(U, plot=False, **args)
    assert out == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize('name, args, expected, title', CASES)
def test_plots_carry_the_title(name: str, args: dict[str, Any],
                               expected: list[float], title: str) -> None:
    ''' All three plots are drawn, under R's title'''
    out = getattr(pysimed, name)(U, show=7, **args)
    assert out.ax_cdf is not None and out.ax_pdf is not None
    assert out.ax_ecdf is not None
    assert title in [t.get_text() for t in out.fig.texts]


@pytest.mark.parametrize('name, args, expected, title', CASES)
def test_population_plots_without_u(name: str, args: dict[str, Any],
                                    expected: list[float], title: str
                                   ) -> None:
    ''' u = None shows the population only'''
    out = getattr(pysimed, name)(None, **args)
    assert out == []


@pytest.mark.parametrize('name, args', [
    ('ibeta', dict(shape1=3)), ('ichisq', {}), ('ifd', dict(df1=2)),
    ('igamma', {}), ('it', {}), ('iweibull', {})])
def test_missing_required_arguments(name: str, args: dict[str, Any]) -> None:
    ''' A required parameter left out is a TypeError'''
    with pytest.raises(TypeError, match='missing required'):
        getattr(pysimed, name)(0.5, plot=False, **args)


@pytest.mark.parametrize('call', [
    lambda: pysimed.icauchy(0.5, scale=0),
    lambda: pysimed.ichisq(0.5, 3, ncp=-1),
    lambda: pysimed.iexp(0.5, rate=-1),
    lambda: pysimed.ifd(0.5, 0, 2),
    lambda: pysimed.igamma(0.5, -1),
    lambda: pysimed.ilnorm(0.5, sdlog=0),
    lambda: pysimed.ilogis(0.5, scale=-2),
    lambda: pysimed.it(0.5, 3, ncp=40),
    lambda: pysimed.iunif(0.5, 2, 1),
    lambda: pysimed.iunif(0.5, 1, 1),
    lambda: pysimed.iweibull(0.5, 2, scale=0),
    lambda: pysimed.iexp(1.5),
    lambda: pysimed.iexp(0.5, minPlotQuantile=0.5, maxPlotQuantile=0.4),
    lambda: pysimed.iexp(0.5, maxPlotQuantile=1),
    lambda: pysimed.icauchy(0.5, minPlotQuantile=0),
])
def test_bad_arguments(call: Any) -> None:
    ''' Out-of-range arguments are errors, as in R'''
    with pytest.raises(ValueError):
        call()


def test_gamma_rate_and_scale() -> None:
    ''' rate and scale are alternatives; both must agree'''
    by_scale = pysimed.igamma(U, 5, scale=0.5, plot=False)
    assert pysimed.igamma(U, 5, rate=2, plot=False) == pytest.approx(by_scale)
    assert pysimed.igamma(U, 5, rate=2, scale=0.5, plot=False) \
        == pytest.approx(by_scale)
    with pytest.raises(ValueError, match='not both'):
        pysimed.igamma(U, 5, rate=2, scale=3, plot=False)


def test_gamma_title_shows_the_rate() -> None:
    ''' With rate given the title is alpha and beta, beta being the rate
    (R shows the scale there)'''
    from pysimed.variates._distributions import gamma_distribution
    assert gamma_distribution(5, 0.5, rate=2).title \
        == 'Gamma ($\\alpha$ = 5, $\\beta$ = 2)'
    assert gamma_distribution(5, 0.5).title \
        == 'Gamma (k = 5, $\\theta$ = 0.5)'


def test_infinite_density_at_a_limit_is_explained() -> None:
    ''' A pdf that is infinite at the left limit cannot be plotted'''
    with pytest.raises(ValueError, match='pdf is infinite'):
        pysimed.igamma(0.5, shape=0.5)
    assert pysimed.igamma(0.5, shape=0.5, minPlotQuantile=0.01,
                          plot=False) is not None


def test_defaults_draw_one_value() -> None:
    ''' With u omitted one variate is drawn'''
    assert len(pysimed.iexp(plot=False)) == 1
    assert len(pysimed.iunif(plot=False)) == 1


################################################################################
@pytest.mark.parametrize('shape1, shape2, ncp, at_ends', [
    (2, 2, 1, [0.0, 0.0]),                   # R: dbeta(c(0, 1), 2, 2, ncp = 1)
    (2, 1, 1, [0.0, 2.5]),
    (1, 1, 2, [0.36787944117144233, 2.0]),
    (0.5, 0.5, 1, [float('inf'), float('inf')]),
])
def test_noncentral_beta_density_at_the_ends(shape1: float, shape2: float,
                                             ncp: float,
                                             at_ends: list[float]) -> None:
    ''' The density at 0 and 1 is R's dbeta limit, not NaN or 0'''
    from pysimed.variates._distributions import beta_distribution
    pdf = beta_distribution(shape1, shape2, ncp).pdf([0.0, 1.0])
    assert list(pdf) == pytest.approx(at_ends)


################################################################################
def test_ibeta_with_ncp_plots_to_the_upper_end() -> None:
    ''' maxPlotQuantile = 1 is plotted, as in R (R's value 0.4191107)'''
    x = pysimed.ibeta(0.3, shape1=2, shape2=2, ncp=1, minPlotQuantile=0,
                      maxPlotQuantile=1)
    assert x == pytest.approx([0.4191107], abs=1e-7)


################################################################################
@pytest.mark.parametrize('u', [float('nan'), [0.2, float('nan')]])
def test_nan_u_is_refused(u: Any) -> None:
    ''' R stops on NA in u; min and max alone would let NaN through'''
    with pytest.raises(ValueError, match='NaN'):
        pysimed.inorm(u, plot=False)
