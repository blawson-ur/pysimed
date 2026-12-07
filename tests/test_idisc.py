''' Tests for igeom, inbinom and ipois (the discrete i* functions besides
ibinom, which has its own tests)'''
from __future__ import annotations

from typing import Any

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import pytest

import pysimed

U: list[float] = [0.01, 0.2, 0.5, 0.77, 0.99]

# function, arguments, R's quantiles at U (R 2.1.0), the plot title
CASES: list[tuple[str, dict[str, Any], list[int], str]] = [
    ('igeom', {'prob': 0.25}, [0, 0, 2, 5, 16], 'Geometric (p = 0.25)'),
    ('inbinom', {'size': 10, 'prob': 0.25}, [10, 21, 29, 37, 60],
     'Negative Binomial (n = 10, p = 0.25)'),
    ('inbinom', {'size': 10, 'mu': 10}, [2, 6, 9, 13, 23],
     r'Negative Binomial (n = 10, $\mu$ = 10)'),
    ('inbinom', {'size': 2.5, 'prob': 0.4}, [0, 1, 3, 6, 14],
     'Negative Binomial (n = 2.5, p = 0.4)'),
    ('ipois', {'lambda_': 5}, [1, 3, 5, 7, 11], r'Poisson ($\lambda$ = 5)'),
]


@pytest.fixture(autouse=True)
def close_figures() -> Any:
    ''' Close every figure a test opens'''
    yield
    plt.close('all')


@pytest.mark.parametrize('name, args, expected, title', CASES)
def test_variates_match_r(name: str, args: dict[str, Any],
                          expected: list[int], title: str) -> None:
    ''' The variates are R's quantiles of u'''
    assert getattr(pysimed, name)(U, plot=False, **args) == expected


@pytest.mark.parametrize('name, args, expected, title', CASES)
def test_all_plots_are_drawn(name: str, args: dict[str, Any],
                             expected: list[int], title: str) -> None:
    ''' All three plots are drawn, with and without variates'''
    out = getattr(pysimed, name)(U, show=7, **args)
    assert out.ax_cdf is not None and out.ax_pdf is not None
    assert out.ax_ecdf is not None
    assert getattr(pysimed, name)(None, **args) == []


@pytest.mark.parametrize('name, args, expected, title', CASES)
def test_titles(name: str, args: dict[str, Any], expected: list[int],
                title: str) -> None:
    ''' The population plots carry R's title'''
    from pysimed.variates import _distributions as d
    dist = {'igeom': lambda: d.geom_distribution(args.get('prob')),
            'inbinom': lambda: d.nbinom_distribution(
                args['size'], args.get('prob'), args.get('mu')),
            'ipois': lambda: d.pois_distribution(args.get('lambda_'))}
    assert dist[name]().title == title  # type: ignore[arg-type]


@pytest.mark.parametrize('call', [
    lambda: pysimed.igeom(0.5, prob=0),
    lambda: pysimed.igeom(0.5, prob=1),
    lambda: pysimed.inbinom(0.5, size=-1, prob=0.5),
    lambda: pysimed.inbinom(0.5, size=0, prob=0.5),
    lambda: pysimed.inbinom(0.5, size=3, prob=1.5),
    lambda: pysimed.inbinom(0.5, size=3, mu=0),
    lambda: pysimed.inbinom(0.5, size=3),
    lambda: pysimed.inbinom(0.5, size=3, prob=0.5, mu=2),
    lambda: pysimed.ipois(0.5, lambda_=0),
    lambda: pysimed.ipois(0.5, lambda_=3, maxPlotQuantile=1),
    lambda: pysimed.ipois(1.5, lambda_=3),
])
def test_bad_arguments(call: Any) -> None:
    ''' Out-of-range arguments are errors, as in R'''
    with pytest.raises(ValueError):
        call()


@pytest.mark.parametrize('name', ['igeom', 'inbinom', 'ipois'])
def test_missing_required_argument(name: str) -> None:
    ''' The required parameter left out is a TypeError'''
    with pytest.raises(TypeError, match='missing required'):
        getattr(pysimed, name)(0.5, plot=False)



################################################################################
def test_nan_u_is_refused() -> None:
    ''' A NaN u would become a garbage integer (0, or INT_MIN on x86)'''
    with pytest.raises(ValueError, match='NaN'):
        pysimed.ipois([0.5, float('nan')], lambda_=2, plot=False)
    with pytest.raises(ValueError, match='NaN'):
        pysimed.ibinom([float('nan'), 0.5], size=5, prob=0.3, plot=False)
