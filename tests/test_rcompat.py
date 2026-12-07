''' Tests for the R-compatibility helpers and the shared i* pieces'''
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pysimed.utils._rcompat import (_nclass, make_hist, r_color, r_discrete_ppf,
                                    r_geom_ppf, r_pretty, r_round, r_signif,
                                    r_str)
from pysimed.utils._error_checks import check_quants, check_u, validate
from pysimed.variates._show import parse_show


@pytest.mark.parametrize('lo, hi, expected', [
    (0, 1, [0, 0.2, 0.4, 0.6, 0.8, 1.0]),
    (1, 10, [0, 2, 4, 6, 8, 10]),
    (0, 97, [0, 20, 40, 60, 80, 100]),
    (-1.3, 2.2, [-1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5]),
])
def test_r_pretty_matches_r(lo: float, hi: float,
                            expected: list[float]) -> None:
    ''' r_pretty reproduces R's pretty() on known cases

    Parameters:
        lo:       lower end of the range
        hi:       upper end of the range
        expected: the break points R returns
    '''
    assert r_pretty(lo, hi) == pytest.approx(expected)


def test_make_hist_is_a_density() -> None:
    ''' The densities integrate to 1 and the breaks cover the data'''
    x = np.random.default_rng(3).normal(10, 2, 200)
    edges, dens = make_hist(x)
    assert (dens * np.diff(edges)).sum() == pytest.approx(1)
    assert edges[0] <= x.min() and edges[-1] >= x.max()


def test_make_hist_handles_one_value() -> None:
    ''' A single variate still gives a valid histogram'''
    edges, dens = make_hist(np.array([3.0]))
    assert (dens * np.diff(edges)).sum() == pytest.approx(1)


def test_r_color_names() -> None:
    ''' R color names that matplotlib lacks are translated'''
    assert r_color('red3') == '#CD0000'
    assert r_color('grey') == '#BEBEBE'
    assert r_color('gray50') == '#7F7F7F'
    assert r_color('blue') == 'blue'


@pytest.mark.parametrize('show, expected', [
    (6, [True, True, False]), (5, [True, False, True]), (7, [True] * 3),
    (0, [False] * 3), ([1, 0, 1], [True, False, True]),
    (None, [True, False, True]),
])
def test_parse_show(show: Any, expected: list[bool]) -> None:
    ''' show is read like chmod, or as a binary sequence, and overrides

    Parameters:
        show:     the show argument
        expected: the flags that result
    '''
    assert parse_show([True, False, True], show) == expected


@pytest.mark.parametrize('show', [8, -1, [1, 2, 0], [1, 0], 1.5])
def test_parse_show_rejects_bad_values(show: Any) -> None:
    ''' Out-of-range or malformed show values raise ValueError

    Parameters:
        show: an invalid show argument
    '''
    with pytest.raises(ValueError):
        parse_show([True, True, True], show)


def test_range_messages() -> None:
    ''' Error messages follow the R wording'''
    with pytest.raises(ValueError, match="'sd' must be positive numeric "
                                         'value greater than 0, not -1'):
        validate(-1, 'sd', type_=float, min_exclusive=0)
    with pytest.raises(ValueError, match=r'in \[0, 1\], not 2'):
        validate(2, 'p', type_=float, min_=0, max_=1)
    with pytest.raises(TypeError):
        validate('a', 'x', type_=float)


def test_check_quants() -> None:
    ''' Quantiles must be in range and ordered'''
    check_quants(0.1, 0.9, 'lo', 'hi')
    with pytest.raises(ValueError, match="'lo' must be less than 'hi'"):
        check_quants(0.9, 0.1, 'lo', 'hi')
    with pytest.raises(ValueError):
        check_quants(0.0, 0.5, 'lo', 'hi', min_exclusive=0)


def test_check_u() -> None:
    ''' u is a number, a sequence, or None/empty, with values in (0, 1)'''
    assert check_u(0.5) == [0.5]
    assert check_u([0.1, 0.2]) == [0.1, 0.2]
    assert check_u(None) is None and check_u([]) is None
    for bad in (0, 1, [0.5, 1.5], -0.1):
        with pytest.raises(ValueError, match='0 < u < 1'):
            check_u(bad)


################################################################################
@pytest.mark.parametrize('x, expected', [
    (1e6, '1e+06'), (1e5, '1e+05'), (123456, '123456'), (1234567, '1234567'),
    (0.001, '0.001'), (1e-4, '1e-04'), (1 / 3, '0.333333333333333'),
    (0.008980686851826005, '0.008980686851826'),     # R's ties to even
    (1.234567890123457e17, '123456789012345696'), (-6611.903357103894,
     '-6611.9033571039'), (0.0, '0'), (float('nan'), 'NaN'),
    (float('-inf'), '-Inf'), (1e-300, '1e-300'),
])
def test_r_str_is_as_character(x: float, expected: str) -> None:
    ''' As R's as.character / paste writes a number (checked against R 4.6
    on 2,526 values)'''
    assert r_str(x) == expected


################################################################################
@pytest.mark.parametrize('x, digits, expected', [
    (13.1865, 5, 13.186), (6610.15, 5, 6610.2), (0.000175115, 5, 0.00017512),
    (0.000123456, 5, 0.00012346), (-2.5, 1, -2.0), (0.0, 5, 0.0),
])
def test_r_signif_is_rs(x: float, digits: int, expected: float) -> None:
    ''' R's signif rounds near-ties as its double arithmetic does'''
    assert r_signif(x, digits) == expected


################################################################################
@pytest.mark.parametrize('x, digits, expected', [
    (56.7605, 3, 56.76), (68.4395, 3, 68.44), (88.1035, 3, 88.104),
    (53.265, 2, 53.26), (84.315, 2, 84.32), (1234.5678, 3, 1234.568),
    (-2.675, 2, -2.67), (2.5, 0, 2.0),
])
def test_r_round_is_rs(x: float, digits: int, expected: float) -> None:
    ''' R 4's round: the nearer of the two candidates, in double arithmetic
    (Python's round gives 56.761 for the first)'''
    assert r_round(x, digits) == expected


################################################################################
@pytest.mark.parametrize('x, rule, expected', [
    ([100000 + k * 0.04 for k in range(1, 21)] + [100003], 'fd', 4),
    ([10 + k * 1e-5 for k in range(1, 41)] + [10.0, 10.01], 'fd', 10),
    ([5.0] * 10, 'fd', 1), ([5.0] * 10, 'scott', 1),
])
def test_nclass_is_rs(x: list[float], rule: str, expected: int) -> None:
    ''' R 4.6's nclass.FD rounds to 5 digits first; scott gives 1 for a
    constant (values from R)'''
    assert _nclass(np.array(x), rule) == expected


################################################################################
def test_discrete_quantiles_at_the_jumps_are_rs() -> None:
    ''' R's fuzz: u at (or a few ulps above) a jump F(k) gives k (the
    values are R's own pbinom, ppois * (1 + 5 eps) and pgeom)'''
    from scipy.stats import binom, poisson
    at_binom = [0.028247524899999987, 0.14930834590000003, 0.38278278639999974,
                0.64961071840000018, 0.84973166740000017, 0.95265101260000007,
                0.98940792160000002, 0.99840961360000002, 0.99985631409999998]
    assert r_discrete_ppf(binom(10, 0.3), at_binom).tolist() == list(range(9))
    above_pois = [0.011108996538242318, 0.061099480960332776,
                  0.17357807091003624, 0.34229595583459149,
                  0.53210357637471617, 0.70293043486082818,
                  0.83105057872541244]
    assert r_discrete_ppf(poisson(4.5), above_pois).tolist() == list(range(7))
    at_geom = [0.20000000000000001, 0.35999999999999999, 0.48800000000000004,
               0.59040000000000004, 0.67232000000000003, 0.73785600000000007]
    assert r_geom_ppf(at_geom, 0.2).tolist() == list(range(6))
    # the ends, as R's R_Q_P01_boundaries; and F(0) = 9.3e-302 < 1e-300
    assert r_discrete_ppf(binom(3, 0.0), [0, 1]).tolist() == [0, 3]
    assert r_discrete_ppf(binom(1000, 0.5), [1e-300]).tolist() == [1]


################################################################################
def test_t_quantile_far_in_the_tails_is_rs() -> None:
    ''' scipy gives +inf (df = 5) or a false plateau (df = 0.5) there; R's
    qt gives these'''
    from pysimed.variates._distributions import t_distribution
    assert t_distribution(5).ppf(1e-250) == pytest.approx(-1.568392559e50,
                                                         rel=1e-9)
    assert t_distribution(0.5).ppf(1e-100) == pytest.approx(-1.028491156e199,
                                                           rel=1e-9)
    assert t_distribution(0.5).ppf(1e-300) == -np.inf
    assert t_distribution(5).ppf(0.3) == pytest.approx(-0.5594296445,
                                                       rel=1e-9)
