''' Tests for the R-compatibility helpers and the shared i* pieces'''
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pysimed.utils._rcompat import make_hist, r_color, r_pretty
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
