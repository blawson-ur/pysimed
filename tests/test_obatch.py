''' Tests for oBatch (overlapping batch confidence intervals)'''
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pysimed import oBatch

# 60 values, rounded exponentials (R: set.seed(1); round(rexp(60), 3))
Y: list[float] = [0.755, 1.182, 0.146, 0.14, 0.436, 2.895, 1.23, 0.54, 0.957, 0.147, 1.391, 0.762, 1.238, 4.424, 1.055, 1.035, 1.876, 0.655, 0.337, 0.588, 2.365, 0.642, 0.294, 0.566, 0.106, 0.059, 0.579, 3.959, 1.173, 0.997, 1.435, 0.037, 0.324, 1.32, 0.204, 1.023, 0.302, 0.725, 0.752, 0.235, 1.08, 1.028, 1.292, 1.253, 0.555, 0.301, 1.293, 0.995, 0.514, 2.008, 0.422, 2.179, 3.218, 0.558, 0.595, 0.977, 0.21, 0.309, 1.106, 0.774]

# estimate, standard error, lower, upper: R 2.1.0's oBatch on Y
R_CASES: list[tuple[dict[str, Any], tuple[float, float, float, float]]] = [
    ({},
     (0.99255, 0.100982330189432, 0.707577864205422, 1.27752213579458)),
    ({'d': 4},
     (0.99255, 0.0916218039110947, 0.733993269362891, 1.25110673063711)),
    ({'theta': np.quantile, 'q': 0.9},
     (2.0251, 0.259612647387745, 1.29247310907178, 2.75772689092822)),
    ({'theta': 'quantile', 'q': 0.5, 'd': 7},
     (0.7585, 0.0967739911192199, 0.485403797061561, 1.03159620293844)),
]


@pytest.mark.parametrize('kwargs, expected', R_CASES)
def test_matches_r(kwargs: dict[str, Any],
                   expected: tuple[float, float, float, float]) -> None:
    ''' The estimate, standard error and interval are R's'''
    out = oBatch(Y, **kwargs)
    got = (out['estimate'], out['standard_error'], *out['conf_int'])
    assert got == pytest.approx(expected, rel=1e-12)


def test_smallest_allowed_series() -> None:
    ''' Ten observations (batches of two) work, as in R'''
    out = oBatch(Y[:10])
    assert out['estimate'] == pytest.approx(0.8428)
    assert out['standard_error'] == pytest.approx(0.293685128061406)


def test_the_interval_is_the_estimate_plus_or_minus_2_822_errors() -> None:
    ''' The critical value is fixed at OB-I's 2.822'''
    out = oBatch(Y)
    lo, hi = out['conf_int']
    assert hi - out['estimate'] == pytest.approx(2.822 * out['standard_error'])
    assert out['estimate'] - lo == pytest.approx(2.822 * out['standard_error'])


def test_theta_may_be_a_function_or_a_string() -> None:
    ''' np.mean and "mean", np.quantile and "quantile" are equivalent'''
    assert oBatch(Y, 'mean') == oBatch(Y, np.mean) == oBatch(Y)
    assert oBatch(Y, 'quantile', q=0.3) == oBatch(Y, np.quantile, q=0.3)


def test_accepts_arrays_and_integers() -> None:
    ''' Any numeric sequence will do'''
    assert oBatch(np.array(Y)) == oBatch(Y)
    whole = list(range(1, 21))
    assert oBatch(whole)['estimate'] == pytest.approx(10.5)


@pytest.mark.parametrize('bad', [
    None, [], list(range(9)), [1.0] * 9 + [float('nan')],
    ['a'] * 10, [True] * 10, [[1.0] * 5] * 2])
def test_bad_y(bad: Any) -> None:
    ''' y must be 10 or more numbers, none missing (R's message)'''
    with pytest.raises(ValueError, match='10 or more numeric values'):
        oBatch(bad)


def test_bad_theta() -> None:
    ''' Only mean and quantile are allowed'''
    with pytest.raises(ValueError, match='either mean or quantile'):
        oBatch(Y, np.median)
    with pytest.raises(ValueError, match='either mean or quantile'):
        oBatch(Y, 'median')


@pytest.mark.parametrize('q', [None, 0, 1, -0.2, 1.5])
def test_quantile_needs_a_q_in_the_open_unit_interval(q: Any) -> None:
    ''' q is required for a quantile, and must satisfy 0 < q < 1'''
    with pytest.raises((TypeError, ValueError)):
        oBatch(Y, np.quantile, q=q)


def test_q_is_ignored_for_the_mean_with_a_warning() -> None:
    ''' As in R'''
    with pytest.warns(UserWarning, match="'q' ignored when 'theta' is mean"):
        out = oBatch(Y, q=0.5)
    assert out == oBatch(Y)


def test_alpha_is_ignored_with_a_warning() -> None:
    ''' As in R'''
    with pytest.warns(UserWarning, match="'alpha' value is being ignored"):
        out = oBatch(Y, alpha=0.1)
    assert out == oBatch(Y)


def test_conf_level_is_ignored_with_a_warning() -> None:
    ''' As for alpha (conf_level is not in R's oBatch)'''
    with pytest.warns(UserWarning, match="'conf_level' value is being ignored"):
        out = oBatch(Y, conf_level=0.95)
    assert out == oBatch(Y)


@pytest.mark.parametrize('d', [0, -1, 1.5, 'a'])
def test_bad_offset(d: Any) -> None:
    ''' d must be a positive integer'''
    with pytest.raises((TypeError, ValueError)):
        oBatch(Y, d=d)


def test_needs_two_batches() -> None:
    ''' A d so large that only one batch fits is an error (R's message)'''
    with pytest.raises(ValueError, match='number of batches is 1'):
        oBatch(Y, d=60)
