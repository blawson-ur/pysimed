''' Tests for meanTPS, sdTPS and quantileTPS, checked against R's simEd'''
import math

import numpy as np
import pytest

import pysimed
from pysimed import meanTPS, quantileTPS, sdTPS

PROBS = [0, 0.1, 0.5, 0.9, 1]

# (times, numbers, mean, sd, quantiles at PROBS), computed by R's tps.R
R_CASES = [
    ([0.708, 1.733, 2.301, 3.196, 3.403, 6.787, 6.796, 9.606, 10.181, 10.481,
      11.023, 11.335],
     [3, 1, 4, 2, 2, 2, 2, 2, 2, 4, 4, 3],
     2.37216523948433, 0.818362614470221, [1, 2, 2, 4, 4]),
    ([8.145, 8.881, 9.229, 10.112, 10.188, 10.248, 11.471, 12.244, 14.44],
     [4, 3, 2, 2, 1, 2, 1, 1],
     1.80794281175536, 0.983485789707381, [1, 1, 2, 4, 4]),
    ([2.522, 2.815, 3.83, 4.464, 5.861, 5.869, 6.773, 7.023, 7.379, 10.454,
      11.858, 15.654, 17.402, 19.645, 19.79, 20.092, 20.331, 21.479, 22.703,
      22.83, 23.214, 24.282, 24.35, 24.449, 25.32, 27.194, 29.89, 30.596,
      31.903, 32.666],
     [2, 3, 4, 0, 2, 2, 1, 1, 0, 2, 4, 0, 2, 4, 4, 1, 0, 3, 0, 1, 2, 4, 0, 3,
      2, 0, 4, 4, 2, 4],
     1.84132829087049, 1.55161626846349, [0, 0, 2, 4, 4]),
]


################################################################################
@pytest.mark.parametrize('times, numbers, mean, sd, quants', R_CASES)
def test_results_match_r(times: list[float], numbers: list[float],
                         mean: float, sd: float,
                         quants: list[float]) -> None:
    ''' Mean, sd and quantiles equal R's, for equal and one-shorter lengths'''
    assert meanTPS(times, numbers) == pytest.approx(mean, rel=1e-12)
    assert sdTPS(times, numbers) == pytest.approx(sd, rel=1e-12)
    assert list(quantileTPS(times, numbers, PROBS).values()) == quants


################################################################################
def test_the_documented_example() -> None:
    ''' R's help example, with the labels R gives the quantiles'''
    times, counts = [1, 2, 3, 4, 5], [1, 2, 1, 1, 2]
    assert meanTPS(times, counts) == 1.25
    assert meanTPS(times, counts[:4]) == 1.25      # one shorter: same result
    assert quantileTPS(times, counts, [0.1, 0.5, 0.9]) \
        == {'10%': 1.0, '50%': 1.0, '90%': 2.0}


################################################################################
def test_a_constant_has_zero_sd_not_nan() -> None:
    ''' A constant has (about) zero sd; R's formula could give NaN or 6e-8'''
    times = list(np.cumsum(np.random.default_rng(1).exponential(1, 500)))
    assert sdTPS(times, [3] * 500) == pytest.approx(0, abs=1e-12)


################################################################################
def test_a_period_of_length_zero_is_nan() -> None:
    ''' All times equal: R's 0/0 gives NaN'''
    assert math.isnan(meanTPS([3, 3], [1, 2]))
    assert math.isnan(sdTPS([3, 3], [1, 2]))


################################################################################
def test_numpy_arrays_and_tuples_are_accepted() -> None:
    ''' Any numeric sequence works'''
    assert meanTPS(np.array([0, 1, 3]), (2, 4)) == pytest.approx(10 / 3)


################################################################################
@pytest.mark.parametrize('times, numbers, error', [
    (None, [1, 2], TypeError),
    ([1], [1, 2], TypeError),
    ([1, 2, 3], ['a', 'b'], TypeError),
    ([1, 2, 3], [True, False], TypeError),
    ([1, float('nan'), 3], [1, 2], ValueError),
    ([1, 2, 3], [1, 2, 3, 4], ValueError),       # lengths do not agree
    ([1, 2, 3, 4], [1, 2], ValueError),
    ([3, 2, 1], [1, 2], ValueError),             # times must not decrease
])
def test_bad_input_is_rejected(times: object, numbers: object,
                               error: type[Exception]) -> None:
    ''' The checks R makes (and the error types of the other pysimed checks)'''
    for fcn in (meanTPS, sdTPS, quantileTPS):
        with pytest.raises(error):
            fcn(times, numbers)


################################################################################
def test_probabilities_outside_zero_one_are_rejected() -> None:
    ''' R leaves these to give NA; the port refuses them'''
    with pytest.raises(ValueError):
        quantileTPS([1, 2, 3], [1, 2], [0.5, 1.5])


################################################################################
def test_the_functions_are_public() -> None:
    ''' Importable from the top of the package'''
    for name in ('meanTPS', 'sdTPS', 'quantileTPS'):
        assert name in pysimed.__all__


################################################################################
def test_labels_are_r_names() -> None:
    ''' The labels are R's paste(probs * 100, "%"): 15 significant digits'''
    q = quantileTPS([0, 1, 2, 3, 4, 5], [1, 2, 1, 1, 2, 0],
                    [0.123456789, 1 / 3, 0.07, 1e-7])
    assert list(q) == ['12.3456789%', '33.3333333333333%', '7%', '1e-05%']


################################################################################
def test_repeated_probabilities_are_rejected() -> None:
    ''' A repeat would silently overwrite an entry of the dict'''
    with pytest.raises(ValueError, match='50%'):
        quantileTPS([0, 1, 2, 3], [1, 2, 1, 0], [0.25, 0.5, 0.5])
