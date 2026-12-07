''' Tests for sample: validity, streams, probabilities, errors, R parity'''
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pysimed import sample, set_seed
from pysimed.generators.rng_mt19937 import BENCHMARK

R_CASES = json.loads((Path(__file__).parent / 'data' / 'mc_r_cases.json')
                     .read_text())


################################################################################
def test_a_whole_number_gives_a_permutation_of_one_to_x() -> None:
    ''' sample(x) is a random permutation of 1..x'''
    set_seed(1)
    got = sample(10)
    assert sorted(got) == list(range(1, 11)) and got != list(range(1, 11))
    assert all(isinstance(v, int) for v in got)
    assert sorted(sample(4.0)) == [1, 2, 3, 4]        # a whole float is 1..x


################################################################################
def test_the_stream_and_the_seed_decide_the_sample() -> None:
    ''' The same seed and stream repeat; another stream differs'''
    set_seed(42)
    a = sample(50, size=20, stream=3)
    set_seed(42)
    b = sample(50, size=20, stream=3)
    set_seed(42)
    c = sample(50, size=20, stream=4)
    assert a == b and a != c
    set_seed(42)
    d = sample(50, size=20)                           # stream 0 by default
    set_seed(42)
    assert d == sample(50, size=20, stream=0)


################################################################################
def test_without_replacement_never_repeats_with_it_may() -> None:
    ''' Sizes and repeats'''
    set_seed(7)
    got = sample(range(100, 110), size=10)
    assert sorted(got) == list(range(100, 110))
    many = sample(['a', 'b'], size=50, replace=True)
    assert len(many) == 50 and set(many) == {'a', 'b'}
    with pytest.raises(ValueError, match='larger than the population'):
        sample(3, size=4)
    assert len(sample(3, size=4, replace=True)) == 4


################################################################################
def test_what_x_may_be() -> None:
    ''' A single non-whole number or a string is the one item; lists, tuples,
    ranges and arrays are their items; an array gives an array'''
    assert sample(867.5309, size=3, replace=True) == [867.5309] * 3
    assert sample(-4, size=2, replace=True) == [-4, -4]        # not 1..x
    assert sample(0.5, size=1) == 0.5
    assert sample('abc', size=2, replace=True) == ['abc', 'abc']
    assert sorted(sample((5, 6, 7))) == [5, 6, 7]
    assert sorted(sample(range(3, 6))) == [3, 4, 5]
    arr = np.array([1.5, 2.5, 3.5])
    got = sample(arr, size=2)
    assert isinstance(got, np.ndarray) and got.dtype == arr.dtype
    assert set(got) <= set(arr)
    assert sample(5, size=0) == [] and len(sample(arr, size=0)) == 0
    assert isinstance(sample(arr, size=0), np.ndarray)


################################################################################
def test_antithetic_mirrors_every_draw() -> None:
    ''' 1 - u picks item n + 1 - k where u picked k'''
    set_seed(3)
    plain = sample(9, size=6, replace=True)
    set_seed(3)
    anti = sample(9, size=6, replace=True, antithetic=True)
    assert anti == [10 - v for v in plain]


################################################################################
def test_probabilities_are_followed() -> None:
    ''' Weights shape the sample; a zero weight is never chosen'''
    set_seed(11)
    got = sample([0, 1], size=20000, replace=True, prob=[0.2, 0.8])
    assert abs(np.mean(got) - 0.8) < 0.02
    picks = sample(['a', 'b', 'c', 'd'], size=3, prob=[0.5, 0.0, 0.3, 0.2])
    assert len(set(picks)) == 3 and 'b' not in picks
    assert len(sample(10, size=10, replace=True, prob=[0.1] * 10)) == 10


################################################################################
@pytest.mark.parametrize('call, error, message', [
    (lambda: sample(5, prob=[0.5, 0.5]), ValueError, 'incorrect number'),
    (lambda: sample(2, prob=[0.5, 0.6]), ValueError, 'sum to 1'),
    (lambda: sample(2, prob=[1.5, -0.5]), ValueError, 'non-negative'),
    (lambda: sample(3, size=2, prob=[1.0, 0.0, 0.0]), ValueError,
     'too few positive'),
    (lambda: sample([]), ValueError, 'one or more'),
    (lambda: sample(5, size=-1), ValueError, 'size'),
    (lambda: sample(5, size=2.5), ValueError, 'size'),
    (lambda: sample(5, replace='no'), TypeError, 'replace'),
    (lambda: sample(5, stream=128), ValueError, 'stream'),
    (lambda: sample(5, stream=-1), ValueError, 'stream'),
    (lambda: sample(5, antithetic=1), TypeError, 'antithetic'),
    (lambda: sample({'a', 'b'}), TypeError, 'sequence'),
    (lambda: sample(True), TypeError, "'x'"),
    (lambda: sample(np.zeros((2, 2))), TypeError, 'one-dimensional')])
def test_bad_arguments_are_refused(call: Any, error: type,
                                   message: str) -> None:
    ''' The checks R makes (and a few for Python types)'''
    with pytest.raises(error, match=message):
        call()


################################################################################
def test_a_probability_sum_with_roundoff_is_accepted() -> None:
    ''' R tests sum(prob) != 1 exactly and so rejects ten values of 0.1'''
    assert len(sample(10, size=3, prob=[0.1] * 10)) == 3


################################################################################
@pytest.mark.skipif(not BENCHMARK, reason='compares with R through rpy2')
def test_samples_equal_rs_under_benchmark() -> None:
    ''' Same seed, same streams (R's 1..100 are 0.. here): same samples'''
    set_seed(8675309)
    assert sample(5, stream=0) == R_CASES['sample5_s1']
    set_seed(8675309)
    assert sample(range(7, 10), size=10, replace=True,
                  stream=0) == R_CASES['sample_rep']
    set_seed(8675309)
    assert sample(['a', 'b', 'c'], size=6, replace=True,
                  prob=[0.2, 0.3, 0.5], stream=1) == R_CASES['sample_prob']
    set_seed(8675309)
    assert sample(5, size=3, prob=[0.1, 0.2, 0.3, 0.15, 0.25],
                  stream=0) == R_CASES['sample_prob_norep']
    set_seed(8675309)
    assert sample(6, size=4, replace=True, stream=0,
                  antithetic=True) == R_CASES['sample_anti']


def test_size_one_returns_the_item_itself():
    assert sample([10, 20, 30], size=1) in (10, 20, 30)
    assert isinstance(sample(5, size=1), int)
    assert isinstance(sample([1, 2, 3]), list)          # no size: a list
    assert len(sample([7], )) == 1


def test_dict_samples_pairs():
    d = {'a': 1, 'b': 2, 'c': 3}
    got = sample(d, size=2)
    assert isinstance(got, dict) and len(got) == 2
    assert all(d[k] == v for k, v in got.items())
    assert sample(d, size=1).keys() <= d.keys()
    assert sample(d, size=0) == {}
    assert sample(d, prob=[0, 0, 1], size=1) == {'c': 3}
    with pytest.raises(ValueError):
        sample(d, size=2, replace=True)
