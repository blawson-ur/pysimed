''' Tests for the random number streams, the v* generators, and error checks'''
from __future__ import annotations

import math
import os
import subprocess
import sys
import typing
from typing import Any

import numpy as np
import pytest
from scipy.stats import binom

import pysimed
from pysimed import set_seed, vbinom, vexp, vunif
from pysimed.generators.generators import _generate_uniforms
from pysimed.generators.rng_mt19937 import BENCHMARK, rng
from pysimed.utils._error_checks import _check_range, _check_type

pytestmark = pytest.mark.skipif(
    BENCHMARK, reason='these tests assume the numpy generator, not R via rpy2')


################################################################################
def test_same_seed_gives_same_sequence() -> None:
    ''' Re-seeding reproduces the draws; a different seed does not'''
    set_seed(2024)
    first = vunif(5)
    set_seed(2024)
    assert vunif(5) == first
    set_seed(2025)
    assert vunif(5) != first


################################################################################
def test_there_are_128_independent_streams() -> None:
    ''' Streams differ, and one stream is unaffected by draws on another'''
    assert rng.num_streams() == 128
    set_seed(5)
    alone = vunif(4, stream=1)
    set_seed(5)
    vunif(10, stream=0)                       # busy on another stream
    assert vunif(4, stream=1) == alone
    set_seed(5)
    assert vunif(4, stream=0) != alone


################################################################################
def test_vunif_range_and_scalar() -> None:
    ''' vunif stays inside (min, max); one draw is a plain float'''
    set_seed(1)
    values = vunif(500, 2.0, 4.0)
    assert len(values) == 500 and 2.0 <= min(values) and max(values) <= 4.0
    assert isinstance(vunif(1), float)


################################################################################
def test_antithetic_uses_one_minus_u() -> None:
    ''' antithetic = True reflects each U(0,1) value'''
    set_seed(7)
    u = vunif(6)
    set_seed(7)
    assert vunif(6, antithetic=True) == pytest.approx([1 - v for v in u])


################################################################################
def test_as_dict_gives_u_and_x() -> None:
    ''' asDict returns the uniforms and the inverted variates'''
    set_seed(11)
    out = vexp(8, rate=2.0, asDict=True)
    assert set(out) == {'u', 'x'} and len(out['u']) == len(out['x']) == 8
    assert out['x'] == pytest.approx([-math.log(1 - u) / 2.0
                                      for u in out['u']])


################################################################################
def test_vexp_mean_is_one_over_rate() -> None:
    ''' The sample mean of many exponentials is close to 1 / rate'''
    set_seed(123)
    assert np.mean(vexp(20000, rate=2.0)) == pytest.approx(0.5, abs=0.02)


################################################################################
def test_vbinom_matches_the_quantile_function() -> None:
    ''' vbinom inverts u with the binomial quantile function'''
    set_seed(99)
    out = vbinom(200, 10, 0.3, asDict=True)
    assert out['x'] == list(binom.ppf(out['u'], 10, 0.3).astype(int))
    assert all(isinstance(v, int) and 0 <= v <= 10 for v in out['x'])


################################################################################
@pytest.mark.parametrize('call, error', [
    (lambda: vunif(0),                    ValueError),
    (lambda: vunif(5, 2.0, 1.0),          ValueError),
    (lambda: vunif(5, stream=128),        ValueError),
    (lambda: vunif(5, stream=-1),         ValueError),
    (lambda: vunif('a'),                  TypeError),
    (lambda: vexp(5, rate=-1.0),          ValueError),
    (lambda: vexp(5, rate=0.0),           ValueError),
    (lambda: vexp(5, rate='fast'),        TypeError),
    (lambda: vexp(5, antithetic='yes'),   TypeError),
    (lambda: vbinom(5, 10, 1.5),          ValueError),
    (lambda: vbinom(5, 10, -0.1),         ValueError),
    (lambda: vexp(5, antithetic=1),       TypeError),
    (lambda: vunif(True),                 TypeError),
    (lambda: vunif(5, stream=True),       TypeError),
    (lambda: vexp(True),                  TypeError),
    (lambda: vbinom(5, -1, 0.5),          ValueError),
    (lambda: vbinom(5, 10, 'half'),       TypeError),
])
def test_argument_checks(call: Any, error: type[Exception]) -> None:
    ''' Bad arguments raise TypeError or ValueError

    Parameters:
        call:  a function making one bad call
        error: the exception it should raise
    '''
    with pytest.raises(error):
        call()


################################################################################
def test_check_type_and_range_helpers() -> None:
    ''' The shared checkers accept good values and reject bad ones'''
    _check_type(5, int)
    _check_type(3.14, float)
    _check_type(3, int | float)
    with pytest.raises(TypeError):
        _check_type('5', int)
    _check_range(5, 0, 10)
    with pytest.raises(ValueError):
        _check_range(11, 0, 10)
    with pytest.raises(ValueError):
        _check_range(0, 0, 10, include_min=False)


################################################################################
def test_generators_load_lazily() -> None:
    ''' import pysimed does not load scipy or the generators'''
    code = ('import sys, pysimed; '
            'loaded = lambda: ("scipy" in sys.modules, '
            '"pysimed.generators" in sys.modules); '
            'print(*loaded()); '
            'pysimed.vunif; '
            'print(*loaded())')
    out = subprocess.run([sys.executable, '-c', code], capture_output=True,
                         text=True, env=dict(os.environ, BENCHMARK='false'))
    first, second = out.stdout.split('\n')[:2]
    assert first == 'False False' and second == 'True True'


################################################################################
def test_unknown_attribute_still_raises() -> None:
    ''' The lazy loader only answers for the generator names'''
    with pytest.raises(AttributeError):
        pysimed.not_a_function
    assert {'set_seed', 'vunif', 'vexp', 'vbinom'} <= set(dir(pysimed))


################################################################################
def test_numpy_numbers_are_accepted() -> None:
    ''' numpy integers, floats and bools stand in for their Python types'''
    _check_type(np.int64(4), int)
    _check_type(np.float32(1.5), float)
    _check_type(np.int32(2), float)           # an integer may act as a float
    _check_type(np.True_, bool)
    set_seed(3)
    assert len(vexp(np.int64(5), rate=np.float64(2.0))) == 5
    assert len(vunif(np.int32(3), np.float32(0.0), np.float32(2.0))) == 3
    assert len(vbinom(np.int64(4), np.int64(10), np.float64(0.5))) == 4


################################################################################
def test_wrong_types_raise_type_error_not_key_error() -> None:
    ''' Any wrong type, including an int for a bool, gives a TypeError'''
    for obj, type_ in [(3, str), (1, bool), (0, bool), (2.5, int),
                       ('a', float), (None, int), ([1], int),
                       (np.int64(1), str)]:
        with pytest.raises(TypeError):
            _check_type(obj, type_)
    with pytest.raises(TypeError):
        _check_type(True, int | float)


################################################################################
def test_a_bool_is_not_a_number() -> None:
    ''' True and False are rejected where numbers are expected (as in R)'''
    for type_ in (int, float, complex):
        with pytest.raises(TypeError):
            _check_type(True, type_)
        with pytest.raises(TypeError):
            _check_type(np.False_, type_)
    _check_type(True, bool)                   # but fine where a bool is wanted
    _check_type(False, bool | str)


################################################################################
def test_check_range_message_uses_the_right_symbols() -> None:
    ''' The error text reflects include_min and include_max separately'''
    with pytest.raises(ValueError, match=r'11 \(arg\) <= 10 \(max\)'):
        _check_range(11, 0, 10)
    with pytest.raises(ValueError, match=r'10 \(arg\) < 10 \(max\)'):
        _check_range(10, 0, 10, include_max=False)
    with pytest.raises(ValueError, match=r'0 \(arg\) > 0 \(min\)'):
        _check_range(0, 0, 10, include_min=False)
    with pytest.raises(ValueError, match=r'-1 \(arg\) >= 0 \(min\)$'):
        _check_range(-1, 0, 10, include_max=False)   # only the min is broken


################################################################################
def test_chisq_is_a_distribution() -> None:
    ''' The chi-square import is the distribution, not the test'''
    from pysimed.generators import generators_continuous as gc
    assert hasattr(gc.chisq, 'ppf') and not hasattr(gc, 'chisquare')
    assert gc.chisq.ppf(0.5, df=3) == pytest.approx(2.3659738843753377)


################################################################################
def test_return_annotations_describe_the_dict() -> None:
    ''' as-dict results are annotated as str-keyed dicts'''
    for fn in (vunif, vexp, vbinom):
        hint = str(typing.get_type_hints(fn)['return'])
        assert 'dict[str, ' in hint and 'dict[list' not in hint


################################################################################
def test_vbinom_allows_a_zero_probability_like_r() -> None:
    ''' prob = 0 is degenerate at 0 and prob = 1 at size, as in R'''
    set_seed(8)
    assert vbinom(6, 5, 0.0) == [0] * 6
    assert vbinom(6, 5, 0) == [0] * 6
    assert vbinom(6, 5, 1.0) == [5] * 6
    assert vbinom(3, 0, 0.5) == [0, 0, 0]     # zero trials


################################################################################
def test_vbinom_messages_name_vbinom() -> None:
    ''' Errors from vbinom no longer say vexp'''
    with pytest.raises(ValueError, match='vbinom: stream must be in'):
        vbinom(5, 10, 0.5, stream=999)
    with pytest.raises(ValueError, match=r'vbinom: must have 0 <= prob <= 1'):
        vbinom(5, 10, 1.5)


################################################################################
@pytest.mark.parametrize('seed, stream', [(1, 0), (123, 5), (2024, 127)])
def test_one_call_draws_the_same_values_as_many(seed: int,
                                                stream: int) -> None:
    ''' rng.uniforms matches successive rng.uniform calls, state included'''
    set_seed(seed)
    one_by_one = [rng.uniform(0, 1, stream) for _ in range(500)]
    after_loop = rng.uniform(0, 1, stream)
    set_seed(seed)
    at_once = rng.uniforms(500, stream)
    assert at_once.tolist() == one_by_one
    assert rng.uniform(0, 1, stream) == after_loop


################################################################################
def test_a_vector_draw_does_not_touch_other_streams() -> None:
    ''' Drawing many values from one stream leaves the others alone'''
    set_seed(9)
    expected = vunif(3, stream=2)
    set_seed(9)
    vunif(1000, stream=1)
    assert vunif(3, stream=2) == expected


################################################################################
def test_scalar_and_list_results_keep_their_types() -> None:
    ''' n = 1 gives a float, n > 1 a list of floats'''
    set_seed(4)
    one, many = _generate_uniforms(1), _generate_uniforms(3)
    assert type(one) is float
    assert isinstance(many, list) and len(many) == 3
    assert all(type(v) is float for v in many)


################################################################################
@pytest.mark.parametrize('antithetic', [False, True])
def test_uniforms_never_reach_zero_or_one(monkeypatch: pytest.MonkeyPatch,
                                          antithetic: bool) -> None:
    ''' Exact 0.0 draws (and their reflection, 1.0) are pulled inside (0,1)

    Parameters:
        monkeypatch: pytest fixture used to force extreme draws
        antithetic:  whether the variates are reflected (1 - u)
    '''
    extremes = np.array([0.0, 0.5, 1 - 2.0 ** -53])
    monkeypatch.setattr(rng, 'uniforms', lambda n, which_stream=0: extremes)
    u = _generate_uniforms(3, antithetic=antithetic)
    assert all(0.0 < v < 1.0 for v in u)
    assert u[1] == 0.5
    assert sorted(u)[0] == 2.0 ** -53 and sorted(u)[-1] == 1 - 2.0 ** -53


################################################################################
def test_extreme_draws_give_valid_variates(monkeypatch: pytest.MonkeyPatch
                                          ) -> None:
    ''' Inversion stays finite and in range even for the extremes

    Parameters:
        monkeypatch: pytest fixture used to force extreme draws
    '''
    monkeypatch.setattr(rng, 'uniforms',
                        lambda n, which_stream=0: np.array([0.0] * n))
    for antithetic in (False, True):
        assert all(math.isfinite(v) for v in vexp(3, antithetic=antithetic))
        assert all(0 <= v <= 10 for v in vbinom(3, 10, 0.5,
                                                antithetic=antithetic))
        assert all(2.0 <= v <= 4.0 for v in vunif(3, 2.0, 4.0,
                                                  antithetic=antithetic))
