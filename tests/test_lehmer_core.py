''' Tests for the Lehmer generator's sequence and period logic'''
from __future__ import annotations

from typing import Any

import pytest

from pysimed import lehmer
from pysimed.demos.lehmer import _lehmer_period


def test_default_full_period() -> None:
    ''' The default generator (13, 31, 1) has a full period of 30'''
    out = lehmer(animate=False, numSteps=30)
    assert len(out) == 30
    assert out[:5] == [13, 14, 27, 10, 6] and out[-1] == 1
    assert sorted(out) == list(range(1, 31))


def test_period_five_with_different_seeds() -> None:
    ''' a=8, m=31 has period 5; both seeds land in the cycle'''
    cycle, clock, idx = _lehmer_period(8, 31, 1)
    assert sorted(cycle) == [1, 2, 4, 8, 16]
    assert clock[0] == 1 and idx == 0
    _, _, idx24 = _lehmer_period(8, 31, 24)
    assert idx24 is not None


def test_seed_not_in_period() -> None:
    ''' a=12, m=20, seed=7 enters a cycle of 4 that excludes the seed'''
    cycle, clock, idx = _lehmer_period(12, 20, 7)
    assert len(cycle) == 4 and idx is None
    assert len(lehmer(12, 20, 7, animate=False)) == 4


def test_period_one() -> None:
    ''' a=4, m=6 is a fixed point, so the period is 1'''
    assert lehmer(4, 6, 1, animate=False) == [4]
    cycle, _, _ = _lehmer_period(4, 6, 1)
    assert len(cycle) == 1


def test_num_steps_wraps_and_truncates() -> None:
    ''' numSteps shorter or longer than the period gives that many values'''
    assert len(lehmer(8, 31, 1, animate=False, numSteps=12)) == 12
    assert len(lehmer(animate=False, numSteps=3)) == 3
    out = lehmer(8, 31, 1, animate=False, numSteps=10)
    assert out[:5] == out[5:]


@pytest.mark.parametrize('kw', [
    dict(m=0), dict(a=31), dict(seed=0), dict(a=5, m=20), dict(m=1000),
    dict(numSteps=0), dict(plotDelay=-2), dict(numSteps=10001),
])
def test_validation_errors(kw: dict[str, Any]) -> None:
    ''' Each invalid argument raises ValueError or TypeError

    Parameters:
        kw: keyword arguments, one of which is invalid
    '''
    with pytest.raises((ValueError, TypeError)):
        lehmer(animate=False, **kw)


def test_modulus_limit() -> None:
    ''' m must be less than 1000: 999 is accepted, 1000 is not'''
    assert len(lehmer(2, 999, animate=False)) > 0
    with pytest.raises(ValueError, match='less than 1000'):
        lehmer(2, 1000, animate=False)


def test_prime_modulus_is_needed_for_a_full_period() -> None:
    ''' Only a prime m reaches a period of m - 1; composite m cannot'''
    best = lambda m: max(len(_lehmer_period(a, m, 1)[0])
                         for a in range(2, 60) if m % a)
    assert best(997) == 996          # prime, with a primitive root among a
    assert best(999) < 998           # composite: never a full period
    assert best(991) == 990


def test_step_limit() -> None:
    ''' numSteps may be 10000 but not more'''
    assert len(lehmer(13, 31, 1, animate=False, numSteps=10000)) == 10000
    with pytest.raises(ValueError, match='at most 10000'):
        lehmer(13, 31, 1, animate=False, numSteps=10001)


def test_degrades_to_zero_is_announced(capsys: pytest.CaptureFixture[str]
                                      ) -> None:
    ''' a=6, m=9, seed=3 reaches 0 at once, which R announces'''
    assert lehmer(6, 9, 3, animate=False) == [0]
    assert 'Warning: degrades to zero' in capsys.readouterr().out
    lehmer(13, 31, 1, animate=False)
    assert 'degrades' not in capsys.readouterr().out
