''' Tests for craps and galileo: estimates, seeds, arguments, R parity'''
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

import pysimed
from pysimed import CURRENT_STATE, craps, galileo, set_seed
from pysimed.generators.rng_mt19937 import BENCHMARK

R_CASES = json.loads((Path(__file__).parent / 'data' / 'mc_r_cases.json')
                     .read_text())


################################################################################
def test_craps_estimates_the_probability_of_winning() -> None:
    ''' 244/495 = 0.4929; 20000 plays give a standard error of 0.0035'''
    p = craps(20000, seed=12345, showProgress=False)
    assert abs(p - 244 / 495) < 0.02
    assert isinstance(p, float)


################################################################################
def test_galileo_estimates_the_sums_of_three_dice() -> None:
    ''' 18 entries, the first two nan; 25/216 for 9 and 27/216 for 10'''
    probs = galileo(30000, seed=12345, showProgress=False)
    assert len(probs) == 18
    assert math.isnan(probs[0]) and math.isnan(probs[1])
    assert sum(probs[2:]) == pytest.approx(1.0)
    assert probs[2] > 0 and probs[17] > 0                   # sums 3 and 18
    assert abs(probs[8] - 25 / 216) < 0.01                  # a sum of 9
    assert abs(probs[9] - 27 / 216) < 0.01                  # a sum of 10
    assert probs[9] > probs[2]


################################################################################
@pytest.mark.parametrize('simulate', [craps, galileo])
def test_seeds_current_none_and_integer(simulate: Any) -> None:
    ''' An integer seed repeats a run; CURRENT_STATE continues; None: random'''
    a = simulate(300, seed=5, showProgress=False)
    b = simulate(300, showProgress=False)                    # continues
    set_seed(5)
    assert simulate(300, showProgress=False) == a            # the default
    assert simulate(300, showProgress=False) == b
    # (craps returns a proportion, so two runs may agree by chance: use five)
    runs = [simulate(300, seed=CURRENT_STATE, showProgress=False)
            for _ in range(5)]
    assert any(r != a for r in runs)
    runs = [simulate(300, seed=None, showProgress=False) for _ in range(5)]
    assert any(r != runs[0] for r in runs)


################################################################################
@pytest.mark.parametrize('simulate', [craps, galileo])
@pytest.mark.parametrize('kwargs, error', [
    (dict(nrep=0), ValueError), (dict(nrep=-5), ValueError),
    (dict(nrep=2.5), ValueError), (dict(nrep='a'), TypeError),
    (dict(nrep=math.inf), ValueError), (dict(seed=0), ValueError),
    (dict(seed=-3), ValueError), (dict(seed='a'), TypeError),
    (dict(showProgress='yes'), TypeError)])
def test_bad_arguments_are_refused(simulate: Any, kwargs: dict[str, Any],
                                   error: type[Exception]) -> None:
    ''' R's checks: nrep a finite positive integer, seed positive, bool bar'''
    with pytest.raises(error):
        simulate(**{'showProgress': False, **kwargs})


################################################################################
@pytest.mark.parametrize('simulate', [craps, galileo])
def test_the_progress_bar_runs_and_finishes(
        simulate: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    ''' With a terminal the tqdm bar is made, runs through nrep and closes'''
    import tqdm
    import pysimed.montecarlo._common as common
    made: list[Any] = []

    class FakeBar:
        ''' A stand-in for tqdm'''
        def __init__(self, **kw: Any) -> None:
            self.n, self.total, self.closed = 0, kw['total'], False
            made.append(self)

        def update(self, n: int) -> None:
            ''' Count'''
            self.n += n

        def close(self) -> None:
            ''' Close'''
            self.closed = True

    monkeypatch.setattr(common, 'interactive', lambda: True)
    monkeypatch.setattr(tqdm, 'tqdm', FakeBar)
    simulate(2500, seed=1)
    assert len(made) == 1 and made[0].n == 2500 and made[0].closed
    made.clear()
    simulate(100, seed=1, showProgress=False)
    assert made == []


################################################################################
def test_the_functions_are_public() -> None:
    ''' Importable from the top of the package'''
    for name in ('craps', 'galileo', 'sample'):
        assert name in pysimed.__all__
    assert pysimed.sample is not None


################################################################################
@pytest.mark.skipif(not BENCHMARK, reason='compares with R through rpy2')
def test_craps_and_galileo_equal_rs_under_benchmark() -> None:
    ''' R's functions draw with base::sample, which BENCHMARK calls too, so a
    seed gives R's numbers'''
    assert craps(100, 8675309, showProgress=False) == R_CASES['craps_100'][0]
    assert craps(1000, 8675309, showProgress=False) == R_CASES['craps_1000'][0]
    got = galileo(200, 8675309, showProgress=False)
    expected = [math.nan if v == 'NA' else v for v in R_CASES['galileo_200']]
    assert [None if math.isnan(v) else v for v in got] == [
        None if math.isnan(v) else v for v in expected]
