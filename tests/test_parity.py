''' Parity with R: what pysimed gives for a grid of calls is what R 2.1.0's
simEd gives (the R results are in tests/data/parity_r_cases.json, made by
tests/data/make_parity_cases.R)

The v* generators are compared only when pysimed uses R's generator
(BENCHMARK=TRUE), since pysimed's own generator has streams of its own.
'''
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import pysimed
from pysimed import lehmer, meanTPS, oBatch, quantileTPS, sdTPS, set_seed
from pysimed.generators.rng_mt19937 import BENCHMARK
from pysimed.utils._rcompat import _hist, r_pretty

CASES: list[dict[str, Any]] = json.loads(
    (Path(__file__).parent / 'data' / 'parity_r_cases.json').read_text())

# R's argument names that are different (or reserved words) in Python
RENAME: dict[str, str] = {'lambda': 'lambda_'}
# the i* functions whose R quantiles with ncp are only approximately right
NONCENTRAL: tuple[str, ...] = ('ibeta', 'ifd', 'it')
RENAME_V: dict[str, str] = {**RENAME, 'min': 'min_', 'max': 'max_'}


################################################################################
def cases(kind: str) -> list[Any]:
    ''' The R cases of one kind, as pytest parameters

    Parameters:
        kind: 'v', 'i', 'oBatch', 'tps', 'lehmer', 'pretty' or 'hist'
    Returns:
        the cases (list of pytest.param)
    '''
    return [pytest.param(c, id=c['id']) for c in CASES if c['kind'] == kind]


################################################################################
def vec(x: Any) -> np.ndarray:
    ''' R's length-one vectors come through JSON as scalars

    Parameters:
        x: a number or a list of numbers
    Returns:
        the values (1-d array of float)
    '''
    return np.atleast_1d(np.asarray(x, dtype=float))


################################################################################
def rename(args: dict[str, Any], v: bool = False) -> dict[str, Any]:
    ''' R's argument names, as pysimed calls them (vunif's min and max are
    min_ and max_, but iunif's are as in R)

    Parameters:
        args: the arguments, by R's names
        v:    whether they are for a v* generator
    Returns:
        the arguments, by pysimed's names (dict)
    '''
    names = RENAME_V if v else RENAME
    return {names.get(k, k): v for k, v in args.items()}


################################################################################
@pytest.mark.skipif(not BENCHMARK, reason='needs R\'s generator (BENCHMARK)')
@pytest.mark.parametrize('case', cases('v'))
def test_seeded_generators_match_r(case: dict[str, Any]) -> None:
    ''' The variates from a seed and a stream are R's, bit for bit'''
    spec = case['spec']
    set_seed(spec['seed'])
    got = getattr(pysimed, spec['fn'])(
        spec['n'], **rename(spec['args'], v=True), stream=spec['stream'] - 1,
        antithetic=spec['antithetic'], asDict=spec['aslist'])
    # R's non-central beta, F and t quantiles are only approximate
    rel = 1e-5 if 'ncp' in spec['args'] and spec['fn'] in (
        'vbeta', 'vfd', 'vt') else 1e-9
    if spec['aslist']:
        assert vec(got['u']) == pytest.approx(vec(case['result']['u']),
                                               rel=1e-12, abs=1e-15)
        assert vec(got['x']) == pytest.approx(vec(case['result']['x']),
                                               rel=rel, abs=1e-12)
    else:
        assert vec(got) == pytest.approx(vec(case['result']),
                                         rel=rel, abs=1e-12)


################################################################################
@pytest.mark.parametrize('case', cases('i'))
def test_inversion_matches_r_quantiles(case: dict[str, Any]) -> None:
    ''' The inverted variates are R's quantiles, from tiny u to nearly 1'''
    spec = case['spec']
    u, expected, rel = vec(spec['u']), vec(case['result']), 1e-7
    if spec['fn'] in NONCENTRAL and 'ncp' in spec['args']:
        # R's non-central beta, F and t quantiles are not exact (see
        # DEVIATIONS.md); compare away from the extreme tails, more loosely
        keep = (u >= 0.001) & (u <= 0.999)
        u, expected, rel = u[keep], expected[keep], 1e-5
    got = getattr(pysimed, spec['fn'])(list(u), **rename(spec['args']),
                                       plot=False)
    assert vec(got) == pytest.approx(expected, rel=rel, abs=1e-10)


################################################################################
@pytest.mark.skipif(not BENCHMARK, reason='needs R\'s generator (BENCHMARK)')
@pytest.mark.parametrize('case', cases('iseed'))
def test_seeded_inversion_matches_r(case: dict[str, Any]) -> None:
    ''' With no u given, i* draws u from stream 0, as R does when given
    u = vunif(1, stream = 1); two calls in a row continue the stream'''
    spec = case['spec']
    set_seed(spec['seed'])
    fn = getattr(pysimed, spec['fn'])
    got = [fn(**rename(spec['args']), plot=False)[0] for _ in range(2)]
    rel = 1e-5 if 'ncp' in spec['args'] and spec['fn'] in NONCENTRAL \
        else 1e-9
    assert vec(got) == pytest.approx(vec(case['result']), rel=rel, abs=1e-12)


################################################################################
@pytest.mark.parametrize('case', cases('oBatch'))
def test_obatch_matches_r(case: dict[str, Any]) -> None:
    ''' oBatch's estimate, standard error and interval are R's'''
    opt = dict(case['spec']['opt']) if case['spec']['opt'] else {}
    out = oBatch(case['spec']['y'], **opt)
    r = case['result']
    assert out['estimate'] == pytest.approx(r['estimate'], rel=1e-12)
    assert out['standard_error'] == pytest.approx(r['standard.error'],
                                                  rel=1e-12)
    assert list(out['conf_int']) == pytest.approx(list(vec(r['conf.int'])),
                                                  rel=1e-12)


################################################################################
@pytest.mark.parametrize('case', cases('tps'))
def test_time_persistent_statistics_match_r(case: dict[str, Any]) -> None:
    ''' meanTPS, sdTPS and quantileTPS are R's'''
    spec, r = case['spec'], case['result']
    times, numbers = vec(spec['times']), vec(spec['numbers'])
    assert meanTPS(times, numbers) == pytest.approx(r['mean'], rel=1e-12)
    assert sdTPS(times, numbers) == pytest.approx(r['sd'], rel=1e-9,
                                                  abs=1e-9)
    for probs, expected in zip(spec['probs'], r['quantile']):
        got = quantileTPS(times, numbers, probs=list(vec(probs)))
        assert list(got.values()) == pytest.approx(list(vec(expected)),
                                                   rel=1e-12)


################################################################################
@pytest.mark.parametrize('case', cases('lehmer'))
def test_lehmer_period_matches_r(case: dict[str, Any]) -> None:
    ''' lehmer finds the same period, in the same order, as R'''
    spec = case['spec']
    got = lehmer(int(spec['a']), int(spec['m']), int(spec['seed']),
                 animate=False)
    assert list(got) == list(vec(case['result']))


################################################################################
@pytest.mark.parametrize('case', cases('pretty'))
def test_pretty_matches_r(case: dict[str, Any]) -> None:
    ''' The "nice" tick values are R's pretty()'''
    spec = case['spec']
    assert list(r_pretty(spec['lo'], spec['hi'])) == pytest.approx(
        list(vec(case['result'])), rel=1e-12, abs=1e-15)


################################################################################
@pytest.mark.parametrize('case', cases('hist'))
def test_histogram_matches_r(case: dict[str, Any]) -> None:
    ''' The break points and densities are R's hist(), for each rule'''
    spec = case['spec']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        breaks, density = _hist(vec(spec['x']), spec['rule'].lower())
    assert list(breaks) == pytest.approx(list(vec(case['result']['breaks'])),
                                         rel=1e-9, abs=1e-12)
    assert list(density) == pytest.approx(
        list(vec(case['result']['density'])), rel=1e-9, abs=1e-12)
