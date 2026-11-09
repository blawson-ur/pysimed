''' Tests for ssq: R parity on trace-driven runs, limits, seeds, validation'''
import json
import math
from collections.abc import Callable
from itertools import cycle
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import pysimed
from pysimed import CURRENT_STATE, set_seed, ssq

CASES = json.loads((Path(__file__).parent / 'data' / 'ssq_r_cases.json')
                   .read_text())


################################################################################
def trace(values: list[float]) -> Callable[[], float]:
    ''' A function returning the values in turn, forever

    Parameters:
        values: the times to return
    Returns:
        the function (callable)
    '''
    it = cycle(values)
    return lambda: next(it)


################################################################################
def run(**kwargs: Any) -> dict[str, Any]:
    ''' ssq with every statistic saved and no printing

    Parameters:
        kwargs: arguments for ssq
    Returns:
        ssq's results (dict)
    '''
    return ssq(saveAllStats=True, showOutput=False, showProgress=False,
               **kwargs)


################################################################################
@pytest.mark.parametrize('case', CASES, ids=[c['name'] for c in CASES])
def test_trace_runs_match_r(case: dict[str, Any]) -> None:
    ''' Every statistic and series equals R's, for the same event times'''
    out = run(interarrivalFcn=trace(case['ia']), serviceFcn=trace(case['sv']),
              **case['args'])
    for key, expected in case['r'].items():
        got = out[key]
        if key == 'avgSojourn' and out['customerDepartures'] == 0:
            continue                  # R is wrong here: see the test below
        if key == 'sojournTimes' and out['customerDepartures'] == 0:
            continue
        if np.ndim(expected) and len(expected) == len(got) - 1:
            got = got[:-1]            # R's series are one short at maxTime
        assert np.allclose(got, expected, rtol=1e-10, atol=1e-12), key


################################################################################
def test_no_departures_has_no_sojourn_time() -> None:
    ''' R's 1:0 slice gives the first job's sojourn (2 here); there is none'''
    out = run(maxTime=0.05, interarrivalFcn=trace([0.04, 0.2]),
              serviceFcn=trace([2.0, 1.0]))
    assert out['customerDepartures'] == 0
    assert out['sojournTimes'] == []
    assert math.isnan(out['avgSojourn'])


################################################################################
def test_series_have_equal_lengths_when_ended_by_maxtime() -> None:
    ''' R's number-in-system values come up one short; the port's do not'''
    out = run(maxTime=20, interarrivalFcn=trace([1.5]),
              serviceFcn=trace([1.0]))
    assert len(out['numInSystemT']) == len(out['numInSystemN'])
    assert out['numInSystemT'][-1] == 20
    assert out['serverStatusT'][-1] == 20


################################################################################
def test_arrival_wins_a_tie_with_a_departure() -> None:
    ''' An arrival at the moment of a completion finds the job still there'''
    out = run(maxArrivals=2, interarrivalFcn=trace([1.0, 1.0]),
              serviceFcn=trace([1.0, 1.0]))
    assert out['waitTimes'] == [0.0, 0.0]
    assert out['numInSystemN'][:4] == [0, 1, 2, 1]


################################################################################
def test_rejections_take_a_job_number() -> None:
    ''' With room for one, jobs arriving while it is busy are rejected'''
    out = run(maxArrivals=6, maxInSystem=1, interarrivalFcn=trace([1.0]),
              serviceFcn=trace([2.5]))
    assert out['customerArrivals'] == 6
    assert out['customerDepartures'] == 2
    assert out['waitTimes'] == [0.0, 0.0]


################################################################################
def test_default_is_mm1_with_streams() -> None:
    ''' Same seed, same run; the default arrivals use stream 0'''
    a = run(maxArrivals=50, seed=8675309)
    assert a == run(maxArrivals=50, seed=8675309)
    set_seed(8675309)
    assert a['interarrivalTimes'][0] == pysimed.vexp(1, rate=1.0, stream=0)


################################################################################
def test_current_seed_continues_the_generator() -> None:
    ''' CURRENT_STATE keeps the generator state, so a second run differs'''
    set_seed(5)
    first = run(maxArrivals=20, seed=CURRENT_STATE)['interarrivalTimes']
    second = run(maxArrivals=20, seed=CURRENT_STATE)['interarrivalTimes']
    assert first != second
    set_seed(5)
    again = run(maxArrivals=20, seed=CURRENT_STATE)['interarrivalTimes']
    assert again == first


################################################################################
def test_functions_are_called_with_no_arguments() -> None:
    ''' The time functions get nothing; one wanting an argument is an error'''
    calls: list[tuple[object, ...]] = []

    def service(*args: object) -> float:
        ''' Record its arguments, and take a unit of time'''
        calls.append(args)
        return 1.0
    run(maxArrivals=5, interarrivalFcn=trace([0.5]), serviceFcn=service)
    assert calls and all(args == () for args in calls)
    with pytest.raises(TypeError):
        run(maxArrivals=5, interarrivalFcn=lambda n: 1.0)


################################################################################
@pytest.mark.parametrize('kwargs, error', [
    ({}, ValueError),                                    # no limit at all
    ({'maxArrivals': 0}, ValueError),
    ({'maxArrivals': 2.5}, ValueError),
    ({'maxArrivals': 5, 'maxInSystem': 0}, ValueError),
    ({'maxArrivals': 5, 'seed': 0}, ValueError),
    ({'maxArrivals': 5, 'showOutput': 1}, TypeError),
    ({'maxArrivals': 5, 'serviceFcn': 3}, TypeError),
    ({'maxArrivals': 5, 'interarrivalFcn': 'x'}, TypeError),
])
def test_invalid_arguments(kwargs: dict[str, Any], error: type) -> None:
    ''' Bad arguments are refused, as in R'''
    with pytest.raises(error):
        ssq(showOutput=False, showProgress=False, **kwargs)


################################################################################
def test_negative_time_from_a_function_is_refused() -> None:
    ''' A time function must return finite non-negative numbers'''
    with pytest.raises(ValueError):
        run(maxArrivals=3, interarrivalFcn=lambda: -1.0)


################################################################################
def test_summary_is_printed(capsys: pytest.CaptureFixture[str]) -> None:
    ''' showOutput prints the statistics, one per line'''
    ssq(maxArrivals=10, seed=1, showProgress=False)
    text = capsys.readouterr().out
    assert 'customer arrivals:     10' in text and 'utilization:' in text


################################################################################
def test_public_export() -> None:
    ''' ssq is available as pysimed.ssq'''
    assert pysimed.ssq is ssq and 'ssq' in pysimed.__all__
