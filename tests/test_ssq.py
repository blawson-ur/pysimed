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
    ''' Every statistic and list equals R's (2.1.0), for the same event times
    '''
    out = run(interarrivalFcn=trace(case['ia']), serviceFcn=trace(case['sv']),
              **case['args'])
    assert set(case['r']) == set(out)
    for key, expected in case['r'].items():
        got = np.atleast_1d(np.asarray(out[key], dtype=float))
        want = np.atleast_1d(np.asarray(expected, dtype=float))  # "NaN" -> nan
        if len(want) == len(got) - 1:
            got = got[:-1]            # R's series are one short at maxTime
        assert got.shape == want.shape, key
        assert np.allclose(got, want, rtol=1e-10, atol=1e-12,
                           equal_nan=True), key


################################################################################
@pytest.mark.parametrize('case', CASES, ids=[c['name'] for c in CASES])
def test_per_arrival_and_per_completed_job_lists(
        case: dict[str, Any]) -> None:
    ''' Per arrival: interarrival times, rejected. Per completed job: the
    rest (so a job still in service at the end is not in them)'''
    out = run(interarrivalFcn=trace(case['ia']), serviceFcn=trace(case['sv']),
              **case['args'])
    assert len(out['interarrivalTimes']) == out['numArrivals']
    assert len(out['rejected']) == out['numArrivals']
    assert sum(out['rejected']) == out['numRejections']
    for key in ('startTimes', 'waitTimes', 'serviceTimes', 'sojournTimes'):
        assert len(out[key]) == out['numDepartures'], key
    sojourn = [w + s for w, s in zip(out['waitTimes'], out['serviceTimes'])]
    assert np.allclose(out['sojournTimes'], sojourn)


################################################################################
def test_no_completed_jobs_gives_nan_averages_and_empty_lists() -> None:
    ''' One job begins service but does not finish: nothing completed'''
    out = run(maxTime=0.05, interarrivalFcn=trace([0.04, 0.2]),
              serviceFcn=trace([2.0, 1.0]))
    assert out['numArrivals'] == 1 and out['numDepartures'] == 0
    for key in ('startTimes', 'waitTimes', 'serviceTimes', 'sojournTimes'):
        assert out[key] == [], key
    assert math.isnan(out['avgWait']) and math.isnan(out['avgSojourn'])


################################################################################
def test_a_job_in_service_at_the_end_is_not_counted_as_completed() -> None:
    ''' Jobs arrive every 1, service takes 3: when time runs out at 7, job 2
    has just completed at 7 and job 3, which began at 7, has not'''
    out = run(maxTime=7, interarrivalFcn=trace([1.0]),
              serviceFcn=trace([3.0]))
    assert out['numArrivals'] == 6 and out['numDepartures'] == 2
    assert out['startTimes'] == [1.0, 4.0]
    assert out['waitTimes'] == [0.0, 2.0]
    assert out['avgWait'] == 1.0 and out['avgSojourn'] == 4.0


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
def test_rejected_arrivals_are_flagged_and_not_served() -> None:
    ''' With room for one, jobs arriving while it is busy are rejected'''
    out = run(maxArrivals=6, maxInSystem=1, interarrivalFcn=trace([1.0]),
              serviceFcn=trace([2.5]))
    assert out['numArrivals'] == 6
    assert out['numDepartures'] == 2
    assert out['numRejections'] == 4
    assert out['rejected'] == [False, True, True, False, True, True]
    assert out['startTimes'] == [1.0, 4.0]
    assert out['waitTimes'] == [0.0, 0.0]
    accepted = [i for i, rej in enumerate(out['rejected']) if not rej]
    assert accepted[:len(out['waitTimes'])] == [0, 3]  # arrivals served


################################################################################
@pytest.mark.parametrize('flag, key', [('saveInterarrivalTimes',
                                         'interarrivalTimes'),
                                        ('saveRejected', 'rejected'),
                                        ('saveStartTimes', 'startTimes'),
                                        ('saveServiceTimes', 'serviceTimes'),
                                        ('saveWaitTimes', 'waitTimes'),
                                        ('saveSojournTimes', 'sojournTimes')])
def test_a_list_is_returned_only_when_asked_for(flag: str, key: str) -> None:
    ''' Each save... flag adds exactly its list; saveAllStats adds them all
    '''
    quiet = dict(showOutput=False, showProgress=False, seed=5, maxArrivals=10)
    assert key not in ssq(**quiet)
    assert key in ssq(**quiet, **{flag: True})
    assert key in ssq(**quiet, saveAllStats=True)


################################################################################
def test_draws_occur_in_the_order_r_uses() -> None:
    ''' At an arrival the next interarrival time is drawn before the
    service time of a job that begins service (as R's ssq does)'''
    drawn: list[str] = []

    def interarrival() -> float:
        ''' Note the draw, and wait one unit'''
        drawn.append('interarrival')
        return 1.0

    def service() -> float:
        ''' Note the draw, and take five units'''
        drawn.append('service')
        return 5.0
    run(maxArrivals=2, interarrivalFcn=interarrival, serviceFcn=service)
    assert drawn == ['interarrival', 'interarrival', 'service',
                     'interarrival', 'service']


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
    ''' showOutput prints each result under the name of its dict key'''
    out = ssq(maxArrivals=10, maxInSystem=2, seed=1, showProgress=False)
    text = capsys.readouterr().out
    for key in ('numArrivals', 'numDepartures', 'numRejections',
                'simulationEndTime', 'avgWait', 'avgSojourn',
                'avgNumInSystem', 'avgNumInQueue', 'utilization'):
        assert f"'{key}':" in text, key
        assert key in out
    assert f"'numArrivals':       {out['numArrivals']}" in text
    ssq(maxArrivals=10, seed=1, showProgress=False, showOutput=False)
    assert capsys.readouterr().out == ''


################################################################################
def test_public_export() -> None:
    ''' ssq is available as pysimed.ssq'''
    assert pysimed.ssq is ssq and 'ssq' in pysimed.__all__
