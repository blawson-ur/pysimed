''' Tests for msq: R parity on trace-driven runs, rules, seeds, validation'''
import json
import math
import warnings
from collections.abc import Callable
from itertools import cycle
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import pysimed
from pysimed import CURRENT_STATE, msq, set_seed
from pysimed.models._defaults import (SimState, default_function,
                                      make_state_fcn, notation_of,
                                      resolve_interarrival, resolve_service)

CASES = json.loads((Path(__file__).parent / 'data' / 'msq_r_cases.json')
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
    ''' msq with every statistic saved and no printing

    Parameters:
        kwargs: arguments for msq
    Returns:
        msq's results (dict)
    '''
    return msq(saveAllStats=True, showOutput=False, showProgress=False,
               **kwargs)


################################################################################
@pytest.mark.filterwarnings('ignore:number of jobs that completed')
@pytest.mark.parametrize('case', CASES, ids=[c['name'] for c in CASES])
def test_trace_runs_match_r(case: dict[str, Any]) -> None:
    ''' Every statistic and series equals R's, for the same event times'''
    out = run(interarrivalFcn=trace(case['ia']), serviceFcn=trace(case['sv']),
              **case['args'])
    for key, expected in case['r'].items():
        got = out[key]
        if key in ('utilization', 'serverShare'):
            expected = np.atleast_1d(expected)
        if key in ('rejected',):
            assert got == expected, key
        elif key in ('serverStatusT', 'serverStatusN',
                     'serviceTimesPerServer'):
            assert len(got) == len(expected), key
            for g, e in zip(got, expected):
                if key != 'serviceTimesPerServer':
                    e = e[1:]          # R repeats each server's (0, 0) start
                assert np.allclose(g, e, rtol=1e-10, atol=1e-12), key
        else:
            if np.ndim(expected) and len(expected) == len(got) - 1:
                got = got[:-1]      # R's series can be one short: see below
            assert np.allclose(got, expected, rtol=1e-10, atol=1e-12), key


############################################################################################################################################################
def test_only_jobs_that_completed_are_in_the_per_job_results() -> None:
    ''' Job 1 (service 10) is still in service when job 2 (service 1) leaves,
    so with maxDepartures=1 only job 2 is in the statistics, as in R 2.1.0'''
    ia = trace([1, 1, 100, 100])
    sv = trace([10, 1, 5, 5])
    out = run(maxArrivals=2, maxDepartures=1, numServers=2,
              interarrivalFcn=ia, serviceFcn=sv)
    assert out['numArrivals'] == 2 and out['numDepartures'] == 1
    assert out['startTimes'] == [2.0]
    assert out['waitTimes'] == [0.0] and out['serviceTimes'] == [1]
    assert out['sojournTimes'] == [1.0]
    assert out['avgWait'] == 0.0 and out['avgSojourn'] == 1.0
    assert out['serverShare'] == [0.0, 1.0]
    assert out['serviceTimesPerServer'] == [[], [1]]
    assert len(out['interarrivalTimes']) == 2     # one per arrival


################################################################################
def test_no_completed_job_leaves_empty_lists_and_nans() -> None:
    ''' If the run ends before any job completes, the means are nan'''
    out = run(maxTime=1.5, interarrivalFcn=trace([1.0]),
              serviceFcn=trace([10.0]))
    assert out['numDepartures'] == 0
    assert out['waitTimes'] == [] and out['startTimes'] == []
    assert math.isnan(out['avgWait']) and math.isnan(out['avgSojourn'])
    assert all(math.isnan(v) for v in out['serverShare'])


################################################################################
def test_a_completed_job_arrived_at_start_minus_wait() -> None:
    ''' The documented way to recover the arrival times of completed jobs'''
    out = run(maxArrivals=40, seed=5, numServers=3, maxInSystem=5,
              maxDepartures=25)
    arrivals = [a for a, r in zip(
        np.cumsum(out['interarrivalTimes']), out['rejected']) if not r]
    arrived = np.array(out['startTimes']) - np.array(out['waitTimes'])
    # each completed job arrived at one of the accepted arrival times
    assert all(any(abs(a - x) < 1e-9 for x in arrivals) for a in arrived)
    assert len(out['startTimes']) == out['numDepartures']


################################################################################
@pytest.mark.parametrize('case', CASES, ids=[c['name'] for c in CASES])
def test_per_job_series_have_the_documented_lengths(
        case: dict[str, Any]) -> None:
    ''' Per arrival: interarrivalTimes, rejected; per completed job: the rest

    The number of completed jobs is numDepartures, except when completions
    tie at the end time (case ties4: two jobs finish at exactly maxTime, but
    the run stops after processing one), where R finds one more.
    '''
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = run(interarrivalFcn=trace(case['ia']),
                  serviceFcn=trace(case['sv']), **case['args'])
    assert len(out['interarrivalTimes']) == len(out['rejected']) \
        == out['numArrivals']
    assert sum(out['rejected']) == out['numRejections']
    done = len(np.atleast_1d(case['r']['startTimes']))
    assert done in (out['numDepartures'], out['numDepartures'] + 1)
    for key in ('startTimes', 'waitTimes', 'serviceTimes', 'sojournTimes'):
        assert len(out[key]) == done, key
    assert np.allclose(out['sojournTimes'],
                       np.add(out['waitTimes'], out['serviceTimes']))
    assert sum(map(len, out['serviceTimesPerServer'])) == done
    assert done == 0 or math.isclose(sum(out['serverShare']), 1.0)


################################################################################
def test_tied_completions_at_the_end_time_warn_as_in_r() -> None:
    ''' Two jobs finish at exactly maxTime; the run stops after one of them

    R finds both completed by the end time and warns that the count differs
    from numDepartures.
    '''
    with pytest.warns(UserWarning, match='differs from numDepartures'):
        out = run(maxTime=5, numServers=2,
                  interarrivalFcn=trace([1.0, 1.0, 100.0]),
                  serviceFcn=[lambda: 4.0, lambda: 3.0])
    assert out['numDepartures'] == 1
    assert len(out['waitTimes']) == 2


################################################################################
def served_by(rule: str) -> list[float]:
    ''' Service times of six well-spaced jobs, when server k takes 1, 5, 2

    The jobs arrive 10 apart and finish long before the next, so every server
    is idle at each arrival and the service time shows which one was chosen.

    Parameters:
        rule: the server selection rule
    Returns:
        the service time of each job, in order (list of float)
    '''
    out = run(maxArrivals=6, numServers=3, serverSelection=rule,
              interarrivalFcn=trace([10.0]),
              serviceFcn=[lambda: 1.0, lambda: 5.0, lambda: 2.0])
    return out['serviceTimes']


################################################################################
def test_in_order_always_takes_the_first_idle_server() -> None:
    ''' ORD: server 1 every time'''
    assert served_by('ORD') == [1.0] * 6


################################################################################
def test_cyclic_takes_the_next_server_after_the_last_used() -> None:
    ''' CYC: servers 1, 2, 3, 1, 2, 3'''
    assert served_by('CYC') == [1.0, 5.0, 2.0, 1.0, 5.0, 2.0]


################################################################################
def test_idle_longest_takes_the_server_free_for_longest() -> None:
    ''' LRU: 1, 2, 3, then 1 (free since 11), 2 (since 25), 3 (since 32)'''
    assert served_by('LRU') == [1.0, 5.0, 2.0, 1.0, 5.0, 2.0]


################################################################################
def test_least_used_takes_the_server_with_least_service() -> None:
    ''' LFU: after job 4 servers 1 and 3 have 2 busy each; the first wins,
    then server 3 (2) beats server 1 (3)'''
    assert served_by('LFU') == [1.0, 5.0, 2.0, 1.0, 1.0, 2.0]


################################################################################
def test_random_rule_uses_every_server_and_its_own_stream() -> None:
    ''' RAN spreads jobs over servers without disturbing arrivals/service'''
    set_seed(5)
    ran = run(maxArrivals=300, numServers=4, serverSelection='RAN')
    set_seed(5)
    ord_ = run(maxArrivals=300, numServers=4, serverSelection='ORD')
    assert min(ran['serverShare']) > 0.05
    assert ran['serverShare'] != ord_['serverShare']
    assert ran['interarrivalTimes'] == ord_['interarrivalTimes']


################################################################################
def test_a_full_system_rejects_arrivals() -> None:
    ''' Arrivals beyond maxInSystem are rejected and never served'''
    out = run(maxArrivals=20, maxInSystem=3, numServers=2,
              interarrivalFcn=trace([0.1]), serviceFcn=trace([5.0]))
    assert out['numArrivals'] == 20
    assert out['numRejections'] == sum(out['rejected']) > 0
    assert len(out['rejected']) == 20
    assert max(out['numInSystemN']) == 3


################################################################################
def test_seeds_current_none_and_integer() -> None:
    ''' An integer seed repeats a run; CURRENT_STATE continues; None: random'''
    a = run(maxArrivals=50, seed=123)
    b = run(maxArrivals=50, seed=123)
    assert a == b
    set_seed(123)
    c = run(maxArrivals=50)                     # CURRENT_STATE is the default
    assert c == a
    d = run(maxArrivals=50)                       # continues the stream
    assert d != a
    assert run(maxArrivals=50, seed=None) != run(maxArrivals=50, seed=None)
    assert run(maxArrivals=50, seed=CURRENT_STATE) != a   # not reseeded


################################################################################
def test_two_runs_continue_one_stream_like_r() -> None:
    ''' R's example: runs of 200 then 300 equal one seeded 200 then 300'''
    first = run(maxArrivals=200, seed=8675309)
    second = run(maxArrivals=300)
    set_seed(8675309)
    assert run(maxArrivals=200) == first
    assert run(maxArrivals=300) == second


################################################################################
def test_default_distributions_scale_with_the_servers() -> None:
    ''' M, G and D defaults follow R: the service scale grows with servers'''
    set_seed(1)
    assert default_function('D', True)() == 1.0
    assert default_function('D', False, 4)() == pytest.approx(3.6)
    g = [default_function('G', False, 3)() for _ in range(200)]
    assert 0 <= min(g) and max(g) <= 5.4 and max(g) > 4.5
    m = np.mean([default_function('M', False, 2)() for _ in range(4000)])
    assert m == pytest.approx(0.9 * 2, rel=0.1)    # mean 1 / (10/(9*2))


################################################################################
def test_an_unknown_type_warns_and_is_markovian() -> None:
    ''' R: "has no defaults. Using default Markovian assumptions"'''
    with pytest.warns(UserWarning, match='no defaults'):
        f, notation = resolve_interarrival(None, 'E')
    assert notation == 'E'
    set_seed(2)
    assert f(SimState(0.0, 0, 0, 0)) > 0


################################################################################
def test_notation_of_custom_functions() -> None:
    ''' Attribute, else the given type, else G; defaults use their type'''
    def mine() -> float:
        ''' A custom time'''
        return 1.0
    assert notation_of(mine, None) == 'G'
    assert notation_of(mine, 'D') == 'D'
    mine.notation = 'E'                       # type: ignore[attr-defined]
    assert notation_of(mine, 'D') == 'E'
    assert resolve_interarrival(None, None)[1] == 'M'
    assert [n for _, n in resolve_service(None, 'G', 2)] == ['G', 'G']
    assert [n for _, n in resolve_service(mine, None, 2)] == ['E', 'E']
    assert [n for _, n in resolve_service([mine, mine], None, 2)] == ['E', 'E']


################################################################################
def test_each_servers_function_keeps_its_own_notation() -> None:
    ''' A list of service functions gives a (function, notation) per server'''
    def fast() -> float:
        ''' A custom time'''
        return 1.0

    def slow() -> float:
        ''' Another custom time'''
        return 2.0
    fast.notation = 'M'                       # type: ignore[attr-defined]
    slow.notation = 'D'                       # type: ignore[attr-defined]
    pairs = resolve_service([fast, slow], None, 2)
    assert [n for _, n in pairs] == ['M', 'D']
    state = SimState(0.0, 0, 0, 0)
    assert [f(state) for f, _ in pairs] == [1.0, 2.0]


################################################################################
@pytest.mark.parametrize('value, error', [
    (-1.0, ValueError), (math.inf, ValueError), (math.nan, ValueError),
    ('x', TypeError), (None, TypeError)])
def test_bad_times_from_a_function_are_rejected(
        value: Any, error: type[Exception]) -> None:
    ''' Times must be finite and non-negative numbers'''
    with pytest.raises(error):
        make_state_fcn(lambda: value, 'f')(SimState(0.0, 0, 0, 0))


################################################################################
@pytest.mark.parametrize('kwargs, error', [
    (dict(), ValueError),                                  # nothing limits it
    (dict(maxArrivals=0), ValueError),
    (dict(maxArrivals=2.5), ValueError),
    (dict(maxArrivals='a'), TypeError),
    (dict(maxArrivals=10, numServers=0), ValueError),
    (dict(maxArrivals=10, numServers=25), ValueError),
    (dict(maxArrivals=10, numServers=3, maxInSystem=2), ValueError),
    (dict(maxArrivals=10, serverSelection='FIFO'), ValueError),
    (dict(maxArrivals=10, seed=0), ValueError),
    (dict(maxArrivals=10, seed='a'), TypeError),
    (dict(maxTime=-1), ValueError),
    (dict(maxArrivals=10, saveAllStats=1), TypeError),
    (dict(maxArrivals=10, showSkyline=8), ValueError),
    (dict(maxArrivals=10, serviceFcn=[lambda: 1.0]), TypeError),  # not 2
    (dict(maxArrivals=10, serviceFcn=3), TypeError),
    (dict(maxArrivals=10, interarrivalFcn=3), TypeError),
    (dict(maxArrivals=10, jobImage=3), TypeError),
])
def test_bad_arguments_are_rejected(kwargs: dict[str, Any],
                                    error: type[Exception]) -> None:
    ''' The checks R makes with checkVal and stop()'''
    with pytest.raises(error):
        msq(showOutput=False, **kwargs)


############################################################################################################################################################
def test_animation_arguments_are_checked_as_in_r() -> None:
    ''' A bad plotDelay is refused; with no show argument R warns and shows
    everything (the animation itself is tested in test_msq_animation.py)'''
    with pytest.raises(ValueError, match='plotDelay'):
        msq(maxArrivals=10, animate=True, showQueue=True, plotDelay=-3)
    with pytest.raises(ValueError, match='showSkyline'):
        msq(maxArrivals=10, showSkyline=8)


################################################################################
def test_only_requested_series_are_saved() -> None:
    ''' The defaults return the summary; flags add series'''
    base = msq(maxArrivals=20, seed=3, showOutput=False)
    assert set(base) == {'numArrivals', 'numDepartures', 'numRejections',
                         'simulationEndTime', 'avgWait', 'avgSojourn',
                         'avgNumInSystem', 'avgNumInQueue', 'utilization',
                         'serverShare'}
    some = msq(maxArrivals=20, seed=3, saveWaitTimes=True,
               saveServerStatus=True, showOutput=False)
    assert set(some) - set(base) == {'waitTimes', 'serverStatusT',
                                     'serverStatusN'}
    every = msq(maxArrivals=20, seed=3, saveAllStats=True, showOutput=False)
    assert {'interarrivalTimes', 'rejected', 'startTimes', 'serviceTimes',
            'sojournTimes', 'serviceTimesPerServer', 'numInSystemT',
            'numInQueueN'} <= set(every)
    one = msq(maxArrivals=20, seed=3, saveRejected=True, saveStartTimes=True,
              showOutput=False)
    assert set(one) - set(base) == {'rejected', 'startTimes'}


################################################################################
def test_the_summary_is_printed(capsys: pytest.CaptureFixture[str]) -> None:
    ''' showOutput prints each result under the name of its dict key'''
    msq(maxArrivals=30, seed=4)
    text = capsys.readouterr().out
    assert text.splitlines()[0].startswith('numArrivals:')
    for key in ('numDepartures', 'numRejections', 'utilization',
                'serverShare'):
        assert f'{key}:' in text, key
    util = [l for l in text.splitlines() if l.startswith('utilization')][0]
    assert len(util.split()[1:]) == 2             # two servers
    msq(maxArrivals=30, seed=4, showOutput=False)
    assert capsys.readouterr().out == ''


################################################################################
def test_the_progress_bar_runs_and_finishes(
        monkeypatch: pytest.MonkeyPatch) -> None:
    ''' With a terminal the tqdm bar is made, advanced to 100% and closed'''
    import sys
    module = sys.modules['pysimed.models.msq']   # the name msq is the function
    made: list[Any] = []
    real = module._make_bar

    def spy(*args: Any) -> Any:
        ''' Keep the bar so the test can inspect it'''
        made.append(real(*args))
        return made[-1]

    monkeypatch.setattr(module, '_interactive', lambda: True)
    monkeypatch.setattr(module, '_make_bar', spy)
    msq(maxTime=20, seed=5, showOutput=False)
    assert made[0].n == 1000 and made[0].desc == 'Time'
    msq(maxArrivals=20, seed=5, showOutput=False)
    assert made[1].desc == 'Arrivals'
    msq(maxDepartures=15, seed=5, showOutput=False)
    assert made[2].desc == 'Departures'
    msq(maxArrivals=20, seed=5, showOutput=False, showProgress=False)
    assert len(made) == 3


################################################################################
def test_msq_is_public() -> None:
    ''' Importable from the top of the package, with CURRENT_STATE'''
    assert 'msq' in pysimed.__all__ and 'CURRENT_STATE' in pysimed.__all__
    assert repr(CURRENT_STATE) == 'CURRENT_STATE'


################################################################################
def test_series_end_with_a_value_at_the_final_time() -> None:
    ''' A run stopped by maxTime ends its step functions at maxTime

    (R leaves numInSystemN and numInQueueN one entry short there, because it
    evaluates numsInSys[timesPos] after timesPos has been incremented.)
    '''
    out = run(maxTime=30, seed=9)
    assert out['numInSystemT'][-1] == 30
    assert len(out['numInSystemT']) == len(out['numInSystemN'])
    assert len(out['numInQueueT']) == len(out['numInQueueN'])
    assert all(ts[-1] == 30 for ts in out['serverStatusT'])


################################################################################
@pytest.mark.parametrize('given, code', [
    ('LR', 'LRU'), ('LF', 'LFU'), ('C', 'CYC'), ('ra', 'RAN'), ('O', 'ORD'),
    ('lru', 'LRU')])
def test_server_selection_takes_a_unique_prefix(given: str, code: str) -> None:
    ''' As R's match.arg does (and, unlike R, in either case)'''
    assert (run(maxArrivals=40, numServers=3, seed=7, serverSelection=given)
            == run(maxArrivals=40, numServers=3, seed=7, serverSelection=code))


################################################################################
@pytest.mark.parametrize('given', ['L', '', 'LRUX', 3])
def test_server_selection_refuses_ambiguous_or_unknown(given: Any) -> None:
    ''' 'L' could be LRU or LFU, as R's match.arg also says'''
    with pytest.raises(ValueError, match='unique prefix'):
        run(maxArrivals=5, serverSelection=given)


################################################################################
@pytest.mark.parametrize('servers, kind, expected', [
    (13, 'D', 11.7), (21, 'D', 18.9), (13, 'G', 23.4)])
def test_default_service_parameters_go_through_text_as_in_r(
        servers: int, kind: str, expected: float) -> None:
    ''' R pastes them into the function's source (0.9 * 13 is then 11.7,
    not 11.700000000000001)'''
    from pysimed.models._defaults import default_function
    import pysimed.generators as g
    if kind == 'D':
        assert default_function('D', False, num_servers=servers)() == expected
    else:
        g.set_seed(1)
        draw = default_function('G', False, num_servers=servers)()
        g.set_seed(1)
        assert draw == g.vunif(1, min_=0.0, max_=expected, stream=1)


################################################################################
def test_series_times_are_floats() -> None:
    ''' The first time of each series is 0.0, as every later one is'''
    out = run(maxTime=0.05, seed=12345)
    assert all(isinstance(out[k][0], float)
               for k in ('numInSystemT', 'numInQueueT'))
