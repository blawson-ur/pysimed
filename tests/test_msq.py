''' Tests for msq: R parity on trace-driven runs, rules, seeds, validation'''
import json
import math
from collections.abc import Callable
from itertools import cycle
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import pysimed
from pysimed import CURRENT_STATE, msq, set_seed
from pysimed.models._defaults import (as_process, default_function,
                                      notation_of, resolve_interarrival,
                                      resolve_service)

CASES = json.loads((Path(__file__).parent / 'data' / 'msq_r_cases.json')
                   .read_text())

# what R computes wrongly (see DEVIATIONS.md): its sojourn times are those of
# the first jobs started, not of the jobs that departed
R_WRONG = ('avgSojourn', 'sojournTimes')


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
@pytest.mark.parametrize('case', CASES, ids=[c['name'] for c in CASES])
def test_trace_runs_match_r(case: dict[str, Any]) -> None:
    ''' Every statistic and series equals R's, for the same event times'''
    out = run(interarrivalFcn=trace(case['ia']), serviceFcn=trace(case['sv']),
              **case['args'])
    for key, expected in case['r'].items():
        if key in R_WRONG:
            continue
        got = out[key]
        if key in ('utilization', 'serverShare'):
            expected = np.atleast_1d(expected)
        if key in ('balked',):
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


################################################################################
def test_sojourn_times_are_those_of_the_jobs_that_departed() -> None:
    ''' R reports the first jobs started (10 here); job 2 left first (1)'''
    ia = trace([1, 1, 100, 100])
    sv = trace([10, 1, 5, 5])
    out = run(maxArrivals=2, maxDepartures=1, numServers=2,
              interarrivalFcn=ia, serviceFcn=sv)
    assert out['customerDepartures'] == 1
    assert out['waitTimes'] == [0.0, 0.0] and out['serviceTimes'] == [10, 1]
    assert out['sojournTimes'] == [1.0]
    assert out['avgSojourn'] == 1.0


################################################################################
@pytest.mark.parametrize('case', CASES, ids=[c['name'] for c in CASES])
def test_sojourn_invariants(case: dict[str, Any]) -> None:
    ''' Sojourn is wait plus service, for the departed jobs, in start order'''
    out = run(interarrivalFcn=trace(case['ia']), serviceFcn=trace(case['sv']),
              **case['args'])
    w, s = out['waitTimes'], out['serviceTimes']
    assert len(out['sojournTimes']) == out['customerDepartures']
    both = [a + b for a, b in zip(w, s)]
    soj = out['sojournTimes']
    it = iter(both)
    assert all(any(abs(x - y) < 1e-12 for y in it) for x in soj)  # subsequence
    if case['args'].get('numServers') == 1:       # one server: R is right too
        assert np.allclose(soj, case['r']['sojournTimes'])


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
    ''' Arrivals beyond maxInSystem are balked and never served'''
    out = run(maxArrivals=20, maxInSystem=3, numServers=2,
              interarrivalFcn=trace([0.1]), serviceFcn=trace([5.0]))
    assert out['customerArrivals'] == 20
    assert sum(out['balked']) > 0
    assert len(out['entryTimes']) == 20 - sum(out['balked'])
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
    assert f() > 0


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
    assert [f() for f, _ in pairs] == [1.0, 2.0]


################################################################################
def test_functions_are_called_with_no_arguments() -> None:
    ''' The time functions are called with nothing; a one-item list is ok'''
    calls: list[tuple[Any, ...]] = []

    def record(*args: Any) -> float:
        ''' Records what it is given'''
        calls.append(args)
        return 1.0

    assert as_process(record, 'f')() == 1.0 and calls == [()]
    assert as_process(lambda: [2.5], 'f')() == 2.5      # one-item list
    with pytest.raises(TypeError):
        as_process(lambda n: 1.0, 'f')()                # wants an argument


################################################################################
@pytest.mark.parametrize('value, error', [
    (-1.0, ValueError), (math.inf, ValueError), (math.nan, ValueError),
    ('x', TypeError), (None, TypeError)])
def test_bad_times_from_a_function_are_rejected(
        value: Any, error: type[Exception]) -> None:
    ''' Times must be finite and non-negative numbers'''
    with pytest.raises(error):
        as_process(lambda: value, 'f')()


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


################################################################################
def test_animation_arguments_warn_and_the_run_goes_on() -> None:
    ''' Animation is not built yet: warn, then simulate as usual'''
    with pytest.warns(UserWarning) as seen:
        out = msq(maxArrivals=10, seed=1, animate=True, showOutput=False)
    messages = [str(w.message) for w in seen]
    assert any('defaulting to showQueue' in m for m in messages)
    assert any('not yet available' in m for m in messages)
    assert out['customerArrivals'] == 10
    with pytest.warns(UserWarning, match='not yet available'):
        msq(maxArrivals=10, seed=1, showSkyline=3, showOutput=False)
    with pytest.warns(UserWarning, match='not yet available'):
        msq(maxArrivals=10, seed=1, plotDelay=0, showQueue=True,
            showOutput=False)
    with pytest.raises(ValueError, match='plotDelay'):
        msq(maxArrivals=10, animate=True, showQueue=True, plotDelay=-3)


################################################################################
def test_only_requested_series_are_saved() -> None:
    ''' The defaults return the summary and entryTimes; flags add series'''
    base = msq(maxArrivals=20, seed=3, showOutput=False)
    assert set(base) == {'customerArrivals', 'customerDepartures',
                         'simulationEndTime', 'avgWait', 'avgSojourn',
                         'avgNumInSystem', 'avgNumInQueue', 'utilization',
                         'serverShare', 'entryTimes'}
    some = msq(maxArrivals=20, seed=3, saveWaitTimes=True,
               saveServerStatus=True, showOutput=False)
    assert set(some) - set(base) == {'waitTimes', 'serverStatusT',
                                     'serverStatusN'}
    every = msq(maxArrivals=20, seed=3, saveAllStats=True, showOutput=False)
    assert {'interarrivalTimes', 'balked', 'serviceTimes', 'sojournTimes',
            'serviceTimesPerServer', 'numInSystemT', 'numInQueueN'} \
        <= set(every)


################################################################################
def test_the_summary_is_printed(capsys: pytest.CaptureFixture[str]) -> None:
    ''' showOutput prints readable lines, one value per server'''
    msq(maxArrivals=30, seed=4)
    text = capsys.readouterr().out
    assert text.splitlines()[0].startswith('customer arrivals:')
    assert 'utilization:' in text and 'server share:' in text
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
