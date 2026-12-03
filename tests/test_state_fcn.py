''' Tests for state-aware interarrival and service functions (ssq and msq)'''
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pysimed import msq, ssq
from pysimed.models._defaults import (STATE_ALIASES, SimState,
                                      make_state_fcn)

CASES = json.loads((Path(__file__).parent / 'data' / 'ssq_state_cases.json')
                   .read_text())
STATE = SimState(time=12.5, num_in_system=7, num_in_queue=6, num_rejections=3)


################################################################################
@pytest.mark.parametrize('canonical, field, spelling', [
    (canonical, field, spelling)
    for canonical, (field, spellings) in STATE_ALIASES.items()
    for spelling in spellings])
def test_every_spelling_receives_its_quantity(canonical: str, field: str,
                                              spelling: str) -> None:
    ''' R's names and their aliases, and the snake_case ones, all work'''
    fcn = eval(f'lambda {spelling}: {spelling}')
    assert make_state_fcn(fcn, 'f')(STATE) == getattr(STATE, field)


################################################################################
def test_a_function_gets_only_what_it_names_in_any_order() -> None:
    ''' Parameters are matched by name, not position; others keep defaults'''
    def fcn(numRejections: int, time: float, scale: float = 10.0) -> float:
        ''' Combine two state values and a parameter that is not supplied'''
        return scale + 100 * numRejections + time
    assert make_state_fcn(fcn, 'f')(STATE) == 10.0 + 300 + 12.5


################################################################################
@pytest.mark.parametrize('fcn', [
    lambda: 2.0,
    lambda *a: 2.0 if not a else 1 / 0,
    lambda **k: 2.0 if not k else 1 / 0,
    lambda *a, **k: 2.0 if not (a or k) else 1 / 0])
def test_a_function_with_no_state_parameters_gets_no_arguments(
        fcn: Any) -> None:
    ''' No parameters, or only *args and **kwargs, means called with nothing
    '''
    assert make_state_fcn(fcn, 'f')(STATE) == 2.0


################################################################################
@pytest.mark.parametrize('fcn, quantity', [
    (lambda t, time: 1.0, 'time'),
    (lambda numSys, numInSystem: 1.0, 'numInSystem'),
    (lambda num_in_system, numInSys: 1.0, 'numInSystem'),
    (lambda numQueue, num_in_queue: 1.0, 'numInQueue'),
    (lambda rejects, numRejections: 1.0, 'numRejections')])
def test_two_names_for_one_quantity_is_an_error(fcn: Any,
                                                quantity: str) -> None:
    ''' R: "has more than one parameter for the same quantity"'''
    with pytest.raises(TypeError, match=f"refer to '{quantity}'.  Use only"):
        make_state_fcn(fcn, 'serviceFcn')


################################################################################
def test_a_required_unknown_parameter_is_an_error() -> None:
    ''' Found before the simulation starts, and says what is allowed'''
    with pytest.raises(TypeError) as err:
        make_state_fcn(lambda time, rate: 1.0, 'serviceFcn')
    text = str(err.value)
    assert "'serviceFcn' has unsupported parameter(s): 'rate'" in text
    assert 'Allowed: time (or t); numInSystem (or numInSys' in text
    with pytest.raises(TypeError, match="'x', 'y'"):
        make_state_fcn(lambda x, y: 1.0, 'serviceFcn')


################################################################################
def test_names_are_case_sensitive() -> None:
    ''' numinsystem is not numInSystem'''
    with pytest.raises(TypeError, match='unsupported'):
        make_state_fcn(lambda numinsystem: 1.0, 'f')


################################################################################
def test_an_unknown_parameter_with_a_default_is_allowed() -> None:
    ''' Any other parameter must have a default, and is not supplied'''
    assert make_state_fcn(lambda rate=4.0: rate, 'f')(STATE) == 4.0


################################################################################
def test_a_parameter_that_cannot_be_passed_by_name_is_unsupported() -> None:
    ''' A positional-only parameter cannot be matched by name'''
    def fcn(time: float, /) -> float:
        ''' Wants time, but only by position'''
        return time
    with pytest.raises(TypeError, match='unsupported'):
        make_state_fcn(fcn, 'f')


################################################################################
def test_values_are_checked_whatever_the_function_asks_for() -> None:
    ''' A returned time must be a finite non-negative number'''
    with pytest.raises(ValueError):
        make_state_fcn(lambda time: -time, 'f')(STATE)
    with pytest.raises(TypeError):
        make_state_fcn(lambda time: 'x', 'f')(STATE)


################################################################################
def test_ssq_supplies_the_state_after_each_event() -> None:
    ''' Capacity 2, arrivals every 1, service 2.5: one arrival is rejected'''
    asked: dict[str, list[tuple[float, int, int, int]]] = {'ia': [], 'svc': []}

    def ia(time: float, numInSystem: int, numInQueue: int,
           numRejections: int) -> float:
        ''' Record the state, wait one unit'''
        asked['ia'].append((time, numInSystem, numInQueue, numRejections))
        return 1.0

    def svc(time: float, numInSystem: int, numInQueue: int,
            numRejections: int) -> float:
        ''' Record the state, take two and a half units'''
        asked['svc'].append((time, numInSystem, numInQueue, numRejections))
        return 2.5
    out = ssq(maxArrivals=4, maxInSystem=2, interarrivalFcn=ia,
              serviceFcn=svc, showOutput=False, showProgress=False)
    assert out['numRejections'] == 1
    assert asked['ia'] == [(0.0, 0, 0, 0), (1.0, 1, 0, 0), (2.0, 2, 1, 0),
                           (3.0, 2, 1, 1), (4.0, 2, 1, 1)]
    assert asked['svc'] == [(1.0, 1, 0, 0), (3.5, 1, 0, 1), (6.0, 1, 0, 1)]


################################################################################
def test_msq_supplies_the_state_after_each_event() -> None:
    ''' Two servers: the queue is the number in the system beyond two'''
    asked: dict[str, list[tuple[float, int, int, int]]] = {'ia': [], 'svc': []}

    def ia(time: float, numInSystem: int, numInQueue: int,
           numRejections: int) -> float:
        ''' Record the state, wait one unit'''
        asked['ia'].append((time, numInSystem, numInQueue, numRejections))
        return 1.0

    def svc(time: float, numInSystem: int, numInQueue: int,
            numRejections: int) -> float:
        ''' Record the state, take ten units'''
        asked['svc'].append((time, numInSystem, numInQueue, numRejections))
        return 10.0
    msq(maxArrivals=4, numServers=2, interarrivalFcn=ia, serviceFcn=svc,
        showOutput=False, showProgress=False)
    assert asked['ia'] == [(0.0, 0, 0, 0), (1.0, 1, 0, 0), (2.0, 2, 0, 0),
                           (3.0, 3, 1, 0), (4.0, 4, 2, 0)]
    assert asked['svc'] == [(1.0, 1, 0, 0), (2.0, 2, 0, 0),
                            (11.0, 3, 1, 0), (12.0, 2, 0, 0)]


################################################################################
def ia_by_state(time: float, numInSystem: int) -> float:
    ''' Interarrival times that depend on the time and the number in system'''
    return 0.4 + 0.05 * numInSystem + 0.01 * (time % 3)


def svc_by_state(time: float, numInQueue: int, numRejections: int) -> float:
    ''' Service times that depend on the time, queue length and rejections'''
    late = 0.2 * (time > 10)
    return 0.9 + 0.2 * numInQueue + 0.1 * numRejections + late


def ia_by_aliases(t: float, numSys: int) -> float:
    ''' The same interarrival times, spelled with aliases'''
    return 0.4 + 0.05 * numSys + 0.01 * (t % 3)


def svc_by_aliases(t: float, num_in_queue: int, rejects: int) -> float:
    ''' The same service times, spelled with aliases (one is snake_case)'''
    late = 0.2 * (t > 10)
    return 0.9 + 0.2 * num_in_queue + 0.1 * rejects + late


@pytest.mark.parametrize('fcns', [(ia_by_state, svc_by_state),
                                  (ia_by_aliases, svc_by_aliases)],
                         ids=['names', 'aliases'])
@pytest.mark.parametrize('case', CASES, ids=[c['name'] for c in CASES])
def test_state_aware_runs_match_r(case: dict[str, Any],
                                  fcns: tuple[Any, Any]) -> None:
    ''' ssq with state-dependent functions equals R 2.1.0, name or alias'''
    out = ssq(interarrivalFcn=fcns[0], serviceFcn=fcns[1], saveAllStats=True,
              showOutput=False, showProgress=False, **case['args'])
    assert set(out) == set(case['r'])
    for key, expected in case['r'].items():
        got = np.atleast_1d(np.asarray(out[key], dtype=float))
        want = np.atleast_1d(np.asarray(expected, dtype=float))
        if len(want) == len(got) - 1:
            got = got[:-1]            # R's series are one short at maxTime
        assert got.shape == want.shape, key
        assert np.allclose(got, want, rtol=1e-10, atol=1e-12,
                           equal_nan=True), key
