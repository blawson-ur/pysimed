''' Tests for the data sets: queueTrace and tylersGrill'''
from __future__ import annotations

from itertools import cycle

import numpy as np
import pytest

import pysimed
from pysimed import queueTrace, tylersGrill
from pysimed.data import NAMES, load


################################################################################
def test_the_shapes_and_sums_are_those_of_rs_data() -> None:
    ''' Lengths and sums computed from simEd 2.1.0's own data'''
    assert len(queueTrace['arrivalTimes']) == 1000
    assert len(queueTrace['serviceTimes']) == 1000
    assert queueTrace['arrivalTimes'].sum() == pytest.approx(4909730.503)
    assert queueTrace['serviceTimes'].sum() == pytest.approx(7124.851)
    assert list(queueTrace['arrivalTimes'][:3]) == [12.448, 22.242, 24.509]
    assert list(queueTrace['serviceTimes'][:3]) == [13.919, 4.606, 0.176]
    assert len(tylersGrill['arrivalTimes']) == 1434
    assert len(tylersGrill['serviceTimes']) == 110
    assert tylersGrill['arrivalTimes'].sum() == 28774188
    assert tylersGrill['serviceTimes'].sum() == 6568
    assert list(tylersGrill['arrivalTimes'][:4]) == [190, 311, 477, 650]


################################################################################
def test_types_and_order() -> None:
    ''' Tyler's Grill's times are integers (as in R); arrivals are sorted'''
    assert queueTrace['arrivalTimes'].dtype == float
    assert np.issubdtype(tylersGrill['arrivalTimes'].dtype, np.integer)
    assert np.issubdtype(tylersGrill['serviceTimes'].dtype, np.integer)
    for data in (queueTrace, tylersGrill):
        assert set(data) == {'arrivalTimes', 'serviceTimes'}
        assert np.all(np.diff(data['arrivalTimes']) >= 0)
        assert np.all(data['serviceTimes'] > 0)


################################################################################
def test_the_arrays_are_shared_and_read_only() -> None:
    ''' One copy is loaded; it cannot be edited by accident'''
    assert load('queueTrace') is load('queueTrace')
    with pytest.raises(ValueError, match='read-only'):
        queueTrace['arrivalTimes'][0] = 0.0
    assert queueTrace['arrivalTimes'][0] == 12.448


################################################################################
def test_loading_by_name_and_the_package_listing() -> None:
    ''' Unknown names are refused; the names are public and listed'''
    assert NAMES == ('queueTrace', 'tylersGrill')
    with pytest.raises(KeyError, match='no data set'):
        load('nothing')
    for name in NAMES:
        assert name in pysimed.__all__ and name in dir(pysimed)
        assert getattr(pysimed, name) is load(name)


################################################################################
def test_a_trace_drives_ssq() -> None:
    ''' The documented way: functions returning the next interarrival and
    service time; with one job per trace entry the arrivals match the trace'''
    from pysimed import ssq
    interarrival = cycle(np.diff(queueTrace['arrivalTimes'], prepend=0.0))
    service = cycle(queueTrace['serviceTimes'])
    out = ssq(maxArrivals=1000, interarrivalFcn=lambda: next(interarrival),
              serviceFcn=lambda: next(service), saveAllStats=True,
              showOutput=False, showProgress=False)
    assert out['numArrivals'] == 1000 and out['numDepartures'] == 1000
    assert np.cumsum(out['interarrivalTimes']) == pytest.approx(
        queueTrace['arrivalTimes'])
    assert out['serviceTimes'] == pytest.approx(queueTrace['serviceTimes'])
