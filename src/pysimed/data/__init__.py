''' Data sets: arrival and service times for queueing simulations

Each is a dict with the keys 'arrivalTimes' and 'serviceTimes' (R's
names, with R's $ becoming brackets), holding read-only NumPy arrays:

    queueTrace:  the arrival times and service times of 1000 jobs arriving to
                 a generic single-server queue (floats)
    tylersGrill: the arrival times (1434, in seconds from the 07:30 opening of
                 Tyler's Grill at the University of Richmond on a day in 2005)
                 and the service times (110, in seconds) of customers
                 (integers)

They are loaded the first time they are used:

    >>> from pysimed import queueTrace, tylersGrill
    >>> len(queueTrace['arrivalTimes']), len(queueTrace['serviceTimes'])
    (1000, 1000)
    >>> len(tylersGrill['arrivalTimes']), len(tylersGrill['serviceTimes'])
    (1434, 110)

A trace is not input for ssq or msq directly: they expect interarrival and
service functions, not times. Wrap the trace in functions that return the next
value each time they are called, starting over at the end (ssq asks for one
interarrival time more than there are arrivals):

    >>> from itertools import cycle
    >>> import numpy as np
    >>> from pysimed import ssq
    >>> arrivals = queueTrace['arrivalTimes']
    >>> interarrival = cycle(np.diff(arrivals, prepend=0.0))
    >>> service = cycle(queueTrace['serviceTimes'])
    >>> out = ssq(maxArrivals=1000, interarrivalFcn=lambda: next(interarrival),
    ...           serviceFcn=lambda: next(service), showOutput=False)
    >>> out['numArrivals']
    1000
    >>> bool(out['avgWait'] > 0)
    True

The same trace, with a gamma fitted to Tyler's Grill service times by the
method of moments:

    >>> svc = tylersGrill['serviceTimes']
    >>> shape = svc.mean() ** 2 / svc.var(ddof=1)    # R's aHat
    >>> bool(2 < shape < 10)
    True
'''
from __future__ import annotations

import json
from importlib import resources

import numpy as np

NAMES: tuple[str, ...] = ('queueTrace', 'tylersGrill')

_loaded: dict[str, dict[str, np.ndarray]] = {}


################################################################################
def load(name: str) -> dict[str, np.ndarray]:
    ''' Read a data set (once; later calls return the same dict)

    Parameters:
        name: 'queueTrace' or 'tylersGrill'
    Returns:
        a dict with 'arrivalTimes' and 'serviceTimes', as read-only NumPy
        arrays (dict)
    Raises:
        KeyError: if there is no data set of that name
    '''
    if name not in NAMES:
        raise KeyError(f"no data set '{name}'; the data sets are "
                       f"{', '.join(NAMES)}")
    if name not in _loaded:
        text = resources.files(__package__).joinpath(f'{name}.json')
        raw = json.loads(text.read_text())
        data = {key: np.asarray(values) for key, values in raw.items()}
        for array in data.values():
            array.flags.writeable = False         # a shared copy: do not edit
        _loaded[name] = data
    return _loaded[name]
