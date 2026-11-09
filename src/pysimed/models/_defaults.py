''' Default and user-supplied interarrival and service functions for queues'''
from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from typing import Any

# the types of default process, as in R: Markovian, General, Degenerate
KNOWN_TYPES: tuple[str, ...] = ('M', 'G', 'D')


################################################################################
def default_function(ptype:       str,
                     is_arrival:  bool,
                     num_servers: int = 1
                    ) -> Callable[[], float]:
    ''' The default interarrival or service time function for a process type

    The default distributions are R's: interarrival times are exponential
    with rate 1 (M), uniform on (0, 2) (G), or 1 (D); service times, which
    are scaled by the number of servers so the system stays stable, are
    exponential with rate 10 / (9 * numServers), uniform on
    (0, 1.8 * numServers), or 0.9 * numServers. R's streams 1 and 2 are
    streams 0 and 1 here.

    Parameters:
        ptype:       'M', 'G' or 'D' (anything else warns and gives 'M')
        is_arrival:  True for the interarrival function, False for service
        num_servers: the number of servers (scales the service distribution)
    Returns:
        a function returning one time (callable)
    '''
    from pysimed.generators import vexp, vunif

    if ptype not in KNOWN_TYPES:
        warnings.warn(
            f"{'Interarrival' if is_arrival else 'Service'} time function "
            f"'{ptype}' has no defaults. Using default Markovian "
            f'assumptions.', stacklevel=4)
        ptype = 'M'

    stream = 0 if is_arrival else 1

    if ptype == 'M':
        rate = 1.0 if is_arrival else 10 / (9 * num_servers)
        return lambda: vexp(1, rate=rate, stream=stream)

    if ptype == 'G':
        max_ = 2.0 if is_arrival else 1.8 * num_servers
        return lambda: vunif(1, min_=0.0, max_=max_, stream=stream)

    # ptype == 'D':
    fixed = 1.0 if is_arrival else 0.9 * num_servers

    return lambda: fixed


################################################################################
def as_process(fcn: Callable[..., Any], name: str) -> Callable[[], float]:
    ''' Wrap a user's time function so each value it returns is checked

    Each value it returns is checked to be a finite non-negative number.

    Parameters:
        fcn:  the user's function
        name: the argument name, used in error messages
    Returns:
        a function returning a time (callable)
    '''
    def call() -> float:
        ''' Call the user's function and check what it returns

        Returns:
            the time (float)
        '''
        value = fcn()
        if isinstance(value, (list, tuple)) and len(value) == 1:
            value = value[0]
        try:
            time = float(value)
        except (TypeError, ValueError):
            raise TypeError(f"'{name}' must return a number, "
                            f'not {value!r}') from None
        if not math.isfinite(time) or time < 0:
            raise ValueError(f"'{name}' must return finite non-negative "
                             f'times, not {time}')
        return time
    return call


################################################################################
def notation_of(fcn: Callable[..., Any], given: str | None) -> str:
    ''' The Kendall-style letter for a user's function

    R guesses it by reading the function's source; here it is the function's
    own `notation` attribute if it has one, else the type the user gave,
    else 'G' (general).

    Parameters:
        fcn:   the user's function
        given: the interarrivalType or serviceType argument, or None
    Returns:
        the letter (str)
    '''
    return getattr(fcn, 'notation', None) or given or 'G'


################################################################################
def resolve_interarrival(fcn:         Callable[..., Any] | None,
                         ptype:       str | None
                        ) -> tuple[Callable[[], float], str]:
    ''' The interarrival function to simulate with, and its notation

    Parameters:
        fcn:   the user's function, or None for the default of ptype
        ptype: 'M', 'G', 'D' or None
    Returns:
        a tuple of (1) the interarrival-time function and (2) the notation
        letter
    '''
    if fcn is None:
        ptype = ptype or 'M'
        base  = default_function(ptype, True)
        return base, ptype
    if not callable(fcn):
        raise TypeError("'interarrivalFcn' must be a function")
    return as_process(fcn, 'interarrivalFcn'), notation_of(fcn, ptype)


################################################################################
def resolve_service(fcn:         Callable[..., Any] | Sequence[Any] | None,
                    ptype:       str | None,
                    num_servers: int
                   ) -> list[tuple[Callable[[], float], str]]:
    ''' The service function of each server, each with its notation

    Parameters:
        fcn:         one function for all servers, a list of one per server,
                     or None for the default of ptype
        ptype:       'M', 'G', 'D' or None
        num_servers: the number of servers
    Returns:
        a list with one tuple per server: (service-time function, notation
        letter)
    '''
    message = (f"'serviceFcn' must be one function or a list of length "
               f'{num_servers} of functions')
    if fcn is None:
        ptype = ptype or 'M'
        base  = default_function(ptype, False, num_servers)
        return [(base, ptype)] * num_servers
    if callable(fcn):
        return [(as_process(fcn, 'serviceFcn'),
                 notation_of(fcn, ptype))] * num_servers
    if (not isinstance(fcn, (list, tuple)) or len(fcn) != num_servers
            or not all(callable(f) for f in fcn)):
        raise TypeError(message)
    return [(as_process(f, f'serviceFcn[{k}]'), notation_of(f, ptype))
            for k, f in enumerate(fcn)]
