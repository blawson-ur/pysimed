''' Default and user-supplied interarrival and service functions for queues'''
from __future__ import annotations

import inspect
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
        a function of no arguments returning one time (callable)
    '''
    from pysimed.generators import vexp, vunif
    stream = 0 if is_arrival else 1
    if ptype not in KNOWN_TYPES:
        warnings.warn(
            f"{'Inter-arrival' if is_arrival else 'Service'} time function "
            f"'{ptype}' has no defaults. Using default Markovian "
            f'assumptions.', stacklevel=4)
        ptype = 'M'
    if ptype == 'M':
        rate = 1.0 if is_arrival else 10 / (9 * num_servers)
        return lambda: vexp(1, rate=rate, stream=stream)
    if ptype == 'G':
        high = 2.0 if is_arrival else 1.8 * num_servers
        return lambda: vunif(1, 0.0, high, stream=stream)
    fixed = 1.0 if is_arrival else 0.9 * num_servers
    return lambda: fixed


################################################################################
def as_process(fcn: Callable[..., Any], name: str) -> Callable[[int], float]:
    ''' Wrap a user's time function so it can be called as fcn(num_in_system)

    A function that takes no arguments, or whose first argument has a
    default, is called with none; a function with a required first argument
    is passed the number currently in the system, as in R. Each value it
    returns is checked to be a finite non-negative number.

    Parameters:
        fcn:  the user's function
        name: the argument name, used in error messages
    Returns:
        a function of the number in the system returning a time (callable)
    '''
    try:
        params = list(inspect.signature(fcn).parameters.values())
    except (TypeError, ValueError):
        params = []
    first = params[0] if params else None
    wants_n = first is not None and (
        first.kind is first.VAR_POSITIONAL
        or (first.kind in (first.POSITIONAL_ONLY, first.POSITIONAL_OR_KEYWORD)
            and first.default is first.empty))

    def call(num_in_system: int) -> float:
        ''' Call the user's function and check what it returns

        Parameters:
            num_in_system: the number of jobs currently in the system
        Returns:
            the time (float)
        '''
        value = fcn(num_in_system) if wants_n else fcn()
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
                        ) -> tuple[Callable[[int], float], str]:
    ''' The interarrival function to simulate with, and its notation

    Parameters:
        fcn:   the user's function, or None for the default of ptype
        ptype: 'M', 'G', 'D' or None
    Returns:
        the function of the number in the system, and its notation (tuple)
    '''
    if fcn is None:
        ptype = ptype or 'M'
        base = default_function(ptype, True)
        return (lambda n: base()), ptype
    if not callable(fcn):
        raise TypeError("'interarrivalFcn' must be a function")
    return as_process(fcn, 'interarrivalFcn'), notation_of(fcn, ptype)


################################################################################
def resolve_service(fcn:         Callable[..., Any] | Sequence[Any] | None,
                    ptype:       str | None,
                    num_servers: int
                   ) -> tuple[list[Callable[[int], float]], str]:
    ''' The service function of each server, and the notation

    Parameters:
        fcn:         one function for all servers, a list of one per server,
                     or None for the default of ptype
        ptype:       'M', 'G', 'D' or None
        num_servers: the number of servers
    Returns:
        the functions of the number in the system, one per server, and the
        notation (tuple)
    '''
    message = (f"'serviceFcn' must be one function or a list of length "
               f'{num_servers} of functions')
    if fcn is None:
        ptype = ptype or 'M'
        base = default_function(ptype, False, num_servers)
        return [(lambda n: base())] * num_servers, ptype
    if callable(fcn):
        return ([as_process(fcn, 'serviceFcn')] * num_servers,
                notation_of(fcn, ptype))
    if (not isinstance(fcn, (list, tuple)) or len(fcn) != num_servers
            or not all(callable(f) for f in fcn)):
        raise TypeError(message)
    return ([as_process(f, f'serviceFcn[{k}]') for k, f in enumerate(fcn)],
            notation_of(fcn[0], ptype))
