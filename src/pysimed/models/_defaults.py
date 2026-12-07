''' Default and user-supplied interarrival and service functions for queues'''
from __future__ import annotations

import inspect
import math
import warnings
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple, cast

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
    from pysimed.utils._rcompat import r_str

    if ptype not in KNOWN_TYPES:
        warnings.warn(
            f"{'Interarrival' if is_arrival else 'Service'} time function "
            f"'{ptype}' has no defaults. Using default Markovian "
            f'assumptions.', stacklevel=4)
        ptype = 'M'

    stream = 0 if is_arrival else 1

    if ptype == 'M':
        rate = 1.0 if is_arrival else 10 / (9 * num_servers)
        return lambda: cast(float, vexp(1, rate=rate, stream=stream))

    # R pastes the G maximum and the D time into the function's source, so
    # they go through as.character (15 digits) and back: 1.8 * 13 is then
    # 23.4, not 23.400000000000002 (the M rate pastes only num_servers)
    if ptype == 'G':
        max_ = 2.0 if is_arrival else float(r_str(1.8 * num_servers))
        return lambda: cast(float,
                            vunif(1, min_=0.0, max_=max_, stream=stream))

    # ptype == 'D':
    fixed = 1.0 if is_arrival else float(r_str(9 / 10 * num_servers))

    return lambda: fixed

################################################################################
class SimState(NamedTuple):
    ''' The state of a queue simulation that a user's function may depend on

    Fields:
        time:           the current simulation time
        num_in_system:  number of customers in the system, including any in
                        service
        num_in_queue:   number of customers waiting, not including any in
                        service
        num_rejections: number of arrivals rejected so far because the system
                        was full
    '''
    time:           float
    num_in_system:  int
    num_in_queue:   int
    num_rejections: int


# the names (aliases) by which a user's function may ask for each quantity, as
# in R; each canonical name maps to the SimState field and to its spellings.
# R's camelCase spellings come first; the snake_case ones are allowed too
STATE_ALIASES: dict[str, tuple[str, tuple[str, ...]]] = {
    'time':          ('time',
                      ('time', 't')),
    'numInSystem':   ('num_in_system',
                      ('numInSystem', 'numInSys', 'numSys',
                       'num_in_system', 'num_in_sys', 'num_sys')),
    'numInQueue':    ('num_in_queue',
                      ('numInQueue', 'numQueue',
                       'num_in_queue', 'num_queue')),
    'numRejections': ('num_rejections',
                      ('numRejections', 'rejections', 'numRejects', 'rejects',
                       'num_rejections', 'num_rejects')),
}

# spelling -> (canonical name, SimState field), for every spelling above
_SPELLINGS: dict[str, tuple[str, str]] = {
    spelling: (canonical, field)
    for canonical, (field, spellings) in STATE_ALIASES.items()
    for spelling in spellings}
assert len(_SPELLINGS) == sum(len(v[1]) for v in STATE_ALIASES.values())


################################################################################
def make_state_fcn(fcn:      Callable[..., Any],
                   name:     str,
                   validate: bool = True
                  ) -> Callable[[SimState], float]:
    ''' Wrap a user's interarrival or service function so the simulation can
    call it with its current state

    The wrapper takes a SimState and calls the user's function with only the
    values the function has parameters for, matched by name (see
    STATE_ALIASES), in whatever order the function lists them. A function with
    no such parameters (including one with only *args or **kwargs) is called
    with no arguments. Each value the function returns is checked to be a
    finite non-negative number.

    Parameters:
        fcn:      the user's function
        name:     the argument name, used in error messages
        validate: if True, refuse a function that has a required parameter
                  (one without a default) that is not a recognized state name
    Returns:
        a function of a SimState returning a time (callable)
    '''
    try:
        params = list(inspect.signature(fcn).parameters.values())
    except (TypeError, ValueError):          # e.g., some builtins
        params = []

    # the recognized parameters: (parameter name, canonical name, field)
    matched: list[tuple[str, str, str]] = []
    unsupported: list[str] = []
    for param in params:
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        if param.name in _SPELLINGS \
                and param.kind is not param.POSITIONAL_ONLY:
            matched.append((param.name, *_SPELLINGS[param.name]))
        elif param.default is param.empty or param.name in _SPELLINGS:
            unsupported.append(param.name)   # required, or not by name

    # two spellings of the same quantity is ambiguous
    canonicals = [canonical for _, canonical, _ in matched]
    duplicated = [c for c in dict.fromkeys(canonicals)
                  if canonicals.count(c) > 1]
    if duplicated:
        said = '; '.join(
            ' and '.join(f"'{p}'" for p, c, _ in matched if c == dup)
            + f" refer to '{dup}'" for dup in duplicated)
        raise TypeError(f"'{name}' has more than one parameter for the same "
                        f'quantity: {said}.  Use only one.')

    # a required parameter that cannot be supplied would fail mid-simulation
    if validate and unsupported:
        allowed = '; '.join(
            canonical if len(spellings) == 1 else
            f"{canonical} (or "
            f"{', '.join(x for x in spellings if x != canonical)})"
            for canonical, (_, spellings) in STATE_ALIASES.items())
        bad = ', '.join(f"'{u}'" for u in unsupported)
        raise TypeError(f"'{name}' has unsupported parameter(s): {bad}.  "
                        f'Allowed: {allowed}.')

    def call(state: SimState) -> float:
        ''' Call the user's function with the state it asks for, and check
        what it returns

        Parameters:
            state: the current state of the simulation
        Returns:
            the time (float)
        '''
        value = fcn(**{param: getattr(state, field)
                       for param, _, field in matched})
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
                        ) -> tuple[Callable[[SimState], float], str]:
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
        return (lambda state: base()), ptype
    if not callable(fcn):
        raise TypeError("'interarrivalFcn' must be a function")
    return make_state_fcn(fcn, 'interarrivalFcn'), notation_of(fcn, ptype)


################################################################################
def resolve_service(fcn:         Callable[..., Any] | Sequence[Any] | None,
                    ptype:       str | None,
                    num_servers: int
                   ) -> list[tuple[Callable[[SimState], float], str]]:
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
        return [((lambda state: base()), ptype)] * num_servers
    if callable(fcn):
        return [(make_state_fcn(fcn, 'serviceFcn'),
                 notation_of(fcn, ptype))] * num_servers
    if (not isinstance(fcn, (list, tuple)) or len(fcn) != num_servers
            or not all(callable(f) for f in fcn)):
        raise TypeError(message)
    return [(make_state_fcn(f, f'serviceFcn[{k}]'), notation_of(f, ptype))
            for k, f in enumerate(fcn)]
