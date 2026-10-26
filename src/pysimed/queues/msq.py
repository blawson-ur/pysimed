''' msq: a next-event simulation of a multiple-server queue'''
from __future__ import annotations

import math
import sys
import warnings
from collections.abc import Callable, Sequence
from typing import Any

from pysimed._sentinels import CURRENT, _Current
from pysimed._validate import check_bool, check_int, check_real, is_num
from pysimed.queues._defaults import resolve_interarrival, resolve_service
from pysimed.queues._msq_core import SELECTIONS, MsqSimulation
from pysimed.variates._show import parse_show

MAX_SERVERS: int = 24          # R's limit: it has 25 streams, one for RAN


################################################################################
def _as_count(value:     Any,
              name:      str,
              min_:      int,
              allow_inf: bool = True
             ) -> float:
    ''' Validate a count: an integer-valued number, or infinity

    Parameters:
        value:     the value to check
        name:      the argument name, used in error messages
        min_:      the smallest allowed value
        allow_inf: whether infinity (no limit) is allowed
    Returns:
        the value as an int, or math.inf (int or float)
    '''
    if isinstance(value, bool) or not is_num(value):
        raise TypeError(f"'{name}' must be a number, not {value!r}")
    if math.isinf(value):
        if allow_inf and value > 0:
            return math.inf
        raise ValueError(f"'{name}' must be finite")
    if value != int(value):
        raise ValueError(f"'{name}' must be an integer value, not {value}")
    if value < min_:
        raise ValueError(f"'{name}' must be >= {min_}, not {value}")
    return int(value)


################################################################################
def _interactive() -> bool:
    ''' Report whether a person is likely watching (a terminal or notebook)

    Returns:
        True if a progress bar would be seen (bool)
    '''
    return sys.stderr.isatty() or 'ipykernel' in sys.modules


################################################################################
def _make_bar(max_time:       float,
              max_arrivals:   float,
              max_departures: float
             ) -> Any:
    ''' A progress bar measured in tenths of a percent of the limiting stat

    Like R, time is used if there is a time limit, else whichever of the
    numbers of arrivals and departures will be reached first.

    Parameters:
        max_time:       simulated time limit (or infinity)
        max_arrivals:   arrival limit (or infinity)
        max_departures: departure limit (or infinity)
    Returns:
        a tqdm progress bar
    '''
    from tqdm import tqdm
    if max_time < math.inf:
        desc = 'Time'
    elif max_arrivals < max_departures:
        desc = 'Arrivals'
    else:
        desc = 'Departures'
    return tqdm(total=1000, desc=desc, ncols=80,
                bar_format='{desc}: {percentage:3.0f}% |{bar}|')


################################################################################
def _print_summary(out: dict[str, Any]) -> None:
    ''' Print the run's summary statistics

    Parameters:
        out: the results of the simulation
    '''
    def each(values: Sequence[float]) -> str:
        ''' Format one value per server

        Parameters:
            values: a value for each server
        Returns:
            the values, 4 decimals each (str)
        '''
        return '  '.join(f'{v:.4f}' for v in values)

    print(f"customer arrivals:     {out['customerArrivals']}")
    print(f"customer departures:   {out['customerDepartures']}")
    print(f"simulation end time:   {out['simulationEndTime']:.4f}")
    print(f"average wait:          {out['avgWait']:.4f}")
    print(f"average sojourn:       {out['avgSojourn']:.4f}")
    print(f"average num in system: {out['avgNumInSystem']:.4f}")
    print(f"average num in queue:  {out['avgNumInQueue']:.4f}")
    print(f"utilization:           {each(out['utilization'])}")
    print(f"server share:          {each(out['serverShare'])}")


################################################################################
def msq(maxArrivals:           float = math.inf,
        seed:                  int | None | _Current = CURRENT,
        numServers:            int = 2,
        serverSelection:       str = 'LRU',
        interarrivalFcn:       Callable[..., float] | None = None,
        serviceFcn:            Callable[..., float] | Sequence[Any] | None
                               = None,
        interarrivalType:      str | None = None,
        serviceType:           str | None = None,
        maxTime:               float = math.inf,
        maxDepartures:         float = math.inf,
        maxInSystem:           float = math.inf,
        maxEventsPerSkyline:   int = 15,
        saveAllStats:          bool = False,
        saveInterarrivalTimes: bool = False,
        saveServiceTimes:      bool = False,
        saveWaitTimes:         bool = False,
        saveSojournTimes:      bool = False,
        saveNumInQueue:        bool = False,
        saveNumInSystem:       bool = False,
        saveServerStatus:      bool = False,
        showOutput:            bool = True,
        animate:               bool = False,
        showQueue:             bool | None = None,
        showSkyline:           int | None = None,
        showSkylineSystem:     bool | None = None,
        showSkylineQueue:      bool | None = None,
        showSkylineServer:     bool | None = None,
        showTitle:             bool = True,
        showProgress:          bool = True,
        plotQueueFcn:          Callable[..., Any] | None = None,
        plotSkylineFcn:        Callable[..., Any] | None = None,
        jobImage:              str | Sequence[str] | None = None,
        plotDelay:             float | None = None,
        axes:                  Sequence[Any] | None = None
       ) -> dict[str, Any]:
    ''' Multi-server queue simulation

    A next-event simulation of a single-queue multiple-server service node
    with first-in-first-out discipline and extensible arrival and service
    processes. By default it is an M/M/2 queue. The system starts empty with
    all servers idle, servers take no breaks, there is no feedback, and a
    server starts the next job as soon as it finishes one. The simulation
    stops at the first of maxTime, maxDepartures, or the clearing of the
    system after maxArrivals arrivals. At least one of these is required.

    The server for a job is chosen from the idle servers by serverSelection:
        'LRU' (least recently used): the server who has been idle longest
        'LFU' (least frequently used): the server with the least service so far
        'CYC' (cyclic): the first idle server after the most recently engaged
        'RAN' (random): a server chosen at random
        'ORD' (in order): the idle server with the lowest index

    Parameters:
        maxArrivals:           number of arrivals allowed into the system
        seed:                  CURRENT (default) to continue from the random
                               number generator's current state, None to seed
                               it from the system, or a positive integer seed
        numServers:            number of servers, from 1 to 24
        serverSelection:       how to choose among idle servers (see above)
        interarrivalFcn:       function giving interarrival times; with a
                               required argument it is passed the number now
                               in the system. Default: by interarrivalType
        serviceFcn:            function giving service times, or a list of
                               one function per server. Default: by
                               serviceType
        interarrivalType:      'M' (exponential, rate 1), 'G' (uniform on
                               (0, 2)) or 'D' (always 1), for the default
                               interarrival function; else the letter shown
                               for a given function (its `notation`
                               attribute if it has one, else 'G')
        serviceType:           'M' (exponential, rate 10 / (9 numServers)),
                               'G' (uniform on (0, 1.8 numServers)) or 'D'
                               (always 0.9 numServers), likewise
        maxTime:               simulated time at which to stop
        maxDepartures:         number of departures at which to stop
        maxInSystem:           most jobs the system holds (servers plus
                               queue); arrivals beyond that are rejected
        maxEventsPerSkyline:   events shown in the skyline plots
        saveAllStats:          save every statistic below
        saveInterarrivalTimes: save interarrivalTimes (and balked)
        saveServiceTimes:      save serviceTimes and serviceTimesPerServer
        saveWaitTimes:         save waitTimes
        saveSojournTimes:      save sojournTimes
        saveNumInQueue:        save numInQueueT and numInQueueN
        saveNumInSystem:       save numInSystemT and numInSystemN
        saveServerStatus:      save serverStatusT and serverStatusN
        showOutput:            print the summary statistics
        animate:               show an animation (not yet available)
        showQueue:             show the queue (animation)
        showSkyline:           skyline plots to show: 1 system, 2 queue,
                               4 server, summed (animation)
        showSkylineSystem:     show the number in system (animation)
        showSkylineQueue:      show the number in queue (animation)
        showSkylineServer:     show the server status (animation)
        showTitle:             show a title (animation)
        showProgress:          show a progress bar when run at a terminal
        plotQueueFcn:          function drawing the queue (animation)
        plotSkylineFcn:        function drawing the skyline (animation)
        jobImage:              image file(s) or URL(s) for jobs (animation)
        plotDelay:             seconds between animation steps, 0 to show only
                               the end, or -1 to step by key (animation)
        axes:                  Axes to draw the animation on (animation)
    Returns:
        a dict with customerArrivals, customerDepartures, simulationEndTime,
        avgWait, avgSojourn, avgNumInSystem, avgNumInQueue, utilization and
        serverShare (the last two lists with one value per server), entryTimes,
        and the series requested by the save arguments (dict)

    Examples:
        >>> out = msq(maxArrivals=100, seed=8675309, showOutput=False)
        >>> out['customerArrivals'], out['customerDepartures']
        (100, 100)
        >>> out = msq(maxTime=100, seed=8675309, numServers=3,
        ...           serverSelection='LFU', showOutput=False)
        >>> len(out['utilization'])
        3

        A queue driven by a trace of times, cycled as needed:

        >>> from itertools import cycle
        >>> arrive = [15, 47, 71, 111, 123, 152, 166, 226, 310, 320]
        >>> gaps = cycle([arrive[0]] + [b - a for a, b in
        ...                             zip(arrive, arrive[1:])])
        >>> work = cycle([43, 36, 34, 30, 38, 40, 31, 29, 36, 30])
        >>> out = msq(maxArrivals=10, interarrivalFcn=lambda: next(gaps),
        ...           serviceFcn=lambda: next(work), saveAllStats=True,
        ...           showOutput=False)
        >>> out['waitTimes']
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    '''
    # ----- check the arguments -----------------------------------------------
    if not isinstance(seed, _Current) and seed is not None:
        check_int(seed, 'seed', min=1)
    check_real(maxTime, 'maxTime', minex=0)
    numServers = int(_as_count(numServers, 'numServers', 1, allow_inf=False))
    if numServers > MAX_SERVERS:
        raise ValueError(f"'numServers' must be <= {MAX_SERVERS}")
    maxArrivals = _as_count(maxArrivals, 'maxArrivals', 1)
    maxDepartures = _as_count(maxDepartures, 'maxDepartures', 1)
    maxInSystem = _as_count(maxInSystem, 'maxInSystem', numServers)
    maxEventsPerSkyline = int(_as_count(maxEventsPerSkyline,
                                        'maxEventsPerSkyline', 1,
                                        allow_inf=False))
    if maxTime == maxArrivals == maxDepartures == math.inf:
        raise ValueError("at least one of 'maxTime', 'maxArrivals', or "
                         "'maxDepartures' must be < Inf")
    if not isinstance(serverSelection, str) \
            or serverSelection.upper() not in SELECTIONS:
        raise ValueError(f"'serverSelection' must be one of "
                         f"{', '.join(SELECTIONS)}")
    serverSelection = serverSelection.upper()
    save = dict(saveInterarrivalTimes=saveInterarrivalTimes,
                saveServiceTimes=saveServiceTimes,
                saveWaitTimes=saveWaitTimes,
                saveSojournTimes=saveSojournTimes,
                saveNumInQueue=saveNumInQueue,
                saveNumInSystem=saveNumInSystem,
                saveServerStatus=saveServerStatus)
    flags = dict(saveAllStats=saveAllStats, **save, showOutput=showOutput,
                 showTitle=showTitle, showProgress=showProgress,
                 animate=animate)
    for name, value in flags.items():
        check_bool(value, name)
    for name, value in dict(showQueue=showQueue,
                            showSkylineSystem=showSkylineSystem,
                            showSkylineQueue=showSkylineQueue,
                            showSkylineServer=showSkylineServer).items():
        if value is not None:
            check_bool(value, name)
    if showSkyline is not None:
        check_int(showSkyline, 'showSkyline', min=1, max=7)
    for name, value in (('plotQueueFcn', plotQueueFcn),
                        ('plotSkylineFcn', plotSkylineFcn)):
        if value is not None and not callable(value):
            raise TypeError(f"'{name}' must be a function")
    if jobImage is not None and not (
            isinstance(jobImage, str) or (isinstance(jobImage, (list, tuple))
            and all(isinstance(j, str) for j in jobImage))):
        raise TypeError("'jobImage' must be a local link or URL to an image "
                        '(or a list of such)')
    if saveAllStats:
        save = dict.fromkeys(save, True)

    # ----- decide what would be animated (as R does) -------------------------
    skyline = [bool(showSkylineSystem), bool(showSkylineQueue),
               bool(showSkylineServer)]
    if not animate and (showQueue is not None or showSkyline is not None
                        or any(skyline) or plotDelay is not None):
        animate = True
    if animate and not showQueue and not showSkyline and not any(skyline):
        warnings.warn('animate is TRUE but no show values given to indicate '
                      'plots; defaulting to showQueue = TRUE and '
                      'showSkyline = 7', stacklevel=2)
        showQueue, showSkyline = True, 7
    if animate and showQueue is None:
        showQueue = True
    skyline = parse_show(skyline, showSkyline)
    if animate:
        if plotDelay is None:
            plotDelay = -1
        if not is_num(plotDelay) or (plotDelay < 0 and plotDelay != -1):
            raise ValueError("'plotDelay' must be a numeric value (in secs) "
                             '>= 0 or -1 (interactive mode)')
        warnings.warn('the animation of msq is not yet available; running '
                      'the simulation without it', stacklevel=2)

    # ----- the processes -----------------------------------------------------
    interarrival, _ = resolve_interarrival(interarrivalFcn, interarrivalType)
    services, _ = resolve_service(serviceFcn, serviceType, numServers)

    # ----- run ---------------------------------------------------------------
    if not isinstance(seed, _Current):
        from pysimed.generators import set_seed
        set_seed(seed)
    sim = MsqSimulation(numServers, serverSelection, interarrival, services,
                        maxTime, maxArrivals, maxDepartures, maxInSystem)
    bar = None
    if showProgress and _interactive():
        bar = _make_bar(maxTime, maxArrivals, maxDepartures)
    shown = 0
    while not sim.done():
        sim.step()
        if bar is not None:
            now = int(1000 * sim.progress())
            if now > shown:
                bar.update(now - shown)
                shown = now
    if bar is not None:
        bar.update(1000 - shown)         # always finish at 100%
        bar.close()

    # ----- report ------------------------------------------------------------
    everything = sim.results()
    if showOutput:
        _print_summary(everything)
    wanted = ('customerArrivals', 'customerDepartures', 'simulationEndTime',
              'avgWait', 'avgSojourn', 'avgNumInSystem', 'avgNumInQueue',
              'utilization', 'serverShare', 'entryTimes')
    out = {key: everything[key] for key in wanted}
    if save['saveInterarrivalTimes']:
        out['interarrivalTimes'] = everything['interarrivalTimes']
        out['balked'] = everything['balked']
    if save['saveServiceTimes']:
        out['serviceTimes'] = everything['serviceTimes']
        out['serviceTimesPerServer'] = everything['serviceTimesPerServer']
    if save['saveWaitTimes']:
        out['waitTimes'] = everything['waitTimes']
    if save['saveSojournTimes']:
        out['sojournTimes'] = everything['sojournTimes']
    if save['saveNumInSystem']:
        out['numInSystemT'] = everything['numInSystemT']
        out['numInSystemN'] = everything['numInSystemN']
    if save['saveNumInQueue']:
        out['numInQueueT'] = everything['numInQueueT']
        out['numInQueueN'] = everything['numInQueueN']
    if save['saveServerStatus']:
        out['serverStatusT'] = everything['serverStatusT']
        out['serverStatusN'] = everything['serverStatusN']
    return out
