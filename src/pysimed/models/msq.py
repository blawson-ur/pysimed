''' msq: a next-event simulation of a multiple-server queue'''
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

from pysimed.utils._error_checks import validate
from pysimed.utils._sentinels import CURRENT_STATE, Seed
from pysimed.models._defaults import resolve_interarrival, resolve_service
from pysimed.models._helpers import check_animation
from pysimed.models._helpers import interactive as _interactive
from pysimed.models._helpers import make_progress_bar as _make_bar
from pysimed.models._msq_core import SELECTIONS, simulate

MAX_SERVERS: int = 24          # R's limit: it has 25 streams, one for RAN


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
        seed:                  Seed = CURRENT_STATE,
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
        seed:                  CURRENT_STATE (default) to continue from the
                               random number generator's current state, None
                               to seed it from the system, or a positive
                               integer seed
        numServers:            number of servers, from 1 to 24
        serverSelection:       how to choose among idle servers (see above)
        interarrivalFcn:       function giving interarrival times. Default:
                               by interarrivalType. It may have no
                               parameters or parameters named for the state
                               of the simulation (time, numInSystem,
                               numInQueue, numRejections); see ssq
        serviceFcn:            function giving service times (with the same
                               state-aware parameters), or a list of one
                               function per server. Default: by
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
    if seed is not CURRENT_STATE:
        seed = validate(seed, 'seed', type_=int, min_=1, allow_none=True)
    max_time        = validate(maxTime,             'maxTime',             type_=float, min_exclusive=0,  allow_inf=True)
    num_servers     = validate(numServers,          'numServers',          type_=int,   min_=1,           max_=MAX_SERVERS)
    max_arrivals    = validate(maxArrivals,         'maxArrivals',         type_=int,   min_=1,           allow_inf=True)
    max_departures  = validate(maxDepartures,       'maxDepartures',       type_=int,   min_=1,           allow_inf=True)
    max_in_system   = validate(maxInSystem,         'maxInSystem',         type_=int,   min_=num_servers, allow_inf=True)
    max_per_skyline = validate(maxEventsPerSkyline, 'maxEventsPerSkyline', type_=int,   min_=1)
    if max_time == max_arrivals == max_departures == math.inf:
        raise ValueError("at least one of 'maxTime', 'maxArrivals', or "
                         "'maxDepartures' must be < Inf")
    if not isinstance(serverSelection, str) \
            or serverSelection.upper() not in SELECTIONS:
        raise ValueError(f"'serverSelection' must be one of "
                         f"{', '.join(SELECTIONS)}")
    server_selection = serverSelection.upper()
    save_flags = dict(saveInterarrivalTimes=saveInterarrivalTimes,
                      saveServiceTimes=saveServiceTimes,
                      saveWaitTimes=saveWaitTimes,
                      saveSojournTimes=saveSojournTimes,
                      saveNumInQueue=saveNumInQueue,
                      saveNumInSystem=saveNumInSystem,
                      saveServerStatus=saveServerStatus)
    flags = dict(saveAllStats=saveAllStats, **save_flags,
                 showOutput=showOutput, showTitle=showTitle,
                 showProgress=showProgress, animate=animate)
    for name, value in flags.items():
        validate(value, name, type_=bool)
    for name, value in dict(showQueue=showQueue,
                            showSkylineSystem=showSkylineSystem,
                            showSkylineQueue=showSkylineQueue,
                            showSkylineServer=showSkylineServer).items():
        validate(value, name, type_=bool, allow_none=True)
    validate(showSkyline, 'showSkyline', type_=int, min_=1, max_=7,
             allow_none=True)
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
        save_flags = dict.fromkeys(save_flags, True)

    # ----- decide what would be animated (as R does) -------------------------
    check_animation('msq', animate, showQueue, showSkyline, showSkylineSystem,
                    showSkylineQueue, showSkylineServer, plotDelay)

    # ----- the processes -----------------------------------------------------
    interarrival, _ = resolve_interarrival(interarrivalFcn, interarrivalType)
    services = [fcn for fcn, _ in
                resolve_service(serviceFcn, serviceType, num_servers)]

    # ----- run ---------------------------------------------------------------
    if seed is not CURRENT_STATE:
        from pysimed.generators import set_seed
        set_seed(seed)
    bar = None
    if showProgress and _interactive():
        bar = _make_bar(max_time, max_arrivals, max_departures)
    everything = simulate(num_servers, server_selection, interarrival,
                          services, max_time, max_arrivals, max_departures,
                          max_in_system, bar)

    # ----- report ------------------------------------------------------------
    if showOutput:
        _print_summary(everything)
    wanted = ('customerArrivals', 'customerDepartures', 'simulationEndTime',
              'avgWait', 'avgSojourn', 'avgNumInSystem', 'avgNumInQueue',
              'utilization', 'serverShare', 'entryTimes')
    out = {key: everything[key] for key in wanted}
    if save_flags['saveInterarrivalTimes']:
        out['interarrivalTimes'] = everything['interarrivalTimes']
        out['balked'] = everything['balked']
    if save_flags['saveServiceTimes']:
        out['serviceTimes'] = everything['serviceTimes']
        out['serviceTimesPerServer'] = everything['serviceTimesPerServer']
    if save_flags['saveWaitTimes']:
        out['waitTimes'] = everything['waitTimes']
    if save_flags['saveSojournTimes']:
        out['sojournTimes'] = everything['sojournTimes']
    if save_flags['saveNumInSystem']:
        out['numInSystemT'] = everything['numInSystemT']
        out['numInSystemN'] = everything['numInSystemN']
    if save_flags['saveNumInQueue']:
        out['numInQueueT'] = everything['numInQueueT']
        out['numInQueueN'] = everything['numInQueueN']
    if save_flags['saveServerStatus']:
        out['serverStatusT'] = everything['serverStatusT']
        out['serverStatusN'] = everything['serverStatusN']
    return out
