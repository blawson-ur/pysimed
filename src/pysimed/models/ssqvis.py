''' ssqvis: a visualization of the event-driven details of ssq'''
from __future__ import annotations

import math
from typing import Any

from pysimed.models._helpers import (DeferredBar, interactive,
                                     make_progress_bar)
from pysimed.models._ssqvis_sim import Process, VisSimulation
from pysimed.utils._error_checks import validate
from pysimed.utils._rcompat import r_round, r_signif, r_str
from pysimed.utils._sentinels import CURRENT_STATE, Seed
from pysimed.variates._show import parse_show


################################################################################
def ssqvis(maxArrivals:           float = math.inf,
           seed:                  Seed = CURRENT_STATE,
           interarrivalType:      str = 'M',
           serviceType:           str = 'M',
           maxTime:               float = math.inf,
           maxDepartures:         float = math.inf,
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
           showSkyline:           int | None = None,
           showSkylineQueue:      bool = True,
           showSkylineSystem:     bool = True,
           showSkylineServer:     bool = True,
           showTitle:             bool = True,
           showProgress:          bool = True,
           jobImage:              str | list[str] | None = None,
           plotDelay:             float = -1
          ) -> dict[str, Any]:
    ''' Single-Server Queue Simulation Visualization

    A modified ssq that illustrates the event-driven details: the event
    calendar, the inversion of a U(0,1) into each interarrival and service
    time, the simulation clock, the state of the queueing system, and the
    collection of statistics. It plots step by step, either interactively or
    in time-delayed automatic mode.

    The simulation is an M/M/1 queue (or with "G", uniform times) with the
    system initially empty and idle, a FIFO queue, no breaks for the server,
    no feedback, and immediate service. It stops at the first of three
    conditions: the number of customers departed (maxDepartures), the
    simulated time exceeding a prescribed ending time (maxTime), or the number
    of arrivals (maxArrivals), which lets the system clear out unless one of
    the others ends the simulation first. At least one is required.

    The event calendar, the inversion for the interarrival and service times,
    and an abbreviated timeline are animated in the top pane of the window. In
    this pane, blue corresponds to the arrival process, orange to the service
    process, and purple (orchid) to the U(0,1) used in inversion; yellow
    highlights recent updates. The state of the queueing system is animated in
    the middle pane: the server is red when idle, orange when a new customer
    has just entered service and its service time is being generated, and
    green when busy. Statistics are displayed in the bottom pane: the
    time-persistent statistics as "skyline functions" at the left, and the
    time-persistent and based-on-observation statistics in tables at the
    right, where yellow highlights recent updates.

    With plotDelay=-1 (the default) you step through the animation: ENTER,
    space, n or the right arrow for the next step; the left arrow or b for the
    previous one; j, then the number of an arrival and ENTER, to jump to that
    arrival; e to run to the end; q to quit, which ends the simulation where
    it is (the statistics are those of the run so far); and h for help. The
    same commands can be typed in the terminal, along with "job N", which
    prints the attributes of the Nth job. A positive plotDelay shows each step
    for that many seconds, and 0 shows only the final picture.

    Parameters:
        maxArrivals:           maximum number of customer arrivals allowed to
                               enter the system
        seed:                  initial seed to the random number generator
                               (CURRENT_STATE uses the current state of the
                               random number generator; None seeds using the
                               system clock)
        interarrivalType:      "M" -- exponential with rate 1; or "G" --
                               uniform(0, 2). (Custom functions are not
                               supported; nor, as in R, "D".)
        serviceType:           "M" -- exponential with rate 10/9; or "G" --
                               uniform(0, 1.8)
        maxTime:               maximum time to simulate
        maxDepartures:         maximum number of customer departures to
                               process
        maxEventsPerSkyline:   maximum number of events viewable at a time in
                               the skyline plot
        saveAllStats:          if True, returns all lists of statistics (see
                               below) collected by the simulation
        saveInterarrivalTimes: if True, returns a list of all interarrival
                               times generated
        saveServiceTimes:      if True, returns a list of the service times of
                               the completed jobs
        saveWaitTimes:         if True, returns a list of the wait times of
                               the completed jobs
        saveSojournTimes:      if True, returns a list of the sojourn times of
                               the completed jobs
        saveNumInQueue:        if True, returns a list of times and a list of
                               counts for whenever the number in the queue
                               changes
        saveNumInSystem:       if True, returns a list of times and a list of
                               counts for whenever the number in the system
                               changes
        saveServerStatus:      if True, returns a list of times and a list of
                               server status (0: idle, 1: busy) for whenever
                               the status changes
        showOutput:            if True, displays summary statistics upon
                               completion
        showSkyline:           if None (default), defers to each individual
                               showSkyline... parameter below; otherwise, an
                               integer from 1 to 7 using a chmod-like octal
                               component specification: use 4, 2, 1 for
                               system, queue, and server respectively,
                               summing to indicate the combination
        showSkylineQueue:      if True, includes the number in queue in the
                               skyline plot
        showSkylineSystem:     if True, includes the number in system in the
                               skyline plot
        showSkylineServer:     if True, includes the number in server in the
                               skyline plot
        showTitle:             if True, displays a title at the top of the
                               window
        showProgress:          if True, displays a progress bar on screen
                               while the simulation runs to the end (after
                               "e" or a jump, or with plotDelay=0)
        jobImage:              a list of URLs/local addresses of images to
                               use as jobs (not yet available: a warning is
                               given and it is ignored)
        plotDelay:             a positive numeric value indicating seconds
                               between steps. A value of -1 (the default)
                               enters "interactive" mode, where the animation
                               pauses for user input at each step. A value of
                               0 will display only the final plot.

    Returns:
        a dict containing numArrivals, numDepartures, simulationEndTime,
        avgWait, avgSojourn, avgNumInSystem, avgNumInQueue and utilization,
        as computed by the simulation. When requested via the "save..."
        parameters, the dict may also contain interarrivalTimes,
        serviceTimes, waitTimes, sojournTimes, numInSystemT, numInSystemN,
        numInQueueT, numInQueueN, serverStatusT and serverStatusN (see ssq).

    Examples:
        >>> # the final picture of a run with 4 arrivals
        >>> out = ssqvis(seed=1234, maxArrivals=4, showSkyline=7,
        ...              plotDelay=0, showOutput=False)
        >>> out['numArrivals'], out['numDepartures']
        (4, 4)
        >>> # to step through it: ssqvis(seed=1234, maxArrivals=4)
    '''
    # ----- check the arguments -----------------------------------------------
    if seed is not CURRENT_STATE:
        seed = validate(seed, 'seed', type_=int, min_=1, allow_none=True)
    max_time = validate(maxTime, 'maxTime', type_=float, min_exclusive=0,
                        allow_inf=True)
    max_arrivals = validate(maxArrivals, 'maxArrivals', type_=int,
                            min_=1, allow_inf=True)
    max_departures = validate(maxDepartures, 'maxDepartures', type_=int,
                              min_=1, allow_inf=True)
    max_events = validate(maxEventsPerSkyline, 'maxEventsPerSkyline',
                          type_=int, min_=1)
    if max_time == max_arrivals == max_departures == math.inf:
        raise ValueError("at least one of 'maxTime', 'maxArrivals', or "
                         "'maxDepartures' must be < Inf")
    for name, value in (('interarrivalType', interarrivalType),
                        ('serviceType', serviceType)):
        if value not in ('M', 'G'):
            raise ValueError(f"for animation purposes, {name} must be "
                             "either 'M' or 'G'")

    flags = dict(saveInterarrivalTimes=saveInterarrivalTimes,
                 saveServiceTimes=saveServiceTimes,
                 saveWaitTimes=saveWaitTimes,
                 saveSojournTimes=saveSojournTimes,
                 saveNumInQueue=saveNumInQueue,
                 saveNumInSystem=saveNumInSystem,
                 saveServerStatus=saveServerStatus)
    for flag_name, flag_value in flags.items():
        validate(flag_value, flag_name, type_=bool)
    for label, flag in (('saveAllStats', saveAllStats),
                        ('showOutput', showOutput),
                        ('showTitle', showTitle),
                        ('showSkylineSystem', showSkylineSystem),
                        ('showSkylineQueue', showSkylineQueue),
                        ('showSkylineServer', showSkylineServer)):
        validate(flag, label, type_=bool)
    validate(showProgress, 'showProgress', type_=bool)
    if saveAllStats:
        flags = dict.fromkeys(flags, True)
    validate(showSkyline, 'showSkyline', type_=int, min_=1, max_=7,
             allow_none=True)
    skyline = parse_show([showSkylineSystem, showSkylineQueue,
                          showSkylineServer], showSkyline)
    show_skyline = (skyline[0], skyline[1], skyline[2])
    if jobImage is not None:
        import warnings
        warnings.warn("'jobImage' is not yet available in pysimed; ignoring "
                      'it', stacklevel=2)
    plot_delay = plotDelay
    from pysimed.utils._error_checks import is_num
    if not is_num(plot_delay) or (plot_delay < 0 and plot_delay != -1):
        raise ValueError("'plotDelay' must be a numeric value (in secs) "
                         '>= 0 or -1 (interactive mode)')

    # ----- run ---------------------------------------------------------------
    if seed is not CURRENT_STATE:
        from pysimed.generators import set_seed
        set_seed(seed)                      # type: ignore[arg-type]

    def make_bar() -> Any:
        ''' A progress bar for this run'''
        return make_progress_bar(max_time, max_arrivals, max_departures)

    show_bar = showProgress and interactive()
    last_only = plot_delay == 0
    deferred = DeferredBar(make_bar) if show_bar and not last_only else None
    simulation = VisSimulation(
        Process(interarrivalType, True), Process(serviceType, False),
        max_time, max_arrivals, max_departures, max_events,
        make_bar() if show_bar and last_only else deferred,
        building=not last_only).run()

    from pysimed.models._ssqvis_animation import animate_ssqvis
    queue_title = _title(interarrivalType, serviceType, max_arrivals)
    results = animate_ssqvis(
        simulation, show_skyline=show_skyline, max_events=max_events,
        title=queue_title if showTitle else None, plot_delay=plot_delay,
        bar=deferred)

    # ----- report ------------------------------------------------------------
    if showOutput:
        print(f"numArrivals:       {results['numArrivals']}")
        print(f"numDepartures:     {results['numDepartures']}")
        print(f"simulationEndTime: {r_str(r_round(results['simulationEndTime'], 5))}")
        print(f"avgWait:           {r_str(r_signif(results['avgWait'], 5))}")
        print(f"avgSojourn:        {r_str(r_signif(results['avgSojourn'], 5))}")
        print(f"avgNumInSystem:    {r_str(r_signif(results['avgNumInSystem'], 5))}")
        print(f"avgNumInQueue:     {r_str(r_signif(results['avgNumInQueue'], 5))}")
        print(f"utilization:       {r_str(r_signif(results['utilization'], 5))}")

    wanted = ['numArrivals', 'numDepartures', 'simulationEndTime', 'avgWait',
              'avgSojourn', 'avgNumInSystem', 'avgNumInQueue', 'utilization']
    if flags['saveInterarrivalTimes']: wanted.append('interarrivalTimes')
    if flags['saveServiceTimes']:      wanted.append('serviceTimes')
    if flags['saveWaitTimes']:         wanted.append('waitTimes')
    if flags['saveSojournTimes']:      wanted.append('sojournTimes')
    if flags['saveNumInSystem']:       wanted += ['numInSystemT',
                                                  'numInSystemN']
    if flags['saveNumInQueue']:        wanted += ['numInQueueT',
                                                  'numInQueueN']
    if flags['saveServerStatus']:      wanted += ['serverStatusT',
                                                  'serverStatusN']
    return {key: results[key] for key in wanted}


################################################################################
def _title(arrival: str, service: str, max_arrivals: float) -> str:
    ''' The title over the window, e.g., "M / M / 1  (N = 25)"

    Parameters:
        arrival:      "M" or "G"
        service:      "M" or "G"
        max_arrivals: the number of arrivals (infinite for no limit)
    Returns:
        the title (str)
    '''
    from pysimed.models._queue_common import queue_title
    return queue_title(arrival, service, math.inf, max_arrivals)
