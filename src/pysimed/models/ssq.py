''' ssq: a next-event simulation of a single-server queue'''
from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Generator
from typing import Any, cast

from pysimed.utils._error_checks import validate
from pysimed.utils._rcompat import r_round, r_signif, r_str
from pysimed.utils._sentinels import CURRENT_STATE, Seed
from pysimed.models._defaults import (SimState, resolve_interarrival,
                                      resolve_service)
from pysimed.models._enums import (ARRIVAL, SERVER, TIME, STATUS,
                                   OPEN, CLOSED, IDLE, BUSY,
                                   CalendarEnum, ArrivalStatus, ServerStatus)
from pysimed.models._helpers import (DeferredBar, interactive,
                                     resolve_animation)
from pysimed.models._ssq_frame import SsqFrame
from pysimed.models._helpers import make_progress_bar


################################################################################
def _get_next_event_type(calendar: dict[CalendarEnum,
                                        list[float|ArrivalStatus|ServerStatus]]
                        ) -> tuple[CalendarEnum, float]:
    ''' (private) function to return the type of minimum-time event in the
        two-entry queue calendar
    Parameters:
        calendar: dict of the form {ARRIVAL:[1.23,OPEN], SERVER:[1.39,BUSY]}
    Returns:
        the type of the minimum-time event, either ARRIVAL or SERVER (both
        members of CalendarEnum); an arrival wins a tie
    '''
    min_time = math.inf
    if calendar[ARRIVAL][STATUS] == OPEN \
            and cast(float, calendar[ARRIVAL][TIME]) < min_time:
        min_type = ARRIVAL; min_time = cast(float, calendar[ARRIVAL][TIME])
    if calendar[SERVER][STATUS] == BUSY \
            and cast(float, calendar[SERVER][TIME]) < min_time:
        min_type = SERVER;  min_time = cast(float, calendar[SERVER][TIME])
    return min_type, min_time


################################################################################
# type-hint note: Callable[[SimState], float]: one SimState arg, float return
################################################################################
def _simulate(ia_fcn:         Callable[[SimState], float],
              svc_fcn:        Callable[[SimState], float],
              max_time:       float,
              max_arrivals:   float,
              max_departures: float,
              max_in_system:  float,
              bar:            Any,
              frames:         str = 'none'
             ) -> Generator[SsqFrame, str | None, dict[str, Any]]:
    ''' the event loop of the single-server queue (a la R's ssq main method)

    This is a generator only so that an animation can pace the loop: when
    frames is 'all' it yields a snapshot (an SsqFrame) after each event, and
    the animation may send 'quit' back to end the simulation there, as R's
    "q" does. Otherwise it never yields, and _run just runs it to its end.

    Parameters:
        ia_fcn:         reference to function giving time between arrivals
        svc_fcn:        reference to function giving service time
        max_time:       simulated time at which to stop
        max_arrivals:   number of arrivals after which no more are allowed
        max_departures: number of departures at which to stop
        max_in_system:  maximum number of jobs the system holds; any arriving
                        job finding # in system equal to this will be rejected
        bar:            a previously-created progress bar, or None
        frames:         'none' to yield nothing, 'last' to yield only the
                        end-of-simulation snapshot, 'all' to yield one after
                        every event as well
    Returns:
        (the generator's return value) as a dict, the simulation statistics
    '''
    from pysimed.stats import meanTPS

    # the event calendar: a type, the time of the event, and a state
    #   arrivals: state 1 when arrivals are allowed, 0 when not
    #   server:   state 1 when busy (time is when service completes), else 0
    calendar: dict[CalendarEnum,
                   list[float | ArrivalStatus | ServerStatus]] = {
        ARRIVAL: [math.inf, OPEN],
        SERVER:  [math.inf, IDLE]
    }

    per_job_info: dict[str, list[float]] = {
        "interarrival_times" : [],   # list of all interarrival times
        "rejected"           : [],   # list (boolean) of rejections per arrival
        "start_times"        : [],   # start times of all jobs
        "wait_times"         : [],   # wait times of all jobs that started
        "service_times"      : [],   # service times of all jobs that started
        "sojourn_times"      : []    # sojourn times of all jobs that started
    }
    currently_in_system: deque[float] = deque()  # arr times of jobs now in sys

    t_current      = 0.0
    num_in_system  = 0
    num_arrivals   = 0
    num_departures = 0
    num_rejections = 0
    shown          = 0               # progress shown so far, out of 1000

    times: list[float]                = [0.0] # for time-persistent stats
    nums_in_system_series: list[int]  = [0]   # for time-persistent stats
    nums_in_queue_series: list[int]   = [0]   # for time-persistent stats
    server_status_values: list[int]   = [0]   # for time-persistent stats
    server_t: list[float]             = [0.0] # times of server status changes
    server_n: list[int]               = [0]   # and status (1 busy, 0 idle)

    # for the animation: the service time last drawn and the latest event, and
    # a snapshot of the system as of the latest event
    service_time = 0.0
    event_type: CalendarEnum | None = None
    accepted_jobs: list[int] = []     # arrival numbers of the accepted jobs
    scanned = 0                       # arrivals looked at for accepted_jobs
    stopped_at_max_time = False       # the loop ended before an event at max_time

    def take_snapshot(final: bool = False) -> SsqFrame:
        ''' Describe the system as it is now (a la R's plotCurrSSQ arguments)

        Parameters:
            final: True for the end-of-simulation snapshot
        Returns:
            the snapshot (SsqFrame)
        '''
        nonlocal scanned
        while scanned < num_arrivals:
            if not per_job_info["rejected"][scanned]:
                accepted_jobs.append(scanned + 1)
            scanned += 1
        # a run ended by max_time stops before the next event is processed,
        # so the final picture shows no job just leaving (comparing times
        # with the last snapshot failed when only the last was taken)
        unprocessed = final and stopped_at_max_time
        return SsqFrame(
            time           = t_current,
            curr_system    = tuple(accepted_jobs[num_departures:]),
            new_dropped    = num_arrivals if (
                event_type == ARRIVAL and not unprocessed
                and per_job_info["rejected"][-1]) else 0,
            new_served     = accepted_jobs[num_departures - 1] if (
                event_type == SERVER and not unprocessed) else 0,
            next_to_enter  = num_arrivals + 1,
            progress       = min(1.0, max(num_departures / max_departures,
                                          num_arrivals / max_arrivals,
                                          t_current / max_time)),
            num_rejections = num_rejections,
            service_time   = service_time,
            completion_time = cast(float, calendar[SERVER][TIME])
                if calendar[SERVER][STATUS] == BUSY else math.nan,
            num_arrivals   = num_arrivals,
            num_started    = len(per_job_info["start_times"]),
            num_departures = num_departures,
            n_times        = len(times),
            times          = times,
            nums_in_system = nums_in_system_series,
            per_job        = per_job_info,
            end_of_sim     = final)

    # initialize the calendar: set up the first arrival
    ia_time = ia_fcn(SimState(t_current, 0, 0, 0))
    arrival_time = t_current + ia_time
    calendar[ARRIVAL][TIME] = arrival_time

    per_job_info["interarrival_times"].append(ia_time)

    # main simulation loop
    while ((t_current < max_time) and \
           (num_departures < max_departures) and \
           (calendar[ARRIVAL][STATUS] == OPEN or num_in_system > 0)):

        # get the minimum-time event type: one of ARRIVAL or SERVER
        event_type, t_current = _get_next_event_type(calendar)

        # if ending criterion is max_time, don't go over; extend each of the
        # series to the end time (R leaves the number in system one short)
        if t_current > max_time:
            t_current = max_time
            times.append(t_current)
            nums_in_system_series.append(nums_in_system_series[-1])
            nums_in_queue_series.append(nums_in_queue_series[-1])
            server_status_values.append(server_status_values[-1])
            server_t.append(t_current)
            server_n.append(server_n[-1])
            stopped_at_max_time = True
            break

        if event_type == ARRIVAL:         # process an arrival to the system

            if num_in_system < max_in_system:
                currently_in_system.append(t_current)

                num_arrivals  += 1
                num_in_system += 1
                per_job_info["rejected"].append(False)
            else:
                # process a rejection
                num_arrivals += 1
                num_rejections += 1
                per_job_info["rejected"].append(True)

            # generate the next arrival; as in R, this is done before any
            # service time is generated below, so the draws occur in the same
            # order as in R's ssq (this matters when the two functions share
            # a single random number generator or other state)
            sim_state = SimState(t_current, num_in_system,
                                 max(0, num_in_system - 1), num_rejections)
            ia_time = ia_fcn(sim_state)
            arrival_time = t_current + ia_time

            if arrival_time >= max_time or num_arrivals == max_arrivals:
                # shut down the arrival process
                calendar[ARRIVAL][STATUS] = CLOSED
            else:
                # schedule the next arrival
                calendar[ARRIVAL][TIME] = arrival_time
                per_job_info["interarrival_times"].append(ia_time)

            # an arrival that finds the server idle (and so was not rejected)
            # immediately begins service
            if calendar[SERVER][STATUS] == IDLE:
                assert(num_in_system == 1)
                service_time = svc_fcn(sim_state)
                completion_of_service = t_current + service_time
                calendar[SERVER][TIME]   = completion_of_service
                calendar[SERVER][STATUS] = BUSY

                server_t.append(t_current)
                server_n.append(1)

                wait_time = 0.0
                per_job_info["start_times"].append(t_current)
                per_job_info["service_times"].append(service_time)
                per_job_info["wait_times"].append(wait_time)
                per_job_info["sojourn_times"].append(wait_time + service_time)

        else:
            # process a completion of service
            assert(event_type == SERVER)

            num_departures += 1
            num_in_system  -= 1

            # remove departing customer from deque
            currently_in_system.popleft()

            if num_in_system > 0:
                # waiting customer in queue, so schedule next comp of service
                assert(calendar[SERVER][STATUS] == BUSY)
                sim_state = SimState(t_current, num_in_system,
                                     max(0, num_in_system - 1), num_rejections)
                service_time = svc_fcn(sim_state)
                completion_of_service = t_current + service_time
                calendar[SERVER][TIME] = completion_of_service

                wait_time = t_current - currently_in_system[0]
                per_job_info["start_times"].append(t_current)
                per_job_info["service_times"].append(service_time)
                per_job_info["wait_times"].append(wait_time)
                per_job_info["sojourn_times"].append(wait_time + service_time)

                # R records every job start, even when the server stays busy
                server_t.append(t_current)
                server_n.append(1)
            else:
                # nothing else in the queue, so server goes idle
                calendar[SERVER][STATUS] = IDLE

                server_t.append(t_current)
                server_n.append(0)

        # update time-persistent stats
        times.append(t_current)
        nums_in_system_series.append(num_in_system)
        nums_in_queue_series.append(max(0, num_in_system - 1))
        server_status_values.append(1 if calendar[SERVER][STATUS] == BUSY else 0)

        # animation: hand the driver a snapshot; it may ask us to stop here
        if frames == 'all':
            if (yield take_snapshot()) == 'quit':
                break

        # update the progress bar: by time if there is a limit on it, else by
        # the arrivals or departures, whichever limit is nearer
        if bar is not None:
            if max_time < math.inf:
                fraction = t_current / max_time
            elif max_arrivals < max_departures:
                fraction = num_arrivals / max_arrivals
            else:
                fraction = num_departures / max_departures
            now = int(1000 * min(1.0, fraction))
            if now > shown:
                bar.update(now - shown)
                shown = now

    # animation: the end-of-simulation picture
    if frames != 'none':
        yield take_snapshot(final=True)

    # final bar advancement
    if bar is not None:
        bar.update(1000 - shown)
        bar.close()

    # if there is a job still in service at the end of the simulation, it will
    # have received a start time, a wait time and a service time, but we should
    # not include any of them (nor its sojourn time), as the job has not
    # actually completed service
    if num_departures != len(per_job_info["sojourn_times"]):
        assert(num_departures == len(per_job_info["sojourn_times"]) - 1)
        for key in ("start_times", "wait_times",
                    "service_times", "sojourn_times"):
            per_job_info[key].pop()  # just pop (and discard) the rightmost

    # a scheduled arrival that never happened (the run ended first) is not a job
    per_job_info["interarrival_times"] = per_job_info["interarrival_times"][:num_arrivals]

    mean = lambda values : sum(values) / len(values) if values else math.nan

    return {
        'numArrivals':        num_arrivals,
        'numDepartures':      num_departures,
        'numRejections':      num_rejections,
        'simulationEndTime':  min(t_current, max_time),
        'avgWait':            mean(per_job_info["wait_times"]),
        'avgSojourn':         mean(per_job_info["sojourn_times"]),
        'avgNumInSystem':     meanTPS(times, nums_in_system_series),
        'avgNumInQueue':      meanTPS(times, nums_in_queue_series),
        'utilization':        meanTPS(times, server_status_values),
        'interarrivalTimes':  per_job_info["interarrival_times"],
        'rejected':           per_job_info["rejected"],
        'startTimes':         per_job_info["start_times"],
        'serviceTimes':       per_job_info["service_times"],
        'waitTimes':          per_job_info["wait_times"],
        'sojournTimes':       per_job_info["sojourn_times"],
        'numInSystemT':       times,
        'numInSystemN':       nums_in_system_series,
        'numInQueueT':        times,
        'numInQueueN':        nums_in_queue_series,
        'serverStatusT':      server_t,
        'serverStatusN':      server_n,
    }


################################################################################
def _run(simulation: Generator[SsqFrame, str | None, dict[str, Any]]
        ) -> dict[str, Any]:
    ''' (private) run a simulation (which yields nothing when not animating)
    to its end

    Parameters:
        simulation: the generator returned by _simulate
    Returns:
        the simulation statistics (dict)
    '''
    try:
        while True:
            next(simulation)
    except StopIteration as done:
        return done.value                     # type: ignore[no-any-return]


################################################################################
def ssq(maxArrivals:           float = math.inf,
        seed:                  Seed = CURRENT_STATE,
        interarrivalFcn:       Callable[..., float] | None = None,
        serviceFcn:            Callable[..., float] | None = None,
        interarrivalType:      str | None = None,
        serviceType:           str | None = None,
        maxTime:               float = math.inf,
        maxDepartures:         float = math.inf,
        maxInSystem:           float = math.inf,
        maxEventsPerSkyline:   int = 15,
        saveAllStats:          bool = False,
        saveInterarrivalTimes: bool = False,
        saveRejected:          bool = False,
        saveStartTimes:        bool = False,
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
        jobImage:              str | list[str] | None = None,
        plotDelay:             float | None = None
       ) -> dict[str, Any]:
    ''' Single-Server Queue Simulation

    A next-event simulation of a single-server queue, with extensible arrival
    and service processes. By default it is an M/M/1 queue: a single FIFO
    queue and one server, with exponentially distributed interarrival and
    service times.

    The system starts empty and idle, the server takes no breaks, there is no
    feedback (once a customer is served, the customer departs), and the server
    starts the next job as soon as it finishes one. The simulation stops at
    the first of three conditions: the number of customers departed
    (maxDepartures), the simulated time exceeding a prescribed ending time
    (maxTime), or the number of arrivals (maxArrivals), which lets the system
    clear out unless one of the other conditions ends the simulation first.
    At least one of the three is required.

    The simulation can be animated: with animate=True (or any of the
    showQueue, showSkyline... or plotDelay arguments), a picture of the queue
    and a skyline plot of the number in the system, in the queue and in the
    server are drawn after each event. With plotDelay=-1 (the default for an
    animation) you step through the events: ENTER, space, n or the right arrow
    for the next event; the left arrow or b for the previous one; j, then the
    number of an arrival and ENTER, to jump to that arrival; e to run to the
    end; q to quit, which ends the simulation where it is (the statistics are
    those of the run so far); and h for help. The same commands can be typed in
    the terminal, along with "job N", which prints the attributes of the Nth
    job. A positive plotDelay shows each event for that many seconds, and 0
    shows only the final picture.

    Parameters:
        maxArrivals:           maximum number of customer arrivals allowed to
                               enter the system
        seed:                  initial seed to the random number generator
                               (CURRENT_STATE uses the current state of the
                               random number generator; None seeds using the
                               system clock); see Details below
        interarrivalFcn:       function for generating interarrival times for
                               the queue simulation. The default value (None)
                               results in use of a default interarrival
                               function based on interarrivalType. The
                               function may have no parameters or, to depend
                               on the state of the simulation, parameters such
                               as time or numInSystem; see the section on
                               state-aware functions below. See the examples.
        serviceFcn:            function for generating service times for the
                               queue simulation. The default value (None)
                               results in use of a default service function
                               based on serviceType. The function may have no
                               parameters or, to depend on the state of the
                               simulation, parameters such as time or
                               numInSystem; see the section on state-aware
                               functions below. See the examples.
        interarrivalType:      string representation of the desired
                               interarrival process. Options are "M" --
                               exponential with rate 1; "G" -- uniform(0, 2),
                               having mean 1; and "D" -- deterministic with
                               constant value 1. Default (None) is "M".
        serviceType:           string representation of the desired service
                               process. Options are "M" -- exponential with
                               rate 10/9; "G" -- uniform(0, 1.8), having mean
                               9/10; and "D" -- deterministic with constant
                               value 9/10. Default (None) is "M".
        maxTime:               maximum time to simulate
        maxDepartures:         maximum number of customer departures to
                               process
        maxInSystem:           maximum number of customers that the system can
                               hold (server plus queue). Infinite by default.
                               Arrivals rejected because the system is full
                               still count toward maxArrivals.
        maxEventsPerSkyline:   maximum number of events viewable at a time in
                               the skyline plot. A large value for this
                               parameter may result in plotting delays. This
                               parameter does not impact the final plotting,
                               which will show all end-of-simulation results.
        saveAllStats:          if True, returns all lists of statistics (see
                               below) collected by the simulation
        saveInterarrivalTimes: if True, returns a list of all interarrival
                               times generated
        saveRejected:          if True, returns a list of booleans (one entry
                               per arrival) indicating which arrivals were
                               rejected because the system was full (see
                               maxInSystem)
        saveStartTimes:        if True, returns a list of the times at which
                               each completed job began service
        saveServiceTimes:      if True, returns a list of the service times of
                               the completed jobs
        saveWaitTimes:         if True, returns a list of the wait times (in
                               the queue) of the completed jobs
        saveSojournTimes:      if True, returns a list of the sojourn times
                               (time spent in the system) of the completed
                               jobs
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
        animate:               if False, no animation plots will be shown
        showQueue:             if True, displays a visualization of the queue
        showSkyline:           if None (default), defers to each individual
                               showSkyline... parameter below; otherwise,
                               supersedes the individual showSkyline...
                               parameter values. An integer from 1 to 7 using
                               a chmod-like octal component specification:
                               use 4, 2, 1 for system, queue, and server
                               respectively, summing to indicate the desired
                               combination (e.g., 7 for all; R's help says
                               1, 2, 4, but its code, like this one, reads 4
                               as the system)
        showSkylineSystem:     if True, includes the number in system as part
                               of the skyline plot. The value for showSkyline
                               supersedes this parameter's value.
        showSkylineQueue:      if True, includes the number in queue as part
                               of the skyline plot. The value for showSkyline
                               supersedes this parameter's value.
        showSkylineServer:     if True, includes the number in server as part
                               of the skyline plot. The value for showSkyline
                               supersedes this parameter's value.
        showTitle:             if True, displays a title at the top of each
                               plot
        showProgress:          if True, displays a progress bar on screen
                               during execution (when animating, only once
                               the run goes to the end, e.g., after "e")
        jobImage:              a list of URLs/local addresses of images to
                               use as jobs (not yet available: a warning is
                               given and it is ignored)
        plotDelay:             a positive numeric value indicating seconds
                               between plots. A value of -1 enters
                               "interactive" mode, where the state will pause
                               for user input at each step. A value of 0 will
                               display only the final end-of-simulation plot.

    Returns:
        a dict containing:
            numArrivals:       the number of arrivals to the system
            numDepartures:     the number of customers processed
            numRejections:     the number of arrivals rejected because the
                               system was full (always 0 when maxInSystem is
                               infinite)
            simulationEndTime: the ending time of the simulation
            avgWait:           average wait time in the queue
            avgSojourn:        average time in the system
            avgNumInSystem:    average number in the system
            avgNumInQueue:     average number in the queue
            utilization:       server utilization
        as computed by the simulation. When requested via the "save..."
        parameters, the dict may also contain:
            interarrivalTimes: a list of interarrival times
            rejected:          a list of booleans, one per arrival
            startTimes:        a list of start times
            waitTimes:         a list of wait times
            serviceTimes:      a list of service times
            sojournTimes:      a list of sojourn times
            numInSystemT, numInSystemN:   two lists (time and count) noting
                               changes to the number in the system
            numInQueueT, numInQueueN:     two lists (time and count) noting
                               changes to the number in the queue
            serverStatusT, serverStatusN: two lists (time and status) noting
                               changes to the server status

    Details:
        The seed parameter can take one of three valid argument types:
          * CURRENT_STATE (default), which will use the current state of the
            random number generator without explicitly setting a new seed
            (see the examples);
          * a positive integer, which will be used as the initial seed in an
            explicit call to set_seed; or
          * None, which will be passed in an explicit call to set_seed,
            thereby setting the initial seed using the system clock.

        The lists returned by ssq are indexed in one of two ways, and the two
        have the same length only when no arrivals are rejected and every
        accepted job has completed service.
          * Per arrival (one entry for every arrival, including rejected
            arrivals and jobs that have not completed service, and therefore
            of length numArrivals): interarrivalTimes and rejected.
          * Per completed job (rejected arrivals and jobs that have not
            completed service by the end of the simulation are omitted, and
            entries appear in order of acceptance, which, because the queue
            is FIFO, is also the order in which jobs departed): startTimes,
            waitTimes, serviceTimes and sojournTimes. These lists all have the
            same length, numDepartures.
        Consequently, the ith entry of waitTimes (for example) describes the
        ith accepted job, not necessarily the ith arrival. If rejected has
        been saved, the (0-based) arrival numbers of the jobs corresponding to
        waitTimes are the first len(waitTimes) indexes i for which
        rejected[i] is False; see the examples.

        If the simulation ends (e.g., via maxTime or maxDepartures) while jobs
        remain in the system, i.e., one job in service and possibly others
        waiting in the queue, those jobs have not completed service. They are
        not included in the lists startTimes, waitTimes, serviceTimes and
        sojournTimes, nor in the averages avgWait and avgSojourn, all of which
        are computed over only the jobs that completed service. Such jobs are,
        however, counted in numArrivals and appear in interarrivalTimes and
        rejected; and the time-averaged statistics (avgNumInSystem,
        avgNumInQueue and utilization) and the corresponding lists reflect the
        state of the system over the entire simulated time, including the
        time spent by these jobs. If no job has completed service, the
        per-job lists are empty and avgWait and avgSojourn are NaN. When the
        simulation ends because all arrivals have been processed and the
        system has emptied (e.g., via maxArrivals alone), every accepted job
        has completed service.

        State-aware interarrival and service functions: a user-supplied
        interarrivalFcn or serviceFcn may have no parameters (e.g.,
        lambda: vexp(1, rate=2, stream=0)) or may have one or more parameters
        whose names correspond to the current state of the simulation. ssq
        matches parameters by recognized name (see below) and supplies the
        current value of each, so a function need include only those
        parameters it needs/uses, in any order. The recognized names (aliases
        are equivalent) are
          * time (or t): the current simulation time;
          * numInSystem (or numInSys, numSys): the number of customers in the
            system, including a customer in service;
          * numInQueue (or numQueue): the number of customers waiting in the
            queue, not including a customer in service; and
          * numRejections (or rejections, numRejects, rejects): the number of
            arrivals rejected so far because the system was full.
        In pysimed the snake_case spellings (num_in_system, num_in_sys,
        num_sys, num_in_queue, num_queue, num_rejections, num_rejects) are
        also recognized. Any other parameter must have a default value, and
        is not supplied by ssq. It is an error (a TypeError) for a function to
        have a parameter with no default value that is not one of the
        recognized names, or to have two parameters that refer to the same
        quantity (e.g., t and time). Parameter names are case sensitive.

        The values supplied to each parameter are the values updated after the
        triggering event has been processed:
          * interarrivalFcn is called once at time 0 (to initiate the
            simulation calendar) and again each time an arrival is processed,
            to generate the interarrival time corresponding to the next
            arrival. Here time is the time of the arrival just processed;
            numInSystem includes that arrival unless it was rejected; and
            numRejections includes that arrival if it was rejected.
          * serviceFcn is called when a customer begins service, so time is
            the time service begins, numInSystem includes the customer
            beginning service, and numInQueue reflects the corresponding
            update of one fewer queued customer.
        Because the interarrival time is generated at the time of the previous
        arrival, an arrival rate that varies with time will exhibit an inertia
        delay due to the new rate not taking effect until the draw of the next
        interarrival; the effect would be most noticeable after an abrupt
        change in rate.

    Examples:
        >>> out = ssq(maxArrivals=100, seed=54321, showOutput=False)
        >>> out['numArrivals'], out['numDepartures']
        (100, 100)
        >>> out = ssq(maxDepartures=100, seed=54321, showOutput=False)
        >>> out['numDepartures']
        100
        >>> out = ssq(maxTime=100, seed=54321, showOutput=False)
        >>> out['simulationEndTime']
        100.0

        Use of seed = CURRENT_STATE (the default) to rely on the current state
        of the generator:

        >>> from pysimed import set_seed
        >>> out1 = ssq(200, 8675309, showOutput=False, saveAllStats=True)
        >>> out2 = ssq(300, showOutput=False, saveAllStats=True)
        >>> set_seed(8675309)
        >>> out3 = ssq(200, showOutput=False, saveAllStats=True)
        >>> out4 = ssq(300, showOutput=False, saveAllStats=True)
        >>> sum(a != b for a, b in zip(out1['sojournTimes'],
        ...                            out3['sojournTimes']))  # should be 0
        0
        >>> sum(a != b for a, b in zip(out2['sojournTimes'],
        ...                            out4['sojournTimes']))  # should be 0
        0

        Indexing of the returned lists when arrivals are rejected (finite
        capacity): interarrivalTimes and rejected have one entry per arrival,
        whereas waitTimes, serviceTimes, etc. have one entry per completed
        job. Jobs still in the system when the simulation ends (here, via
        maxTime) are not included in the latter.

        >>> out = ssq(maxTime=20, seed=1234, maxInSystem=2,
        ...           saveAllStats=True, showOutput=False)
        >>> out['numArrivals'], out['numRejections'], out['numDepartures']
        (15, 3, 11)
        >>> len(out['interarrivalTimes'])      # one per arrival
        15
        >>> len(out['waitTimes'])              # one per completed job
        11
        >>> arrival_num = [i for i, rej in enumerate(out['rejected'])
        ...                if not rej][:len(out['waitTimes'])]
        >>> arrival_num[:5]
        [0, 1, 2, 3, 4]
        >>> [round(w, 4) for w in out['waitTimes'][:3]]
        [0.0, 0.4662, 0.0]
        >>> (sum(out['sojournTimes']) / len(out['sojournTimes'])
        ...  == out['avgSojourn'])
        True

        Your own interarrival and service functions:

        >>> from pysimed import meanTPS, vexp
        >>> my_arr_fcn = lambda: vexp(1, rate=1/4, stream=0)    # mean is 4
        >>> my_svc_fcn = lambda: vexp(1, rate=1/3.3, stream=1)  # mean is 3.3
        >>> out = ssq(maxArrivals=100, seed=54321, interarrivalFcn=my_arr_fcn,
        ...           serviceFcn=my_svc_fcn, saveAllStats=True,
        ...           showOutput=False)
        >>> times = out['interarrivalTimes']
        >>> round(sum(times) / len(times), 4)
        3.9694
        >>> times = out['serviceTimes']
        >>> round(sum(times) / len(times), 4)
        3.2111
        >>> round(meanTPS(out['numInQueueT'], out['numInQueueN']), 4)
        0.9339
        >>> round(meanTPS(out['serverStatusT'], out['serverStatusN']), 4)
        0.7993

        State-aware service functions: parameters are matched by name and
        supplied with the current state of the simulation. In the first
        example, the service rate changes at time 500; in the second, the
        service rate changes when the queue length surpasses a threshold.

        >>> def svc_by_time(time):
        ...     rate = 1.25 if time < 500 else 1.5
        ...     return vexp(1, rate=rate, stream=1)
        >>> out = ssq(maxTime=1000, seed=54321, serviceFcn=svc_by_time,
        ...           saveStartTimes=True, saveServiceTimes=True,
        ...           showOutput=False)
        >>> early = [v for t, v in zip(out['startTimes'], out['serviceTimes'])
        ...          if t < 500]
        >>> late = [v for t, v in zip(out['startTimes'], out['serviceTimes'])
        ...         if t >= 500]
        >>> round(sum(early) / len(early), 4)    # near 1/1.25
        0.7865
        >>> round(sum(late) / len(late), 4)      # near 1/1.5
        0.7059

        >>> def svc_by_queue_length(numInQueue):
        ...     rate = 2 if numInQueue > 5 else 10 / 9
        ...     return vexp(1, rate=rate, stream=1)
        >>> out1 = ssq(maxArrivals=500, seed=54321, saveWaitTimes=True,
        ...            showOutput=False)
        >>> out2 = ssq(maxArrivals=500, seed=54321, saveWaitTimes=True,
        ...            serviceFcn=svc_by_queue_length, showOutput=False)
        >>> round(sum(out1['waitTimes']) / len(out1['waitTimes']), 4)
        3.5209
        >>> round(sum(out2['waitTimes']) / len(out2['waitTimes']), 4)
        2.2484

        Trace data for the arrival and service times; ssq will need one more
        interarrival (arrival) time than jobs processed, so the trace ends
        with a very large arrival time, and cycle recycles the service times
        if more are needed:

        >>> from itertools import cycle
        >>> arrival_times = [15, 47, 71, 111, 123, 152, 232, 245, 99999]
        >>> gaps = cycle([arrival_times[0]]
        ...              + [b - a for a, b in zip(arrival_times,
        ...                                       arrival_times[1:])])
        >>> work = cycle([43, 36, 34, 30, 38, 30, 31, 29])
        >>> out = ssq(maxArrivals=8, interarrivalFcn=lambda: next(gaps),
        ...           serviceFcn=lambda: next(work), saveAllStats=True,
        ...           showOutput=False)
        >>> out['interarrivalTimes']
        [15.0, 32.0, 24.0, 40.0, 12.0, 29.0, 80.0, 13.0]
        >>> out['waitTimes']
        [0.0, 11.0, 23.0, 17.0, 35.0, 44.0, 0.0, 18.0]
    '''
    # ----- check the arguments -----------------------------------------------
    if seed is not CURRENT_STATE:
        seed = validate(seed, 'seed', type_=int, min_=1, allow_none=True)

    max_time       = validate(maxTime,       'maxTime',       type_=float, min_exclusive=0, allow_inf=True)
    max_arrivals   = validate(maxArrivals,   'maxArrivals',   type_=int,   min_=1,          allow_inf=True)
    max_departures = validate(maxDepartures, 'maxDepartures', type_=int,   min_=1,          allow_inf=True)
    max_in_system  = validate(maxInSystem,   'maxInSystem',   type_=int,   min_=1,          allow_inf=True)

    if max_time == max_arrivals == max_departures == math.inf:
        raise ValueError("at least one of 'maxTime', 'maxArrivals', or 'maxDepartures' must be < Inf")

    # dump the user's save* arguments into a dict for later use
    user_save_flags = dict(saveInterarrivalTimes = saveInterarrivalTimes,
                           saveRejected          = saveRejected,
                           saveStartTimes        = saveStartTimes,
                           saveServiceTimes      = saveServiceTimes,
                           saveWaitTimes         = saveWaitTimes,
                           saveSojournTimes      = saveSojournTimes,
                           saveNumInQueue        = saveNumInQueue,
                           saveNumInSystem       = saveNumInSystem,
                           saveServerStatus      = saveServerStatus)

    # validate all of those flags, plus the other bool-type
    for name, value in user_save_flags.items():
        validate(value, name, type_=bool)
    validate(saveAllStats, "saveAllStats", type_=bool)
    validate(showOutput,   "showOutput",   type_=bool)
    validate(showProgress, "showProgress", type_=bool)

    # if user turns on saveAllStats, set all to true ignoring other arguments
    save_flags = user_save_flags
    if saveAllStats: save_flags = dict.fromkeys(user_save_flags, True)

    # set up interarrival and service processes
    if interarrivalFcn is not None and not callable(interarrivalFcn):
        raise TypeError("'interarrivalFcn' must be a callable function")
    if serviceFcn is not None and not callable(serviceFcn):
        raise TypeError("'serviceFcn' must be a callable function")
    
    # the resolve* functions return a tuple of the function and its notation
    # (M,G,D), the latter for animation display;  note that resolve_service is
    # also used by msq
    ia_fcn, ia_notation  = resolve_interarrival(interarrivalFcn, interarrivalType)
    svc_fcn,svc_notation = resolve_service(serviceFcn, serviceType, num_servers=1)[0]

    # the animation arguments, as R resolves them
    anim = resolve_animation(animate, showQueue, showSkyline,
                             showSkylineSystem, showSkylineQueue,
                             showSkylineServer, plotDelay, showTitle,
                             jobImage)
    max_events = validate(maxEventsPerSkyline, 'maxEventsPerSkyline',
                          type_=int, min_=1)

    # -------------------------------------------------------------------------
    # set the seed (if appropriate) and then run the simulation loop
    if seed is not CURRENT_STATE:
        from pysimed.generators import set_seed
        set_seed(cast('int | None', seed))

    def make_bar() -> Any:
        ''' A progress bar for this run'''
        return make_progress_bar(max_time, max_arrivals, max_departures)

    show_bar = showProgress and interactive()
    if anim.animate:
        from pysimed.models._queue_common import queue_title
        from pysimed.models._ssq_animation import animate_ssq
        last_only = anim.plot_delay == 0      # then R shows the bar as usual
        bar = make_bar() if show_bar and last_only else None
        deferred = DeferredBar(make_bar) if show_bar and not last_only \
            else None
        simulation = _simulate(ia_fcn, svc_fcn, max_time, max_arrivals,
                               max_departures, max_in_system,
                               bar if last_only else deferred,
                               frames='last' if last_only else 'all')
        sim_results = animate_ssq(
            simulation, show_queue=anim.show_queue,
            show_skyline=anim.show_skyline, max_events=max_events,
            title=queue_title(ia_notation, svc_notation, max_in_system,
                              max_arrivals) if showTitle else None,
            skyline_title='Number in System and In Queue' if showTitle
            else None, plot_delay=anim.plot_delay, bar=deferred)
    else:
        sim_results = _run(_simulate(ia_fcn, svc_fcn, max_time, max_arrivals,
                                     max_departures, max_in_system,
                                     make_bar() if show_bar else None))

    # ----- report ------------------------------------------------------------
    if showOutput:
        print(f"numArrivals:       {sim_results['numArrivals']}")
        print(f"numDepartures:     {sim_results['numDepartures']}")
        print(f"numRejections:     {sim_results['numRejections']}")
        print(f"simulationEndTime: {r_str(r_round(sim_results['simulationEndTime'], 5))}")
        print(f"avgWait:           {r_str(r_signif(sim_results['avgWait'], 5))}")
        print(f"avgSojourn:        {r_str(r_signif(sim_results['avgSojourn'], 5))}")
        print(f"avgNumInSystem:    {r_str(r_signif(sim_results['avgNumInSystem'], 5))}")
        print(f"avgNumInQueue:     {r_str(r_signif(sim_results['avgNumInQueue'], 5))}")
        print(f"utilization:       {r_str(r_signif(sim_results['utilization'], 5))}")

    wanted = ['numArrivals', 'numDepartures', 'numRejections',
              'simulationEndTime',
              'avgWait', 'avgSojourn',
              'avgNumInSystem', 'avgNumInQueue',
              'utilization']

    if save_flags['saveInterarrivalTimes']: wanted.append('interarrivalTimes')
    if save_flags['saveRejected']:          wanted.append('rejected')
    if save_flags['saveStartTimes']:        wanted.append('startTimes')
    if save_flags['saveServiceTimes']:      wanted.append('serviceTimes')
    if save_flags['saveWaitTimes']:         wanted.append('waitTimes')
    if save_flags['saveSojournTimes']:      wanted.append('sojournTimes')

    if save_flags['saveNumInSystem']:
        wanted += ['numInSystemT', 'numInSystemN']
    if save_flags['saveNumInQueue']:
        wanted += ['numInQueueT', 'numInQueueN']
    if save_flags['saveServerStatus']:
        wanted += ['serverStatusT', 'serverStatusN']

    return {key: sim_results[key] for key in wanted}
