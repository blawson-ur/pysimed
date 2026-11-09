''' ssq: a next-event simulation of a single-server queue'''
from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from typing import Any

from pysimed.utils._error_checks import validate
from pysimed.utils._sentinels import CURRENT_STATE, Seed
from pysimed.models._defaults import resolve_interarrival, resolve_service
from pysimed.models._enums import (ARRIVAL, SERVER, TIME, STATUS,
                                   OPEN, CLOSED, IDLE, BUSY,
                                   CalendarEnum, ArrivalStatus, ServerStatus)
from pysimed.models._helpers import interactive
from pysimed.models._helpers import make_progress_bar


################################################################################
def _get_next_event_type(calendar: dict[CalendarEnum,
                                        list[float|ArrivalStatus|ServerStatus]]
                        ) -> tuple[CalendarEnum, float]:
    ''' (private) function to return the type of minimum-time event in the
        two-entry queue calendar
    Parameters:
        calendar: dictionary of the form {ARRIVAL:[1.23,OPEN], SERVER:[1.39,BUSY]}
    Returns:
        the type of the minimum-time event, either ARRIVAL or SERVER (both
        members of CalendarEnum); an arrival wins a tie
    '''
    min_time = math.inf
    if calendar[ARRIVAL][STATUS] == OPEN and calendar[ARRIVAL][TIME] < min_time:
        min_type = ARRIVAL; min_time = calendar[ARRIVAL][TIME]
    if calendar[SERVER][STATUS] == BUSY and calendar[SERVER][TIME] < min_time:
        min_type = SERVER;  min_time = calendar[SERVER][TIME]
    return min_type, min_time


################################################################################
# type-hint note:             Callable[[], float]: no args, float return
def _simulate(ia_fcn:         Callable[[], float],
              svc_fcn:        Callable[[], float],
              max_time:       float,
              max_arrivals:   float,
              max_departures: float,
              max_in_system:  float,
              bar:            Any
             ) -> dict[str, Any]:
    ''' the event loop of the single-server queue (a la R's ssq main method)

    Parameters:
        ia_fcn:         reference to function giving time between arrivals
        svc_fcn:        reference to function giving service time
        max_time:       simulated time at which to stop
        max_arrivals:   number of arrivals after which no more are allowed
        max_departures: number of departures at which to stop
        max_in_system:  maximum number of jobs the system holds; any arriving
                        job finding # in system equal to this will be rejected
        bar:            a previously-created progress bar, or None
    Returns:
        as a dict, the simulation statistics
    '''
    from pysimed.stats import meanTPS

    # the event calendar: a type, the time of the event, and a state
    #   arrivals: state 1 when arrivals are allowed, 0 when not
    #   server:   state 1 when busy (time is when service completes), else 0
    calendar = {
        ARRIVAL: [math.inf, OPEN],
        SERVER:  [math.inf, IDLE]
    }

    per_job_info: dict[str, list[float]] = {
        "interarrival_times" : [],   # interarrival time of each job
        "arrival_times"      : [],   # arrival time of each job
        "wait_times"         : [],   # wait time of each job that started
        "service_times"      : [],   # service time of each job that started
        "sojourn_times"      : []    # sojourn time of each job that started
    }
    currently_in_system: deque[int] = deque()  # indices of jobs now in system

    t_current      = 0.0
    num_in_system  = 0
    num_arrivals   = 0
    num_departures = 0
    num_rejected   = 0
    shown          = 0               # progress shown so far, out of 1000

    times: list[float]                = [0.0]  # for time-persistent stats
    nums_in_system_series: list[int]  = [0]    # for time-persistent stats
    nums_in_queue_series: list[int]   = [0]    # for time-persistent stats
    server_status_values: list[int]   = [0]    # for time-persistent stats
    server_t: list[float]             = [0.0]  # times of server status changes
    server_n: list[int]               = [0]    # and the status (1 busy, 0 idle)

    # initialize the calendar: set up the first arrival
    ia_time = ia_fcn()
    arrival_time = t_current + ia_time
    calendar[ARRIVAL][TIME] = arrival_time

    per_job_info["interarrival_times"].append(ia_time)
    per_job_info["arrival_times"].append(arrival_time)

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
            break

        if event_type == ARRIVAL:         # process an arrival to the system

            if num_in_system < max_in_system:
                now_arriving_index = num_arrivals
                currently_in_system.append(now_arriving_index)

                num_arrivals  += 1
                num_in_system += 1

                if num_in_system == 1:
                    # immediately generate a new service time for this job
                    assert(calendar[SERVER][STATUS] == IDLE)
                    service_time = svc_fcn()
                    completion_of_service = t_current + service_time
                    calendar[SERVER][TIME]   = completion_of_service
                    calendar[SERVER][STATUS] = BUSY

                    server_t.append(t_current)
                    server_n.append(1)

                    wait_time = 0.0
                    per_job_info["service_times"].append(service_time)
                    per_job_info["wait_times"].append(wait_time)
                    per_job_info["sojourn_times"].append(wait_time + service_time)
            else:
                # process a rejection
                num_arrivals += 1
                num_rejected += 1

            # generate the next arrival
            ia_time = ia_fcn()
            arrival_time = t_current + ia_time

            if arrival_time >= max_time or num_arrivals == max_arrivals:
                # shut down the arrival process
                calendar[ARRIVAL][STATUS] = CLOSED
            else:
                # schedule the next arrival
                calendar[ARRIVAL][TIME] = arrival_time
                per_job_info["interarrival_times"].append(ia_time)
                per_job_info["arrival_times"].append(arrival_time)

        else:
            # process a completion of service
            assert(event_type == SERVER)

            num_departures += 1
            num_in_system  -= 1

            # remove departing customer's index from deque
            currently_in_system.popleft()

            if num_in_system > 0:
                # waiting customer in queue, so schedule next completion of service
                assert(calendar[SERVER][STATUS] == BUSY)
                service_time = svc_fcn()
                completion_of_service = t_current + service_time
                calendar[SERVER][TIME] = completion_of_service

                now_serving_index = currently_in_system[0]
                wait_time = t_current - per_job_info["arrival_times"][now_serving_index]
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

    # final bar advancement
    if bar is not None:
        bar.update(1000 - shown)
        bar.close()

    # if there is a job still in service at the end of the simulation, it will
    # have received a wait time and a service time, but we should not include
    # its sojourn time, as the job has not actually completed service
    if num_departures != len(per_job_info["sojourn_times"]):
        assert(num_departures == len(per_job_info["sojourn_times"]) - 1)
        per_job_info["sojourn_times"].pop()  # just pop (and discard) the rightmost

    # a scheduled arrival that never happened (the run ended first) is not a job
    per_job_info["interarrival_times"] = per_job_info["interarrival_times"][:num_arrivals]
    per_job_info["arrival_times"] = per_job_info["arrival_times"][:num_arrivals]

    mean = lambda values : sum(values) / len(values) if values else math.nan

    return {
        'customerArrivals':   num_arrivals,
        'customerDepartures': num_departures,
        'simulationEndTime':  min(t_current, max_time),
        'avgWait':            mean(per_job_info["wait_times"]),
        'avgSojourn':         mean(per_job_info["sojourn_times"]),
        'avgNumInSystem':     meanTPS(times, nums_in_system_series),
        'avgNumInQueue':      meanTPS(times, nums_in_queue_series),
        'utilization':        meanTPS(times, server_status_values),
        'interarrivalTimes':  per_job_info["interarrival_times"],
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
    ''' Single-server queue simulation

    A next-event simulation of a single-queue single-server service node with
    first-in-first-out discipline and extensible arrival and service
    processes. By default it is an M/M/1 queue. The system starts empty and
    idle, the server takes no breaks, and it starts the next job as soon as it
    finishes one. The simulation stops at the first of maxTime, maxDepartures,
    or the clearing of the system after maxArrivals arrivals. At least one of
    these is required.

    Parameters:
        maxArrivals:           number of arrivals allowed into the system
        seed:                  CURRENT_STATE (default) to continue from the
                               random number generator's current state, None
                               to seed it from the system, or a positive
                               integer seed
        interarrivalFcn:       function giving interarrival times. Default:
                               by interarrivalType
        serviceFcn:            function giving service times. Default: by
                               serviceType
        interarrivalType:      'M' (exponential, rate 1), 'G' (uniform on
                               (0, 2)) or 'D' (always 1), for the default
                               interarrival function; else the letter shown
                               for a given function (its `notation`
                               attribute if it has one, else 'G')
        serviceType:           'M' (exponential, rate 10/9), 'G' (uniform on
                               (0, 1.8)) or 'D' (always 0.9), likewise
        maxTime:               simulated time at which to stop
        maxDepartures:         number of departures at which to stop
        maxInSystem:           most jobs the system holds (server plus queue);
                               arrivals beyond that are rejected
        maxEventsPerSkyline:   events shown in the skyline plots
        saveAllStats:          save every statistic below
        saveInterarrivalTimes: save interarrivalTimes
        saveServiceTimes:      save serviceTimes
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
        jobImage:              image file(s) or URL(s) for jobs (animation)
        plotDelay:             seconds between animation steps, 0 to show only
                               the end, or -1 to step by key (animation)
    Returns:
        a dict with customerArrivals, customerDepartures, simulationEndTime,
        avgWait, avgSojourn, avgNumInSystem, avgNumInQueue and utilization,
        and the series requested by the save arguments (dict)

    Examples:
        >>> out = ssq(maxArrivals=100, seed=8675309, showOutput=False)
        >>> out['customerArrivals'], out['customerDepartures']
        (100, 100)
        >>> out = ssq(maxTime=50, seed=8675309, saveWaitTimes=True,
        ...           showOutput=False)
        >>> out['waitTimes'][0]
        0.0
    '''
    # ----- check the arguments -----------------------------------------------
    if seed is not CURRENT_STATE:
        seed = validate(seed, 'seed', type_=int, min_=1, allow_none=True)

    max_time        = validate(maxTime,             'maxTime',             type_=float, min_exclusive=0, allow_inf=True)
    max_arrivals    = validate(maxArrivals,         'maxArrivals',         type_=int,   min_=1,          allow_inf=True)
    max_departures  = validate(maxDepartures,       'maxDepartures',       type_=int,   min_=1,          allow_inf=True)
    max_in_system   = validate(maxInSystem,         'maxInSystem',         type_=int,   min_=1,          allow_inf=True)

    if max_time == max_arrivals == max_departures == math.inf:
        raise ValueError("at least one of 'maxTime', 'maxArrivals', or 'maxDepartures' must be < Inf")

    # dump the user's save* arguments into a dict for later use
    user_save_flags = dict(saveInterarrivalTimes = saveInterarrivalTimes,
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
    
    # the resolve* functions return a tuple of the function and its notation (M,G,D),
    # the latter for animation display;  note that resolve_service is also used by msq
    ia_fcn, ia_notation  = resolve_interarrival(interarrivalFcn, interarrivalType)
    svc_fcn,svc_notation = resolve_service(serviceFcn, serviceType, num_servers=1)[0]

    # -------------------------------------------------------------------------
    # set the seed (if appropriate) and then run the simulation loop
    if seed is not CURRENT_STATE:
        from pysimed.generators import set_seed
        set_seed(seed)

    bar = None
    if showProgress and interactive():
        bar = make_progress_bar(max_time, max_arrivals, max_departures)

    sim_results = _simulate(ia_fcn, svc_fcn, max_time, max_arrivals,
                           max_departures, max_in_system, bar)

    # ----- report ------------------------------------------------------------
    if showOutput:
        print(f"customer arrivals:     {sim_results['customerArrivals']}")
        print(f"customer departures:   {sim_results['customerDepartures']}")
        print(f"simulation end time:   {sim_results['simulationEndTime']:.4f}")
        print(f"average wait:          {sim_results['avgWait']:.4f}")
        print(f"average sojourn:       {sim_results['avgSojourn']:.4f}")
        print(f"average num in system: {sim_results['avgNumInSystem']:.4f}")
        print(f"average num in queue:  {sim_results['avgNumInQueue']:.4f}")
        print(f"utilization:           {sim_results['utilization']:.4f}")
    wanted = ['customerArrivals', 'customerDepartures', 'simulationEndTime',
              'avgWait', 'avgSojourn', 'avgNumInSystem', 'avgNumInQueue',
              'utilization']
    if save_flags['saveInterarrivalTimes']:
        wanted.append('interarrivalTimes')
    if save_flags['saveServiceTimes']:
        wanted.append('serviceTimes')
    if save_flags['saveWaitTimes']:
        wanted.append('waitTimes')
    if save_flags['saveSojournTimes']:
        wanted.append('sojournTimes')
    if save_flags['saveNumInSystem']:
        wanted += ['numInSystemT', 'numInSystemN']
    if save_flags['saveNumInQueue']:
        wanted += ['numInQueueT', 'numInQueueN']
    if save_flags['saveServerStatus']:
        wanted += ['serverStatusT', 'serverStatusN']
    return {key: sim_results[key] for key in wanted}
