''' The next-event simulation behind msq: one FIFO line, many servers

This follows R's msq (its main method) closely: two event calendars, a loop
that gets the next event and handles it by its type, and the same helper
functions. Differences are listed in DEVIATIONS.md; the code marks them.

Jobs are numbered 1, 2, ... in order of arrival (rejected arrivals take a
number too). Servers are numbered 1, 2, ... in the event types ('s1', ...),
as in R, and 0, 1, ... in lists.
'''
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

from pysimed.models._defaults import SimState

SELECTIONS: tuple[str, ...] = ('LRU', 'LFU', 'CYC', 'RAN', 'ORD')


################################################################################
def simulate(num_servers:    int,
             selection:      str,
             interarrival:   Callable[[SimState], float],
             services:       Sequence[Callable[[SimState], float]],
             max_time:       float,
             max_arrivals:   float,
             max_departures: float,
             max_in_system:  float,
             bar:            Any = None
            ) -> dict[str, Any]:
    ''' Simulate a multiple-server queue (R's msq main method)

    Parameters:
        num_servers:    number of servers
        selection:      how an idle server is chosen: 'LRU' (idle longest),
                        'LFU' (least busy so far), 'CYC' (cyclic after the
                        last one engaged), 'RAN' (at random) or 'ORD' (the
                        lowest numbered)
        interarrival:   function giving the time until the next arrival
        services:       one function per server, giving a service time
        max_time:       simulated time at which to stop
        max_arrivals:   number of arrivals after which none are allowed
        max_departures: number of departures at which to stop
        max_in_system:  most jobs the system holds; later arrivals are
                        rejected
        bar:            a progress bar with update() and close(), counting
                        to 1000, or None
    Returns:
        the statistics and every recorded series; the keys match R's (dict)
    '''
    from pysimed.stats import meanTPS

    # the event calendars: the next arrival, and one entry per server
    #   type:  'a' for arrivals, 'sk' for server k = 1, 2, ..., num_servers
    #   time:  time of the next arrival, or of the next (state == 1) or last
    #          (state == 0) completion of service
    #   state: arrivals: 0 disallowed, 1 allowed; servers: 0 idle, 1 busy
    arrivals_cal: dict[str, Any] = {'type': 'a', 'time': math.inf, 'state': 0}
    servers_cal: list[dict[str, Any]] = [
        {'type': f's{i + 1}', 'time': 0.0, 'state': 0, 'job': 0}
        for i in range(num_servers)]

    # these two are used, respectively, by CYC and LFU server selection
    last_server_engaged = 0
    area_per_server = [0.0] * num_servers

    # per-job lists: one entry per customer, optionally returned on exit
    jobs: dict[str, list[Any]] = {
        'arr_times':     [],    # arrival time of customer i (with rejects)
        'balked':        [],    # whether customer i was rejected
        'int_arr_times': [],    # interarrival time of customer i (ditto)
        'entry_times':   [],    # arrival times of those that get in
        'ids_by_entry':  [],    # ids of those that get in
        'wait_times':    [],    # wait time of those that start service
        'service_times': [],    # service time of those that start service
        'server':        [],    # server (1, 2, ...) handling the job
    }
    start_of: dict[int, int] = {}     # job id -> its place in the start order
    departed: set[int] = set()        # places in the start order that left

    curr_in_system: list[int] = []      # ids of jobs currently in service
                                      # and queue
    curr_in_service: list[bool] = []    # True for those in service

    # for storing system-state changes: times and corresponding numbers
    times: list[float] = []
    nums_in_sys: list[int] = []
    nums_in_que: list[int] = []
    nums_in_svr: list[int] = []

    # times of per-customer idle/busy changes to server s, and the number
    # (0: idle, 1: busy); R repeats the start (0, 0) here, which is dropped
    times_per_server: list[list[float]] = [[0.0] for _ in range(num_servers)]
    nums_per_server: list[list[int]] = [[0] for _ in range(num_servers)]

    # initialize system variables
    t_current = 0.0              # current time
    num_in_system = 0              # number in the node
    num_arrivals = 0              # used to count jobs arriving to the system
    num_started = 0               # used to count jobs that have begun service
    num_departures = 0            # used to count processed jobs
    num_rejects = 0               # used to count dropout count
    shown = 0                    # progress shown so far, out of 1000

    ############################################################################
    # Setter functions
    ############################################################################
    ############################################################################
    def set_sys_state(t: float, n: int) -> None:
        ''' Set the current time and number in system/queue/server

        Parameters:
            t: the time
            n: the number in the system
        '''
        times.append(t)
        nums_in_sys.append(n)
        nums_in_que.append(max(0, n - num_servers))
        nums_in_svr.append(min(num_servers, n))

    ############################################################################
    def set_svr_state(t: float, n: int, svr: int) -> None:
        ''' Set the current state of one server

        Parameters:
            t:   the time
            n:   0 (idle) or 1 (busy)
            svr: the server's index in the lists
        '''
        times_per_server[svr].append(t)
        nums_per_server[svr].append(n)

    ############################################################################
    def set_job_state_arrival(a: float, r: float, state: str) -> None:
        ''' Set arrival and interarrival times, and whether the job balked

        Parameters:
            a:     the arrival time
            r:     the interarrival time
            state: 'queued' or 'dropped'
        '''
        jobs['arr_times'].append(a)
        jobs['int_arr_times'].append(r)
        jobs['balked'].append(state == 'dropped')

    ############################################################################
    def set_job_state_service(job: int, w: float, s: float, svr: int) -> None:
        ''' Set the service and wait times of a job that starts service

        Parameters:
            job: the job's id
            w:   how long it waited
            s:   its service time
            svr: the server's number (1, 2, ...)
        '''
        start_of[job] = len(jobs['wait_times'])
        jobs['wait_times'].append(w)
        jobs['service_times'].append(s)
        jobs['server'].append(svr)

    ############################################################################
    # Event and server selection functions
    ############################################################################
    ############################################################################
    def get_next_event() -> dict[str, Any]:
        ''' Find the next event: the arrival or completion of service with
        the least time (the arrival wins a tie, then the lower numbered
        server)

        Returns:
            the event's entry in its calendar (dict)
        '''
        min_time = math.inf
        next_event: dict[str, Any] = {}

        # first search the arrivals calendar
        if arrivals_cal['state'] == 1 and arrivals_cal['time'] < min_time:
            min_time = arrivals_cal['time']
            next_event = arrivals_cal

        # then search the list of one-per-server events
        for i in range(num_servers):
            if (servers_cal[i]['state'] == 1
                    and servers_cal[i]['time'] < min_time):
                min_time = servers_cal[i]['time']
                next_event = servers_cal[i]

        return next_event

    ############################################################################
    def find_a_server_lru() -> int:
        ''' Use the 'least recently used' criterion: the available server
        idle longest

        Returns:
            the server's index in the lists (int)
        '''
        s = -1

        # find index of first available (idle) server
        for i in range(num_servers):
            if servers_cal[i]['state'] == 0:
                s = i
                break

        if s == -1:
            raise RuntimeError('error in finding one idle server')

        # now check the others to find which has been idle longest
        for i in range(s + 1, num_servers):
            if (servers_cal[i]['state'] == 0
                    and servers_cal[i]['time'] < servers_cal[s]['time']):
                s = i
        return s

    ############################################################################
    def find_a_server_lfu() -> int:
        ''' Use the 'least frequently used' criterion: the available server
        with the lowest utilization

        Returns:
            the server's index in the lists (int)
        '''
        s = -1

        # find index of first available (idle) server
        for i in range(num_servers):
            if servers_cal[i]['state'] == 0:
                s = i
                break

        if s == -1:
            raise RuntimeError('error in finding one idle server')

        # now check the others; area_per_server[s] is just a sum of the
        # service times completed by server s thus far
        min_util = area_per_server[s]
        for i in range(s + 1, num_servers):
            if servers_cal[i]['state'] == 0:
                util = area_per_server[i]
                if util < min_util:
                    min_util = util
                    s = i
        return s

    ############################################################################
    def find_a_server_cyc() -> int:
        ''' Use the 'cyclic' criterion: the first available server starting
        after the most recently engaged

        Returns:
            the server's index in the lists (int)
        '''
        nonlocal last_server_engaged
        s = 0
        for cnt in range(num_servers):
            s = (last_server_engaged + cnt) % num_servers
            if servers_cal[s]['state'] == 0:
                break
        last_server_engaged = s + 1        # as in R, a server number
        return s

    ############################################################################
    def find_a_server_ran() -> int:
        ''' Use the 'random' criterion: an available server picked at random

        Returns:
            the server's index in the lists (int)
        '''
        from pysimed.generators import vunif
        avail = [s for s in range(num_servers)
                 if servers_cal[s]['state'] == 0]

        # R draws from stream num_servers + 1 (ours: num_servers), which with
        # one server is the service stream, so there no draw is made
        if num_servers == 1:
            return avail[0]
        u = vunif(1, 0.0, 1.0, stream=num_servers)
        return avail[int(math.floor(len(avail) * u))]

    ############################################################################
    def find_a_server_ord() -> int:
        ''' Use the 'in order' criterion: the first available server

        Returns:
            the server's index in the lists (int)
        '''
        s = 0
        for s in range(num_servers):
            if servers_cal[s]['state'] == 0:
                break
        return s

    ############################################################################
    def find_a_server() -> int:
        ''' Select a server by the selection criterion

        Returns:
            the server's index in the lists (int)
        '''
        return {'LRU': find_a_server_lru,      # least recently used
                'LFU': find_a_server_lfu,      # least frequently used
                'CYC': find_a_server_cyc,      # cyclic, from most recent
                'RAN': find_a_server_ran,      # random
                'ORD': find_a_server_ord,      # in order, from first server
                }[selection]()

    ############################################################################
    def update_progress_bar(t:            float,
                            n_arrivals:   int,
                            n_departures: int
                           ) -> None:
        ''' Update the progress bar: by time if there is a limit on it, else
        by the arrivals or departures, whichever limit is nearer

        Parameters:
            t:            the current time
            n_arrivals:   number of arrivals so far
            n_departures: number of departures so far
        '''
        nonlocal shown
        if max_time < math.inf:
            fraction = t / max_time
        elif max_arrivals < max_departures:
            fraction = n_arrivals / max_arrivals
        else:
            fraction = n_departures / max_departures
        now = int(1000 * min(1.0, fraction))
        if now > shown:
            bar.update(now - shown)
            shown = now

    ############################################################################
    # Main method
    ############################################################################
    set_sys_state(0, 0)

    # generate initial arrival time, and save the first interarrival to
    # be added below to the list of saved arrivals
    curr_iar = interarrival(SimState(t_current, 0, 0, 0))
    arrivals_cal['time'] = t_current + curr_iar
    arrivals_cal['state'] = 1          # indicate that arrivals are permitted

    # Continue so long as the maximum simulated time has not been reached, and
    # the maximum number of departures has not been reached, and there are
    # jobs in the system still to be flushed out
    while (t_current < max_time
           and num_departures < max_departures
           and (arrivals_cal['state'] == 1 or num_in_system > 0)):

        next_event = get_next_event()
        t_current = next_event['time']                 # advance the clock

        # handle end of simulation
        if t_current > max_time:
            t_current = max_time
            # ensure max time vals are added to end of times/num structures
            set_sys_state(t_current, nums_in_sys[-1])
            # update server states to reflect end of simulation state
            for s in range(num_servers):
                set_svr_state(t_current, nums_per_server[s][-1], s)
            break

        # event type 'a': process an arrival
        if next_event['type'] == 'a':
            # if queue is infinite OR finite with room, process arrival
            if num_in_system < max_in_system:
                set_job_state_arrival(t_current, curr_iar, 'queued')
                num_arrivals += 1

                jobs['entry_times'].append(t_current)
                jobs['ids_by_entry'].append(num_arrivals)

                num_in_system += 1
                curr_in_system.append(num_arrivals)
                curr_in_service.append(False)       # assume not in svc yet

                # the next interarrival is generated here (not after the
                # if/else) to keep the draws in the order of the original ssq;
                # the same state is used for a service time drawn below
                sim_state = SimState(t_current, num_in_system,
                                     max(0, num_in_system - num_servers),
                                     num_rejects)
                curr_iar = interarrival(sim_state)
                arrivals_cal['time'] += curr_iar

                # handle end-of-simulation scenarios
                if (arrivals_cal['time'] >= max_time
                        or num_arrivals == max_arrivals):
                    arrivals_cal['state'] = 0     # NO MORE ARRIVALS PERMITTED

                # if the system was not full, get a service time immediately
                if num_in_system <= num_servers:
                    s = find_a_server()
                    curr_svc = services[s](sim_state)

                    servers_cal[s]['time'] = t_current + curr_svc
                    servers_cal[s]['state'] = 1   # INDICATE SERVER IS BUSY
                    servers_cal[s]['job'] = num_arrivals

                    # add service time/wait time statistics for the job
                    set_job_state_service(num_arrivals, 0.0, curr_svc, s + 1)
                    num_started += 1

                    # update the server's series to the current time state
                    set_svr_state(t_current, 1, s)

                    # previously assumed this job was not in service
                    curr_in_service[-1] = True

                    # no need to add to server area here -- server just now
                    # busy (again)
            else:                                 # otherwise, a rejection
                set_job_state_arrival(t_current, curr_iar, 'dropped')
                num_arrivals += 1

                num_rejects += 1

                # see comment above RE having moved this...
                sim_state = SimState(t_current, num_in_system,
                                     max(0, num_in_system - num_servers),
                                     num_rejects)
                curr_iar = interarrival(sim_state)
                arrivals_cal['time'] += curr_iar
                if (arrivals_cal['time'] >= max_time
                        or num_arrivals == max_arrivals):
                    arrivals_cal['state'] = 0     # NO MORE ARRIVALS PERMITTED

            # add new time interval and system population size
            set_sys_state(t_current, num_in_system)

        else:                                     # type 's': a departure
            num_departures += 1
            num_in_system -= 1

            # grab the server index (e.g., type == 's2')
            s = int(next_event['type'][1:]) - 1

            # record the index of the job that just completed, and remove
            # the correct job (not necessarily the first)
            new_served = servers_cal[s]['job']
            idx = curr_in_system.index(new_served)
            del curr_in_system[idx]
            assert curr_in_service[idx]                # sanity check
            del curr_in_service[idx]
            servers_cal[s]['job'] = 0
            departed.add(start_of[new_served])

            # update time intervals and numbers in system to current state
            set_sys_state(t_current, num_in_system)

            # add to server area -- job just completed
            area_per_server[s] += t_current - times_per_server[s][-1]

            if num_in_system >= num_servers:
                # generate the current service time for the queue
                sim_state = SimState(t_current, num_in_system,
                                     max(0, num_in_system - num_servers),
                                     num_rejects)
                curr_svc = services[s](sim_state)
                servers_cal[s]['time'] = t_current + curr_svc

                # the next job to start is the first one not in service
                to_start_idx = curr_in_service.index(False)
                servers_cal[s]['job'] = curr_in_system[to_start_idx]
                curr_in_service[to_start_idx] = True

                set_job_state_service(
                    curr_in_system[to_start_idx],
                    t_current - jobs['entry_times'][num_started],
                    curr_svc,
                    s + 1)
                num_started += 1

                # used in computation of LFU server selection (technically
                # in computation of area_per_server)
                set_svr_state(t_current, 1, s)
            else:
                # nothing waiting in queue -- server goes idle
                servers_cal[s]['state'] = 0       # INDICATE SERVER IS IDLE
                set_svr_state(t_current, 0, s)

        # update console progress bar
        if bar is not None:
            update_progress_bar(t_current, num_arrivals, num_departures)

    # ensure bar runs through end (e.g., if maxTime too big for maxArrivals)
    if bar is not None:
        bar.update(1000 - shown)
        bar.close()

    # if the simulation ends on max arrivals or max departures (not max time)
    # then each per-server series needs an additional value at its end so
    # that all servers match through the end of the simulation
    for s in range(num_servers):
        if (times_per_server[s][-1] != t_current
                or len(times_per_server[s]) == 1):
            set_svr_state(t_current, nums_per_server[s][-1], s)

    # jobs still in service at the end have a wait and a service time but are
    # not included in the sojourn times, as they have not completed service;
    # R takes the first numDepartures jobs started, which are not necessarily
    # the ones that departed with several servers
    sojourn_times = [w + v for i, (w, v) in
                    enumerate(zip(jobs['wait_times'], jobs['service_times']))
                    if i in departed]

    avg_wait = (sum(jobs['wait_times']) / len(jobs['wait_times'])
               if jobs['wait_times'] else math.nan)
    avg_sojourn = (sum(sojourn_times) / len(sojourn_times)
                  if sojourn_times else math.nan)
    avg_num_in_sys = meanTPS(times, nums_in_sys)
    avg_num_in_que = meanTPS(times, nums_in_que)

    util = [meanTPS(times_per_server[s], nums_per_server[s])
            for s in range(num_servers)]
    # for share, remember there may still be some in queue not started
    share = [jobs['server'].count(s + 1) / num_started
             if num_started else math.nan for s in range(num_servers)]

    return {
        'customerArrivals':      num_arrivals,
        'customerDepartures':    num_departures,
        'simulationEndTime':     min(t_current, max_time),
        'avgWait':               avg_wait,
        'avgSojourn':            avg_sojourn,
        'avgNumInSystem':        avg_num_in_sys,
        'avgNumInQueue':         avg_num_in_que,
        'utilization':           util,
        'serverShare':           share,
        'entryTimes':            jobs['entry_times'],
        'interarrivalTimes':     jobs['int_arr_times'],
        'balked':                jobs['balked'],
        'serviceTimes':          jobs['service_times'],
        'waitTimes':             jobs['wait_times'],
        'sojournTimes':          sojourn_times,
        'serviceTimesPerServer': [
            [v for v, who in zip(jobs['service_times'], jobs['server'])
             if who == s + 1] for s in range(num_servers)],
        'numInSystemT':          times,
        'numInSystemN':          nums_in_sys,
        'numInQueueT':           times,
        'numInQueueN':           nums_in_que,
        'serverStatusT':         times_per_server,
        'serverStatusN':         nums_per_server,
    }
