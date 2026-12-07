''' msq: a next-event simulation of a multiple-server queue

The event loop (_simulate) follows R's msq (its main method) closely: two
event calendars, a loop that gets the next event and handles it by its type,
and the same helper functions. Differences are listed in DEVIATIONS.md; the
code marks them.

Jobs are numbered 1, 2, ... in order of arrival (rejected arrivals take a
number too). Servers are numbered 1, 2, ... in the event types ('s1', ...),
as in R, and 0, 1, ... in lists.
'''
from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Generator, Sequence
from typing import Any, cast

from pysimed.utils._error_checks import validate
from pysimed.utils._rcompat import r_round, r_signif, r_str
from pysimed.utils._sentinels import CURRENT_STATE, Seed
from pysimed.models._defaults import (SimState, resolve_interarrival,
                                      resolve_service)
from pysimed.models._enums import (ARRIVAL, SERVER, TIME, STATUS,
                                   OPEN, CLOSED, IDLE, BUSY, CalendarEnum)
from pysimed.models._helpers import DeferredBar, resolve_animation
from pysimed.models._helpers import interactive as _interactive
from pysimed.models._msq_frame import MsqFrame
from pysimed.models._helpers import make_progress_bar as _make_bar

MAX_SERVERS: int = 24          # R's limit: it has 25 streams, one for RAN
SELECTIONS: tuple[str, ...] = ('LRU', 'LFU', 'CYC', 'RAN', 'ORD')


################################################################################
def _simulate(num_servers:    int,
              selection:      str,
              interarrival:   Callable[[SimState], float],
              services:       Sequence[Callable[[SimState], float]],
              max_time:       float,
              max_arrivals:   float,
              max_departures: float,
              max_in_system:  float,
              bar:            Any = None,
              frames:         str = 'none'
             ) -> Generator[MsqFrame, str | None, dict[str, Any]]:
    ''' Simulate a multiple-server queue (R's msq main method)

    This is a generator only so that an animation can pace the loop: when
    frames is 'all' it yields a snapshot (an MsqFrame) after each event, and
    the animation may send 'quit' back to end the simulation there, as R's
    "q" does. Otherwise it never yields, and _run just runs it to its end.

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
        frames:         'none' to yield nothing, 'last' to yield only the
                        end-of-simulation snapshot, 'all' to yield one after
                        every event as well
    Returns:
        (the generator's return value) the statistics and every recorded
        series; the keys match R's (dict)
    '''
    from pysimed.stats import meanTPS

    # the event calendar: the next arrival, and one entry per server
    #   arrivals: [time of the next arrival, OPEN (allowed) or CLOSED]
    #   servers:  [time of the next (BUSY) or last (IDLE) completion of
    #             service, BUSY or IDLE], one entry for each server
    calendar: dict[CalendarEnum, Any] = {
        ARRIVAL: [math.inf, CLOSED],
        SERVER:  [[0.0, IDLE] for _ in range(num_servers)]
    }
    server_job = [0] * num_servers     # id of the job each server is serving

    # these two are used, respectively, by CYC and LFU server selection
    last_server_engaged = 0
    area_per_server = [0.0] * num_servers

    # per-job lists, optionally returned on exit; the first three have one
    # entry per arrival (rejected ones too), the rest one entry per job that
    # started service, in the order the jobs started (the order accepted)
    per_job_info: dict[str, list[Any]] = {
        "arrival_times"      : [],   # arrival time of each arrival
        "interarrival_times" : [],   # interarrival time of each arrival
        "rejected"           : [],   # whether each arrival was rejected
        "start_times"        : [],   # start times of all jobs that started
        "wait_times"         : [],   # wait times of all jobs that started
        "service_times"      : [],   # service times of all jobs that started
        "server"             : [],   # server (1, 2, ...) handling each job
    }
    entry_times: list[float] = []    # arrival times of those accepted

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

    # for the animation: the jobs the latest event rejected or finished,
    # and a snapshot of the system as of the latest event
    just_dropped = 0                  # the job the latest event rejected
    just_served = 0                   # the job the latest event finished
    stopped_at_max_time = False       # the loop ended before an event at max_time

    def take_snapshot(final: bool = False) -> MsqFrame:
        ''' Describe the system as it is now (a la R's plotCurrMSQ arguments)

        Parameters:
            final: True for the end-of-simulation snapshot
        Returns:
            the snapshot (MsqFrame)
        '''
        # a run ended by max_time stops before the next event is processed,
        # so the final picture shows no job just leaving (comparing times
        # with the last snapshot failed when only the last was taken)
        unprocessed = final and stopped_at_max_time
        return MsqFrame(
            time           = t_current,
            curr_system    = tuple(curr_in_system),
            new_dropped    = 0 if unprocessed else just_dropped,
            new_served     = 0 if unprocessed else just_served,
            next_to_enter  = num_arrivals + 1,
            progress       = min(1.0, max(num_departures / max_departures,
                                          num_arrivals / max_arrivals,
                                          t_current / max_time)),
            num_rejections = num_rejects,
            num_servers    = num_servers,
            server_busy    = tuple(c[STATUS] == BUSY
                                   for c in calendar[SERVER]),
            server_job     = tuple(server_job),
            server_time    = tuple(c[TIME] for c in calendar[SERVER]),
            num_arrivals   = num_arrivals,
            num_started    = num_started,
            num_departures = num_departures,
            n_times        = len(times),
            times          = times,
            nums_in_system = nums_in_sys,
            nums_in_queue  = nums_in_que,
            nums_in_server = nums_in_svr,
            per_job        = per_job_info,
            end_of_sim     = final)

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
    def set_job_state_arrival(a: float, r: float, rejected: bool) -> None:
        ''' Set arrival and interarrival times, and whether it was rejected

        Parameters:
            a:        the arrival time
            r:        the interarrival time
            rejected: True if the arrival found the system full
        '''
        per_job_info['arrival_times'].append(a)
        per_job_info['interarrival_times'].append(r)
        per_job_info['rejected'].append(rejected)

    ############################################################################
    def set_job_state_service(start_t: float, w: float, s: float,
                              svr: int) -> None:
        ''' Set the start, wait and service times of a job that starts service

        Parameters:
            start_t: when service starts
            w:       how long it waited
            s:       its service time
            svr:     the server's number (1, 2, ...)
        '''
        per_job_info['start_times'].append(start_t)
        per_job_info['wait_times'].append(w)
        per_job_info['service_times'].append(s)
        per_job_info['server'].append(svr)

    ############################################################################
    # Event and server selection functions
    ############################################################################
    ############################################################################
    def get_next_event() -> tuple[CalendarEnum, int, float]:
        ''' Find the next event: the arrival or completion of service with
        the least time (the arrival wins a tie, then the lower numbered
        server)

        Returns:
            the event's type (ARRIVAL or SERVER), the index of its server
            in the lists (-1 for an arrival), and its time
        '''
        min_time = math.inf
        min_type = ARRIVAL
        min_server = -1

        # first search the arrivals calendar
        if (calendar[ARRIVAL][STATUS] == OPEN
                and calendar[ARRIVAL][TIME] < min_time):
            min_time = calendar[ARRIVAL][TIME]

        # then search the list of one-per-server events
        for i in range(num_servers):
            if (calendar[SERVER][i][STATUS] == BUSY
                    and calendar[SERVER][i][TIME] < min_time):
                min_time = calendar[SERVER][i][TIME]
                min_type = SERVER
                min_server = i

        return min_type, min_server, min_time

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
            if calendar[SERVER][i][STATUS] == IDLE:
                s = i
                break

        if s == -1:
            raise RuntimeError('error in finding one idle server')

        # now check the others to find which has been idle longest
        for i in range(s + 1, num_servers):
            if (calendar[SERVER][i][STATUS] == IDLE
                    and calendar[SERVER][i][TIME] < calendar[SERVER][s][TIME]):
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
            if calendar[SERVER][i][STATUS] == IDLE:
                s = i
                break

        if s == -1:
            raise RuntimeError('error in finding one idle server')

        # now check the others; area_per_server[s] is just a sum of the
        # service times completed by server s thus far
        min_util = area_per_server[s]
        for i in range(s + 1, num_servers):
            if calendar[SERVER][i][STATUS] == IDLE:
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
            if calendar[SERVER][s][STATUS] == IDLE:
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
                 if calendar[SERVER][s][STATUS] == IDLE]

        # R draws from stream num_servers + 1 (ours: num_servers), which with
        # one server is the service stream, so there no draw is made
        if num_servers == 1:
            return avail[0]
        u = cast(float, vunif(1, 0.0, 1.0, stream=num_servers))
        return avail[int(math.floor(len(avail) * u))]

    ############################################################################
    def find_a_server_ord() -> int:
        ''' Use the 'in order' criterion: the first available server

        Returns:
            the server's index in the lists (int)
        '''
        s = 0
        for s in range(num_servers):
            if calendar[SERVER][s][STATUS] == IDLE:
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
    set_sys_state(0.0, 0)         # a float time, as every later time is

    # generate initial arrival time, and save the first interarrival to
    # be added below to the list of saved arrivals
    curr_iar = interarrival(SimState(t_current, 0, 0, 0))
    calendar[ARRIVAL][TIME] = t_current + curr_iar
    calendar[ARRIVAL][STATUS] = OPEN   # indicate that arrivals are permitted

    # Continue so long as the maximum simulated time has not been reached, and
    # the maximum number of departures has not been reached, and there are
    # jobs in the system still to be flushed out
    while (t_current < max_time
           and num_departures < max_departures
           and (calendar[ARRIVAL][STATUS] == OPEN or num_in_system > 0)):

        event_type, event_server, t_current = get_next_event()

        # handle end of simulation
        if t_current > max_time:
            t_current = max_time
            # ensure max time vals are added to end of times/num structures
            set_sys_state(t_current, nums_in_sys[-1])
            # update server states to reflect end of simulation state
            for s in range(num_servers):
                set_svr_state(t_current, nums_per_server[s][-1], s)
            stopped_at_max_time = True
            break
        just_dropped = just_served = 0

        if event_type == ARRIVAL:             # process an arrival
            # if queue is infinite OR finite with room, process arrival
            if num_in_system < max_in_system:
                set_job_state_arrival(t_current, curr_iar, False)
                num_arrivals += 1

                entry_times.append(t_current)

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
                calendar[ARRIVAL][TIME] += curr_iar

                # handle end-of-simulation scenarios
                if (calendar[ARRIVAL][TIME] >= max_time
                        or num_arrivals == max_arrivals):
                    calendar[ARRIVAL][STATUS] = CLOSED   # NO MORE ARRIVALS

                # if the system was not full, get a service time immediately
                if num_in_system <= num_servers:
                    s = find_a_server()
                    curr_svc = services[s](sim_state)

                    calendar[SERVER][s][TIME] = t_current + curr_svc
                    calendar[SERVER][s][STATUS] = BUSY    # SERVER IS BUSY
                    server_job[s] = num_arrivals

                    # add start/service/wait time statistics for the job
                    set_job_state_service(t_current, 0.0, curr_svc, s + 1)
                    num_started += 1

                    # update the server's series to the current time state
                    set_svr_state(t_current, 1, s)

                    # previously assumed this job was not in service
                    curr_in_service[-1] = True

                    # no need to add to server area here -- server just now
                    # busy (again)
            else:                                 # otherwise, a rejection
                set_job_state_arrival(t_current, curr_iar, True)
                num_arrivals += 1

                num_rejects += 1
                just_dropped = num_arrivals

                # see comment above RE having moved this...
                sim_state = SimState(t_current, num_in_system,
                                     max(0, num_in_system - num_servers),
                                     num_rejects)
                curr_iar = interarrival(sim_state)
                calendar[ARRIVAL][TIME] += curr_iar
                if (calendar[ARRIVAL][TIME] >= max_time
                        or num_arrivals == max_arrivals):
                    calendar[ARRIVAL][STATUS] = CLOSED   # NO MORE ARRIVALS

            # add new time interval and system population size
            set_sys_state(t_current, num_in_system)

        else:                                     # a completion of service
            assert event_type == SERVER
            num_departures += 1
            num_in_system -= 1

            # the server that just finished
            s = event_server

            # record the index of the job that just completed, and remove
            # the correct job (not necessarily the first)
            new_served = server_job[s]
            idx = curr_in_system.index(new_served)
            del curr_in_system[idx]
            assert curr_in_service[idx]                # sanity check
            del curr_in_service[idx]
            server_job[s] = 0
            just_served = new_served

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
                calendar[SERVER][s][TIME] = t_current + curr_svc

                # the next job to start is the first one not in service
                to_start_idx = curr_in_service.index(False)
                server_job[s] = curr_in_system[to_start_idx]
                curr_in_service[to_start_idx] = True

                set_job_state_service(
                    t_current,
                    t_current - entry_times[num_started],
                    curr_svc,
                    s + 1)
                num_started += 1

                # used in computation of LFU server selection (technically
                # in computation of area_per_server)
                set_svr_state(t_current, 1, s)
            else:
                # nothing waiting in queue -- server goes idle
                calendar[SERVER][s][STATUS] = IDLE
                set_svr_state(t_current, 0, s)

        # animation: hand the driver a snapshot; it may ask us to stop here
        if frames == 'all':
            if (yield take_snapshot()) == 'quit':
                break

        # update console progress bar
        if bar is not None:
            update_progress_bar(t_current, num_arrivals, num_departures)

    # animation: the end-of-simulation picture
    if frames != 'none':
        yield take_snapshot(final=True)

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

    # jobs still in service at the end (and any still waiting) have not
    # completed service; with several servers, they are not necessarily the
    # most recently started jobs.  Only the jobs that completed are in the
    # per-job statistics (as in R 2.1.0)
    departed = [st + sv <= t_current for st, sv in
                zip(per_job_info['start_times'],
                    per_job_info['service_times'])]
    if sum(departed) != num_departures:
        # only if jobs complete at exactly the same time and the run stops
        # (via maxDepartures) after processing just one of them
        warnings.warn(
            f'number of jobs that completed service by the end of the '
            f'simulation ({sum(departed)}) differs from numDepartures '
            f'({num_departures}), likely due to tied completion times; '
            f'sojournTimes and avgSojourn include all jobs that completed by '
            f'the end time', stacklevel=3)

    def completed(values: list[Any]) -> list[Any]:
        ''' Keep the entries of the jobs that completed service

        Parameters:
            values: a value for each job that started
        Returns:
            the values of the jobs that completed (list)
        '''
        return [v for v, done in zip(values, departed) if done]

    start_times   = completed(per_job_info['start_times'])
    wait_times    = completed(per_job_info['wait_times'])
    service_times = completed(per_job_info['service_times'])
    servers       = completed(per_job_info['server'])
    sojourn_times = [w + v for w, v in zip(wait_times, service_times)]

    mean = lambda values: sum(values) / len(values) if values else math.nan
    avg_num_in_sys = meanTPS(times, nums_in_sys)
    avg_num_in_que = meanTPS(times, nums_in_que)

    util = [meanTPS(times_per_server[s], nums_per_server[s])
            for s in range(num_servers)]
    # the share of the completed jobs handled by each server
    share = [servers.count(s + 1) / len(servers) if servers else math.nan
             for s in range(num_servers)]

    return {
        'numArrivals':           num_arrivals,
        'numDepartures':         num_departures,
        'numRejections':         num_rejects,
        'simulationEndTime':     min(t_current, max_time),
        'avgWait':               mean(wait_times),
        'avgSojourn':            mean(sojourn_times),
        'avgNumInSystem':        avg_num_in_sys,
        'avgNumInQueue':         avg_num_in_que,
        'utilization':           util,
        'serverShare':           share,
        'interarrivalTimes':     per_job_info['interarrival_times'],
        'rejected':              per_job_info['rejected'],
        'startTimes':            start_times,
        'serviceTimes':          service_times,
        'waitTimes':             wait_times,
        'sojournTimes':          sojourn_times,
        'serviceTimesPerServer': [
            [v for v, who in zip(service_times, servers) if who == s + 1]
            for s in range(num_servers)],
        'numInSystemT':          times,
        'numInSystemN':          nums_in_sys,
        'numInQueueT':           times,
        'numInQueueN':           nums_in_que,
        'serverStatusT':         times_per_server,
        'serverStatusN':         nums_per_server,
    }


################################################################################
def _run(simulation: Generator[MsqFrame, str | None, dict[str, Any]]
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
            the values to 5 significant digits, as R prints them (str)
        '''
        return '  '.join(r_str(r_signif(v, 5)) for v in values)

    print(f"numArrivals:       {out['numArrivals']}")
    print(f"numDepartures:     {out['numDepartures']}")
    print(f"numRejections:     {out['numRejections']}")
    print(f"simulationEndTime: {r_str(r_round(out['simulationEndTime'], 5))}")
    print(f"avgWait:           {r_str(r_signif(out['avgWait'], 5))}")
    print(f"avgSojourn:        {r_str(r_signif(out['avgSojourn'], 5))}")
    print(f"avgNumInSystem:    {r_str(r_signif(out['avgNumInSystem'], 5))}")
    print(f"avgNumInQueue:     {r_str(r_signif(out['avgNumInQueue'], 5))}")
    print(f"utilization:       {each(out['utilization'])}")
    print(f"serverShare:       {each(out['serverShare'])}")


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
    As in R, a unique prefix of a code will do ('LR', 'C'); case does not
    matter.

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
        saveInterarrivalTimes: save interarrivalTimes
        saveRejected:          save rejected
        saveStartTimes:        save startTimes
        saveServiceTimes:      save serviceTimes and serviceTimesPerServer
        saveWaitTimes:         save waitTimes
        saveSojournTimes:      save sojournTimes
        saveNumInQueue:        save numInQueueT and numInQueueN
        saveNumInSystem:       save numInSystemT and numInSystemN
        saveServerStatus:      save serverStatusT and serverStatusN
        showOutput:            print the summary statistics
        animate:               show an animation of the simulation
        showQueue:             show the queue (animation)
        showSkyline:           skyline plots to show: 4 system, 2 queue,
                               1 servers, summed (animation)
        showSkylineSystem:     show the number in system (animation)
        showSkylineQueue:      show the number in queue (animation)
        showSkylineServer:     show the number of busy servers (animation)
        showTitle:             show a title (animation)
        showProgress:          show a progress bar when run at a terminal
                               (when animating, only once the run goes to
                               the end, e.g., after "e")
        plotQueueFcn:          function drawing the queue (not yet
                               available: a warning is given and it is
                               ignored)
        plotSkylineFcn:        function drawing the skyline (likewise)
        jobImage:              image file(s) or URL(s) for jobs (not yet
                               available: a warning is given and it is
                               ignored)
        plotDelay:             seconds between animation steps, 0 to show only
                               the end, or -1 (default) to step by key
        axes:                  Axes to draw the animation on (not yet
                               available: a warning is given and it is
                               ignored)
    Returns:
        a dict with numArrivals, numDepartures, numRejections,
        simulationEndTime, avgWait, avgSojourn, avgNumInSystem,
        avgNumInQueue, utilization and serverShare (the last two lists with
        one value per server), and the series requested by the save
        arguments (dict)

    Indexing of the per-job series:
        interarrivalTimes and rejected have one entry for every arrival
        (rejected ones included), so numArrivals of them. startTimes,
        waitTimes, serviceTimes and sojournTimes have one entry for every
        job that completed service, so numDepartures of them, in the order
        the jobs were accepted, which with a FIFO queue is the order they
        started service. With several servers the jobs need not complete in
        that order, so the ith entry of waitTimes (say) describes the ith
        completed job, whose arrival time is startTimes[i] - waitTimes[i].
        serviceTimesPerServer holds the same service times split by server.

    Jobs not completed when the simulation ends:
        If the run ends (by maxTime or maxDepartures) with jobs in the
        system, those jobs have not completed service. They are left out of
        startTimes, waitTimes, serviceTimes, sojournTimes and
        serviceTimesPerServer, and of avgWait, avgSojourn and serverShare
        (the fraction of completed jobs handled by each server). They are
        counted in numArrivals and appear in interarrivalTimes and rejected,
        and the time-averaged statistics (avgNumInSystem, avgNumInQueue,
        utilization) and the series for the numbers in system and queue and
        the server status cover the whole simulated time. If no job
        completed, the per-job series are empty and avgWait, avgSojourn and
        serverShare are nan. If jobs complete at exactly the same time and
        the run stops (via maxDepartures) after processing just one of them,
        the number of jobs found completed can differ from numDepartures,
        and a warning is issued.

    Examples:
        >>> out = msq(maxArrivals=100, seed=8675309, showOutput=False)
        >>> out['numArrivals'], out['numDepartures']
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
    # as R's match.arg, a unique prefix will do ('LR', 'C'); unlike R, case
    # does not matter
    matches = [s for s in SELECTIONS
               if isinstance(serverSelection, str) and serverSelection
               and s.startswith(serverSelection.upper())]
    if len(matches) != 1:
        raise ValueError(f"'serverSelection' must be one of "
                         f"{', '.join(SELECTIONS)} (or a unique prefix of "
                         f"one), not {serverSelection!r}")
    server_selection = matches[0]

    save_flags = dict(saveInterarrivalTimes=saveInterarrivalTimes,
                      saveRejected=saveRejected,
                      saveStartTimes=saveStartTimes,
                      saveServiceTimes=saveServiceTimes,
                      saveWaitTimes=saveWaitTimes,
                      saveSojournTimes=saveSojournTimes,
                      saveNumInQueue=saveNumInQueue,
                      saveNumInSystem=saveNumInSystem,
                      saveServerStatus=saveServerStatus)
    flags = dict(saveAllStats=saveAllStats, **save_flags,
                 showOutput=showOutput, showTitle=showTitle,
                 animate=animate)

    for name, flag in flags.items():
        validate(flag, name, type_=bool)
    validate(showProgress, 'showProgress', type_=bool)

    for name, option in dict(showQueue=showQueue,
                             showSkylineSystem=showSkylineSystem,
                             showSkylineQueue=showSkylineQueue,
                             showSkylineServer=showSkylineServer).items():
        validate(option, name, type_=bool, allow_none=True)
    validate(showSkyline, 'showSkyline', type_=int, min_=1, max_=7,
             allow_none=True)

    for name, fcn in (('plotQueueFcn', plotQueueFcn),
                      ('plotSkylineFcn', plotSkylineFcn)):
        if fcn is not None and not callable(fcn):
            raise TypeError(f"'{name}' must be a function")

    if jobImage is not None and not (
            isinstance(jobImage, str) or (isinstance(jobImage, (list, tuple))
            and all(isinstance(j, str) for j in jobImage))):
        raise TypeError("'jobImage' must be a local link or URL to an image "
                        '(or a list of such)')
    if saveAllStats:
        save_flags = dict.fromkeys(save_flags, True)

    # ----- decide what would be animated (as R does) -------------------------
    anim = resolve_animation(animate, showQueue, showSkyline,
                             showSkylineSystem, showSkylineQueue,
                             showSkylineServer, plotDelay, showTitle,
                             jobImage)
    for name, given in (('plotQueueFcn', plotQueueFcn),
                        ('plotSkylineFcn', plotSkylineFcn), ('axes', axes)):
        if given is not None:
            warnings.warn(f"'{name}' is not yet available in pysimed; "
                          'ignoring it', stacklevel=2)

    # ----- the processes -----------------------------------------------------
    interarrival, ia_notation = resolve_interarrival(interarrivalFcn,
                                                     interarrivalType)
    resolved = resolve_service(serviceFcn, serviceType, num_servers)
    services = [fcn for fcn, _ in resolved]
    svc_notation = resolved[0][1]       # as R, the first server's

    # ----- run ---------------------------------------------------------------
    if seed is not CURRENT_STATE:
        from pysimed.generators import set_seed
        set_seed(cast('int | None', seed))
    show_bar = showProgress and _interactive()

    def make_bar() -> Any:
        ''' A progress bar for this run'''
        return _make_bar(max_time, max_arrivals, max_departures)

    if anim.animate:
        from pysimed.models._msq_animation import animate_msq
        from pysimed.models._queue_common import queue_title
        last_only = anim.plot_delay == 0      # then R shows the bar as usual
        bar = make_bar() if show_bar and last_only else None
        deferred = DeferredBar(make_bar) if show_bar and not last_only \
            else None
        simulation = _simulate(num_servers, server_selection, interarrival,
                               services, max_time, max_arrivals,
                               max_departures, max_in_system,
                               bar if last_only else deferred,
                               frames='last' if last_only else 'all')
        everything = animate_msq(
            simulation, num_servers=num_servers, show_queue=anim.show_queue,
            show_skyline=anim.show_skyline, max_events=max_per_skyline,
            title=queue_title(ia_notation, svc_notation, max_in_system,
                              max_arrivals, num_servers) if showTitle
            else None,
            skyline_title='Number in System and In Queue' if showTitle
            else None, plot_delay=anim.plot_delay, bar=deferred)
    else:
        everything = _run(_simulate(
            num_servers, server_selection, interarrival, services, max_time,
            max_arrivals, max_departures, max_in_system,
            make_bar() if show_bar else None))

    # ----- report ------------------------------------------------------------
    if showOutput:
        _print_summary(everything)
    wanted = ['numArrivals', 'numDepartures', 'numRejections',
              'simulationEndTime', 'avgWait', 'avgSojourn',
              'avgNumInSystem', 'avgNumInQueue',
              'utilization', 'serverShare']
    if save_flags['saveInterarrivalTimes']: wanted.append('interarrivalTimes')
    if save_flags['saveRejected']:          wanted.append('rejected')
    if save_flags['saveStartTimes']:        wanted.append('startTimes')
    if save_flags['saveServiceTimes']:
        wanted += ['serviceTimes', 'serviceTimesPerServer']
    if save_flags['saveWaitTimes']:         wanted.append('waitTimes')
    if save_flags['saveSojournTimes']:      wanted.append('sojournTimes')
    if save_flags['saveNumInSystem']:
        wanted += ['numInSystemT', 'numInSystemN']
    if save_flags['saveNumInQueue']:
        wanted += ['numInQueueT', 'numInQueueN']
    if save_flags['saveServerStatus']:
        wanted += ['serverStatusT', 'serverStatusN']
    return {key: everything[key] for key in wanted}
