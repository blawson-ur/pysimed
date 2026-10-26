''' The next-event simulation behind msq: a single FIFO queue, many servers

The simulation is a stepwise object (one call to step() per event), so that
a visualization can later advance it on demand, back up through its history,
or run it to the end; the plain simulation just steps until it is done.

Jobs are numbered 1, 2, ... in order of arrival (rejected arrivals take a
number too). Servers are numbered 0, 1, ... here (s1, s2, ... for the user).
'''
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

SELECTIONS: tuple[str, ...] = ('LRU', 'LFU', 'CYC', 'RAN', 'ORD')


class MsqSimulation:
    ''' A multiple-server queue with one FIFO line, simulated event by event

    Parameters:
        num_servers:      number of servers
        selection:        how an idle server is chosen: 'LRU' (idle longest),
                          'LFU' (least busy so far), 'CYC' (cyclic after the
                          last one engaged), 'RAN' (at random) or 'ORD' (the
                          lowest numbered)
        interarrival:     function of the number in the system, giving the
                          time until the next arrival
        services:         one function of the number in the system per
                          server, giving a service time
        max_time:         simulated time at which to stop
        max_arrivals:     number of arrivals after which none are allowed
        max_departures:   number of departures at which to stop
        max_in_system:    most jobs the system holds; later arrivals are
                          rejected
    '''

    ############################################################################
    def __init__(self,
                 num_servers:    int,
                 selection:      str,
                 interarrival:   Callable[[int], float],
                 services:       Sequence[Callable[[int], float]],
                 max_time:       float,
                 max_arrivals:   float,
                 max_departures: float,
                 max_in_system:  float
                ) -> None:
        self.k:              int = num_servers
        self.selection:      str = selection
        self.interarrival:   Callable[[int], float] = interarrival
        self.services:       Sequence[Callable[[int], float]] = services
        self.max_time:       float = max_time
        self.max_arrivals:   float = max_arrivals
        self.max_departures: float = max_departures
        self.max_in_system:  float = max_in_system

        # event calendars: the next arrival, and one entry per server (its next
        # completion if busy, its last completion if idle)
        self.arr_time:  float = math.inf
        self.arr_open:  bool = False
        self.svr_time:  list[float] = [0.0] * self.k
        self.svr_busy:  list[bool] = [False] * self.k
        self.svr_job:   list[int] = [0] * self.k

        # state for the LFU and CYC rules
        self.area_per_server: list[float] = [0.0] * self.k   # service so far
        self.last_engaged:    int = -1

        # per arrival (rejected ones included)
        self.arr_times:     list[float] = []
        self.int_arr_times: list[float] = []
        self.balked:        list[bool] = []
        # per job that entered the system, in order of entry
        self.entry_times:   list[float] = []
        # per job that started service, in order of starting (which is the
        # order of entry, the line being first-in-first-out)
        self.wait_times:    list[float] = []
        self.svc_times:     list[float] = []
        self.server_of:     list[int] = []
        self.departed:      list[bool] = []
        self.start_index:   dict[int, int] = {}      # job number -> the above

        # the jobs now in the system, oldest first, and whether each is in
        # service rather than waiting
        self.curr_in_system:  list[int] = []
        self.curr_in_service: list[bool] = []

        # step functions of time, each changing value at the listed times
        self.times:     list[float] = [0.0]
        self.nums_sys:  list[int] = [0]
        self.nums_que:  list[int] = [0]
        self.nums_svr:  list[int] = [0]
        self.svr_times: list[list[float]] = [[0.0] for _ in range(self.k)]
        self.svr_nums:  list[list[int]] = [[0] for _ in range(self.k)]

        self.t:              float = 0.0
        self.num_in_system:  int = 0
        self.num_arrivals:   int = 0
        self.num_departures: int = 0
        self.num_rejects:    int = 0
        self.num_started:    int = 0
        self.finished:       bool = False      # stopped by reaching max_time

        # the first arrival is scheduled before anything happens
        self.cur_iar: float = self.interarrival(0)
        self.arr_time = self.t + self.cur_iar
        self.arr_open = True

    ############################################################################
    def done(self) -> bool:
        ''' Report whether the simulation has ended

        Returns:
            True once no further event will happen (bool)
        '''
        return (self.finished or self.t >= self.max_time
                or self.num_departures >= self.max_departures
                or not (self.arr_open or self.num_in_system > 0))

    ############################################################################
    def progress(self) -> float:
        ''' How far along the simulation is, by its limiting condition

        Returns:
            a fraction in [0, 1] (float)
        '''
        if self.max_time < math.inf:
            return min(1.0, self.t / self.max_time)
        if self.max_arrivals < self.max_departures:
            return min(1.0, self.num_arrivals / self.max_arrivals)
        return min(1.0, self.num_departures / self.max_departures)

    ############################################################################
    def step(self) -> None:
        ''' Process the next event: an arrival, a completion of service, or
        the end of the simulated time'''
        kind, s = self._next_event()
        self.t = self.arr_time if kind == 'a' else self.svr_time[s]
        if self.t > self.max_time:
            self._end_of_time()
        elif kind == 'a':
            self._arrival()
        else:
            self._departure(s)

    ############################################################################
    def _next_event(self) -> tuple[str, int]:
        ''' Find the event with the least time (the arrival wins a tie, then
        the lower numbered server)

        Returns:
            'a' and -1 for an arrival, or 's' and the server's index (tuple)
        '''
        least, kind, who = math.inf, '', -1
        if self.arr_open and self.arr_time < least:
            least, kind = self.arr_time, 'a'
        for i in range(self.k):
            if self.svr_busy[i] and self.svr_time[i] < least:
                least, kind, who = self.svr_time[i], 's', i
        return kind, who

    ############################################################################
    def _set_system(self, n: int) -> None:
        ''' Record the number in the system, and in queue and service, now

        Parameters:
            n: the number of jobs in the system
        '''
        self.times.append(self.t)
        self.nums_sys.append(n)
        self.nums_que.append(max(0, n - self.k))
        self.nums_svr.append(min(self.k, n))

    ############################################################################
    def _set_server(self, s: int, busy: int) -> None:
        ''' Record a server becoming busy (1) or idle (0) now

        Parameters:
            s:    the server's index
            busy: 1 or 0
        '''
        self.svr_times[s].append(self.t)
        self.svr_nums[s].append(busy)

    ############################################################################
    def _end_of_time(self) -> None:
        ''' The next event is past max_time: stop the clock there, and extend
        every step function to that time'''
        self.t = self.max_time
        self._set_system(self.nums_sys[-1])
        for s in range(self.k):
            self._set_server(s, self.svr_nums[s][-1])
        self.finished = True

    ############################################################################
    def _schedule_arrival(self) -> None:
        ''' Draw the next interarrival time and schedule that arrival, closing
        the arrival process if it is past max_time or max_arrivals is met'''
        self.cur_iar = self.interarrival(self.num_in_system)
        self.arr_time += self.cur_iar
        if self.arr_time >= self.max_time \
                or self.num_arrivals == self.max_arrivals:
            self.arr_open = False

    ############################################################################
    def _arrival(self) -> None:
        ''' Process an arrival: it enters the system (and starts service at
        once if a server is idle) or, if the system is full, is rejected'''
        self.arr_times.append(self.t)
        self.int_arr_times.append(self.cur_iar)
        self.num_arrivals += 1
        if self.num_in_system < self.max_in_system:
            self.balked.append(False)
            self.entry_times.append(self.t)
            self.num_in_system += 1
            self.curr_in_system.append(self.num_arrivals)
            self.curr_in_service.append(False)
            self._schedule_arrival()
            if self.num_in_system <= self.k:      # so a server is idle
                s = self._find_a_server()
                self._start_service(s, self.num_arrivals, 0.0)
                self.curr_in_service[-1] = True
        else:
            self.balked.append(True)
            self.num_rejects += 1
            self._schedule_arrival()
        self._set_system(self.num_in_system)

    ############################################################################
    def _start_service(self, s: int, job: int, wait: float) -> None:
        ''' Server s begins serving a job

        Parameters:
            s:    the server's index
            job:  the job's number
            wait: how long the job waited in the line
        '''
        service = self.services[s](self.num_in_system)
        self.svr_time[s] = self.t + service
        self.svr_busy[s] = True
        self.svr_job[s] = job
        self.start_index[job] = self.num_started
        self.wait_times.append(wait)
        self.svc_times.append(service)
        self.server_of.append(s)
        self.departed.append(False)
        self.num_started += 1
        self._set_server(s, 1)

    ############################################################################
    def _departure(self, s: int) -> None:
        ''' Process the completion of service by server s: the job leaves,
        and the server takes the job at the head of the line, if any

        Parameters:
            s: the server's index
        '''
        self.num_departures += 1
        self.num_in_system -= 1
        job = self.svr_job[s]
        pos = self.curr_in_system.index(job)
        assert self.curr_in_service[pos]
        del self.curr_in_system[pos]
        del self.curr_in_service[pos]
        self.svr_job[s] = 0
        self.departed[self.start_index[job]] = True
        self._set_system(self.num_in_system)

        # the service just completed counts toward the server's busy time
        self.area_per_server[s] += self.t - self.svr_times[s][-1]

        if self.num_in_system >= self.k:          # someone is waiting
            pos = self.curr_in_service.index(False)
            nxt = self.curr_in_system[pos]
            self.curr_in_service[pos] = True
            wait = self.t - self.entry_times[self.num_started]
            self._start_service(s, nxt, wait)
        else:
            self.svr_busy[s] = False
            self._set_server(s, 0)

    ############################################################################
    def _find_a_server(self) -> int:
        ''' Choose an idle server by the selection rule

        Returns:
            the server's index (int)
        '''
        idle = [i for i in range(self.k) if not self.svr_busy[i]]
        if not idle:
            raise RuntimeError('error in finding one idle server')
        rule = self.selection
        if rule == 'LRU':          # idle longest: the earliest last completion
            s = idle[0]
            for i in idle[1:]:
                if self.svr_time[i] < self.svr_time[s]:
                    s = i
            return s
        if rule == 'LFU':          # the least service so far
            s = idle[0]
            for i in idle[1:]:
                if self.area_per_server[i] < self.area_per_server[s]:
                    s = i
            return s
        if rule == 'CYC':          # first idle, starting after the last used
            for cnt in range(self.k):
                s = (self.last_engaged + 1 + cnt) % self.k
                if not self.svr_busy[s]:
                    break
            self.last_engaged = s
            return s
        if rule == 'RAN':
            from pysimed.generators import vunif
            # R draws its own stream (numServers + 1, i.e., ours: numServers);
            # with one server that is the service stream, so none is drawn
            if self.k == 1:
                return idle[0]
            u = vunif(1, 0.0, 1.0, stream=self.k)
            return idle[int(math.floor(len(idle) * u))]
        return idle[0]             # 'ORD'

    ############################################################################
    def results(self) -> dict[str, Any]:
        ''' Summarize the run (call once it is done)

        Returns:
            the statistics and every recorded series; the keys match R's
            (dict)
        '''
        from pysimed.stats import meanTPS
        for s in range(self.k):                  # all end at the same time
            if self.svr_times[s][-1] != self.t or len(self.svr_times[s]) == 1:
                self._set_server(s, self.svr_nums[s][-1])
        sojourn = [w + v for w, v, d in
                   zip(self.wait_times, self.svc_times, self.departed) if d]

        def mean(x: Sequence[float]) -> float:
            ''' Sample mean, NaN for no values (as R)

            Parameters:
                x: the values
            Returns:
                their mean (float)
            '''
            return sum(x) / len(x) if x else math.nan

        started = self.num_started
        return {
            'customerArrivals':   self.num_arrivals,
            'customerDepartures': self.num_departures,
            'simulationEndTime':  min(self.t, self.max_time),
            'avgWait':            mean(self.wait_times),
            'avgSojourn':         mean(sojourn),
            'avgNumInSystem':     meanTPS(self.times, self.nums_sys),
            'avgNumInQueue':      meanTPS(self.times, self.nums_que),
            'utilization':        [meanTPS(self.svr_times[s], self.svr_nums[s])
                                   for s in range(self.k)],
            'serverShare':        [self.server_of.count(s) / started
                                   if started else math.nan
                                   for s in range(self.k)],
            'entryTimes':         self.entry_times,
            'interarrivalTimes':  self.int_arr_times,
            'balked':             self.balked,
            'serviceTimes':       self.svc_times,
            'waitTimes':          self.wait_times,
            'sojournTimes':       sojourn,
            'serviceTimesPerServer':
                [[v for v, who in zip(self.svc_times, self.server_of)
                  if who == s] for s in range(self.k)],
            'numInSystemT':       self.times,
            'numInSystemN':       self.nums_sys,
            'numInQueueT':        self.times,
            'numInQueueN':        self.nums_que,
            'serverStatusT':      self.svr_times,
            'serverStatusN':      self.svr_nums,
        }
