''' The simulation behind ssqvis: R's main loop, as a generator that pauses

R's ssqvis animates an event-driven simulation of a single-server queue,
pausing (PauseCurrPlot) at each step of handling each event: generating a
U(0,1), inverting it, computing the new calendar time, placing it on the
calendar, and so on. Here the simulation is a generator that yields a
snapshot of the whole window (a VisFrame) at each of those pauses. The
animation pulls the frames as the user steps, and may send back a command:

    'quit'     stop the simulation where it is (R's "q")
    'end'      run to the end without building frames (R's "e")
    'jump:N'   run, without building frames, to the arrival of job N (R's "j")
'''
from __future__ import annotations

import dataclasses
import math
from collections.abc import Generator
from typing import Any

import numpy as np

from pysimed.models._ssqvis_frame import (NAN, Calendar, Idf, QueueVals, Stats,
                                          Timeline, VisFrame)

Simulation = Generator[VisFrame, 'str | None', 'dict[str, Any]']

# the steps (R's SpecifyEventSteps messages) shown in the chyron, keyed by the
# process: 0 initializes the calendar; 1 handles an arrival to an idle server;
# 2 generates the next arrival after process 1; 3 handles an arrival to a
# busy server; 4 handles a completion with jobs waiting
MESSAGES: dict[int, tuple[str, str, str, str, str, str]] = {
    0: ('Initialize Calendar',
        'Initially, Impossible Events',
        'Generate U(0, 1) For 1st Interarrival',
        'Generate 1st Interarrival Time By Inverting',
        'Compute 1st Arrival Time',
        'Place 1st Arrival Time On Calendar'),
    1: ('Process Arrival (Server Idle)',
        'Check Calendar Times For Minimum Time',
        'Generate U(0, 1) For Next Service Time',
        'Compute Next Service Time By Inverting',
        'Compute Next Completion Time',
        'Place Next Completion Time On Calendar'),
    2: ('Process Arrival',
        'Check Calendar Times For Minimum Time',
        'Generate U(0, 1) For Next Interarrival Time',
        'Compute Next Interarrival Time By Inverting',
        'Compute Next Arrival Time',
        'Place Next Arrival Time On Calendar'),
    3: ('Process Arrival (System Not Empty)',
        'Check Calendar Times For Minimum Time',
        'Generate U(0, 1) For Next Interarrival Time',
        'Compute Next Interarrival Time By Inverting',
        'Compute Next Arrival Time',
        'Place Next Arrival Time On Calendar'),
    4: ('Process Completion (Queue Not Empty)',
        'Check Calendar Times For Minimum Time',
        'Generate U(0, 1) For Next Service Time',
        'Compute Next Service Time By Inverting',
        'Compute Next Completion Time',
        'Place Next Completion Time On Calendar'),
}

MIN_TIME_TITLE: str = ('Determine Next Event Type : Find Minimum Time On '
                       'Calendar')


################################################################################
class Process:
    ''' A default interarrival or service process, with what the inversion
    plot needs to draw it

    Parameters:
        kind:       'M' (exponential) or 'G' (uniform)
        is_arrival: True for the interarrival process, False for service
    '''

    ############################################################################
    def __init__(self, kind: str, is_arrival: bool) -> None:
        self.kind:       str = kind
        self.is_arrival: bool = is_arrival
        self.stream:     int = 0 if is_arrival else 1
        if kind == 'M':
            self.rate: float = 1.0 if is_arrival else 10 / 9
            self.title: str = rf'Exp ($\lambda$ = {round(self.rate, 3):g})'
        else:
            self.high: float = 2.0 if is_arrival else 1.8
            self.title = f'Unif (a = 0, b = {round(self.high, 3):g})'

    ############################################################################
    def draw(self) -> tuple[float, float]:
        ''' Generate one U(0,1) and its inversion

        Returns:
            (u, x) (tuple)
        '''
        from pysimed.generators import vexp, vunif
        if self.kind == 'M':
            both = vexp(1, rate=self.rate, stream=self.stream, asDict=True)
        else:
            both = vunif(1, min_=0.0, max_=self.high, stream=self.stream,
                         asDict=True)
        return float(both['u']), float(both['x'])        # type: ignore

    ############################################################################
    def quantile(self, p: Any) -> Any:
        ''' The quantile function

        Parameters:
            p: probabilities in [0, 1]
        Returns:
            the quantiles (array)
        '''
        from scipy.stats import expon, uniform
        p = np.asarray(p, float)
        if self.kind == 'M':
            return expon.ppf(p, scale=1 / self.rate)
        return uniform.ppf(p, loc=0, scale=self.high)


################################################################################
def mean_sd(values: list[float]) -> tuple[float, float, float] | None:
    ''' R's GetBOOAvg: the latest value, the mean and the sample standard
    deviation of observation-based values

    Parameters:
        values: the values so far
    Returns:
        (latest, mean, sd), or None if there are none (tuple or None)
    '''
    if not values:
        return None
    sd = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return values[-1], float(np.mean(values)), sd


################################################################################
class VisSimulation:
    ''' R's ssqvis main(): the simulation loop with its pauses

    Parameters:
        ia:             the interarrival process
        svc:            the service process
        max_time:       simulated time at which to stop
        max_arrivals:   number of arrivals after which no more are allowed
        max_departures: number of departures at which to stop
        max_events:     events shown at a time in the skyline
        bar:            a DeferredBar to count progress into, or None
        building:       whether to build frames (False: only the last)
    '''

    ############################################################################
    def __init__(self,
                 ia:             Process,
                 svc:            Process,
                 max_time:       float,
                 max_arrivals:   float,
                 max_departures: float,
                 max_events:     int,
                 bar:            Any,
                 building:       bool
                ) -> None:
        self.ia, self.svc = ia, svc
        self.max_time, self.max_arrivals = max_time, max_arrivals
        self.max_departures, self.max_events = max_departures, max_events
        self.bar = bar
        self.shown = 0                       # progress shown, out of 1000
        self.building = building
        self.skip_to = 0                     # arrival to resume frames at
        self.quit = False
        self.jump_next = 0                   # arrival the next frame starts

        # R's per-job vectors, one entry per job (index 0 is job 1)
        self.arr_times:   list[float] = []
        self.int_arr:     list[float] = []
        self.start_times: list[float] = []
        self.wait_times:  list[float] = []
        self.service_times: list[float] = []

        # the system's history
        self.times:       list[float] = [0.0]
        self.nums_sys:    list[int] = [0]
        self.nums_que:    list[int] = [0]
        self.nums_svr:    list[int] = [0]
        self.times_server: list[float] = [0.0]
        self.nums_server: list[int] = [0]

        self.ids: list[int] = []             # jobs in the system, in order
        self.t = 0.0
        self.num_in_system = 0
        self.num_arrivals = 0
        self.num_started = 0
        self.num_departures = 0
        self.id_just_served = 0
        self.cur_ia = 0.0                    # latest interarrival time
        self.cur_svc = 0.0                   # latest service time
        self.arr_cal_time, self.arr_open = math.inf, False
        self.svr_cal_time, self.svr_busy = 0.0, False

        # what R's setDraw... functions remember: the queue, calendar and
        # timeline values, and the last statistics drawn
        self.qv = QueueVals()
        self.cal = Calendar()
        self.tl = Timeline()
        self.last_stats: Stats | None = Stats()
        self.fresh = False

        # the window as drawn now
        self.scr = VisFrame(chyron='Initialize Calendar')
        self.sky_n = 1
        self.end_of_sim = False

    # -- the screen ----------------------------------------------------------
    ############################################################################
    def snapshot(self) -> VisFrame:
        ''' A copy of the window as it is

        Returns:
            the frame (VisFrame)
        '''
        frame = dataclasses.replace(
            self.scr, n_times=self.sky_n, times=self.times,
            nums_in_system=self.nums_sys, end_of_sim=self.end_of_sim,
            jump_job=self.jump_next, num_arrivals=self.num_arrivals,
            num_departures=self.num_departures,
            time=self.t, num_started=self.num_started,
            per_job=dict(arrival_times=self.arr_times,
                         interarrival_times=self.int_arr,
                         start_times=self.start_times,
                         wait_times=self.wait_times,
                         service_times=self.service_times))
        self.jump_next = 0
        return frame

    ############################################################################
    def pause(self) -> Generator[VisFrame, 'str | None', None]:
        ''' R's PauseCurrPlot: show the window and wait for the user

        Yields a frame if frames are being built, and acts on the command
        sent back (see the module's comments).
        '''
        if not self.building:
            return
        command = yield self.snapshot()
        if command == 'quit':
            self.quit = True
        elif command == 'end':
            self.building = False
        elif command is not None and command.startswith('jump:'):
            self.skip_to = int(command[5:])
            self.building = False

    ############################################################################
    def progress(self) -> float:
        ''' R's getCurrProgress

        Returns:
            how far along the run is, in [0, 1] (float)
        '''
        return min(1.0, max(self.num_departures / self.max_departures,
                            self.num_arrivals / self.max_arrivals,
                            self.t / self.max_time))

    ############################################################################
    def count_progress(self) -> None:
        ''' Count the run's progress into the progress bar'''
        if self.bar is not None:
            now = int(1000 * self.progress())
            if now > self.shown:
                self.bar.update(now - self.shown)
                self.shown = now

    # -- states drawn from the simulation -------------------------------------
    ############################################################################
    def current_queue(self) -> QueueVals:
        ''' R's drawCurrQueue values, from the simulation's state

        Returns:
            what the queue picture shows now (QueueVals)
        '''
        nxt = self.num_arrivals + 1
        iar = self.int_arr[nxt - 1] if nxt <= len(self.int_arr) else NAN
        svc = NAN
        if self.ids and self.ids[0] <= len(self.service_times):
            svc = self.service_times[self.ids[0] - 1]
        arr = iar if math.isnan(iar) else self.arr_cal_time
        cmp = svc if math.isnan(svc) else self.svr_cal_time
        return QueueVals(self.t, tuple(self.ids), nxt, self.id_just_served,
                         self.progress(), iar, arr, svc, cmp)

    ############################################################################
    def tps(self, series: list[int]) -> tuple[float, float, float]:
        ''' R's GetTPSAvg: the latest value, the time average and the
        time-weighted standard deviation

        Parameters:
            series: the number in system, queue or server at self.times
        Returns:
            (latest, average, sd) (tuple)
        '''
        from pysimed.stats import meanTPS, sdTPS
        n = len(self.times)
        if n == 1:
            return series[-1], float(series[-1]), 0.0
        sd = sdTPS(self.times[:n], series[:n])
        return series[-1], meanTPS(self.times[:n], series[:n]), \
            0.0 if math.isnan(sd) else sd

    ############################################################################
    def current_stats(self) -> Stats:
        ''' R's drawCurrStatsTable values

        Returns:
            the statistics now (Stats)
        '''
        k = self.num_departures
        sojourn = [w + s for w, s in zip(self.wait_times[:k],
                                         self.service_times[:k])]
        return Stats(k, self.tps(self.nums_sys), self.tps(self.nums_que),
                     self.tps(self.nums_svr),
                     mean_sd(self.wait_times[:k]),
                     mean_sd(self.service_times[:k]), mean_sd(sojourn))

    ############################################################################
    def draw_queue_skyline_stats(self,
                                 force:      bool = False,
                                 end_of_sim: bool = False
                                ) -> None:
        ''' R's drawQueueSkylineStats: redraw the queue, the skyline and the
        statistics tables from the simulation

        The statistics are yellow where they changed since they were last
        drawn; R draws them only if they changed or are fresh.

        Parameters:
            force:      draw even if the statistics have not changed
            end_of_sim: this is the last drawing
        '''
        if not self.building and not force:
            return
        self.qv = self.current_queue()
        self.sky_n = len(self.times)
        self.end_of_sim = end_of_sim
        stats = self.current_stats()
        changed: tuple[bool, ...] = (False,) * 6
        if stats == self.last_stats:
            if not force and not self.fresh:
                self.scr = dataclasses.replace(self.scr, queue=self.qv)
                return
            self.fresh = False
        else:
            self.fresh = True
            old = self.last_stats or Stats()
            changed = tuple(a != b for a, b in (
                (stats.in_system, old.in_system),
                (stats.in_queue, old.in_queue),
                (stats.in_server, old.in_server),
                (stats.wait, old.wait), (stats.service, old.service),
                (stats.sojourn, old.sojourn)))
        self.last_stats = stats
        self.scr = dataclasses.replace(self.scr, queue=self.qv, stats=stats,
                                       stats_changed=changed)

    # -- drawing the steps ---------------------------------------------------
    ############################################################################
    def set(self, **changes: Any) -> None:
        ''' Change what the top pane shows

        Parameters:
            changes: VisFrame fields and their new values
        '''
        self.scr = dataclasses.replace(self.scr, **changes)

    ############################################################################
    def draw_queue(self) -> None:
        ''' R's DrawCurrQueue: redraw the queue picture from its values'''
        self.set(queue=self.qv)

    ############################################################################
    def inversion_process(self,
                          process:     int,
                          is_arrival:  bool,
                          advance:     bool,
                          arr_time:    float,
                          cmp_time:    float,
                          u:           float,
                          x:           float
                         ) -> Generator[VisFrame, 'str | None', None]:
        ''' R's DrawInversionProcess: the steps of generating one time

        Parameters:
            process:    which process (0 to 4; see MESSAGES)
            is_arrival: whether an interarrival (True) or a service time
            advance:    whether the clock advances in this step
            arr_time:   next arrival time on the calendar (0 for none yet)
            cmp_time:   next completion time on the calendar (0 for none yet)
            u:          the U(0,1) generated
            x:          its inversion
        '''
        msg = MESSAGES[process]
        proc = self.ia if is_arrival else self.svc
        t = 0.0 if process == 0 else self.t
        arr0 = math.inf if arr_time == 0 else arr_time
        cmp0 = math.inf if cmp_time == 0 else cmp_time
        # (one width for both processes, so that the plot and the timeline
        # do not change scale from the interarrival to the service time;
        # R's is each process's own 0.01 and 0.99 quantiles)
        both = (self.ia, self.svc)
        gx = (min(float(p.quantile(0.01)) for p in both),
              max(float(p.quantile(0.99)) for p in both))
        curve = proc.quantile(np.linspace(0, 1, 1001))
        kind = 'r' if is_arrival else 's'
        when = 'a' if is_arrival else 'c'

        def idf(value: float) -> Idf:
            return Idf(u, value, is_arrival, proc.title, gx, curve)

        # setup: the clean window for this event
        self.set(chyron=msg[0] if t == 0 else 'Advance System Clock',
                 idf=None, calendar=Calendar(arr0, cmp0), tease=None,
                 timeline=Timeline(t, gx[1], arr0, cmp0), box_u=NAN,
                 box_new=None, box_when=None)
        if advance:
            yield from self.pause()
            if self.quit:
                return

        # stage 1: the calendar's times, the next event to come from it
        self.set(chyron=f'{msg[0]} : {msg[1]}',
                 calendar=Calendar(arr0, cmp0, (t == 0 or is_arrival,
                                                t == 0 or not is_arrival)))
        if t == 0:
            yield from self.pause()
            if self.quit:
                return

        # stage 2: generate the U(0,1) and put it on the cdf
        cal = self.scr.calendar
        if t == 0:
            cal = Calendar(arr0, cmp0, (is_arrival, not is_arrival))
        self.set(chyron=f'{msg[0]} : {msg[2]}', calendar=cal, idf=idf(NAN),
                 timeline=Timeline(t, gx[1], arr0, cmp0), box_u=u)
        yield from self.pause()
        if self.quit:
            return

        # stage 3: invert it
        self.set(chyron=f'{msg[0]} : {msg[3]}', idf=idf(x),
                 box_new=(f'New {kind}', x))
        self.qv = dataclasses.replace(self.qv, interarrival=x) if is_arrival \
            else dataclasses.replace(self.qv, service=x)
        self.draw_queue()
        yield from self.pause()
        if self.quit:
            return

        # stage 4: the new time on the timeline, about to enter the calendar
        self.set(chyron=f'{msg[0]} : {msg[4]}',
                 box_when=(f'New {when}', f'{_pround(t)} + {kind}'),
                 timeline=Timeline(t, gx[1], arr0, cmp0, new_time=t + x,
                                   new_is_arrival=is_arrival),
                 tease=f'{when} = {_pround(t + x)}')
        self.qv = dataclasses.replace(self.qv, arrival=t + x) if is_arrival \
            else dataclasses.replace(self.qv, completion=t + x)
        self.draw_queue()
        yield from self.pause()
        if self.quit:
            return

        # stage 5: put it on the calendar
        arr1 = t + x if is_arrival else arr0
        cmp1 = t + x if not is_arrival else cmp0
        self.cal = dataclasses.replace(self.cal, arrival=arr1,
                                       completion=cmp1)
        self.set(chyron=f'{msg[0]} : {msg[5]}', tease=None,
                 calendar=Calendar(arr1, cmp1, (is_arrival, not is_arrival),
                                   (is_arrival, not is_arrival)),
                 timeline=Timeline(t, gx[1], arr1, cmp1, (arr0, cmp0),
                                   inversion_line=False))
        yield from self.pause()
        if self.quit:
            return

        # stage 6: clear the generation
        self.tl = Timeline(t, gx[1], arr1, cmp1)
        self.set(idf=None, box_u=NAN, box_new=None, box_when=None,
                 calendar=Calendar(arr1, cmp1), timeline=self.tl,
                 chyron='Initialization Complete : Begin Event Loop')
        if process == 0:
            yield from self.pause()
            if self.quit:
                return

        # stage 7: what comes next
        if t == 0 or cmp1 < math.inf:
            min_is_arrival = arr1 < cmp1 and arr1 != math.inf
            self.set(chyron=MIN_TIME_TITLE,
                     timeline=dataclasses.replace(self.tl,
                                                  inversion_line=False),
                     calendar=Calendar(arr1, cmp1, (min_is_arrival,
                                                    not min_is_arrival)))
        else:
            self.set(chyron='Process Arrival : Generate New Service Time',
                     timeline=dataclasses.replace(self.tl,
                                                  inversion_line=False),
                     calendar=Calendar(arr1, cmp1, (False, True)))

    ############################################################################
    def generate(self,
                 process:    int,
                 is_arrival: bool,
                 advance:    bool = True,
                 pre_draw:   bool = True
                ) -> Generator[VisFrame, 'str | None', float]:
        ''' R's specifyCurrentEventSteps/SpecifyEventSteps: generate one time
        (an interarrival or a service time), showing the steps if building

        Parameters:
            process:    which process (0 to 4)
            is_arrival: interarrival (True) or service (False)
            advance:    whether the clock advances in this step
            pre_draw:   redraw the queue, skyline and statistics first (not
                        done when initializing the calendar)
        Returns:
            the time generated (float)
        '''
        if pre_draw:
            self.draw_queue_skyline_stats()
        u, x = (self.ia if is_arrival else self.svc).draw()
        if self.building:
            arr = math.inf if self.cur_ia == math.inf else self.arr_cal_time
            cmp = math.inf if self.cur_svc == math.inf else self.svr_cal_time
            yield from self.inversion_process(
                process, is_arrival, advance, 0 if process == 0 else arr,
                0 if process == 0 else cmp, u, x)
        return x

    ############################################################################
    def service_impossible(self) -> Generator[VisFrame, 'str | None', None]:
        ''' R's DrawServiceAsImpossible: process 5, the server goes idle and
        its completion leaves the calendar'''
        self.draw_queue_skyline_stats()
        if not self.building:
            return
        arr_time = math.inf if self.cur_ia == math.inf else self.arr_cal_time
        cmp_time = math.inf if self.cur_svc == math.inf else self.svr_cal_time
        self.set(chyron='Advance System Clock', idf=None, tease=None,
                 box_u=NAN, box_new=None, box_when=None,
                 calendar=Calendar(self.cal.arrival, self.cal.completion,
                                   (False, True)),
                 timeline=dataclasses.replace(self.tl, time=cmp_time))
        yield from self.pause()
        if self.quit:
            return
        self.cal = dataclasses.replace(self.cal, completion=math.inf)
        self.tl = dataclasses.replace(self.tl, time=cmp_time,
                                      completion=NAN)
        self.set(chyron='Process Completion (Queue Empty) : Remove Expired '
                        'Completion From Calendar',
                 calendar=Calendar(self.cal.arrival, math.inf,
                                   (False, False), (False, True)),
                 timeline=dataclasses.replace(self.tl, new_time=cmp_time,
                                              inversion_line=False))
        yield from self.pause()
        if self.quit:
            return
        if arr_time != math.inf:
            self.set(chyron=MIN_TIME_TITLE,
                     timeline=dataclasses.replace(self.tl,
                                                  inversion_line=False),
                     calendar=Calendar(self.cal.arrival, self.cal.completion,
                                       (True, False)))
        yield from self.pause()

    ############################################################################
    def arrival_impossible(self) -> Generator[VisFrame, 'str | None', None]:
        ''' R's DrawArrivalAsImpossible: process 6, no more arrivals are
        allowed, so the next arrival leaves the calendar'''
        self.draw_queue_skyline_stats()
        if not self.building:
            return
        arr_time = math.inf if self.cur_ia == math.inf else self.arr_cal_time
        self.set(chyron='Advance System Clock', idf=None, tease=None,
                 box_u=NAN, box_new=None, box_when=None,
                 calendar=Calendar(self.cal.arrival, self.cal.completion,
                                   (True, False)),
                 timeline=dataclasses.replace(self.tl, time=arr_time))
        yield from self.pause()
        if self.quit:
            return
        self.cal = dataclasses.replace(self.cal, arrival=math.inf)
        self.tl = dataclasses.replace(self.tl, time=arr_time, arrival=NAN)
        self.set(chyron='Finalizing Arrival : Cease Further Arrival '
                        'Generations',
                 calendar=Calendar(math.inf, self.cal.completion,
                                   (False, False), (True, False)),
                 timeline=dataclasses.replace(self.tl, new_time=arr_time,
                                              inversion_line=False))
        yield from self.pause()
        if self.quit:
            return
        self.set(chyron='Progressing Simulation : Awaiting Next Service')
        yield from self.pause()

    # -- the simulation ------------------------------------------------------
    ############################################################################
    def set_system_state(self, time: float, num_in_system: int) -> None:
        ''' R's SetSystemState

        Parameters:
            time:          the time of the change
            num_in_system: the number in the system after it
        '''
        self.times.append(time)
        self.nums_sys.append(num_in_system)
        self.nums_que.append(max(0, num_in_system - 1))
        self.nums_svr.append(min(1, num_in_system))

    ############################################################################
    def set_server_state(self, time: float, num_in_service: int) -> None:
        ''' R's SetServerState

        Parameters:
            time:           the time of the change
            num_in_service: 1 if the server is now busy, else 0
        '''
        self.times_server.append(time)
        self.nums_server.append(num_in_service)

    ############################################################################
    def next_event(self) -> tuple[str, float]:
        ''' R's getNextEvent

        Returns:
            ('a' or 's', its time) (tuple)
        '''
        best, kind = math.inf, 'a'
        if self.arr_open and self.arr_cal_time < best:
            best, kind = self.arr_cal_time, 'a'
        if self.svr_busy and self.svr_cal_time < best:
            best, kind = self.svr_cal_time, 's'
        return kind, best

    ############################################################################
    def run(self) -> Simulation:
        ''' Run the simulation, pausing as R's animation does

        Returns:
            (the generator's return value) the simulation's statistics (dict)
        '''
        from pysimed.stats import meanTPS

        # draw the initial window, then initialize the calendar (process 0)
        self.draw_queue_skyline_stats(force=True)
        self.cur_ia = yield from self.generate(0, True, True, pre_draw=False)
        quitting = self.quit
        self.arr_cal_time, self.arr_open = self.cur_ia, True
        self.int_arr.append(self.cur_ia)
        self.arr_times.append(self.cur_ia)
        if self.building and not self.quit:
            self.qv = QueueVals(
                0.0, (), 1, 0, 0.0, self.cur_ia, self.cur_ia, NAN, NAN)
            self.set(queue=self.qv)
            yield from self.pause()          # R's "After Initial Drawing"
        quitting = quitting or self.quit

        while (not quitting and self.t < self.max_time
               and self.num_departures < self.max_departures
               and (self.arr_open or self.num_in_system > 0)):
            self.id_just_served = 0
            kind, new_time = self.next_event()
            self.t = new_time

            # the end of the run
            if self.t > self.max_time \
                    or self.num_departures >= self.max_departures:
                if self.t > self.max_time:
                    self.t = self.max_time
                self.set_system_state(self.t, self.nums_sys[-1])
                self.set_server_state(self.t, self.nums_server[-1])
                break

            if kind == 'a':
                self.arrival_event_start()
                yield from self.arrival(quitting)
            else:
                yield from self.departure()
            if self.quit:
                break

            # the end of the cycle: update the timeline, then the window
            cur_arr = math.inf if self.t >= self.arr_cal_time \
                else self.arr_cal_time
            cur_cmp = math.inf if self.t >= self.svr_cal_time \
                else self.svr_cal_time
            self.tl = dataclasses.replace(self.tl, time=self.t,
                                          arrival=cur_arr,
                                          completion=cur_cmp)
            self.cal = dataclasses.replace(self.cal, arrival=cur_arr,
                                           completion=cur_cmp)
            if self.building:
                self.set(timeline=self.tl)
                self.draw_queue_skyline_stats()
                yield from self.pause()
                if self.quit:
                    break
            self.count_progress()

        # ensure the bar runs through the end, whichever limit ended the run
        if self.bar is not None:
            self.bar.update(1000 - self.shown)
            self.shown = 1000
            self.bar.close()

        return (yield from self.finish(meanTPS))

    ############################################################################
    def arrival_event_start(self) -> None:
        ''' The bookkeeping of an arrival (before its steps)'''
        self.num_arrivals += 1
        self.arr_times[self.num_arrivals - 1] = self.t
        self.num_in_system += 1
        if self.skip_to and self.num_arrivals == self.skip_to:
            self.building, self.skip_to = True, 0
        if self.building:
            self.jump_next = self.num_arrivals
        self.ids.append(self.num_arrivals)
        self.set_system_state(self.t, self.num_in_system)

    ############################################################################
    def arrival(self, _quitting: bool) -> Generator[VisFrame,
                                                     'str | None', None]:
        ''' Process an arrival (R's event type 'a'), after its bookkeeping'''
        if self.num_in_system == 1:
            self.cur_svc = yield from self.generate(1, False)
            if self.quit:
                return
            self.svr_cal_time, self.svr_busy = self.t + self.cur_svc, True
            self.start_times.append(self.t)
            self.wait_times.append(0.0)
            self.service_times.append(self.cur_svc)
            self.num_started += 1
            self.set_server_state(self.t, 1)

        if self.arr_cal_time >= self.max_time \
                or self.num_arrivals == self.max_arrivals:
            self.arr_open = False

        if self.num_arrivals < self.max_arrivals:
            if self.num_in_system == 1:
                self.cur_ia = yield from self.generate(2, True,
                                                       advance=False)
            else:
                self.cur_ia = yield from self.generate(3, True)
            if self.quit:
                return
            self.arr_cal_time += self.cur_ia
            self.int_arr.append(self.cur_ia)
            self.arr_times.append(self.arr_cal_time)
        else:
            yield from self.arrival_impossible()
            if self.quit:
                return
            self.cur_ia = math.inf

    ############################################################################
    def departure(self) -> Generator[VisFrame, 'str | None', None]:
        ''' Process a departure (R's event type 's')'''
        self.num_departures += 1
        self.num_in_system -= 1
        self.id_just_served = self.ids.pop(0)
        self.set_system_state(self.t, self.num_in_system)
        if self.num_in_system > 0:
            self.cur_svc = yield from self.generate(4, False)
            if self.quit:
                return
            self.svr_cal_time = self.t + self.cur_svc
            self.start_times.append(self.t)
            self.wait_times.append(
                self.t - self.arr_times[self.ids[0] - 1])
            self.service_times.append(self.cur_svc)
            self.num_started += 1
            self.set_server_state(self.t, 1)
        else:
            self.svr_busy = False
            self.set_server_state(self.t, 0)
            yield from self.service_impossible()
            if self.quit:
                return
            self.cur_svc = math.inf

    ############################################################################
    def finish(self, mean_tps: Any) -> Simulation:
        ''' The end of the run: the final window, the statistics

        Parameters:
            mean_tps: meanTPS
        Returns:
            (the generator's return value) the statistics (dict)
        '''
        # R's quit adds the last busy/idle stretch of the server
        if self.quit and self.t > 0:
            self.times_server.append(self.t)
            self.nums_server.append(self.nums_server[-1])

        # the last window: the whole run
        self.end_of_sim = True
        self.draw_queue_skyline_stats(force=True, end_of_sim=True)
        self.set(chyron='Execution Finished', idf=None, tease=None,
                 box_u=NAN, box_new=None, box_when=None,
                 calendar=Calendar(self.cal.arrival, self.cal.completion),
                 timeline=dataclasses.replace(self.tl, time=self.t,
                                              arrival=NAN, completion=NAN,
                                              old_times=(), new_time=NAN))
        yield self.snapshot()
        return self.results(mean_tps)

    ############################################################################
    def results(self, mean_tps: Any) -> dict[str, Any]:
        ''' R's ssqvis results

        Parameters:
            mean_tps: meanTPS
        Returns:
            the statistics (dict)
        '''
        k = self.num_departures
        wait, service = self.wait_times[:k], self.service_times[:k]
        sojourn = [w + s for w, s in zip(wait, service)]
        mean = lambda v: sum(v) / len(v) if v else math.nan      # noqa: E731
        times = self.times

        def average(t: list[float], n: list[int]) -> float:
            ''' A time average; 0 if the run stopped before anything
            happened, as R reports'''
            return mean_tps(t, n) if len(t) > 1 else 0.0

        return {
            'numArrivals':       self.num_arrivals,
            'numDepartures':     k,
            'simulationEndTime': min(self.t, self.max_time),
            'avgWait':           mean(wait),
            'avgSojourn':        mean(sojourn),
            'avgNumInSystem':    average(times, self.nums_sys),
            'avgNumInQueue':     average(times, self.nums_que),
            'utilization':       average(self.times_server, self.nums_server),
            'interarrivalTimes': self.int_arr[:self.num_arrivals],
            'serviceTimes':      service,
            'waitTimes':         wait,
            'sojournTimes':      sojourn,
            'numInSystemT':      times,
            'numInSystemN':      self.nums_sys,
            'numInQueueT':       times,
            'numInQueueN':       self.nums_que,
            'serverStatusT':     self.times_server,
            'serverStatusN':     self.nums_server,
        }


################################################################################
def _pround(x: float) -> str:
    ''' R's pround: a whole number as it is, otherwise rounded to 3 places

    Parameters:
        x: the number
    Returns:
        the text (str)
    '''
    if x == math.floor(x):
        return str(int(x)) if math.isfinite(x) else 'Inf'
    return f'{round(x, 3):.3f}'
