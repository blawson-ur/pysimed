''' VisFrame: everything ssqvis's window shows at one pause of the animation'''
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

NAN: float = math.nan


@dataclass(frozen=True)
class Idf:
    ''' The inversion plot: the cdf of the interarrival or service times, with
    the u on the vertical axis and (once inverted) the variate on the
    horizontal axis

    Parameters:
        u:          the U(0,1) value
        x:          the variate, or NaN before u has been inverted
        is_arrival: True for the interarrival cdf, False for the service cdf
        title:      the distribution, e.g., "Exp (λ = 1)" (mathtext)
        gx_range:   the horizontal limits of the plot (0.01 and 0.99
                    quantiles)
        curve_x:    horizontal values of the cdf (the quantiles of 0, 0.001,
                    ..., 1; the last is infinite for an unbounded
                    distribution)
    '''
    u:          float
    x:          float
    is_arrival: bool
    title:      str
    gx_range:   tuple[float, float]
    curve_x:    Any


@dataclass(frozen=True)
class Calendar:
    ''' The event calendar box

    Parameters:
        arrival:    time of the next arrival (inf for none)
        completion: time of the next completion of service (inf for none)
        encircle:   draw a blue frame around (arrival, completion)
        highlight:  color (arrival, completion) yellow
    '''
    arrival:    float = 0.0
    completion: float = 0.0
    encircle:   tuple[bool, bool] = (False, False)
    highlight:  tuple[bool, bool] = (False, False)


@dataclass(frozen=True)
class Timeline:
    ''' The abbreviated timeline under the inversion plot

    Parameters:
        time:           the current time (left end of the timeline)
        max_time:       the length of time the timeline shows
        arrival:        the next arrival time (NaN for none)
        completion:     the next completion time (NaN for none)
        old_times:      the arrival and completion times just replaced (in
                        that order)
        new_time:       the time just generated (NaN for none)
        new_is_arrival: whether new_time is an arrival's, else a completion's
        inversion_line: draw the dashed line down from the inversion plot
                        at new_time
    '''
    time:           float = 0.0
    max_time:       float = 4.0
    arrival:        float = 0.0
    completion:     float = 0.0
    old_times:      tuple[float, ...] = ()
    new_time:       float = NAN
    new_is_arrival: bool = True
    inversion_line: bool = True


@dataclass(frozen=True)
class QueueVals:
    ''' What the queue picture shows (R's SSQVals)

    Parameters:
        time:             the clock
        ids_in_system:    numbers of the jobs in the system, the one in
                          service first
        id_next_to_enter: number of the next job to arrive
        id_just_served:   number of the job just served (0 for none)
        progress:         how far along the run is, in [0, 1]
        interarrival:     the next interarrival time (NaN if not generated)
        arrival:          the next arrival time (NaN if not generated)
        service:          the service time of the job in service (NaN if not
                          generated)
        completion:       its completion time (NaN if not generated)
    '''
    time:             float = 0.0
    ids_in_system:    tuple[int, ...] = ()
    id_next_to_enter: int = 1
    id_just_served:   int = 0
    progress:         float = 0.0
    interarrival:     float = NAN
    arrival:          float = NAN
    service:          float = NAN
    completion:       float = NAN


@dataclass(frozen=True)
class Stats:
    ''' The statistics tables: each entry is (current, average, sd), or None
    for "-"

    Parameters:
        n:         the number of departures (observations)
        in_system: n(t), time-averaged
        in_queue:  q(t), time-averaged
        in_server: x(t), time-averaged
        wait:      wait times, observation-based
        service:   service times, observation-based
        sojourn:   sojourn times, observation-based
    '''
    n:         int = 0
    in_system: tuple[float, float, float] = (0, 0, 0)
    in_queue:  tuple[float, float, float] = (0, 0, 0)
    in_server: tuple[float, float, float] = (0, 0, 0)
    wait:      tuple[float, float, float] | None = None
    service:   tuple[float, float, float] | None = None
    sojourn:   tuple[float, float, float] | None = None


@dataclass
class VisFrame:
    ''' A snapshot of the whole ssqvis window at one pause

    The top pane (chyron through timeline) changes stage by stage as an event
    is processed; the queue and the statistics change when R's animation
    redraws them. The lists times and nums_in_system are the simulation's
    own, which only grow, so a frame reads them up to its own n_times.

    Parameters:
        chyron:         the title bar over the top pane
        idf:            the inversion plot, or None for "No Active Generation"
        calendar:       the calendar box
        tease:          text of the yellow box under the calendar (the new
                        calendar time about to enter it), or None
        timeline:       the timeline
        box_u:          the U(0,1) value in the box at the right (NaN for no
                        box)
        box_new:        (title, value) of the generated variate's box, or
                        None
        box_when:       (title, text) of the new calendar time's box, or None
        queue:          the queue picture
        stats:          the statistics tables
        stats_changed:  which of the six table columns (n(t), q(t), x(t),
                        wait, service, sojourn) just changed (yellow)
        n_times:        how many entries of times and nums_in_system the
                        skyline shows
        times:          times at which the number in the system changed
        nums_in_system: the number in the system at those times
        end_of_sim:     True for the last frame, which shows the whole run
        jump_job:       the number of the arrival being processed, on the
                        first frame of its event (0 for any other frame)
        per_job:        the simulation's per-job lists (arrival_times,
                        interarrival_times, start_times, wait_times,
                        service_times)
        num_arrivals:   arrivals so far
        num_departures: departures so far
        time:           the simulation clock
        num_started:    jobs that have begun service so far
    '''
    chyron:         str = ''
    idf:            Idf | None = None
    calendar:       Calendar = field(default_factory=Calendar)
    tease:          str | None = None
    timeline:       Timeline = field(default_factory=Timeline)
    box_u:          float = NAN
    box_new:        tuple[str, float] | None = None
    box_when:       tuple[str, str] | None = None
    queue:          QueueVals = field(default_factory=QueueVals)
    stats:          Stats = field(default_factory=Stats)
    stats_changed:  tuple[bool, ...] = (False,) * 6
    n_times:        int = 1
    times:          Sequence[float] = (0.0,)
    nums_in_system: Sequence[int] = (0,)
    end_of_sim:     bool = False
    jump_job:       int = 0
    per_job:        dict[str, list[Any]] = field(default_factory=dict)
    num_arrivals:   int = 0
    num_departures: int = 0
    time:           float = 0.0
    num_started:    int = 0
