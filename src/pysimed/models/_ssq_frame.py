''' SsqFrame: what the animation needs to know after each event of ssq'''
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SsqFrame:
    ''' A snapshot of a single-server queue after one event

    The lists times, nums_in_system and per_job are the simulation's own, which
    only grow, so a frame reads them up to its own n_times, num_arrivals and
    num_started and stays correct however far the simulation has since gone.

    Parameters:
        time:           the simulation clock
        curr_system:    numbers of the jobs now in the system (numbered by
                        arrival, rejected arrivals included), the job in
                        service first
        new_dropped:    number of the job this event rejected (0 for none)
        new_served:     number of the job this event finished (0 for none)
        next_to_enter:  number of the next job to arrive
        progress:       how far along the run is, in [0, 1]
        num_rejections: arrivals rejected so far
        service_time:   the service time of the job in service
        completion_time: when that job completes service (nan if idle)
        num_arrivals:   arrivals so far
        num_started:    jobs that have begun service so far
        num_departures: jobs that have finished so far
        n_times:        how many entries of times and nums_in_system are known
        times:          times at which the number in the system changed
        nums_in_system: the number in the system at those times
        per_job:        the simulation's per-job lists (interarrival_times,
                        rejected, start_times, wait_times, service_times)
        end_of_sim:     True for the last frame, which shows the whole run
    '''
    time:           float
    curr_system:    tuple[int, ...]
    new_dropped:    int
    new_served:     int
    next_to_enter:  int
    progress:       float
    num_rejections: int
    service_time:   float
    num_arrivals:   int
    num_started:    int
    num_departures: int
    n_times:        int
    times:          Sequence[float]
    nums_in_system: Sequence[int]
    per_job:        dict[str, list[Any]]
    end_of_sim:     bool = False
    completion_time: float = math.nan
