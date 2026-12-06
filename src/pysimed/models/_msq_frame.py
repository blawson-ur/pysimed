''' MsqFrame: what the animation needs to know after each event of msq'''
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MsqFrame:
    ''' A snapshot of a multiple-server queue after one event

    The lists times, nums_in_system, nums_in_queue, nums_in_server and per_job
    are the simulation's own, which only grow, so a frame reads them up to its
    own n_times, num_arrivals and num_started and stays correct however far
    the simulation has since gone. The per-server tuples are copies.

    Parameters:
        time:            the simulation clock
        curr_system:     numbers of the jobs now in the system (numbered by
                         arrival, rejected arrivals included), in order of
                         arrival: the jobs in service, then those waiting
        new_dropped:     number of the job this event rejected (0 for none)
        new_served:      number of the job this event finished (0 for none)
        next_to_enter:   number of the next job to arrive
        progress:        how far along the run is, in [0, 1]
        num_rejections:  arrivals rejected so far
        num_servers:     number of servers
        server_busy:     whether each server is busy
        server_job:      the number of the job each server has (0 if idle)
        server_time:     when each busy server completes its job (when each
                         idle server last completed one)
        num_arrivals:    arrivals so far
        num_started:     jobs that have begun service so far
        num_departures:  jobs that have finished so far
        n_times:         how many entries of the series are known
        times:           times at which the number in the system changed
        nums_in_system:  the number in the system at those times
        nums_in_queue:   the number in the queue at those times
        nums_in_server:  the number of busy servers at those times
        per_job:         the simulation's per-job lists (interarrival_times,
                         rejected, start_times, wait_times, service_times)
        end_of_sim:      True for the last frame, which shows the whole run
    '''
    time:           float
    curr_system:    tuple[int, ...]
    new_dropped:    int
    new_served:     int
    next_to_enter:  int
    progress:       float
    num_rejections: int
    num_servers:    int
    server_busy:    tuple[bool, ...]
    server_job:     tuple[int, ...]
    server_time:    tuple[float, ...]
    num_arrivals:   int
    num_started:    int
    num_departures: int
    n_times:        int
    times:          Sequence[float]
    nums_in_system: Sequence[int]
    nums_in_queue:  Sequence[int]
    nums_in_server: Sequence[int]
    per_job:        dict[str, list[Any]]
    end_of_sim:     bool = False
