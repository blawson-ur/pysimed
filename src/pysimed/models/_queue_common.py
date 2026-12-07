''' What the animations of ssq, msq and ssqvis share: the window's geometry,
the text R prints, the title over the queue, and the recorder

The simulations themselves know nothing of drawing. Each is a generator
that yields a snapshot (SsqFrame, MsqFrame) after each event; here a
recorder pulls those snapshots as the Player asks for steps, remembers them
so the user can step back, and sends 'quit' back to the simulation to stop it
where the user stops, as R's animation does.
'''
from __future__ import annotations

import math
from collections.abc import Generator
from itertools import accumulate
from typing import Any

from pysimed.models._helpers import DeferredBar
from pysimed.models._msq_frame import MsqFrame
from pysimed.models._ssq_frame import SsqFrame

# R draws ssq in a window 5.5 inches wide and 6 high (a canvas in hundredths of
# an inch). Ours is wider (WIDTH) so that long job numbers have room, and
# taller (HEIGHT) to keep R's look, has a strip (PAD) below for the Player's
# status line and key legend, and opens ZOOM times larger still
WIDTH:   float = 7.5
HEIGHT:  float = 6.8
PAD:     float = 55.0
FIGSIZE: tuple[float, float] = (WIDTH, HEIGHT + PAD / 100)
CANVAS:  tuple[float, float] = (100 * WIDTH, 100 * HEIGHT + PAD)
ZOOM:    float = 1.1

# R draws each plot in a region with one line (20 hundredths of an inch) of
# margin, and its axis range lies inside the region, 4% in from each edge
MARGIN: float = 20.0
INSET:  float = 4 / 108

# what R prints in front of a message
ALERT:  str = '<!>'
BULLET: str = '•'

# the recorder serves both queues: their snapshots share what it reads
Frame = SsqFrame | MsqFrame
Simulation = Generator[Frame, 'str | None', 'dict[str, Any]']


################################################################################
def plot_rect(row: int, rows: int) -> tuple[float, float, float, float]:
    ''' Where R puts the data area of a plot, when it stacks plots in rows

    Parameters:
        row:  which plot, counting from the top (0-based)
        rows: how many plots
    Returns:
        (xmin, xmax, ymin, ymax) on the canvas, y increasing upward (tuple)
    '''
    picture = CANVAS[1] - PAD
    top = CANVAS[1] - row * picture / rows - MARGIN
    bottom = CANVAS[1] - (row + 1) * picture / rows + MARGIN
    height = top - bottom
    width = CANVAS[0] - 2 * MARGIN
    return (MARGIN + width * INSET, CANVAS[0] - MARGIN - width * INSET,
            bottom + height * INSET, top - height * INSET)


################################################################################
def queue_title(arrival_notation: str,
                service_notation: str,
                max_in_system:    float,
                max_arrivals:     float,
                num_servers:      int = 1
               ) -> str:
    ''' The title over the queue, e.g., "M / M / 1  (K = 4, N = 25)"

    K is the capacity and N the number of arrivals, each shown only if it is
    finite. (R forgets the closing parenthesis when only K is shown.)

    Parameters:
        arrival_notation: "M", "G" or "D" for the interarrival times
        service_notation: "M", "G" or "D" for the service times
        max_in_system:    the capacity (infinite for no limit)
        max_arrivals:     the number of arrivals (infinite for no limit)
        num_servers:      the number of servers
    Returns:
        the title (str)
    '''
    limits = ([f'K = {max_in_system}'] if max_in_system < math.inf else []) \
        + ([f'N = {max_arrivals}'] if max_arrivals < math.inf else [])
    extra = f'  ({", ".join(limits)})' if limits else ''
    return f'{arrival_notation} / {service_notation} / {num_servers}{extra}'


################################################################################
def seconds_text(x: float) -> str:
    ''' A number as R's format(round(x, 3), nsmall = 3) writes it

    Parameters:
        x: the number
    Returns:
        the text (str)
    '''
    return f'{round(x, 3):.3f}'


class QueueRecorder:
    ''' Pulls snapshots from a running ssq simulation, one at a time, and
    remembers them

    Step k of the animation is the kth snapshot: one after each event, then a
    last one that shows the whole run. The recorder answers the Player's
    requests for a step by advancing the simulation just far enough.

    Parameters:
        simulation: the generator returned by ssq's _simulate
        bar:        a DeferredBar the simulation counts its progress into, or
                    None
    '''

    ############################################################################
    def __init__(self, simulation: Simulation, bar: DeferredBar | None
                ) -> None:
        self.simulation: Simulation = simulation
        self.bar:        DeferredBar | None = bar
        self.frames:     list[Frame] = []
        self.results:    dict[str, Any] | None = None
        self.player:     Any = None          # set once the Player exists

    ############################################################################
    @property
    def finished(self) -> bool:
        ''' Whether the simulation has ended and its results are known'''
        return self.results is not None

    ############################################################################
    def _advance(self, command: str | None = None) -> None:
        ''' Let the simulation run to its next snapshot

        Parameters:
            command: 'quit' to tell the simulation to stop at its current event
        '''
        try:
            frame = (self.simulation.send(command) if command
                     else next(self.simulation))
        except StopIteration as done:
            self.results = done.value
            return
        self.frames.append(frame)
        if frame.end_of_sim:           # that was the last step: the rest is
            self._advance()            # the statistics
            if self.player is not None:
                self.player.num_steps = len(self.frames)

    ############################################################################
    def frame(self, step: int) -> Frame:
        ''' The snapshot for a step (1-based), running the simulation as far
        as needed

        Parameters:
            step: the step the Player is showing
        Returns:
            the snapshot (SsqFrame or MsqFrame)
        '''
        while len(self.frames) < step and not self.finished:
            self._advance()
        return self.frames[min(step, len(self.frames)) - 1]

    ############################################################################
    def end(self) -> int:
        ''' Run the simulation to its end (the user asked for the end)

        Returns:
            the last step (int)
        '''
        if self.bar is not None:
            self.bar.start()
        while not self.finished:
            self._advance()
        return len(self.frames)

    ############################################################################
    def stop(self) -> None:
        ''' Stop the simulation where it is, as R's "quit" does, and finish its
        statistics'''
        if not self.finished:
            self._advance('quit')
        while not self.finished:
            self._advance()

    ############################################################################
    def jump(self, job: int) -> int:
        ''' The step at which a job arrives (R's "jump N")

        Parameters:
            job: the number of the arrival to go to
        Returns:
            the step, or the last step if the simulation ends first (int)
        Raises:
            ValueError: if the job has already arrived
        '''
        now = self.frame(self.player.i).num_arrivals
        if job <= now:
            raise ValueError(f"'jump' needs an arrival after {now}")
        step = self.player.i
        while True:
            step += 1
            frame = self.frame(step)
            if frame.num_arrivals >= job or frame.end_of_sim:
                return min(step, len(self.frames))

    ############################################################################
    def view_job(self, text: str) -> None:
        ''' Print what is known of one job at the current step (R's "job n")

        Parameters:
            text: what the user typed after "job"
        '''
        say = self.player.say
        try:
            job = int(text)
        except ValueError:
            job = 0
        if job < 1:
            say(f"\t{ALERT} 'job' must be followed by the job # you want to "
                "view, e.g., 'job 5'")
            return
        frame = self.frame(self.player.i)
        if job > frame.num_arrivals:
            say(f'\t{ALERT} Job {job} has not yet arrived')
            return
        per_job = frame.per_job
        interarrival = per_job['interarrival_times'][job - 1]
        arrival = list(accumulate(per_job['interarrival_times'][:job]))[-1]
        say(f'\tViewing Job {job}')
        say(f'\t {BULLET} Interarrival Time = {seconds_text(interarrival)}')
        say(f'\t {BULLET} Arrival Time      = {seconds_text(arrival)}')
        rejected = per_job.get('rejected', [])      # (ssqvis has none)
        if rejected and rejected[job - 1]:
            say(f'\t {BULLET} (job rejected -- system full)')
            return
        # rejected arrivals are not served, so the job's place among the
        # served is its number less the earlier rejections
        place = sum(1 for r in rejected[:job] if not r) if rejected else job
        if place > frame.num_started:
            say(f'\t {BULLET} (job queued but not started)')
            return
        start = per_job['start_times'][place - 1]
        wait = per_job['wait_times'][place - 1]
        service = per_job['service_times'][place - 1]
        departure = start + service
        say(f'\t {BULLET} Start Time        = {seconds_text(start)}')
        say(f'\t {BULLET} Wait Time         = {seconds_text(wait)}')
        say(f'\t {BULLET} Service Time      = {seconds_text(service)}')
        say(f'\t {BULLET} Sojourn Time      = {seconds_text(wait + service)}')
        say(f'\t {BULLET} Departure Time    = {seconds_text(departure)}'
            + (' (future)' if departure > frame.time else ''))
