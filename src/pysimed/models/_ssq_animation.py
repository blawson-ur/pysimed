''' The animation of ssq: the queue and the skylines, stepped by a Player

The simulation itself (ssq's _simulate) knows nothing of drawing. It is a
generator that yields a snapshot (SsqFrame) after each event; here a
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


class SsqRecorder:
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


################################################################################
def animate_ssq(simulation:    Simulation,
                *,
                show_queue:    bool,
                show_skyline:  tuple[bool, bool, bool],
                max_events:    int,
                title:         str | None,
                skyline_title: str | None,
                plot_delay:    float,
                bar:           DeferredBar | None
               ) -> dict[str, Any]:
    ''' Show a single-server queue simulation as it runs

    With plot_delay 0 only the final picture is shown; with a positive delay
    each event is shown for that many seconds; with -1 the user steps through
    the events (keys in the window, or commands typed in the terminal). In
    every case the simulation ends where the user stops it, and its
    statistics are those of the run so far, as in R.

    Parameters:
        simulation:    ssq's _simulate generator (frames 'all', or 'last' when
                       plot_delay is 0)
        show_queue:    show the queue
        show_skyline:  show the number in system, queue and server skylines
        max_events:    events shown at a time in the skyline
        title:         title over the queue, or None
        skyline_title: title over the skyline, or None
        plot_delay:    0, a number of seconds, or -1 for interactive
        bar:           a DeferredBar the simulation reports progress to, or
                       None
    Returns:
        the simulation's results (dict)
    '''
    from pysimed.viz.panels import QueuePanel, SkylinePanel
    from pysimed.viz.player import Player
    from pysimed.viz.scene import Scene

    rows = int(show_queue) + int(any(show_skyline))
    panels: list[Any] = []
    if show_queue:
        panels.append(QueuePanel(plot_rect(len(panels), rows), title=title))
    if any(show_skyline):
        panels.append(SkylinePanel(plot_rect(len(panels), rows),
                                   show=show_skyline, max_events=max_events,
                                   title=skyline_title, axis_label='t',
                                   numbers_left=CANVAS[0] - plot_rect(
                                       len(panels), rows)[1]))
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(FIGSIZE[0] * ZOOM, FIGSIZE[1] * ZOOM))
    scene = Scene(panels, canvas=CANVAS, figsize=FIGSIZE, fig=fig)

    recorder = SsqRecorder(simulation, bar)
    if plot_delay == 0:                       # only the final picture
        recorder.end()
        Player(scene, recorder.frame, plot_delay=0).run(len(recorder.frames))
    else:
        player = Player(
            scene, recorder.frame, plot_delay=plot_delay,
            show_counter=False, announce=False, end_fn=recorder.end,
            jump_fn=recorder.jump,
            jump_label='arrival',
            terminal_commands={
                'job': ('job N', 'show the attributes of the Nth job',
                        recorder.view_job)})
        recorder.player = player
        player.run(math.inf)
        recorder.stop()
        if scene.is_open():                   # leave the final picture up
            scene.render(recorder.frames[-1])
    assert recorder.results is not None
    return recorder.results
