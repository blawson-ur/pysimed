''' The animation of ssqvis: the window of R's ssqvis, stepped by a Player

The simulation (_ssqvis_sim) is a generator that yields a VisFrame at each of
R's pauses; here a recorder pulls those frames as the Player asks for steps,
remembers them so the user can step back, and sends back 'quit', 'end' or
'jump:N' as the user asks, as the ssq animation does.
'''
from __future__ import annotations

import math
from typing import Any

from pysimed.models._ssq_animation import ALERT, BULLET, SsqRecorder
from pysimed.models._ssqvis_frame import VisFrame
from pysimed.models._ssqvis_sim import Simulation
from pysimed.viz.panels.ssqvis import Y_TOTAL, stretch

# R opens ssqvis in a window 5.5 inches wide and 6 high, with every region
# drawn on a canvas of 200 by 200 units. Ours is larger (WIDTH), keeping R's
# proportions, with a strip (PAD) below for the Player's status line and key
# legend; the canvas is in hundredths of an inch
R_WIDTH: float = 5.5
WIDTH:   float = 8.4
HEIGHT:  float = 7.8
PAD:     float = 55.0
FIGSIZE: tuple[float, float] = (WIDTH, HEIGHT + PAD / 100)
CANVAS:  tuple[float, float] = (100 * WIDTH, 100 * HEIGHT + PAD)
ZOOM:    float = 1.0
FONT:    float = 1.45           # text size relative to R's window


################################################################################
def canvas_rect(region: tuple[float, float, float, float]
               ) -> tuple[float, float, float, float]:
    ''' Where one of R's regions lies on our canvas

    Parameters:
        region: (xmin, xmax, ymin, ymax) on R's 200 by 200 canvas
    Returns:
        the same region in hundredths of an inch (tuple)
    '''
    sx, sy = 100 * WIDTH / 200, 100 * HEIGHT / Y_TOTAL
    return (region[0] * sx, region[1] * sx,
            PAD + stretch(region[2]) * sy, PAD + stretch(region[3]) * sy)


################################################################################
def seconds_text(x: float | None) -> str:
    ''' A number as R's format(round(x, 3), nsmall = 3) writes it

    Parameters:
        x: the number, or None if not yet known
    Returns:
        the text, "NA" if not known (str)
    '''
    return 'NA' if x is None or math.isnan(x) else f'{round(x, 3):.3f}'


class VisRecorder(SsqRecorder):
    ''' Pulls frames from a running ssqvis simulation and remembers them

    The simulation builds frames only while the user steps; asking for the
    end, or a jump, makes it run on without building them, so a few steps
    are then missing from the history.

    Parameters:
        simulation: the generator returned by ssqvis's simulation
        bar:        a DeferredBar the simulation counts its progress into, or
                    None
    '''

    def __init__(self, simulation: Any, bar: Any) -> None:
        super().__init__(simulation, bar)
        self.frames: list[Any] = []

    ############################################################################
    def end(self) -> int:
        ''' Run the simulation to its end (the user asked for the end)

        Returns:
            the last step (int)
        '''
        if self.bar is not None:
            self.bar.start()
        if not self.finished and self.frames:       # (not before the first)
            self._advance('end')
        while not self.finished:
            self._advance()
        return len(self.frames)

    ############################################################################
    def jump(self, job: int) -> int:
        ''' The step at which job number job arrives (R's "jump N")

        Parameters:
            job: the number of the arrival to go to
        Returns:
            the step, or the last step if the simulation ends first (int)
        Raises:
            ValueError: if the job has already arrived
        '''
        frames: list[Any] = self.frames
        now = frames[self.player.i - 1].num_arrivals
        if job <= now:
            raise ValueError(f"'jump' needs an arrival after {now}")
        for k in range(self.player.i, len(frames)):     # already seen
            if frames[k].jump_job == job:
                return k + 1
        if job <= frames[-1].num_arrivals:              # passed in a skip
            raise ValueError(f"'jump' needs an arrival after "
                             f'{frames[-1].num_arrivals}')
        if not self.finished:
            self._advance(f'jump:{job}')
        return len(frames)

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
        frame: VisFrame = self.frame(self.player.i)       # type: ignore
        if job > frame.num_arrivals:
            say(f'\t{ALERT} Job {job} has not yet arrived')
            return
        per = frame.per_job

        def known(key: str) -> float | None:
            values = per[key]
            return values[job - 1] if job <= len(values) else None

        wait, service = known('wait_times'), known('service_times')
        sojourn = None if wait is None or service is None else wait + service
        arrived = known('arrival_times')
        departure = None if sojourn is None or arrived is None \
            else arrived + sojourn
        say(f'\tViewing Job {job}')
        for label, value in (
                ('Arrival Time     ', known('arrival_times')),
                ('Interarrival Time', known('interarrival_times')),
                ('Wait Time        ', wait), ('Service Time     ', service),
                ('Sojourn Time     ', sojourn),
                ('Departure Time   ', departure)):
            say(f'\t {BULLET} {label} = {seconds_text(value)}')


################################################################################
def animate_ssqvis(simulation:   Simulation,
                   *,
                   show_skyline: tuple[bool, bool, bool],
                   max_events:   int,
                   title:        str | None,
                   plot_delay:   float,
                   bar:          Any
                  ) -> dict[str, Any]:
    ''' Show the event-driven simulation of a single-server queue as it runs

    With plot_delay 0 only the final picture is shown; with a positive delay
    each step is shown for that many seconds; with -1 the user steps (keys in
    the window, or commands typed in the terminal). In every case the
    simulation ends where the user stops it, and its statistics are those of
    the run so far, as in R.

    Parameters:
        simulation:   the simulation generator
        show_skyline: show the system, queue and server skylines
        max_events:   events shown at a time in the skyline
        title:        the title over the window, or None
        plot_delay:   0, a number of seconds, or -1 for interactive
        bar:          a DeferredBar the simulation reports progress to, or
                      None
    Returns:
        the simulation's results (dict)
    '''
    import matplotlib.pyplot as plt

    from pysimed.viz.panels import SkylinePanel
    from pysimed.viz.panels.ssqvis import SKYLINE_PLOT, SsqvisPanel
    from pysimed.viz.player import Player
    from pysimed.viz.scene import Scene

    panels: list[Any] = [
        SsqvisPanel(canvas_rect((0, 200, 0, 200)), title=title,
                    font_scale=FONT, width_in=WIDTH),
        SkylinePanel(canvas_rect(SKYLINE_PLOT), show=show_skyline,
                     max_events=max_events, font_scale=0.72 * FONT / 1.31,
                     title_pad=2, tick_scale=1.3, axis_label='t',
                     title='Number in System and In Queue'
                     if title is not None else None)]
    fig = plt.figure(figsize=(FIGSIZE[0] * ZOOM, FIGSIZE[1] * ZOOM))
    scene = Scene(panels, canvas=CANVAS, figsize=FIGSIZE, fig=fig)

    recorder = VisRecorder(simulation, bar)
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
