''' MsqQueuePanel: a multiple-server queue, as R's defaultPlotMSQ draws it'''
from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

from pysimed.viz import primitives as P
from pysimed.viz.panels.queue import (BUSY_SERVER, DROPPED_COLOR, IDLE_SERVER,
                                      PROGRESS_BACK, PROGRESS_FILL,
                                      QueuePanel, pround, BAR_BOTTOM, CLOCK_Y)

# R's ScaleFont(1) on the 5.5-inch device it opens for a queue, so that a
# length of "20" in its server sizes is 1.1 plot units
UNIT_PER_SCALE: float = 0.055

# the text in the servers is larger than R's sizes, which leave the boxes
# looking empty
SERVER_FONT: float = 1.25

# the room the servers' boxes (and, beyond six servers, the progress bar)
# leave on the right
MANY_SERVERS: int = 6

# the right side of the servers' outlines (R's is 184, which leaves the
# finished job's box touching the arrowhead; the outlines stand 5 units beyond
# the servers' boxes, as they stand 4 on the left), where the departure arrow
# starts (R starts it inside them, at 180, so that it crosses the outline), and
# where it ends (a gap from the border equal to the one to the left of the
# entering job)
OUTLINE_RIGHT: float = 180.0
OUT_END: float = 193.2
SERVER_RIGHT: float = 175.0      # the right of the servers' boxes (160 + 15)
EXIT_GAP: float = 1.5            # between them and the job that has left


class MsqState(Protocol):
    ''' Attributes MsqQueuePanel reads from a state'''
    time:           float
    curr_system:    tuple[int, ...]
    new_dropped:    int
    new_served:     int
    next_to_enter:  int
    progress:       float
    num_rejections: int
    num_servers:    int
    server_busy:    Sequence[bool]
    server_job:     Sequence[int]
    server_time:    Sequence[float]


class MsqQueuePanel(QueuePanel):
    ''' The queue, the servers (stacked, each showing its job and when it
    completes) and the arrival and departure paths, with a progress bar
    below; a job rejected by a full system drops out below the arrival path
    '''

    # x of the middle of the first waiting job (R's is 121; this leaves room
    # for 7 jobs in the queue's lines, not 8 that hang out of them)
    queue_first_x: float = 122.5

    ############################################################################
    def draw(self, ax: Axes, state: MsqState) -> None:        # type: ignore
        ''' Draw the system as of one event

        Parameters:
            ax:    the Axes for this panel (data coordinates 0..200)
            state: an object with time, curr_system (job numbers, in order of
                   arrival), new_dropped and new_served (0 for none),
                   next_to_enter, progress, num_rejections, num_servers and,
                   for each server, server_busy, server_job and server_time
        '''
        P.blank_axes(ax)
        ax.add_patch(Rectangle((0, 0), 200, 200, fill=False, edgecolor='grey',
                               linewidth=2, clip_on=False))
        n = len(state.curr_system)
        per_cm = self._units_per_cm()
        self._text(ax, f'System Clock: t = {pround(state.time)}', 60,
                   CLOCK_Y, 25, size=18)

        if state.new_dropped > 0:                    # the rejection path
            P.arrow(ax, 25, 100, 25, 70, per_cm=per_cm)
            self._job(ax, state.new_dropped, 25, 50, bg=DROPPED_COLOR)

        # the queue's slot: each side runs to the servers and turns in, as one
        # line so that the corner is filled
        P.polyline(ax, [(30, 73), (128, 73), (128, 80)], lw=2)
        P.polyline(ax, [(30, 127), (128, 127), (128, 120)], lw=2)
        self._text(ax, f'n(t) =  {n}', 80, 60, 50, size=15)

        self._servers(ax, state)

        P.arrow(ax, 5, 100, 25, 100, per_cm=per_cm)
        P.arrow(ax, OUTLINE_RIGHT, 100, OUT_END, 100, per_cm=per_cm)
        if state.next_to_enter > 0:
            self._job(ax, state.next_to_enter, 10, 100)
        if state.new_served > 0:
            # the job that has just left sits just right of the
            # servers' boxes (which end at SERVER_RIGHT), on the outline's
            # line when that is clear of them
            self._job(ax, state.new_served,
                      max(OUTLINE_RIGHT, SERVER_RIGHT + EXIT_GAP
                          + self._job_half_width(state.new_served)), 100)

        self._progress_bar(ax, state)
        self._waiting(ax, state)

    ############################################################################
    def _servers(self, ax: Axes, state: MsqState) -> None:
        ''' The servers, stacked from the bottom: red and idle, or green and
        showing the job and when it completes. Nested outlines join each
        server to its mirror image in the stack

        Parameters:
            ax:    the Axes
            state: the state to draw
        '''
        k = state.num_servers
        fs = 1 - k / 50                     # font scaling for more servers
        top = 140 if k < 4 else 150 + 45 * (k / 24)
        bottom = 60 if k < 4 else 50 - 45 * (k / 24)
        half = max(25 - 4 * k, 4) * 20 * UNIT_PER_SCALE
        # R fills the stack's height with the boxes from 5 servers on; with
        # 4 its formula leaves boxes far shorter than the room they have, so
        # the stack is filled from 4 on
        if k >= 4:
            half = (top - bottom) / (k * 2)

        for s in range(k):
            y = bottom + (top - bottom) * (s / (k - 1)) if k > 1 else 100
            if s + 1 <= (k + 1) / 2:                 # the outline from here
                ax.add_patch(Rectangle(
                    (130, y), OUTLINE_RIGHT - 130, top - (y - bottom) - y, fill=False,
                    edgecolor='black', linewidth=0.8, zorder=1))
            if not state.server_busy[s]:
                self._text(ax, 'idle', 160, y, 15, half, size=15 * fs,
                           bg=IDLE_SERVER)
                continue
            job = state.server_job[s]
            size = 12 if job < 100 else 10 if job < 1000 else 8
            self._text(ax, rf'$c_{{{job}}}$ = {pround(state.server_time[s])}',
                       160, y, 15, half, size=size * fs * SERVER_FONT,
                       bg=BUSY_SERVER)
            if k == 1:
                self._job(ax, job, 139, y)
            else:
                self._text(ax, str(job), 140, y, 6, half,
                           size=10 * SERVER_FONT * min(1.0, half / 6),
                           color='white', bg='#383838', va='center_baseline')

    ############################################################################
    def _progress_bar(self, ax: Axes, state: MsqState) -> None:
        ''' The progress bar, with a message about how far along the run is;
        with many servers it stops short of them

        Parameters:
            ax:    the Axes
            state: the state to draw
        '''
        width = 200 if state.num_servers <= MANY_SERVERS else 120
        ax.add_patch(Rectangle((0, BAR_BOTTOM), width, 20,
                               facecolor=PROGRESS_BACK, edgecolor='black',
                               linewidth=0.8, zorder=2))
        ax.add_patch(Rectangle((0, BAR_BOTTOM), width * state.progress, 20,
                               facecolor=PROGRESS_FILL, edgecolor='black',
                               linewidth=0.8, zorder=2))
        text = f'{round(state.progress * 100)}% Completed'
        if state.num_rejections > 0:
            text += f' ({state.num_rejections} Rejected)'
        self._text(ax, text, width / 2, BAR_BOTTOM + 10, 50, 10, size=15,
                   color='white')

    ############################################################################
    def _waiting(self, ax: Axes, state: MsqState) -> None:
        ''' The jobs waiting in the queue, nearest the servers first; a long
        queue shows "..." and then its last job

        The jobs in service are the first of the jobs in the system (jobs
        start in order of arrival), so those waiting are the rest. (R tests
        the length of the whole system against the number of slots, which
        drops a waiting job from the picture while the queue still fits.)

        Parameters:
            ax:    the Axes
            state: the state to draw
        '''
        waiting = state.curr_system[state.num_servers:]
        if not waiting:
            return
        last = waiting[-1]
        slots, job_hw = self._queue_slots(last)

        def x_of(i: int) -> float:
            ''' The x position of the ith waiting job (1 is the first)'''
            return self.queue_first_x - 100 * (i - 1) / slots

        for i, job in enumerate(waiting[:slots], start=1):
            if i == slots - 1 and len(waiting) > slots:     # too many: "..."
                ax.scatter([x_of(slots - 1) + d for d in (-3, 0, 3)],
                           [100, 100, 100], s=3, color='black', zorder=3)
            elif i == slots:
                self._job(ax, last, x_of(i), 100, half_width=job_hw)
            else:
                self._job(ax, job, x_of(i), 100, half_width=job_hw)
