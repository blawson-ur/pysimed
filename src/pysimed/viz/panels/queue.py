''' QueuePanel: a single-server queue, as R's defaultPlotSSQ draws it'''
from __future__ import annotations

import math
from typing import Protocol

from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

from pysimed.viz import primitives as P
from pysimed.viz.panels.base import Panel

# colors, as in R's simcolors
JOB_COLOR:     str = '#383838'       # grey22: jobs in the queue and server
DROPPED_COLOR: str = 'red'           # a job rejected because the system is full
BUSY_SERVER:   str = '#7FFF00'       # chartreuse
IDLE_SERVER:   str = 'red'
PROGRESS_BACK: str = '#A9A9A9'       # darkgrey
PROGRESS_FILL: str = '#262626'       # grey15

# R sizes its text by its device: a font "size" of 15 is 9.9 points on the
# 5.5-inch device ssq opens, so a size is worth 0.66 points
POINTS_PER_SIZE: float = 0.66
# the width of a digit and the room left at each end of a job's number, in
# inches (R's boxes let numbers of 5 or more digits touch their sides)
DIGIT_IN:   float = 0.0875
JOB_PAD_IN: float = 0.047
JOB_HALF_HEIGHT: float = 11.0        # taller than R's 8.25 (ScaleFont(150))


# a little room between neighboring jobs in the queue (plot units)
QUEUE_GAP: float = 2.5


class QueueState(Protocol):
    ''' Attributes QueuePanel reads from a state'''
    time:           float
    curr_system:    tuple[int, ...]
    new_dropped:    int
    new_served:     int
    next_to_enter:  int
    progress:       float
    num_rejections: int
    service_time:   float


################################################################################
def pround(x: float) -> str:
    ''' Format a number for display, as R's pround: a whole number as it is,
    otherwise rounded to 3 decimals (with trailing zeros kept)

    Parameters:
        x: the number
    Returns:
        the text (str)
    '''
    if x == math.floor(x):
        return str(int(x))
    return f'{round(x, 3):.3f}'


class QueuePanel(Panel):
    ''' The queue, the server and the arrival and departure paths, with a
    progress bar below; a job rejected by a full system drops out below the
    arrival path'''

    border: bool = False

    ############################################################################
    def draw(self, ax: Axes, state: QueueState) -> None:
        ''' Draw the system as of one event

        Parameters:
            ax:    the Axes for this panel (data coordinates 0..200)
            state: an object with time, curr_system (job numbers, the job in
                   service first), new_dropped and new_served (0 for none),
                   next_to_enter, progress, num_rejections and service_time
        '''
        P.blank_axes(ax)
        ax.add_patch(Rectangle((0, 0), 200, 200, fill=False, edgecolor='grey',
                               linewidth=2, clip_on=False))
        n = len(state.curr_system)
        per_cm = self._units_per_cm()
        self._text(ax, f'System Clock: t = {pround(state.time)}', 80, 165, 25,
                   size=18)

        if state.new_dropped > 0:                    # the rejection path
            P.arrow(ax, 25, 100, 25, 70, per_cm=per_cm)
            self._job(ax, state.new_dropped, 25, 50, bg=DROPPED_COLOR)

        # the queue's slot: each side runs to the server and turns in, as one
        # line so that the corner is filled
        P.polyline(ax, [(30, 73), (128, 73), (128, 80)], lw=2)
        P.polyline(ax, [(30, 127), (128, 127), (128, 120)], lw=2)
        self._text(ax, f'n(t) =  {n}', 80, 60, 50, size=15)

        self._server(ax, state)

        P.arrow(ax, 5, 100, 25, 100, per_cm=per_cm)
        P.arrow(ax, 170, 100, 190, 100, per_cm=per_cm)
        if state.next_to_enter > 0:
            self._job(ax, state.next_to_enter, 10, 100)
        if state.new_served > 0:
            self._job(ax, state.new_served, 179, 100)

        self._progress(ax, state)
        self._queue(ax, state)

    ############################################################################
    def _inches_per_unit(self) -> float:
        ''' How many plot units across make one inch of the printed plot

        Returns:
            the inches in one x unit (float)
        '''
        assert self.rect is not None
        return (self.rect[1] - self.rect[0]) / 100 / 200

    ############################################################################
    def _units_per_cm(self) -> tuple[float, float]:
        ''' Plot units in a centimeter of the printed plot, as R's Arrows
        measures them (its arrow heads have a size in centimeters)

        Returns:
            (x units, y units) per centimeter (tuple)
        '''
        assert self.rect is not None
        x0, x1, y0, y1 = self.rect              # hundredths of an inch
        return (200 / ((x1 - x0) / 100 * 2.54), 200 / ((y1 - y0) / 100 * 2.54))

    ############################################################################
    @staticmethod
    def _text(ax:   Axes,
              text: str,
              mw:   float,
              mh:   float,
              hw:   float,
              hh:   float | None = None,
              *,
              size: float,
              color: str = 'black',
              bg:   str | None = None,
              va:   str = 'center'
             ) -> None:
        ''' R's TextBox: text centered in a box (outlined if it has a
        background)

        Parameters:
            ax:    the Axes
            text:  the text
            mw:    x of the middle of the box
            mh:    y of the middle of the box
            hw:    half the box's width
            hh:    half the box's height (default hw)
            size:  R's font size (see POINTS_PER_SIZE)
            color: text color
            bg:    background color, or None for text alone
            va:    vertical alignment of the text
        '''
        P.text_box(ax, text, mw, mh, hw, hw if hh is None else hh, bg=bg,
                   color=color, size=size * POINTS_PER_SIZE, va=va)

    ############################################################################
    def _job(self,
             ax:   Axes,
             job:  int,
             mw:   float,
             mh:   float,
             bg:   str = JOB_COLOR,
             half_width: float | None = None
            ) -> None:
        ''' A job: its number, white on a dark box

        Parameters:
            ax:  the Axes
            job: the job's number
            mw:  x of the middle of the box
            mh:  y of the middle of the box
            bg:  the box's color
            half_width: half the box's width (default as R's)
        '''
        # R's box (6 wide, or 2 per digit) is widened for a long number
        inch = self._inches_per_unit()
        needed = (DIGIT_IN * len(str(job)) / 2 + JOB_PAD_IN) / inch
        half_width = max(needed, 6 if half_width is None
                         else half_width)
        self._text(ax, str(job), mw, mh, half_width, JOB_HALF_HEIGHT,
                   size=15, color='white', bg=bg, va='center_baseline')

    ############################################################################
    def _server(self, ax: Axes, state: QueueState) -> None:
        ''' The server: green and showing its service time while busy, red
        and idle otherwise, with the job in service inside

        Parameters:
            ax:    the Axes
            state: the state to draw
        '''
        busy = bool(state.curr_system) and not math.isnan(state.service_time)
        P.roundrect(ax, 150, 100, 15, 30, 5,
                    color=BUSY_SERVER if busy else IDLE_SERVER)
        if busy:
            self._job(ax, state.curr_system[0], 150, 88)
            if state.service_time <= 0:
                label = rf'$s_{{{state.curr_system[0]}}}$ = ∞'
            else:
                label = (rf'$s_{{{state.curr_system[0]}}}$ = '
                         f'{round(state.service_time, 3):g}')
        else:
            label = 'idle'
        self._text(ax, label, 150, 115, 20, size=15)

    ############################################################################
    def _progress(self, ax: Axes, state: QueueState) -> None:
        ''' The progress bar, with a message about how far along the run is

        Parameters:
            ax:    the Axes
            state: the state to draw
        '''
        ax.add_patch(Rectangle((0, 10), 200, 20, facecolor=PROGRESS_BACK,
                               edgecolor='black', linewidth=0.8, zorder=2))
        ax.add_patch(Rectangle((0, 10), 200 * state.progress, 20,
                               facecolor=PROGRESS_FILL, edgecolor='black',
                               linewidth=0.8, zorder=2))
        text = f'{round(state.progress * 100)}% Completed'
        if state.num_rejections > 0:
            text += f' ({state.num_rejections} Rejected)'
        self._text(ax, text, 100, 20, 50, 10, size=15, color='white')

    ############################################################################
    def _queue(self, ax: Axes, state: QueueState) -> None:
        ''' The jobs waiting in the queue, nearest the server first; a long
        queue shows "..." and then its last job

        Parameters:
            ax:    the Axes
            state: the state to draw
        '''
        system = state.curr_system
        if len(system) <= 1:
            return
        last = system[-1]
        slots = max(5, 8 - math.floor(math.log10(last)))   # most jobs drawn

        spacing = 100 / slots
        job_hw = spacing / 2 - QUEUE_GAP / 2     # the same gap, whatever the
                                                 # number of digits

        def x_of(k: int) -> float:
            ''' The x position of the kth job (2 is the first waiting)'''
            return 134 - 100 * (k - 1) / slots

        for k in range(2, min(slots, len(system)) + 1):
            if k == slots - 1 and len(system) > slots:      # too many: "..."
                ax.scatter([x_of(slots - 1) + d for d in (-3, 0, 3)],
                           [100, 100, 100], s=3, color='black', zorder=3)
            elif k == slots:
                self._job(ax, last, x_of(k), 100, half_width=job_hw)
            else:
                self._job(ax, system[k - 1], x_of(k), 100,
                          half_width=job_hw)
