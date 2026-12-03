''' Argument checks, progress bar and animation shared by msq and ssq'''
from __future__ import annotations

import math
import sys
import warnings
from collections.abc import Callable
from typing import Any, NamedTuple

from pysimed.utils._error_checks import is_num, validate
from pysimed.variates._show import parse_show


################################################################################
def interactive() -> bool:
    ''' Report whether a person is likely watching (a terminal or notebook)

    Returns:
        True if a progress bar would be seen (bool)
    '''
    return sys.stderr.isatty() or 'ipykernel' in sys.modules


################################################################################
def make_progress_bar(max_time:       float,
                      max_arrivals:   float,
                      max_departures: float
                     ) -> Any:
    ''' A progress bar measured in tenths of a percent of the limiting stat

    time is used if there is a time limit, else whichever of the numbers of
    arrivals and departures will be reached first.

    Parameters:
        max_time:       simulated time limit (or infinity)
        max_arrivals:   arrival limit (or infinity)
        max_departures: departure limit (or infinity)
    Returns:
        a tqdm progress bar
    '''
    from tqdm import tqdm
    if max_time < math.inf:
        desc = 'Time'
    elif max_arrivals < max_departures:
        desc = 'Arrivals'
    else:
        desc = 'Departures'
    return tqdm(total=1000, desc=desc, ncols=80,
                bar_format='{desc}: {percentage:3.0f}% |{bar}|')


################################################################################
def check_animation(name:                str,
                    animate:             bool,
                    show_queue:          bool | None,
                    show_skyline:        int | None,
                    show_skyline_system: bool | None,
                    show_skyline_queue:  bool | None,
                    show_skyline_server: bool | None,
                    plot_delay:          float | None
                   ) -> bool:
    ''' Decide whether the user asked for an animation, as R does

    Any show argument or plotDelay implies animate. The animation itself is
    not yet available, so a request only draws a warning.

    Parameters:
        name:                the calling function, for the warning
        animate:             the animate argument
        show_queue:          the showQueue argument
        show_skyline:        the showSkyline argument
        show_skyline_system: the showSkylineSystem argument
        show_skyline_queue:  the showSkylineQueue argument
        show_skyline_server: the showSkylineServer argument
        plot_delay:          the plotDelay argument
    Returns:
        whether an animation was requested (bool)
    '''
    skyline = [bool(show_skyline_system), bool(show_skyline_queue),
               bool(show_skyline_server)]
    if not animate and (show_queue is not None or show_skyline is not None
                        or any(skyline) or plot_delay is not None):
        animate = True
    if animate and not show_queue and not show_skyline and not any(skyline):
        warnings.warn('animate is TRUE but no show values given to indicate '
                      'plots; defaulting to showQueue = TRUE and '
                      'showSkyline = 7', stacklevel=3)
    parse_show(skyline, show_skyline)
    if animate:
        if plot_delay is None:
            plot_delay = -1
        if not is_num(plot_delay) or (plot_delay < 0 and plot_delay != -1):
            raise ValueError("'plotDelay' must be a numeric value (in secs) "
                             '>= 0 or -1 (interactive mode)')
        warnings.warn(f'the animation of {name} is not yet available; running '
                      'the simulation without it', stacklevel=3)
    return animate


################################################################################
class Animation(NamedTuple):
    ''' What the user asked to see, once R's rules have been applied

    Fields:
        animate:      whether to animate at all
        show_queue:   whether to show the queue
        show_skyline: whether to show the system, queue and server skylines
        plot_delay:   seconds between steps, 0 for the last picture only, or
                      -1 for stepping by key
    '''
    animate:      bool
    show_queue:   bool
    show_skyline: tuple[bool, bool, bool]
    plot_delay:   float


################################################################################
def resolve_animation(animate:             bool,
                      show_queue:          bool | None,
                      show_skyline:        int | None,
                      show_skyline_system: bool | None,
                      show_skyline_queue:  bool | None,
                      show_skyline_server: bool | None,
                      plot_delay:          float | None,
                      show_title:          bool,
                      job_image:           Any
                     ) -> Animation:
    ''' Check the animation arguments and decide what to show, as R does

    Any show argument or plotDelay turns the animation on; with none of the
    show arguments, the queue and all three skylines are shown (with a
    warning); the queue is shown unless said otherwise; and the compact
    showSkyline overrides the three individual flags.

    Parameters:
        animate:             the animate argument
        show_queue:          the showQueue argument
        show_skyline:        the showSkyline argument (1 to 7, or None)
        show_skyline_system: the showSkylineSystem argument
        show_skyline_queue:  the showSkylineQueue argument
        show_skyline_server: the showSkylineServer argument
        plot_delay:          the plotDelay argument
        show_title:          the showTitle argument
        job_image:           the jobImage argument
    Returns:
        what to show (Animation)
    '''
    validate(animate,   'animate',   type_=bool)
    validate(show_title, 'showTitle', type_=bool)
    for name, value in (('showQueue', show_queue),
                        ('showSkylineSystem', show_skyline_system),
                        ('showSkylineQueue', show_skyline_queue),
                        ('showSkylineServer', show_skyline_server)):
        validate(value, name, type_=bool, allow_none=True)
    validate(show_skyline, 'showSkyline', type_=int, min_=1, max_=7,
             allow_none=True)
    if job_image is not None:
        warnings.warn("'jobImage' is not yet available in pysimed; ignoring "
                      'it', stacklevel=3)

    components = [bool(show_skyline_system), bool(show_skyline_queue),
                  bool(show_skyline_server)]
    if not animate and (show_queue is not None or show_skyline is not None
                        or any(components) or plot_delay is not None):
        animate = True
    if animate and not show_queue and not show_skyline \
            and not any(components):
        warnings.warn('animate is TRUE but no show values given to indicate '
                      'plots; defaulting to showQueue = TRUE and '
                      'showSkyline = 7', stacklevel=3)
        show_queue, show_skyline = True, 7
        components = [True, True, True]
    if animate and show_queue is None:
        show_queue = True
    skyline = parse_show(components, show_skyline)
    if animate:
        if plot_delay is None:
            plot_delay = -1
        if not is_num(plot_delay) or (plot_delay < 0 and plot_delay != -1):
            raise ValueError("'plotDelay' must be a numeric value (in secs) "
                             '>= 0 or -1 (interactive mode)')
    return Animation(animate, bool(show_queue),
                     (skyline[0], skyline[1], skyline[2]),
                     -1 if plot_delay is None else plot_delay)


################################################################################
class DeferredBar:
    ''' A progress bar that starts only when asked

    A simulation counts its progress into it throughout; nothing is shown
    until start() (R shows the bar only once the user asks to run to the end
    of an animation), which then shows the progress so far.

    Parameters:
        make: makes the real progress bar when it is needed
    '''

    def __init__(self, make: Callable[[], Any]) -> None:
        self._make: Callable[[], Any] = make
        self._bar:  Any = None
        self._n:    int = 0

    def update(self, n: int) -> None:
        ''' Count n more units of progress

        Parameters:
            n: units of progress
        '''
        self._n += n
        if self._bar is not None:
            self._bar.update(n)

    def start(self) -> None:
        ''' Show the bar, at the progress made so far'''
        if self._bar is None:
            self._bar = self._make()
            self._bar.update(self._n)

    def close(self) -> None:
        ''' Finish the bar if it was shown'''
        if self._bar is not None:
            self._bar.close()
