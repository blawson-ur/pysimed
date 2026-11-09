''' Argument checks, progress bar and animation shared by msq and ssq'''
from __future__ import annotations

import math
import sys
import warnings
from typing import Any

from pysimed.utils._error_checks import is_num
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
