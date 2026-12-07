''' The animation of msq: the queue and the skylines, stepped by a Player

As for ssq, the simulation (msq's _simulate) is a generator that yields a
snapshot (an MsqFrame) after each event. The recorder, the window's geometry
and the job report are ssq's (in _queue_common): only the picture of the
queue differs, so this module builds the window and hands the rest on.
'''
from __future__ import annotations

import math
from typing import Any

from pysimed.models._helpers import DeferredBar
from pysimed.models._queue_common import (CANVAS, FIGSIZE, ZOOM,
                                          QueueRecorder, Simulation,
                                          plot_rect)


################################################################################
def animate_msq(simulation:    Simulation,
                *,
                num_servers:   int,
                show_queue:    bool,
                show_skyline:  tuple[bool, bool, bool],
                max_events:    int,
                title:         str | None,
                skyline_title: str | None,
                plot_delay:    float,
                bar:           DeferredBar | None
               ) -> dict[str, Any]:
    ''' Show a multiple-server queue simulation as it runs

    With plot_delay 0 only the final picture is shown; with a positive delay
    each event is shown for that many seconds; with -1 the user steps through
    the events (keys in the window, or commands typed in the terminal). In
    every case the simulation ends where the user stops it, and its
    statistics are those of the run so far, as in R.

    Parameters:
        simulation:    msq's _simulate generator (frames 'all', or 'last'
                       when plot_delay is 0)
        num_servers:   the number of servers
        show_queue:    show the queue
        show_skyline:  show the number in system, queue and servers skylines
        max_events:    events shown at a time in the skyline
        title:         title over the queue, or None
        skyline_title: title over the skyline, or None
        plot_delay:    0, a number of seconds, or -1 for interactive
        bar:           a DeferredBar the simulation reports progress to, or
                       None
    Returns:
        the simulation's results (dict)
    '''
    from pysimed.viz.panels import MsqQueuePanel, SkylinePanel
    from pysimed.viz.player import Player
    from pysimed.viz.scene import Scene

    rows = int(show_queue) + int(any(show_skyline))
    panels: list[Any] = []
    if show_queue:
        panels.append(MsqQueuePanel(plot_rect(len(panels), rows),
                                    title=title))
    if any(show_skyline):
        panels.append(SkylinePanel(plot_rect(len(panels), rows),
                                   show=show_skyline, max_events=max_events,
                                   title=skyline_title, axis_label='t',
                                   numbers_left=CANVAS[0] - plot_rect(
                                       len(panels), rows)[1]))
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(FIGSIZE[0] * ZOOM, FIGSIZE[1] * ZOOM))
    scene = Scene(panels, canvas=CANVAS, figsize=FIGSIZE, fig=fig)

    recorder = QueueRecorder(simulation, bar)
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
