''' Tests for the animation of msq: the snapshots, the panel, the run'''
from __future__ import annotations

import json
import math
import sys
from collections.abc import Callable
from itertools import cycle
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

import pysimed.models.msq                        # noqa: F401 (see below)
import pysimed.viz.player as pl
from pysimed import msq
from pysimed.models._defaults import SimState
from pysimed.models._msq_frame import MsqFrame
from pysimed.models._queue_common import QueueRecorder, plot_rect, queue_title
from pysimed.viz.panels import MsqQueuePanel, SkylinePanel
from pysimed.viz.panels.queue import pround
from pysimed.viz.scene import Scene

# pysimed.models.msq is the function (it shadows its module), so the engine is
# reached through sys.modules
ENGINE = sys.modules['pysimed.models.msq']

CASES = json.loads((Path(__file__).parent / 'data' / 'msq_r_cases.json')
                   .read_text())


################################################################################
def trace(values: list[float]) -> Callable[[SimState], float]:
    ''' A time function returning the values in turn, forever

    Parameters:
        values: the times to return
    Returns:
        the function (callable)
    '''
    it = cycle(values)
    return lambda state: next(it)


################################################################################
def simulate(case: dict[str, Any], frames: str = 'all') -> Any:
    ''' The generator for one of the R fixture cases

    Parameters:
        case:   a fixture case (its arguments and the traces)
        frames: 'none', 'last' or 'all'
    Returns:
        msq's _simulate generator
    '''
    args = case['args']
    servers = args.get('numServers', 2)
    return ENGINE._simulate(
        servers, args.get('serverSelection', 'LRU'), trace(case['ia']),
        [trace(case['sv']) for _ in range(servers)],
        args.get('maxTime', math.inf), args.get('maxArrivals', math.inf),
        args.get('maxDepartures', math.inf), args.get('maxInSystem', math.inf),
        None, frames=frames)


################################################################################
def collect(simulation: Any) -> tuple[list[MsqFrame], dict[str, Any]]:
    ''' Run a simulation generator to its end

    Parameters:
        simulation: the generator
    Returns:
        the snapshots it yielded, and its results (tuple)
    '''
    frames: list[MsqFrame] = []
    try:
        while True:
            frames.append(next(simulation))
    except StopIteration as done:
        return frames, done.value


################################################################################
def flat(value: Any) -> np.ndarray:
    ''' The numbers in a result, which may be lists of lists, as one array

    Parameters:
        value: a number, a list or a list of lists
    Returns:
        the numbers (ndarray)
    '''
    out: list[float] = []

    def walk(v: Any) -> None:
        if isinstance(v, (list, tuple, np.ndarray)):
            for e in v:
                walk(e)
        else:
            out.append(float(v))
    walk(value)
    return np.array(out)


################################################################################
@pytest.mark.filterwarnings('ignore:number of jobs that completed')
@pytest.mark.parametrize('case', CASES, ids=[c['name'] for c in CASES])
def test_one_snapshot_per_event_and_a_last_one(case: dict[str, Any]) -> None:
    ''' Every processed event gives a snapshot, then the whole-run snapshot'''
    frames, results = collect(simulate(case))
    events = results['numArrivals'] + results['numDepartures']
    assert len(frames) == events + 1
    assert [f.end_of_sim for f in frames] == [False] * events + [True]
    assert [f.time for f in frames] == sorted(f.time for f in frames)


################################################################################
@pytest.mark.filterwarnings('ignore:number of jobs that completed')
@pytest.mark.parametrize('case', CASES, ids=[c['name'] for c in CASES])
def test_snapshots_do_not_change_the_simulation(case: dict[str, Any]) -> None:
    ''' The same results whether or not snapshots are taken'''
    plain = collect(simulate(case, 'none'))
    assert plain[0] == []
    for frames in ('last', 'all'):
        got = collect(simulate(case, frames))[1]
        assert got.keys() == plain[1].keys()
        for key, value in plain[1].items():
            assert np.allclose(flat(got[key]), flat(value),
                               equal_nan=True), key


################################################################################
@pytest.mark.filterwarnings('ignore:number of jobs that completed')
@pytest.mark.parametrize('case', CASES, ids=[c['name'] for c in CASES])
def test_snapshots_describe_the_system(case: dict[str, Any]) -> None:
    ''' The jobs in the system, in service and waiting, and who was just
    rejected or served'''
    frames, results = collect(simulate(case))
    rejected = results['rejected']
    servers = case['args'].get('numServers', 2)
    for frame in frames:
        n = len(frame.curr_system)
        in_service = [j for j in frame.server_job if j]
        assert frame.num_servers == servers
        assert frame.next_to_enter == frame.num_arrivals + 1
        assert 0 <= frame.progress <= 1
        assert frame.n_times <= len(frame.times)
        # the jobs in service are the earliest in the system, and every
        # server that is busy has a job
        assert sum(frame.server_busy) == min(n, servers) == len(in_service)
        assert sorted(in_service) \
            == sorted(frame.curr_system[:len(in_service)])
        assert all(not rejected[j - 1] for j in frame.curr_system)
        if frame.new_dropped:
            assert rejected[frame.new_dropped - 1]
            assert frame.new_dropped == frame.num_arrivals
        if frame.new_served:
            assert frame.new_served not in frame.curr_system


################################################################################
def test_a_run_ended_by_time_shows_no_new_event_at_the_end() -> None:
    ''' R draws the last picture with nothing new, if time ran out first'''
    case = next(c for c in CASES if c['name'] == 'cyc3')
    frames, _ = collect(simulate(case))
    last, before = frames[-1], frames[-2]
    assert last.end_of_sim and last.time == 30.0
    assert (last.new_dropped, last.new_served) == (0, 0)
    assert last.curr_system == before.curr_system


################################################################################
def test_a_job_finished_by_a_later_server_is_removed_from_the_system() -> None:
    ''' Job 2 (service 1) leaves before job 1 (service 10), so the jobs in
    the system are not the first accepted'''
    # server 1 takes 10, server 2 takes 1; jobs arrive at 1, 2 and 3
    frames, _ = collect(ENGINE._simulate(
        2, 'ORD', trace([1.0]), [trace([10.0]), trace([1.0])], math.inf, 3,
        math.inf, math.inf, None, frames='all'))
    left = next(f for f in frames if f.new_served)
    assert left.new_served == 2 and left.curr_system == (1, 3)
    assert left.server_busy == (True, True)    # job 3 took server 2


################################################################################
@pytest.mark.parametrize('stop_after', [1, 3, 7])
def test_quit_stops_the_simulation_where_it_is(stop_after: int) -> None:
    ''' A "quit" sent after k events ends the run there: R's "q"'''
    case = next(c for c in CASES if c['name'] == 'cap2')
    sim = simulate(case)
    frames = [next(sim) for _ in range(stop_after)]
    last = sim.send('quit')               # the end-of-simulation snapshot
    assert last.end_of_sim
    assert (last.num_arrivals, last.num_departures) == (
        frames[-1].num_arrivals, frames[-1].num_departures)
    with pytest.raises(StopIteration) as done:
        next(sim)
    results = done.value.value
    assert results['numArrivals'] + results['numDepartures'] == stop_after


################################################################################
class FakePlayer:
    ''' Stands in for a Player: the step being shown and a place to print'''

    def __init__(self, i: int = 1) -> None:
        self.i = i
        self.num_steps = math.inf
        self.said: list[str] = []

    def say(self, text: str) -> None:
        ''' Keep what was printed'''
        self.said.append(text)


################################################################################
def recorder_for(case: dict[str, Any], i: int = 1
                ) -> tuple[QueueRecorder, FakePlayer]:
    ''' A recorder over one case, with a fake player

    Parameters:
        case: the case (its arguments and the traces)
        i:    the step the player shows
    Returns:
        the recorder and its player (tuple)
    '''
    recorder = QueueRecorder(simulate(case), None)
    recorder.player = FakePlayer(i)
    return recorder, recorder.player


############################################################################################################################################################
def test_jump_and_the_job_report_work_for_msq() -> None:
    ''' The ssq recorder serves msq: "jump N" and "job N"

    Two servers, arrivals every 1, service 10, room for 3: jobs 1 and 2 start,
    job 3 waits, and job 4 arrives to a full system and is rejected.
    '''
    case = dict(name='x', args={'maxArrivals': 6, 'numServers': 2,
                                'maxInSystem': 3}, ia=[1.0], sv=[10.0])
    recorder, player = recorder_for(case)
    step = recorder.jump(4)
    assert recorder.frame(step).new_dropped == 4
    player.i = step
    recorder.view_job('4')
    assert player.said[-1] == '\t • (job rejected -- system full)'
    player.said.clear()
    recorder.view_job('3')
    assert player.said[-1] == '\t • (job queued but not started)'
    player.said.clear()
    recorder.view_job('2')
    assert player.said == ['\tViewing Job 2',
                           '\t • Interarrival Time = 1.000',
                           '\t • Arrival Time      = 2.000',
                           '\t • Start Time        = 2.000',
                           '\t • Wait Time         = 0.000',
                           '\t • Service Time      = 10.000',
                           '\t • Sojourn Time      = 10.000',
                           '\t • Departure Time    = 12.000 (future)']


################################################################################
def test_the_queue_title_has_the_number_of_servers() -> None:
    ''' M / M / 3 and its limits'''
    assert queue_title('M', 'G', math.inf, math.inf, 3) == 'M / G / 3'
    assert queue_title('M', 'M', 5, 40, 2) == 'M / M / 2  (K = 5, N = 40)'


################################################################################
def draw(frame:      MsqFrame,
         *,
         show:       tuple[bool, bool, bool] = (True, True, True),
         max_events: int = 15
        ) -> Scene:
    ''' Render one snapshot on both panels

    Parameters:
        frame:      the snapshot
        show:       the skylines to show
        max_events: the events shown at a time in the skyline
    Returns:
        the scene (Scene)
    '''
    scene = Scene([MsqQueuePanel(plot_rect(0, 2), title='M / M / 2'),
                   SkylinePanel(plot_rect(1, 2), show=show,
                                max_events=max_events,
                                title='Number in System and In Queue')],
                  canvas=(550, 600), figsize=(5.5, 6.0))
    scene.render(frame)
    return scene


################################################################################
def texts(scene: Scene) -> list[str]:
    ''' All the text drawn in the scene's panels'''
    return [t.get_text() for ax in scene.axes for t in ax.texts]


################################################################################
@pytest.mark.filterwarnings('ignore:number of jobs that completed')
@pytest.mark.parametrize('case', CASES, ids=[c['name'] for c in CASES])
def test_every_snapshot_renders(case: dict[str, Any]) -> None:
    ''' No snapshot, including the last, breaks either panel'''
    frames, _ = collect(simulate(case))
    for frame in frames[::max(1, len(frames) // 12)] + frames[-1:]:
        draw(frame).close()
    plt.close('all')


################################################################################
@pytest.mark.parametrize('servers', [1, 2, 5, 6, 7, 24])
def test_any_number_of_servers_renders(servers: int) -> None:
    ''' R lays out the servers differently for few, 5 or more, and many'''
    case = dict(name='x', args={'maxArrivals': 60, 'numServers': servers},
                ia=[0.2], sv=[3.0 * servers])
    frames, _ = collect(simulate(case))
    frame = max(frames, key=lambda f: sum(f.server_busy) + len(f.curr_system))
    scene = draw(frame)
    shown = texts(scene)
    busy = [j for j in frame.server_job if j]
    assert all(str(j) in shown for j in busy)
    assert shown.count('idle') == servers - sum(frame.server_busy)
    scene.close()


################################################################################
def test_the_queue_picture_shows_the_state() -> None:
    ''' Clock, servers' jobs and completion times, rejection path, progress'''
    case = next(c for c in CASES if c['name'] == 'cap2')
    frames, _ = collect(simulate(case))
    dropped = next(f for f in frames if f.new_dropped)
    scene = draw(dropped)
    shown = texts(scene)
    assert f'System Clock: t = {pround(dropped.time)}' in shown
    assert str(dropped.new_dropped) in shown
    assert f'n(t) =  {len(dropped.curr_system)}' in shown
    assert f'{round(dropped.progress * 100)}% Completed ' \
        f'({dropped.num_rejections} Rejected)' in shown
    for job, when in zip(dropped.server_job, dropped.server_time):
        assert rf'$c_{{{job}}}$ = {pround(when)}' in shown
    scene.close()


################################################################################
def test_waiting_jobs_are_those_after_the_jobs_in_service() -> None:
    ''' With 3 servers, the first 3 jobs are in service; the rest queue'''
    case = dict(name='x', args={'maxArrivals': 9, 'numServers': 3},
                ia=[0.1], sv=[50.0])
    frames, _ = collect(simulate(case))
    frame = max(frames, key=lambda f: len(f.curr_system))
    scene = draw(frame)
    queue_ax = scene.axes[0]
    big = [t.get_text() for t in queue_ax.texts if t.get_text().isdigit()
           and 30 < t.get_position()[0] < 128]     # in the queue's slot
    for job in frame.curr_system[3:]:
        assert str(job) in big
    for job in frame.curr_system[:3]:
        assert str(job) not in big               # these are in the servers
    scene.close()


################################################################################
@pytest.mark.parametrize('waiting', [4, 6, 7, 8, 9, 12])
def test_a_long_queue_shows_dots_and_its_last_job(waiting: int) -> None:
    ''' R shows the first waiting jobs, "...", and the newest job; unlike R,
    a queue that fits is drawn whole (R draws the dots, and loses a job, when
    the whole system, not the queue, is longer than the slots)'''
    servers = 2
    case = dict(name='x', args={'maxArrivals': servers + waiting,
                                'numServers': servers},
                ia=[0.1], sv=[500.0])
    frames, _ = collect(simulate(case))
    frame = max(frames, key=lambda f: len(f.curr_system))
    assert len(frame.curr_system) == servers + waiting
    scene = draw(frame)
    queue_ax = scene.axes[0]
    drawn = [t.get_text() for t in queue_ax.texts if t.get_text().isdigit()
             and 30 < t.get_position()[0] < 128]       # in the queue's slot
    last = frame.curr_system[-1]
    slots = MsqQueuePanel(plot_rect(0, 2))._queue_slots(last)[0]
    dots = any(len(c.get_offsets()) == 3 for c in queue_ax.collections)
    assert str(last) in drawn
    if waiting > slots:
        assert dots and len(drawn) == slots - 1
    else:
        assert not dots
        assert drawn == [str(j) for j in frame.curr_system[servers:]]
    scene.close()


################################################################################
def test_the_skyline_uses_the_queue_and_server_series_of_msq() -> None:
    ''' The queue and server lines are the simulation's own (with several
    servers the server line counts the busy servers)'''
    case = dict(name='x', args={'maxArrivals': 12, 'numServers': 3},
                ia=[0.2], sv=[5.0])
    frames, results = collect(simulate(case))
    scene = draw(frames[-1])
    lines = scene.axes[1].lines
    steps = [ln.get_ydata() for ln in lines if len(ln.get_xdata()) > 2]
    assert [max(s) for s in steps[:3]] == [max(results['numInSystemN']),
                                           max(results['numInQueueN']), 3]
    scene.close()


################################################################################
@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> Callable[[list[str]], None]:
    ''' Make every Player take scripted keys instead of a window

    Parameters:
        monkeypatch: pytest fixture
    Returns:
        a function that sets the keys (callable)
    '''
    orig = pl.Player.__init__
    keys: list[list[str]] = [[]]

    def patched(self: pl.Player, *a: Any, **kw: Any) -> None:
        ''' Player.__init__ with scripted keys'''
        orig(self, *a, **kw, key_source=list(keys[0]))

    monkeypatch.setattr(pl.Player, '__init__', patched)

    def set_keys(new: list[str]) -> None:
        ''' Choose the keys the next Player will receive'''
        keys[0] = new
    return set_keys


################################################################################
def same_results(a: dict[str, Any], b: dict[str, Any]) -> bool:
    ''' Whether two sets of results agree

    Parameters:
        a: results
        b: results
    Returns:
        True if every entry is equal (bool)
    '''
    return a.keys() == b.keys() and all(
        np.allclose(flat(a[k]), flat(b[k]), equal_nan=True) for k in a)


################################################################################
def test_animating_does_not_change_the_results() -> None:
    ''' The final picture only (plotDelay 0), or each frame timed'''
    plain = msq(maxArrivals=40, seed=99, numServers=3, maxInSystem=5,
                saveAllStats=True, showOutput=False)
    for delay in (0, 0.001):
        got = msq(maxArrivals=40, seed=99, numServers=3, maxInSystem=5,
                  saveAllStats=True, showOutput=False, plotDelay=delay,
                  showQueue=True, showSkyline=7)
        assert same_results(plain, got), delay
        plt.close('all')


################################################################################
def test_interactive_keys_step_and_quit_at_the_current_event(
        scripted: Callable[[list[str]], None]) -> None:
    ''' ENTER three times, then q: the run is what has happened by step 4'''
    scripted(['enter', 'enter', 'enter', 'q'])
    got = msq(maxArrivals=40, seed=99, showQueue=True, showOutput=False)
    assert got['numArrivals'] + got['numDepartures'] == 4
    plt.close('all')


################################################################################
def test_e_runs_to_the_end_with_full_results(
        scripted: Callable[[list[str]], None]) -> None:
    ''' "e" finishes the simulation; the results are the whole run's'''
    plain = msq(maxArrivals=40, seed=99, saveAllStats=True, showOutput=False)
    scripted(['enter', 'e', 'q'])
    got = msq(maxArrivals=40, seed=99, saveAllStats=True, showOutput=False,
              showQueue=True, showSkyline=7)
    assert same_results(plain, got)
    plt.close('all')


################################################################################
def test_jump_goes_to_an_arrival_in_the_window(
        scripted: Callable[[list[str]], None]) -> None:
    ''' j, 6, ENTER shows the event after the 6th arrival'''
    scripted(['j', '6', 'enter', 'q'])
    got = msq(maxArrivals=40, seed=99, showQueue=True, showOutput=False)
    assert got['numArrivals'] == 6
    plt.close('all')


################################################################################
def test_the_progress_bar_waits_for_the_end_while_animating(
        monkeypatch: pytest.MonkeyPatch) -> None:
    ''' As in R, showProgress is True by default: the bar is shown as usual
    without animation or with plotDelay 0, and while stepping not until the
    user runs to the end (e)'''
    made: list[Any] = []
    monkeypatch.setattr(ENGINE, '_interactive', lambda: True)
    monkeypatch.setattr(ENGINE, '_make_bar',
                        lambda *a: made.append(a) or _Bar())
    msq(maxArrivals=10, seed=1, plotDelay=0, showQueue=True,
        showOutput=False)
    assert len(made) == 1          # only the last picture: R's bar as usual
    made.clear()
    msq(maxArrivals=10, seed=1, plotDelay=0.001, showQueue=True,
        showOutput=False)
    assert made == []              # not until the user runs to the end ('e')
    msq(maxArrivals=10, seed=1, showOutput=False)
    assert len(made) == 1          # not animating: the bar
    made.clear()
    msq(maxArrivals=10, seed=1, showOutput=False, showProgress=False)
    assert made == []              # asked not to
    plt.close('all')


class _Bar:
    ''' A stand-in for tqdm'''

    def update(self, n: int) -> None:
        ''' Count'''

    def close(self) -> None:
        ''' Close'''


################################################################################
def test_unavailable_arguments_warn_and_are_ignored() -> None:
    ''' jobImage, plotQueueFcn, plotSkylineFcn and axes are not yet used'''
    with pytest.warns(UserWarning, match="'jobImage' is not yet available"):
        msq(maxArrivals=10, seed=1, plotDelay=0, showQueue=True,
            jobImage='cat.png', showOutput=False)
    for name in ('plotQueueFcn', 'plotSkylineFcn'):
        with pytest.warns(UserWarning, match=f"'{name}' is not yet"):
            msq(maxArrivals=10, seed=1, showOutput=False,
                **{name: lambda *a, **k: 1})
    with pytest.warns(UserWarning, match="'axes' is not yet"):
        msq(maxArrivals=10, seed=1, showOutput=False, axes=[object()])
    plt.close('all')


################################################################################
@pytest.mark.parametrize('last', [9, 99, 999, 9999])
def test_every_waiting_job_stays_inside_the_queue_lines(last: int) -> None:
    ''' The leftmost job (job 999 and the "..." case in particular) does not
    hang out of the queue's lines, which begin at x=30'''
    from dataclasses import replace
    from pysimed.viz.panels.queue import QUEUE_START
    case = dict(name='x', args={'maxArrivals': 14, 'numServers': 2},
                ia=[0.1], sv=[500.0])
    frames, _ = collect(simulate(case))
    base = max(frames, key=lambda f: len(f.curr_system))
    ids = (last - 11, last - 10) + tuple(range(last - 9, last + 1))
    frame = replace(base, curr_system=ids, server_job=ids[:2],
                    next_to_enter=last + 1)
    panel = MsqQueuePanel(plot_rect(0, 2))
    slots, half = panel._queue_slots(last)
    scene = draw(frame)
    xs = [t.get_position()[0] for t in scene.axes[0].texts
          if t.get_text().isdigit() and 30 < t.get_position()[0] < 128]
    assert min(xs) - half >= QUEUE_START
    assert slots <= 7
    scene.close()


################################################################################
def test_the_departure_arrow_starts_at_the_servers_outline() -> None:
    ''' R starts it inside the outline, so it crosses the outline's line'''
    from pysimed.viz.panels import msq_queue
    assert msq_queue.OUTLINE_RIGHT == 130 + 50          # the outlines' edge
    assert msq_queue.OUT_END < 200


################################################################################
@pytest.mark.parametrize('servers', [2, 4, 5])
def test_the_progress_bar_sits_at_the_bottom_clear_of_the_servers(
        servers: int) -> None:
    ''' R's bar (10 to 30 up the panel) touches the lowest of four servers'''
    from matplotlib.patches import Rectangle
    case = dict(name='x', args={'maxArrivals': 30, 'numServers': servers},
                ia=[0.2], sv=[3.0 * servers])
    frames, _ = collect(simulate(case))
    frame = max(frames, key=lambda f: sum(f.server_busy))
    scene = draw(frame)
    boxes = [p for p in scene.axes[0].patches if isinstance(p, Rectangle)]
    bar = max((p for p in boxes if p.get_width() >= 100
               and p.get_height() == 20), key=lambda p: p.get_width())
    assert bar.get_y() < 1                        # at the bottom border
    lowest = min(p.get_y() for p in boxes if p.get_facecolor()[:3] ==
                 (0.4980392156862745, 1.0, 0.0))     # chartreuse servers
    assert lowest > bar.get_y() + bar.get_height()
    scene.close()


################################################################################
def test_four_servers_fill_their_stack_as_three_and_five_do() -> None:
    ''' R's formula leaves boxes for 4 servers far shorter than the room they
    have (18 units of white between them, where 3 and 5 have 11 and 6)'''
    from matplotlib.patches import Rectangle
    gaps = {}
    for servers in (3, 4, 5):
        case = dict(name='x', args={'maxArrivals': 40, 'numServers': servers},
                    ia=[0.1], sv=[200.0])
        frames, _ = collect(simulate(case))
        frame = max(frames, key=lambda f: sum(f.server_busy))
        assert all(frame.server_busy)
        scene = draw(frame)
        boxes = sorted((p for p in scene.axes[0].patches
                        if isinstance(p, Rectangle)
                        and p.get_facecolor()[:3] == (0.4980392156862745,
                                                      1.0, 0.0)),
                       key=lambda p: p.get_y())
        gaps[servers] = boxes[1].get_y() - (boxes[0].get_y()
                                            + boxes[0].get_height())
        scene.close()
    assert gaps[3] > gaps[4] > gaps[5] > 0
    assert gaps[4] < 12


################################################################################
@pytest.mark.parametrize('servers', [1, 2, 3, 4])
def test_the_finished_job_does_not_touch_a_server_or_the_arrowhead(
        servers: int) -> None:
    ''' With one (or three) servers, a server box is at the height of the
    finished job; its box must stand clear of the server, and of the head'''
    from matplotlib.patches import Rectangle
    case = dict(name='x', args={'maxArrivals': 30, 'numServers': servers},
                ia=[0.2], sv=[2.0 * servers])
    frames, _ = collect(simulate(case))
    frame = next(f for f in frames if f.new_served and all(f.server_busy))
    scene = draw(frame)
    ax = scene.axes[0]
    boxes = [p for p in ax.patches if isinstance(p, Rectangle)]
    servers_right = max(p.get_x() + p.get_width() for p in boxes
                        if p.get_facecolor()[:3] == (0.4980392156862745,
                                                     1.0, 0.0))
    job = next(t for t in ax.texts if t.get_text() == str(frame.new_served)
               and t.get_position()[0] > 170)
    half = MsqQueuePanel(plot_rect(0, 2))._job_half_width(frame.new_served)
    left, right = job.get_position()[0] - half, job.get_position()[0] + half
    assert left >= servers_right + 1                 # clear of the servers
    assert right <= 193.2 - 2.2 - 2                  # clear of the arrowhead
    scene.close()


################################################################################
@pytest.mark.parametrize('case', CASES, ids=[c['name'] for c in CASES])
def test_final_frame_is_the_same_with_only_the_last(case: dict[str, Any]
                                                    ) -> None:
    ''' plotDelay = 0 (frames='last') shows the job that just left or was
    rejected, as R's final picture and the stepped animation do; a run
    ended by maxTime shows none in either mode'''
    every, _ = collect(simulate(case, 'all'))
    only, _ = collect(simulate(case, 'last'))
    assert len(only) == 1
    keys = ('time', 'new_served', 'new_dropped', 'curr_system', 'end_of_sim')
    assert ({k: getattr(only[0], k) for k in keys}
            == {k: getattr(every[-1], k) for k in keys})
