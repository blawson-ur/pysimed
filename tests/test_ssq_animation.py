''' Tests for the animation of ssq: the snapshots, the recorder, the panels'''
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

import pysimed.models.ssq                        # noqa: F401 (see below)
import pysimed.viz.player as pl
from pysimed import ssq
from pysimed.models._defaults import SimState
from pysimed.models._helpers import DeferredBar, resolve_animation
from pysimed.models._queue_common import (QueueRecorder, plot_rect,
                                          queue_title)
from pysimed.models._ssq_frame import SsqFrame
from pysimed.viz.panels import QueuePanel, SkylinePanel
from pysimed.viz.panels.queue import pround
from pysimed.viz.scene import Scene

# pysimed.models.ssq is the function (it shadows its module), so the engine
# is reached through sys.modules
ENGINE = sys.modules['pysimed.models.ssq']

CASES = json.loads((Path(__file__).parent / 'data' / 'ssq_r_cases.json')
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
def simulate(case: dict[str, Any], frames: str = 'all'
            ) -> Any:
    ''' The generator for one of the R fixture cases

    Parameters:
        case:   a fixture case (its arguments and the traces)
        frames: 'none', 'last' or 'all'
    Returns:
        ssq's _simulate generator
    '''
    args = case['args']
    return ENGINE._simulate(
        trace(case['ia']), trace(case['sv']),
        args.get('maxTime', math.inf), args.get('maxArrivals', math.inf),
        args.get('maxDepartures', math.inf), args.get('maxInSystem', math.inf),
        None, frames=frames)


################################################################################
def collect(simulation: Any) -> tuple[list[SsqFrame], dict[str, Any]]:
    ''' Run a simulation generator to its end

    Parameters:
        simulation: the generator
    Returns:
        the snapshots it yielded, and its results (tuple)
    '''
    frames: list[SsqFrame] = []
    try:
        while True:
            frames.append(next(simulation))
    except StopIteration as done:
        return frames, done.value


################################################################################
@pytest.mark.parametrize('case', CASES, ids=[c['name'] for c in CASES])
def test_one_snapshot_per_event_and_a_last_one(case: dict[str, Any]) -> None:
    ''' Every processed event gives a snapshot, then the whole-run snapshot'''
    frames, results = collect(simulate(case))
    events = results['numArrivals'] + results['numDepartures']
    assert len(frames) == events + 1
    assert [f.end_of_sim for f in frames] == [False] * events + [True]
    assert [f.time for f in frames] == sorted(f.time for f in frames)


################################################################################
@pytest.mark.parametrize('case', CASES, ids=[c['name'] for c in CASES])
def test_snapshots_do_not_change_the_simulation(case: dict[str, Any]) -> None:
    ''' The same results whether or not snapshots are taken'''
    plain = collect(simulate(case, 'none'))
    assert plain[0] == []
    for frames in ('last', 'all'):
        got = collect(simulate(case, frames))[1]
        assert got.keys() == plain[1].keys()
        for key, value in plain[1].items():
            assert np.allclose(np.asarray(got[key], dtype=float),
                               np.asarray(value, dtype=float),
                               equal_nan=True), key


################################################################################
@pytest.mark.parametrize('case', CASES, ids=[c['name'] for c in CASES])
def test_snapshots_describe_the_system(case: dict[str, Any]) -> None:
    ''' The jobs in the system, and who was just rejected or served'''
    frames, results = collect(simulate(case))
    rejected = results['rejected']
    accepted = [i + 1 for i, rej in enumerate(rejected) if not rej]
    for frame in frames:
        accepted_so_far = [j for j in accepted if j <= frame.num_arrivals]
        assert list(frame.curr_system) \
            == accepted_so_far[frame.num_departures:]
        assert frame.next_to_enter == frame.num_arrivals + 1
        assert frame.num_started <= frame.num_arrivals
        assert 0 <= frame.progress <= 1
        assert frame.n_times <= len(frame.times)
        if frame.new_dropped:
            assert rejected[frame.new_dropped - 1]
            assert frame.new_dropped == frame.num_arrivals
        if frame.new_served:
            assert frame.new_served \
                == accepted_so_far[frame.num_departures - 1]


################################################################################
def test_a_run_ended_by_time_shows_no_new_event_at_the_end() -> None:
    ''' R draws the last picture with nothing new, if time ran out first'''
    case = next(c for c in CASES if c['name'] == 'time20')
    frames, _ = collect(simulate(case))
    last, before = frames[-1], frames[-2]
    assert last.end_of_sim and last.time == 20.0
    assert (last.new_dropped, last.new_served) == (0, 0)
    assert last.curr_system == before.curr_system


################################################################################
@pytest.mark.parametrize('stop_after', [1, 3, 7])
def test_quit_stops_the_simulation_where_it_is(stop_after: int) -> None:
    ''' A "quit" sent after k events ends the run there: R's "q"'''
    case = next(c for c in CASES if c['name'] == 'caprej_time')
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
def test_quitting_after_a_departure_equals_a_run_ended_there() -> None:
    ''' The statistics of a quit run are those of a run that stops there'''
    case = next(c for c in CASES if c['name'] == 'arr30')
    frames, _ = collect(simulate(case))
    k = next(i for i, f in enumerate(frames) if f.num_departures == 6
             and f.new_served)
    sim = simulate(case)
    for _ in range(k + 1):
        next(sim)
    sim.send('quit')
    with pytest.raises(StopIteration) as done:
        next(sim)
    case_short = dict(case, args={'maxDepartures': 6})
    expected = collect(simulate(case_short, 'none'))[1]
    for key, value in expected.items():
        assert np.allclose(np.asarray(done.value.value[key], dtype=float),
                           np.asarray(value, dtype=float),
                           equal_nan=True), key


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
def recorder_for(name: str) -> tuple[QueueRecorder, FakePlayer]:
    ''' A recorder over one fixture case, with a fake player

    Parameters:
        name: the fixture's name
    Returns:
        the recorder and its player (tuple)
    '''
    case = next(c for c in CASES if c['name'] == name)
    recorder = QueueRecorder(simulate(case), None)
    recorder.player = FakePlayer()
    return recorder, recorder.player


################################################################################
def test_the_recorder_runs_the_simulation_only_as_far_as_asked() -> None:
    ''' Step k needs only k events; asking again, or going back, replays'''
    recorder, player = recorder_for('arr30')
    first = recorder.frame(3)
    assert len(recorder.frames) == 3 and not recorder.finished
    assert recorder.frame(5) is recorder.frames[4]
    assert recorder.frame(3) is first            # back to an earlier step
    assert len(recorder.frames) == 5


################################################################################
def test_the_last_step_is_known_once_it_is_reached() -> None:
    ''' The player learns the number of steps when the run ends'''
    recorder, player = recorder_for('arr30')
    total = recorder.end()
    assert total == len(recorder.frames) and recorder.finished
    assert recorder.frames[-1].end_of_sim
    assert recorder.frame(total + 5) is recorder.frames[-1]
    recorder2, player2 = recorder_for('arr30')
    recorder2.frame(total)
    assert player2.num_steps == total


################################################################################
def test_stopping_gives_the_results_so_far() -> None:
    ''' stop() ends the run where it is and finishes the statistics'''
    recorder, player = recorder_for('arr30')
    recorder.frame(10)
    recorder.stop()
    assert recorder.finished and recorder.frames[-1].end_of_sim
    assert (recorder.results['numArrivals'] + recorder.results['numDepartures']
            == 10)


################################################################################
def test_jump_goes_to_the_arrival_of_a_job() -> None:
    ''' R's "jump N" goes to the event that is the arrival of job N'''
    recorder, player = recorder_for('arr30')
    step = recorder.jump(5)
    frame = recorder.frame(step)
    assert frame.num_arrivals == 5
    assert frame.new_dropped == 0 and frame.next_to_enter == 6
    player.i = step
    with pytest.raises(ValueError, match='after 5'):
        recorder.jump(5)
    far = recorder.jump(10 ** 6)               # beyond the end: the last step
    assert recorder.frame(far).end_of_sim


################################################################################
def test_view_job_tells_what_is_known_of_a_job() -> None:
    ''' Capacity 1, arrivals every 1, service 2.5: jobs 2 and 3 are rejected'''
    case = dict(name='x', args={'maxArrivals': 5, 'maxInSystem': 1},
                ia=[1.0], sv=[2.5])
    recorder = QueueRecorder(simulate(case), None)
    player = recorder.player = FakePlayer()
    player.i = 3                      # after arrivals 1, 2 (rejected) and 3
    recorder.view_job('3')
    assert player.said == ['\tViewing Job 3',
                           '\t • Interarrival Time = 1.000',
                           '\t • Arrival Time      = 3.000',
                           '\t • (job rejected -- system full)']
    player.said.clear()
    recorder.view_job('1')
    assert player.said == ['\tViewing Job 1',
                           '\t • Interarrival Time = 1.000',
                           '\t • Arrival Time      = 1.000',
                           '\t • Start Time        = 1.000',
                           '\t • Wait Time         = 0.000',
                           '\t • Service Time      = 2.500',
                           '\t • Sojourn Time      = 2.500',
                           '\t • Departure Time    = 3.500 (future)']
    player.said.clear()
    recorder.view_job('4')
    assert player.said == ['\t<!> Job 4 has not yet arrived']
    player.said.clear()
    recorder.view_job('')
    assert 'must be followed by the job #' in player.said[0]


################################################################################
def test_view_job_notes_a_job_queued_but_not_started() -> None:
    ''' A job waiting in the queue has an arrival but no start yet'''
    case = dict(name='x', args={'maxArrivals': 5}, ia=[1.0], sv=[10.0])
    recorder = QueueRecorder(simulate(case), None)
    player = recorder.player = FakePlayer(i=3)
    recorder.view_job('3')
    assert player.said[-1] == '\t • (job queued but not started)'


################################################################################
@pytest.mark.parametrize('limits, title', [
    ((math.inf, math.inf), 'M / G / 1'),
    ((4, 25), 'M / G / 1  (K = 4, N = 25)'),
    ((4, math.inf), 'M / G / 1  (K = 4)'),          # R leaves this unclosed
    ((math.inf, 25), 'M / G / 1  (N = 25)')])
def test_the_queue_title(limits: tuple[float, float], title: str) -> None:
    ''' The notation, 1 server, and the finite limits'''
    assert queue_title('M', 'G', *limits) == title


################################################################################
def test_animation_arguments_follow_r() -> None:
    ''' Any show argument or plotDelay turns it on; defaults; overrides'''
    nothing = (None, None, None, None, None)
    assert not resolve_animation(False, *nothing, None, True, None).animate
    got = resolve_animation(False, True, None, None, None, None, None, True,
                            None)
    assert got.animate and got.show_queue and got.plot_delay == -1
    assert got.show_skyline == (False, False, False)
    with pytest.warns(UserWarning, match='defaulting to showQueue'):
        assert resolve_animation(False, *nothing, 0.5, True, None).animate
    with pytest.warns(UserWarning, match='defaulting to showQueue'):
        got = resolve_animation(True, *nothing, None, True, None)
    assert got.show_queue and got.show_skyline == (True, True, True)
    got = resolve_animation(True, False, 5, None, None, None, 0, True, None)
    assert got == (True, False, (True, False, True), 0)   # chmod-like octal
    got = resolve_animation(True, None, 2, True, None, True, None, True, None)
    assert got.show_skyline == (False, True, False)      # showSkyline wins


################################################################################
@pytest.mark.parametrize('kwargs, error', [
    (dict(plot_delay=-3), ValueError), (dict(plot_delay='x'), ValueError),
    (dict(show_skyline=0), ValueError), (dict(show_skyline=8), ValueError),
    (dict(show_queue='yes'), TypeError), (dict(show_title=1), TypeError)])
def test_bad_animation_arguments_are_refused(kwargs: dict[str, Any],
                                             error: type) -> None:
    ''' The same checks as R makes'''
    base: dict[str, Any] = dict(
        animate=True, show_queue=True, show_skyline=None,
        show_skyline_system=None, show_skyline_queue=None,
        show_skyline_server=None, plot_delay=None, show_title=True,
        job_image=None)
    with pytest.raises(error):
        resolve_animation(**{**base, **kwargs})


################################################################################
def test_job_images_are_not_yet_available() -> None:
    ''' Asking for them warns, and the animation goes on without them'''
    with pytest.warns(UserWarning, match="'jobImage' is not yet available"):
        got = resolve_animation(True, True, None, None, None, None, 0, True,
                                'cat.png')
    assert got.animate


################################################################################
def test_the_progress_bar_waits_until_asked() -> None:
    ''' A DeferredBar counts, and shows itself with the progress so far'''
    made: list[Any] = []

    class Bar:
        ''' A stand-in for tqdm'''
        def __init__(self) -> None:
            self.n, self.closed = 0, False
            made.append(self)

        def update(self, n: int) -> None:
            ''' Count'''
            self.n += n

        def close(self) -> None:
            ''' Close'''
            self.closed = True

    deferred = DeferredBar(Bar)
    deferred.update(100)
    assert made == []
    deferred.start()
    deferred.update(50)
    deferred.close()
    assert made[0].n == 150 and made[0].closed
    DeferredBar(Bar).close()                    # never shown: nothing to close


################################################################################
def test_plot_regions_follow_rs_stacking() -> None:
    ''' Two plots share the window; one fills it'''
    top, bottom = plot_rect(0, 2), plot_rect(1, 2)
    assert top[2] > bottom[3]                         # one above the other
    assert top[0] == bottom[0] and top[1] == bottom[1]
    assert plot_rect(0, 1)[3] - plot_rect(0, 1)[2] > top[3] - top[2]


################################################################################
def draw(frame:      SsqFrame,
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
    scene = Scene([QueuePanel(plot_rect(0, 2), title='M / M / 1'),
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
@pytest.mark.parametrize('case', CASES, ids=[c['name'] for c in CASES])
def test_every_snapshot_renders(case: dict[str, Any]) -> None:
    ''' No snapshot, including the last, breaks either panel'''
    frames, _ = collect(simulate(case))
    for frame in frames[::max(1, len(frames) // 12)] + frames[-1:]:
        scene = draw(frame)
        scene.close()
    plt.close('all')


################################################################################
def test_the_queue_picture_shows_the_state() -> None:
    ''' Clock, jobs, the server, the rejection path and the progress'''
    case = next(c for c in CASES if c['name'] == 'cap1')
    frames, _ = collect(simulate(case))
    dropped = next(f for f in frames if f.new_dropped)
    scene = draw(dropped)
    shown = texts(scene)
    assert f'System Clock: t = {pround(dropped.time)}' in shown
    assert str(dropped.new_dropped) in shown               # the rejected job
    assert f'n(t) =  {len(dropped.curr_system)}' in shown
    assert f'{round(dropped.progress * 100)}% Completed ' \
        f'({dropped.num_rejections} Rejected)' in shown
    assert str(dropped.next_to_enter) in shown
    scene.close()
    idle = next(f for f in frames if not f.curr_system)
    scene = draw(idle)
    assert 'idle' in texts(scene)
    scene.close()


################################################################################
def test_a_long_queue_is_drawn_with_dots_and_its_last_job() -> None:
    ''' R shows the first few waiting jobs, "...", and the newest job'''
    case = dict(name='x', args={'maxArrivals': 30}, ia=[0.1], sv=[5.0])
    frames, _ = collect(simulate(case))
    frame = max(frames, key=lambda f: len(f.curr_system))
    assert len(frame.curr_system) > 8
    scene = draw(frame)
    queue_ax = scene.axes[0]
    drawn = [t.get_text() for t in queue_ax.texts if t.get_text().isdigit()]
    assert str(frame.curr_system[-1]) in drawn            # the newest job
    assert str(frame.curr_system[1]) in drawn             # the first waiting
    assert len(drawn) < len(frame.curr_system) + 3        # not every job
    assert any(len(c.get_offsets()) == 3 for c in queue_ax.collections)
    scene.close()


################################################################################
def test_the_skyline_shows_recent_events_then_everything() -> None:
    ''' R plots the latest maxEventsPerSkyline events; the end shows all'''
    case = next(c for c in CASES if c['name'] == 'arr30')
    frames, _ = collect(simulate(case))
    middle, last = frames[40], frames[-1]
    scene = draw(middle, max_events=10)
    xs = scene.axes[1].lines[0].get_xdata()
    lo, hi = scene.axes[1].get_xlim()               # R's 4% beyond the data
    pad = 0.04 * (xs[-1] - xs[0])
    assert len(xs) == 11 and lo == pytest.approx(xs[0] - pad)
    assert hi == pytest.approx(xs[-1] + pad)
    scene.close()
    scene = draw(last, max_events=10)
    assert len(scene.axes[1].lines[0].get_xdata()) == last.n_times
    scene.close()


################################################################################
@pytest.mark.parametrize('show, names', [
    ((True, True, True), ['System', 'Queue', 'Server', 'Avg']),
    ((False, True, True), ['Queue', 'Server', 'Avg']),   # R drops Avg here
    ((True, False, False), ['System', 'Avg'])])
def test_the_skyline_legend(show: tuple[bool, bool, bool],
                            names: list[str]) -> None:
    ''' One entry per series shown, and always the average'''
    case = next(c for c in CASES if c['name'] == 'arr30')
    frames, _ = collect(simulate(case))
    scene = draw(frames[20], show=show)
    legend = scene.axes[1].get_legend()
    assert [t.get_text() for t in legend.get_texts()] == names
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
        np.allclose(np.asarray(a[k], dtype=float),
                    np.asarray(b[k], dtype=float), equal_nan=True) for k in a)


################################################################################
def test_animating_does_not_change_the_results() -> None:
    ''' The final picture only (plotDelay 0), or each frame timed'''
    plain = ssq(maxArrivals=40, seed=99, maxInSystem=4, saveAllStats=True,
                showOutput=False)
    for delay in (0, 0.001):
        got = ssq(maxArrivals=40, seed=99, maxInSystem=4, saveAllStats=True,
                  showOutput=False, plotDelay=delay, showQueue=True,
                  showSkyline=7)
        assert same_results(plain, got), delay
        plt.close('all')


################################################################################
def test_interactive_keys_step_and_quit_at_the_current_event(
        scripted: Callable[[list[str]], None]) -> None:
    ''' ENTER three times, then q: the run is what has happened by step 4'''
    scripted(['enter', 'enter', 'enter', 'q'])
    got = ssq(maxArrivals=40, seed=99, showQueue=True, showOutput=False)
    assert got['numArrivals'] + got['numDepartures'] == 4
    plt.close('all')


################################################################################
def test_back_does_not_undo_the_simulation(
        scripted: Callable[[list[str]], None]) -> None:
    ''' Going back shows an earlier picture; the run has still advanced'''
    scripted(['enter'] * 5 + ['left'] * 3 + ['q'])
    got = ssq(maxArrivals=40, seed=99, showQueue=True, showOutput=False)
    assert got['numArrivals'] + got['numDepartures'] == 6
    plt.close('all')


################################################################################
def test_e_runs_to_the_end_with_full_results(
        scripted: Callable[[list[str]], None]) -> None:
    ''' "e" finishes the simulation; the results are the whole run's'''
    plain = ssq(maxArrivals=40, seed=99, saveAllStats=True, showOutput=False)
    scripted(['enter', 'e', 'q'])
    got = ssq(maxArrivals=40, seed=99, saveAllStats=True, showOutput=False,
              showQueue=True, showSkyline=7)
    assert same_results(plain, got)
    plt.close('all')


################################################################################
def test_jump_goes_to_an_arrival_in_the_window(
        scripted: Callable[[list[str]], None]) -> None:
    ''' j, 6, ENTER shows the event after the 6th arrival'''
    scripted(['j', '6', 'enter', 'q'])
    got = ssq(maxArrivals=40, seed=99, showQueue=True, showOutput=False)
    assert got['numArrivals'] == 6
    plt.close('all')


################################################################################
def test_closing_the_window_ends_the_simulation_there(
        monkeypatch: pytest.MonkeyPatch) -> None:
    ''' A closed window is a quit: the results are those of the run so far'''
    orig = pl.Player.__init__

    def patched(self: pl.Player, *a: Any, **kw: Any) -> None:
        ''' Player.__init__ with a key that closes the window'''
        orig(self, *a, **kw, key_source=['enter', 'enter'])

    monkeypatch.setattr(pl.Player, '__init__', patched)
    got = ssq(maxArrivals=40, seed=99, showQueue=True, showOutput=False)
    assert got['numArrivals'] + got['numDepartures'] == 3
    plt.close('all')


################################################################################
def test_the_server_shows_service_and_completion_times() -> None:
    ''' As in ssqvis: s_i above the job in service, c_i below it'''
    case = dict(name='x', args={'maxArrivals': 5}, ia=[1.0], sv=[2.5])
    frames, _ = collect(simulate(case))
    busy = next(f for f in frames if f.curr_system and f.time == 2.0)
    assert busy.completion_time == pytest.approx(3.5)      # started at 1
    scene = draw(busy)
    shown = texts(scene)
    job = busy.curr_system[0]
    assert rf'$s_{{{job}}}$ = 2.5' in shown
    assert rf'$c_{{{job}}}$ = 3.500' in shown
    scene.close()
    idle = next(f for f in frames if not f.curr_system)
    assert math.isnan(idle.completion_time)
    scene = draw(idle)
    assert 'idle' in texts(scene)
    assert not any(t.startswith('$c_') for t in texts(scene))
    scene.close()


################################################################################
@pytest.mark.parametrize('before, after', [(9, 10), (99, 100)])
def test_the_queue_spacing_does_not_change_when_a_power_of_ten_arrives(
        before: int, after: int) -> None:
    ''' R takes a slot away at each power of ten, respacing the queue (and
    here resizing the boxes) though the numbers need no more room'''
    from dataclasses import replace
    case = dict(name='x', args={'maxArrivals': 30}, ia=[0.1], sv=[5.0])
    frames, _ = collect(simulate(case))
    base = max(frames, key=lambda f: len(f.curr_system))

    def drawn(last: int) -> list[tuple[float, float]]:
        ''' (x, width) of the boxes of two waiting jobs'''
        frame = replace(base, curr_system=(1, 2, 3, last - 1, last))
        scene = draw(frame)
        ax = scene.axes[0]
        out = []
        for job in (2, 3):
            t = next(t for t in ax.texts if t.get_text() == str(job))
            box = t.get_bbox_patch()
            out.append((t.get_position()[0], box.get_width()
                        if box is not None else 0.0))
        scene.close()
        return out

    for one, other in zip(drawn(before), drawn(after)):
        assert one == pytest.approx(other)


################################################################################
@pytest.mark.parametrize('job', [2, 96, 9944, 99999])
def test_the_finished_job_clears_the_server_and_arrow_tip(job: int) -> None:
    ''' The box sits just right of the server, and the departure arrow's head
    shows beyond it, whatever the digits of the number'''
    from pysimed.viz.panels.queue import (EXIT_GAP, OUT_END, OUT_START,
                                          SERVER_RADX, SERVER_X)
    panel = QueuePanel(plot_rect(0, 2))
    half = panel._job_half_width(job)
    assert OUT_START == SERVER_X + SERVER_RADX + 5          # the server's edge
    left = OUT_START + EXIT_GAP
    assert left - OUT_START >= 2                            # not touching it
    assert left + 2 * half < OUT_END - 2                    # head not covered


################################################################################
def test_the_skyline_leaves_off_a_last_tick_beyond_the_data() -> None:
    ''' As in ssqvis: pretty() for 0 to 3.3 ends at 3.5, which is not drawn,
    and the axis runs most of the way toward it; the label t follows the axis
    '''
    case = dict(name='x', args={'maxTime': 3.3}, ia=[0.9, 1.3, 0.4],
                sv=[0.8, 1.1, 0.5])
    frames, _ = collect(simulate(case))
    scene = Scene([SkylinePanel(plot_rect(0, 1), show=(True, True, True),
                                max_events=15, axis_label='t')],
                  canvas=(550, 600), figsize=(5.5, 6.0))
    scene.render(frames[-1])
    ax = scene.axes[0]
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels[-1] == '3' and '3.5' not in labels
    assert any(t.get_text() == 't' for t in ax.texts)
    scene.close()


################################################################################
def test_the_skyline_axis_is_the_same_length_in_every_frame() -> None:
    ''' The axis ends where the curves do, whatever ticks fall in range'''
    case = dict(name='x', args={'maxTime': 400}, ia=[0.9, 1.3, 0.4],
                sv=[0.8, 1.1, 0.5])
    frames, _ = collect(simulate(case))
    scene = Scene([SkylinePanel(plot_rect(0, 1), show=(True, True, True),
                                max_events=15, axis_label='t')],
                  canvas=(550, 600), figsize=(5.5, 6.0))
    ends = set()
    for frame in frames[20::7] + frames[-1:]:
        scene.render(frame)
        ax = scene.axes[0]
        lo, hi = ax.get_xlim()
        ends.add(round((ax.spines['bottom'].get_bounds()[1] - lo) / (hi - lo),
                       9))
    # it ends where the data does: 4% of the range short of the plot's edge
    assert len(ends) == 1
    assert next(iter(ends)) == pytest.approx(1.04 / 1.08, abs=1e-6)
    scene.close()


################################################################################
def test_the_room_above_the_clock_equals_the_room_below_the_count() -> None:
    ''' From the top border to the clock's text is as far as from the "n(t)"
    text down to the progress bar, which itself sits at the bottom border'''
    from matplotlib.patches import Rectangle
    case = dict(name='x', args={'maxArrivals': 30}, ia=[0.4, 0.7, 0.3],
                sv=[1.2345, 2.0, 0.7])
    frames, _ = collect(simulate(case))
    scene = Scene([QueuePanel(plot_rect(0, 2))], canvas=(550, 600),
                  figsize=(5.5, 6.0))
    scene.render([f for f in frames if len(f.curr_system) >= 3][4])
    ax = scene.axes[0]
    scene.fig.canvas.draw()
    inv, render = ax.transData.inverted(), scene.fig.canvas.get_renderer()

    def span(prefix: str) -> tuple[float, float]:
        t = next(t for t in ax.texts if t.get_text().startswith(prefix))
        bb = t.get_window_extent(render)
        return (inv.transform((bb.x0, bb.y0))[1],
                inv.transform((bb.x1, bb.y1))[1])

    bar = max(p.get_y() + p.get_height() for p in ax.patches
              if isinstance(p, Rectangle) and p.get_height() == 20
              and p.get_width() >= 100)
    above = 200 - span('System Clock')[1]
    below = span('n(t)')[0] - bar
    assert above == pytest.approx(below, abs=0.6)
    assert min(p.get_y() for p in ax.patches if isinstance(p, Rectangle)
               and p.get_height() == 20) < 1       # the bar at the border
    scene.close()


################################################################################
@pytest.mark.parametrize('max_time', [3.3, 100, 10000])
def test_the_skyline_margins_left_and_right_are_equal(max_time: float) -> None:
    ''' White space from the window's left edge to the left of the vertical
    axis's numbers equals that from where the curves stop to the right edge'''
    from pysimed.models._queue_common import CANVAS
    case = dict(name='x', args={'maxTime': max_time}, ia=[0.9, 1.3, 0.4],
                sv=[0.8, 1.1, 0.5])
    frames, _ = collect(simulate(case))
    rect = plot_rect(1, 2)
    sky = SkylinePanel(rect, show=(True, True, True), max_events=15,
                       axis_label='t', numbers_left=CANVAS[0] - rect[1])
    scene = Scene([QueuePanel(plot_rect(0, 2)), sky], canvas=CANVAS,
                  figsize=(7.5, 6.8 + 0.55))
    scene.render(frames[-1])
    fig, ax = scene.fig, scene.axes[1]
    fig.canvas.draw()
    render = fig.canvas.get_renderer()
    width = fig.get_figwidth() * fig.dpi
    left = min(t.get_window_extent(render).x0 for t in ax.get_yticklabels()
               if t.get_text())
    right = width - max(ln.get_window_extent(render).x1 for ln in ax.lines
                        if len(ln.get_xdata()) > 2)
    assert left == pytest.approx(right, abs=2)       # pixels of 750
    scene.close()


############################################################################################################################################################
def test_no_time_tick_is_drawn_left_of_the_axis_line() -> None:
    ''' A pretty() tick (such as 42 when the times begin at 44.9) left of
    where the horizontal axis line begins must not be drawn, alone'''
    from pysimed.models._queue_common import CANVAS
    case = dict(name='x', args={'maxTime': 400}, ia=[0.9, 1.3, 0.4],
                sv=[0.8, 1.1, 0.5])
    frames, _ = collect(simulate(case))
    rect = plot_rect(1, 2)
    for numbers_left in (None, CANVAS[0] - rect[1]):
        scene = Scene([SkylinePanel(rect, show=(True, True, True),
                                    max_events=15,
                                    numbers_left=numbers_left)],
                      canvas=CANVAS, figsize=(7.5, 6.8 + 0.55))
        for frame in frames[30:300:3]:
            scene.render(frame)
            ax = scene.axes[0]
            start = ax.spines['bottom'].get_bounds()[0]
            ticks = [float(t.get_text()) for t in ax.get_xticklabels()
                     if t.get_text()]
            assert all(v >= start - 1e-9 for v in ticks)
        scene.close()


################################################################################
def test_the_time_axis_has_no_line_left_of_zero() -> None:
    ''' While the times begin at 0 the axis line begins at 0; once they have
    shifted (0 is gone) it begins at the vertical axis, left of the first time
    '''
    from pysimed.models._queue_common import CANVAS
    case = dict(name='x', args={'maxTime': 400}, ia=[0.9, 1.3, 0.4],
                sv=[0.8, 1.1, 0.5])
    frames, _ = collect(simulate(case))
    rect = plot_rect(1, 2)
    scene = Scene([SkylinePanel(rect, show=(True, True, True), max_events=15,
                                numbers_left=CANVAS[0] - rect[1])],
                  canvas=CANVAS, figsize=(7.5, 6.8 + 0.55))
    scene.render(frames[5])                     # early: the times begin at 0
    ax = scene.axes[0]
    assert ax.spines['bottom'].get_bounds()[0] == 0
    scene.render(frames[100])                   # shifted
    ax = scene.axes[0]
    first = ax.lines[0].get_xdata()[0]
    assert first > 0 and ax.spines['bottom'].get_bounds()[0] < first
    scene.close()


################################################################################
def test_no_axis_line_left_of_zero_while_zero_is_still_shown() -> None:
    ''' Even when the times have begun to shift (0 is a little left of the
    first time, not yet gone), the line begins at 0 whenever 0 is drawn'''
    from pysimed.models._queue_common import CANVAS
    case = dict(name='x', args={'maxTime': 400}, ia=[0.9, 1.3, 0.4],
                sv=[0.8, 1.1, 0.5])
    frames, _ = collect(simulate(case))
    rect = plot_rect(1, 2)
    scene = Scene([SkylinePanel(rect, show=(True, True, True), max_events=15,
                                numbers_left=CANVAS[0] - rect[1])],
                  canvas=CANVAS, figsize=(7.5, 6.8 + 0.55))
    seen = set()
    for frame in frames[:60]:
        scene.render(frame)
        ax = scene.axes[0]
        ticks = [float(t.get_text()) for t in ax.get_xticklabels()
                 if t.get_text()]
        start = ax.spines['bottom'].get_bounds()[0]
        if 0 in ticks:
            assert start == 0
            seen.add('zero')
        else:
            seen.add('shifted')
    assert seen == {'zero', 'shifted'}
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
