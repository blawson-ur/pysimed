''' Tests for ssqvis: the simulation, its frames and the animation'''
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

import pysimed.viz.player as pl
from pysimed import set_seed, ssq, ssqvis
from pysimed.generators.rng_mt19937 import BENCHMARK
from pysimed.models import _ssqvis_animation as anim
from pysimed.models._ssqvis_animation import VisRecorder
from pysimed.models._ssqvis_sim import Process, VisSimulation

pytestmark = pytest.mark.skipif(
    BENCHMARK, reason='these tests assume the numpy generator, not R via rpy2')

CONFIGS: list[dict[str, Any]] = [
    dict(maxArrivals=4), dict(maxArrivals=25), dict(maxTime=20),
    dict(maxDepartures=10),
    dict(maxArrivals=15, interarrivalType='G', serviceType='G')]

SAVE = dict(saveAllStats=True, showOutput=False)


@pytest.fixture(autouse=True)
def close_figures() -> Any:
    ''' Close every figure a test opens'''
    yield
    plt.close('all')


################################################################################
def simulate(seed: int = 1234, building: bool = True, **kw: Any
            ) -> tuple[dict[str, Any], list[Any]]:
    ''' Run the simulation to its end, collecting its frames

    Parameters:
        seed:     the seed
        building: whether to build frames
        kw:       maxArrivals, maxTime, maxDepartures
    Returns:
        the results and the frames (tuple)
    '''
    set_seed(seed)
    sim = VisSimulation(Process(kw.get('interarrivalType', 'M'), True),
                        Process(kw.get('serviceType', 'M'), False),
                        kw.get('maxTime', math.inf),
                        kw.get('maxArrivals', math.inf),
                        kw.get('maxDepartures', math.inf), 15, None,
                        building).run()
    frames = []
    try:
        while True:
            frames.append(next(sim))
    except StopIteration as done:
        return done.value, frames


################################################################################
@pytest.mark.parametrize('kw', CONFIGS)
def test_results_equal_ssqs(kw: dict[str, Any]) -> None:
    ''' ssqvis simulates the same queue as ssq: same draws, same statistics'''
    got = ssqvis(seed=1234, plotDelay=0, **SAVE, **kw)
    want = ssq(seed=1234, **SAVE, **kw)
    for key in got:
        assert np.allclose(got[key], want[key]), key


################################################################################
@pytest.mark.parametrize('kw', CONFIGS)
def test_building_frames_does_not_change_the_simulation(
        kw: dict[str, Any]) -> None:
    ''' The same results whether or not the steps are drawn'''
    plain, none = simulate(building=False, **kw)
    framed, frames = simulate(building=True, **kw)
    assert len(none) == 1                            # only the last frame
    assert plain.keys() == framed.keys()
    assert all(np.allclose(plain[k], framed[k]) for k in plain)


################################################################################
def expected_pauses(results: dict[str, Any], max_arrivals: float) -> int:
    ''' How many frames R's animation has, from the course of the run:
    8 to start, then for each event the pauses of its steps and one at the
    end of the cycle, and the final picture

    Parameters:
        results:      the simulation's results
        max_arrivals: the arrival limit
    Returns:
        the number of frames (int)
    '''
    n = results['numInSystemN']
    total, arrivals = 8 + 1, 0
    for before, after in zip(n, n[1:]):
        if after == before:               # the run's end, not an event
            continue
        if after > before:                # an arrival
            arrivals += 1
            last = arrivals == max_arrivals
            total += 5 + (3 if last else 4 if after == 1 else 5) + 1
            total -= 0 if after == 1 else 5   # no service step unless empty
        else:                             # a departure
            total += (5 if after > 0 else 3) + 1
    return total


################################################################################
@pytest.mark.parametrize('kw', [dict(maxArrivals=4), dict(maxArrivals=25),
                                dict(maxDepartures=10)])
def test_the_number_of_frames_follows_rs_pauses(kw: dict[str, Any]) -> None:
    ''' 8 pauses to initialize, 5 + 4 + 1 for an arrival to an idle server
    (5 + 5 + 1... see expected_pauses), and so on'''
    results, frames = simulate(**kw)
    assert len(frames) == expected_pauses(results, kw.get('maxArrivals',
                                                          math.inf))


################################################################################
def test_the_first_frames_are_the_calendar_initialization() -> None:
    ''' R's seven steps, then "Determine Next Event Type", then the clock
    advances to the first arrival'''
    _, frames = simulate(maxArrivals=4)
    assert [f.chyron for f in frames[:9]] == [
        'Initialize Calendar',
        'Initialize Calendar : Initially, Impossible Events',
        'Initialize Calendar : Generate U(0, 1) For 1st Interarrival',
        'Initialize Calendar : Generate 1st Interarrival Time By Inverting',
        'Initialize Calendar : Compute 1st Arrival Time',
        'Initialize Calendar : Place 1st Arrival Time On Calendar',
        'Initialization Complete : Begin Event Loop',
        'Determine Next Event Type : Find Minimum Time On Calendar',
        'Advance System Clock']
    assert frames[0].calendar.arrival == math.inf
    assert frames[5].calendar.arrival == frames[8].calendar.arrival
    assert frames[2].idf is not None and math.isnan(frames[2].idf.x)
    assert frames[3].idf is not None and not math.isnan(frames[3].idf.x)
    assert frames[8].queue.ids_in_system == (1,)


################################################################################
def test_the_last_frame_shows_the_whole_run() -> None:
    ''' "Execution Finished", with the full skyline and final statistics'''
    results, frames = simulate(maxArrivals=6)
    last = frames[-1]
    assert last.end_of_sim and last.chyron == 'Execution Finished'
    assert last.n_times == len(results['numInSystemT'])
    assert last.stats.n == results['numDepartures']
    assert last.stats.wait is not None
    assert last.stats.wait[1] == pytest.approx(results['avgWait'])
    assert last.stats.in_system[1] == pytest.approx(
        results['avgNumInSystem'])
    assert not any(f.end_of_sim for f in frames[:-1])


################################################################################
def test_statistics_are_yellow_only_when_they_just_changed() -> None:
    ''' The first drawing after an event highlights what changed; the drawing
    at the end of the cycle shows no highlight'''
    _, frames = simulate(maxArrivals=6)
    assert any(any(f.stats_changed) for f in frames)
    ends = [f for f in frames if f.chyron.startswith('Determine Next Event')
            and f.calendar.encircle != (False, False)]
    assert ends and not any(any(f.stats_changed) for f in ends[1:2])


################################################################################
def test_the_jump_marker_is_on_the_first_frame_of_each_arrival() -> None:
    ''' R's "jump N" lands on the first step of the Nth arrival'''
    _, frames = simulate(maxArrivals=8)
    marks = [f.jump_job for f in frames if f.jump_job]
    assert marks == list(range(1, 9))
    for f in frames:
        if f.jump_job:
            assert f.num_arrivals == f.jump_job
            assert f.chyron == 'Advance System Clock'


################################################################################
def test_a_pending_service_makes_the_server_orange() -> None:
    ''' The queue picture knows which of the service and completion times
    are known'''
    _, frames = simulate(maxArrivals=4)
    after_clock = frames[8].queue                        # job 1 has arrived
    assert math.isnan(after_clock.service)
    inverted = frames[10].queue
    assert not math.isnan(inverted.service)
    assert math.isnan(inverted.completion)
    placed = frames[12].queue
    assert placed.completion == pytest.approx(
        frames[12].calendar.completion)


################################################################################
@pytest.mark.parametrize('stop', [1, 5, 9, 12, 20])
def test_quit_stops_the_simulation_there(stop: int) -> None:
    ''' q at a frame ends the run where it is; its results are the run so
    far, and the last frame says it is finished'''
    set_seed(7)
    sim = VisSimulation(Process('M', True), Process('M', False), math.inf,
                        30, math.inf, 15, None, True).run()
    rec = VisRecorder(sim, None)
    rec.frame(stop)
    rec.stop()
    assert rec.results is not None
    assert rec.frames[-1].end_of_sim
    assert len(rec.frames) <= stop + 1
    assert rec.results['numArrivals'] <= 30


################################################################################
def test_end_runs_to_the_end_without_building_frames() -> None:
    ''' "e" gives the whole run's results, with only the final frame added'''
    full, _ = simulate(maxArrivals=30, building=False)
    set_seed(1234)
    sim = VisSimulation(Process('M', True), Process('M', False), math.inf,
                        30, math.inf, 15, None, True).run()
    rec = VisRecorder(sim, None)
    rec.frame(3)
    last = rec.end()
    assert last == 4 and rec.frames[-1].end_of_sim
    assert rec.results is not None
    assert all(np.allclose(rec.results[k], full[k]) for k in full)


################################################################################
def test_jump_goes_to_the_arrival_of_a_job() -> None:
    ''' jump N shows the first step of arrival N, building no frames between'''
    set_seed(1234)
    sim = VisSimulation(Process('M', True), Process('M', False), math.inf,
                        30, math.inf, 15, None, True).run()
    rec = VisRecorder(sim, None)

    class Fake:
        i = 1
    rec.player = Fake()
    rec.frame(1)
    step = rec.jump(5)
    assert rec.frames[step - 1].jump_job == 5
    assert len(rec.frames) < 40                     # frames were skipped
    Fake.i = step
    with pytest.raises(ValueError, match='needs an arrival after 5'):
        rec.jump(4)
    # a jump past the end goes to the last step
    step = rec.jump(99)
    assert rec.frames[step - 1].end_of_sim


################################################################################
def test_every_frame_renders() -> None:
    ''' The panels draw every frame of a short run'''
    from pysimed.viz.panels import SkylinePanel
    from pysimed.viz.panels.ssqvis import SKYLINE_PLOT, SsqvisPanel
    from pysimed.viz.scene import Scene
    _, frames = simulate(maxArrivals=5)
    panels: list[Any] = [
        SsqvisPanel(anim.canvas_rect((0, 200, 0, 200)), title='t',
                    font_scale=1.3),
        SkylinePanel(anim.canvas_rect(SKYLINE_PLOT), show=(True, True, True),
                     max_events=15, font_scale=0.72, title_pad=2)]
    scene = Scene(panels, canvas=anim.CANVAS, figsize=anim.FIGSIZE,
                  fig=plt.figure(figsize=anim.FIGSIZE))
    for frame in frames:
        scene.render(frame)


################################################################################
def test_a_long_queue_and_big_job_numbers_render() -> None:
    ''' Many jobs waiting (the "..."), with numbers of several digits'''
    from pysimed.viz.panels.ssqvis import SsqvisPanel
    from pysimed.viz.scene import Scene
    _, frames = simulate(maxArrivals=60, interarrivalType='G',
                         serviceType='M', seed=3)
    longest = max(frames, key=lambda f: len(f.queue.ids_in_system))
    assert len(longest.queue.ids_in_system) >= 4
    scene = Scene([SsqvisPanel(anim.canvas_rect((0, 200, 0, 200)), title=None,
                               font_scale=1.3)],
                  canvas=anim.CANVAS, figsize=anim.FIGSIZE,
                  fig=plt.figure(figsize=anim.FIGSIZE))
    scene.render(longest)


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
def test_animating_does_not_change_the_results() -> None:
    ''' The final picture only (plotDelay 0), or each step timed'''
    plain = ssqvis(seed=99, maxArrivals=12, plotDelay=0, **SAVE)
    got = ssqvis(seed=99, maxArrivals=12, plotDelay=0.0001, **SAVE)
    assert all(np.allclose(plain[k], got[k]) for k in plain)


################################################################################
def test_interactive_keys_step_and_quit(
        scripted: Callable[[list[str]], None]) -> None:
    ''' 8 ENTERs reach the clock's first advance (frame 9); then q'''
    scripted(['enter'] * 8 + ['q'])
    got = ssqvis(seed=99, maxArrivals=12, showOutput=False)
    assert got['numArrivals'] == 1 and got['numDepartures'] == 0


################################################################################
def test_e_runs_to_the_end_with_full_results(
        scripted: Callable[[list[str]], None]) -> None:
    ''' "e" finishes the simulation; the results are the whole run's'''
    plain = ssqvis(seed=99, maxArrivals=12, plotDelay=0, **SAVE)
    scripted(['enter', 'e', 'q'])
    got = ssqvis(seed=99, maxArrivals=12, **SAVE)
    assert all(np.allclose(plain[k], got[k]) for k in plain)


################################################################################
def test_jump_goes_to_an_arrival_in_the_window(
        scripted: Callable[[list[str]], None]) -> None:
    ''' j, 6, ENTER shows the 6th arrival; then q'''
    scripted(['j', '6', 'enter', 'q'])
    got = ssqvis(seed=99, maxArrivals=30, showOutput=False)
    assert got['numArrivals'] == 6


################################################################################
def test_view_job_tells_what_is_known_of_a_job() -> None:
    ''' "job n" prints what ssq's does: the times known so far'''
    set_seed(1234)
    sim = VisSimulation(Process('M', True), Process('M', False), math.inf,
                        10, math.inf, 15, None, True).run()
    rec = VisRecorder(sim, None)
    said: list[str] = []

    class Fake:
        i = 1
        say = staticmethod(said.append)
    rec.player = Fake()
    Fake.i = 14                              # job 1 is in service
    rec.frame(14)
    rec.view_job('1')
    assert said[0] == '\tViewing Job 1'
    assert said[1].startswith('\t • Interarrival Time = ')
    assert said[2].startswith('\t • Arrival Time      = ')
    assert said[3].startswith('\t • Start Time        = ')
    assert 'Wait Time         = 0.000' in said[4]
    assert said[-1].startswith('\t • Departure Time    = ')
    said.clear()
    rec.view_job('2')
    assert 'has not yet arrived' in said[0]
    said.clear()
    rec.view_job('x')
    assert "must be followed by the job #" in said[0]


################################################################################
@pytest.mark.parametrize('kwargs, message', [
    (dict(), 'at least one of'),
    (dict(maxArrivals=5, interarrivalType='D'), "must be either 'M' or 'G'"),
    (dict(maxArrivals=5, serviceType='X'), "must be either 'M' or 'G'"),
    (dict(maxArrivals=5, plotDelay=-2), 'plotDelay'),
    (dict(maxArrivals=0), 'maxArrivals'),
    (dict(maxArrivals=5, maxEventsPerSkyline=0), 'maxEventsPerSkyline'),
    (dict(maxArrivals=5, showSkyline=9), 'showSkyline'),
])
def test_bad_arguments_are_refused(kwargs: dict[str, Any],
                                   message: str) -> None:
    ''' Arguments are checked as in R (custom functions and "D" are not
    supported)'''
    with pytest.raises(ValueError, match=message):
        ssqvis(plotDelay=kwargs.pop('plotDelay', 0), **kwargs)


################################################################################
def test_show_skyline_chooses_the_skylines() -> None:
    ''' showSkyline overrides the individual flags, as in ssq'''
    got = ssqvis(seed=5, maxArrivals=3, showSkyline=1, plotDelay=0,
                 showOutput=False)
    assert got['numArrivals'] == 3


################################################################################
def test_job_images_are_not_yet_available() -> None:
    ''' A warning, and the argument is ignored'''
    with pytest.warns(UserWarning, match='jobImage'):
        ssqvis(seed=5, maxArrivals=3, plotDelay=0, showOutput=False,
               jobImage='x.png')


################################################################################
def test_progress_bars_follow_r_while_animating(monkeypatch: Any) -> None:
    ''' showProgress is True by default (as in R): with only the last picture
    the bar is shown as usual, and asking for none shows none'''
    import sys

    import pysimed.models.ssq     # noqa: F401  (the modules, not the functions)
    import pysimed.models.ssqvis  # noqa: F401
    made: list[int] = []
    for name in ('pysimed.models.ssq', 'pysimed.models.ssqvis'):
        module = sys.modules[name]
        monkeypatch.setattr(module, 'interactive', lambda: True)
        monkeypatch.setattr(module, 'make_progress_bar',
                            lambda *a: made.append(1) or _Bar())
    from pysimed import ssq, ssqvis
    quiet = dict(maxTime=30, seed=1, plotDelay=0, showOutput=False)
    ssq(animate=True, showQueue=True, **quiet)
    ssqvis(**quiet)
    assert len(made) == 2
    made.clear()
    ssq(animate=True, showQueue=True, showProgress=False, **quiet)
    ssqvis(showProgress=False, **quiet)
    assert made == []
    ssq(maxTime=30, seed=1, showOutput=False)        # not animating
    assert len(made) == 1


class _Bar:
    ''' A progress bar that does nothing'''

    def update(self, n: int) -> None:
        ''' Count progress'''

    def close(self) -> None:
        ''' Finish'''


################################################################################
def test_the_queue_spacing_does_not_change_when_job_10_arrives() -> None:
    ''' R takes a slot away at every power of ten, shifting the whole queue,
    though the boxes are no wider; here the slots follow the box width'''
    from dataclasses import replace
    from pysimed.viz.panels.ssqvis import SsqvisPanel
    from pysimed.viz.scene import Scene
    _, frames = simulate(maxArrivals=60, interarrivalType='G',
                         serviceType='M', seed=3)
    base = max(frames, key=lambda f: len(f.queue.ids_in_system))

    def positions(ids: tuple[int, ...]) -> list[float]:
        ''' x of the waiting jobs' numbers (all but the one in service)'''
        frame = replace(base, queue=replace(base.queue, ids_in_system=ids))
        scene = Scene([SsqvisPanel(anim.canvas_rect((0, 200, 0, 200)),
                                   title=None, font_scale=1.3)],
                      canvas=anim.CANVAS, figsize=anim.FIGSIZE,
                      fig=plt.figure(figsize=anim.FIGSIZE))
        scene.render(frame)
        got = {t.get_text(): t.get_position()[0]
               for t in scene.axes[0].texts}
        return [got[str(j)] for j in ids[1:3]]

    assert positions((1, 2, 3, 8, 9)) == pytest.approx(
        positions((1, 2, 3, 8, 10)))
    assert positions((1, 2, 3, 98, 99)) == pytest.approx(
        positions((1, 2, 3, 98, 100)))


################################################################################
def test_the_skyline_axes_in_ssqvis() -> None:
    ''' No axis line left of 0 while 0 is the first time, no tick alone left
    of the line, and a 0-to-1 left axis before anything is plotted'''
    from pysimed.viz.panels import SkylinePanel
    from pysimed.viz.panels.ssqvis import SKYLINE_PLOT, SsqvisPanel
    from pysimed.viz.scene import Scene
    _, frames = simulate(maxTime=100, seed=12345)
    panels: list[Any] = [
        SsqvisPanel(anim.canvas_rect((0, 200, 0, 200)), title='t',
                    font_scale=anim.FONT, width_in=anim.WIDTH),
        SkylinePanel(anim.canvas_rect(SKYLINE_PLOT), show=(True, True, True),
                     max_events=15, font_scale=0.72, title_pad=2)]
    scene = Scene(panels, canvas=anim.CANVAS, figsize=anim.FIGSIZE,
                  fig=plt.figure(figsize=anim.FIGSIZE))
    scene.render(frames[0])                        # nothing plotted yet
    ax = scene.axes[1]
    assert [t.get_text() for t in ax.get_yticklabels()] == ['0', '1']
    assert ax.spines['left'].get_bounds() == (0, 1)
    for frame in frames[::5]:
        scene.render(frame)
        ax = scene.axes[1]
        start = ax.spines['bottom'].get_bounds()[0]
        ticks = [float(t.get_text()) for t in ax.get_xticklabels()
                 if t.get_text()]
        assert all(v >= start - 1e-9 for v in ticks)
        first = next((ln.get_xdata()[0] for ln in ax.lines
                      if len(ln.get_xdata()) > 2), None)
        if first == 0:
            assert start == 0                      # no line left of 0


################################################################################
def test_the_progress_bar_runs_through_100_percent() -> None:
    ''' However the run ends, the bar is brought to the full 1000 and closed'''
    class Count:
        ''' A bar that counts'''
        total, closed = 0, False

        def update(self, n: int) -> None:
            ''' Count progress'''
            self.total += n

        def close(self) -> None:
            ''' Finish'''
            self.closed = True

    for kwargs in (dict(max_time=50.0, max_arrivals=math.inf),
                   dict(max_time=math.inf, max_arrivals=12)):
        set_seed(1234)
        bar = Count()
        sim = VisSimulation(Process('M', True), Process('M', False),
                            kwargs['max_time'], kwargs['max_arrivals'],
                            math.inf, 15, bar, False).run()
        try:
            while True:
                next(sim)
        except StopIteration:
            pass
        assert bar.total == 1000 and bar.closed
