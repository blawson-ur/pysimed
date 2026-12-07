''' Tests of iNHPP: the intensity function, the generation (against R's results
under BENCHMARK=TRUE), the arguments and the plots'''
from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pytest

from pysimed import iNHPP, set_seed
from pysimed.generators.rng_mt19937 import BENCHMARK
from pysimed.utils._rcompat import r_color
from pysimed.variates._pwl import PwlIntensity, previous_colors
from pysimed.viz import player as pl

DAY = {'x': [8, 10, 12, 14, 16, 18, 20, 22],
       'y': [1, 4, 2, 0, 0, 6, 3, 1]}
CASES = json.loads((Path(__file__).parent / 'data'
                    / 'inhpp_r_cases.json').read_text())


@pytest.fixture(autouse=True)
def close_figures() -> Any:
    ''' Close every figure a test opens'''
    yield
    plt.close('all')


################################################################################
def test_lambda_and_its_inverse() -> None:
    ''' The area under the trapezoid is 8; the inverse undoes Lambda, also
    across the flat stretch of zero rate in the day example'''
    trap = PwlIntensity({'x': [0, 2, 4, 6], 'y': [0, 2, 2, 0]})
    assert trap.total == pytest.approx(8)
    assert trap.Lambda(2.0) == pytest.approx(2)
    assert trap.Lambda(6.0) == pytest.approx(8)
    t = np.linspace(0, 6, 101)
    assert trap.LambdaInv(trap.Lambda(t)) == pytest.approx(t, abs=1e-9)
    day = PwlIntensity(DAY)
    e = np.linspace(0, day.total, 57)
    assert day.Lambda(day.LambdaInv(e)) == pytest.approx(e, abs=1e-9)


def test_a_table_may_be_given_several_ways() -> None:
    ''' dict, list of pairs, array and anything with to_numpy'''
    pairs = [(0, 1), (4, 3)]
    expect = PwlIntensity({'x': [0, 4], 'y': [1, 3]}).total

    class Frame:
        ''' Stands for a DataFrame'''
        def to_numpy(self) -> np.ndarray:
            ''' The values'''
            return np.array(pairs)

    for table in (pairs, np.array(pairs), Frame(), {'t': [0, 4], 'r': [1, 3]}):
        assert PwlIntensity(table).total == pytest.approx(expect)


@pytest.mark.parametrize('table, error, message', [
    ('abc', TypeError, 'table of two columns'),
    ({'x': [0, 1], 'y': [1, 1], 'z': [0, 0]}, TypeError, 'two columns'),
    ({'x': [0, 1], 'y': [1]}, TypeError, 'two columns'),
    ([(0, 1, 2), (1, 1, 1)], TypeError, 'two columns'),
    ({'x': [0], 'y': [1]}, ValueError, 'at least 2 rows'),
    ({'x': list(range(26)), 'y': [1] * 26}, ValueError, 'at most 25 rows'),
    ({'x': [0, 0, 1], 'y': [1, 1, 1]}, ValueError, 'strictly increasing'),
    ({'x': [0, 1], 'y': [1, -1]}, ValueError, 'non-negative'),
    ({'x': [0, 1], 'y': [0, 0]}, ValueError, 'positive rate'),
    ({'x': [0, math.inf], 'y': [1, 1]}, ValueError, 'finite'),
    ({'x': [0, 1], 'y': [1, True]}, ValueError, 'numeric'),
])
def test_bad_intensity_functions_are_refused(table: Any, error: type,
                                             message: str) -> None:
    ''' The checks R's MakePWLIntensity makes'''
    with pytest.raises(error, match=message):
        PwlIntensity(table)


@pytest.mark.parametrize('kwargs, error, message', [
    (dict(numRealizations=0), ValueError, 'numRealizations'),
    (dict(numRealizations=6), ValueError, 'at most 5'),
    (dict(seed=0), ValueError, 'seed'),
    (dict(plot='yes'), TypeError, 'plot'),
    (dict(maxInvPlotted=2), ValueError, 'maxInvPlotted'),
    (dict(plotDelay=-2), ValueError, 'plotDelay'),
    (dict(sampleColor='nocolor'), ValueError, 'sampleColor'),
    (dict(populationColor='nocolor'), ValueError, 'populationColor'),
    (dict(show=8), ValueError, 'show'),
    (dict(bogus=1), TypeError, 'bogus'),
])
def test_bad_arguments_are_refused(kwargs: dict[str, Any], error: type,
                                   message: str) -> None:
    ''' The checks R makes (R's extra arguments are TypeErrors here)'''
    with pytest.raises(error, match=message):
        iNHPP(**kwargs)


def test_many_realizations_are_allowed_without_plotting() -> None:
    ''' Only plotting is limited to 5'''
    assert len(iNHPP(numRealizations=50, seed=1, plot=False)) == 50


################################################################################
def test_seed_reproduces_and_current_state_continues() -> None:
    ''' The same seed gives the same times; no seed continues the stream'''
    first = iNHPP(seed=5, plot=False)
    assert iNHPP(seed=5, plot=False) == first
    set_seed(5)
    again = iNHPP(plot=False)
    assert again == first
    assert iNHPP(plot=False) != first


def test_the_times_are_sorted_and_inside_the_axis() -> None:
    ''' Times are in the units given, not shifted to begin at zero'''
    out = iNHPP(DAY, numRealizations=4, seed=3, plot=False)
    assert len(out) == 4
    for times in out:
        assert times == sorted(times)
        assert all(8 <= t <= 22 for t in times)
        assert not any(14 < t < 16 for t in times)       # no arrivals


def test_the_mean_count_is_the_area_under_the_intensity() -> None:
    ''' 1000 realizations average near 8 events'''
    out = iNHPP(numRealizations=1000, seed=8675309, plot=False)
    assert np.mean([len(t) for t in out]) == pytest.approx(8, abs=0.3)


@pytest.mark.skipif(not BENCHMARK, reason='compares with R (BENCHMARK=TRUE)')
def test_matches_r_under_benchmark() -> None:
    ''' Exp(1) variates from stream 0 here are R's stream 1'''
    got = dict(default=iNHPP(seed=8675309, plot=False),
               three=iNHPP(numRealizations=3, seed=8675309, plot=False),
               const=iNHPP({'x': [0, 10], 'y': [3, 3]}, seed=8675309,
                           plot=False),
               day=iNHPP(DAY, numRealizations=3, seed=8675309, plot=False))
    for name, expected in CASES.items():
        flat = (lambda v: np.concatenate([np.ravel(x) for x in v])
                if isinstance(v[0], list) else np.asarray(v))
        assert flat(got[name]) == pytest.approx(flat(expected), rel=0,
                                                abs=1e-12)


@pytest.mark.parametrize('color, expected', [
    ('red3', ['#0072B2', '#E69F00', '#009E73', '#CC79A7']),
    ('#0072B2', ['#E69F00', '#009E73', '#CC79A7', '#D55E00']),
    ('orange', ['#0072B2', '#009E73', '#CC79A7', '#56B4E9']),
    ('grey', ['#0072B2', '#E69F00', '#009E73', '#CC79A7']),
])
def test_earlier_realization_colors_match_r(color: str,
                                            expected: list[str]) -> None:
    ''' Candidates too near the sample color (Delta-E < 30) are skipped'''
    assert previous_colors(r_color(color), 4) == expected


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


@pytest.mark.parametrize('kwargs, n_axes', [
    (dict(), 3), (dict(show=7), 3), (dict(show=6), 2), (dict(show=3), 2),
    (dict(show=1), 1), (dict(showIF=False, showRealization=False), 1),
    (dict(showTitle=False), 3), (dict(numRealizations=5), 3),
    (dict(maxInvPlotted=3), 3), (dict(sampleColor='blue'), 3)])
def test_plots_draw(kwargs: dict[str, Any], n_axes: int) -> None:
    ''' The final picture for each combination of plots'''
    res = iNHPP(seed=8675309, **kwargs)
    axes = [a for a in (res.ax_if, res.ax_inversion, res.ax_realization)
            if a is not None]
    assert len(axes) == n_axes and res.fig is not None


def test_a_realization_with_no_events_still_plots() -> None:
    ''' A tiny rate gives none: one step each, an empty stair'''
    res = iNHPP({'x': [0, 1], 'y': [1e-9, 1e-9]}, numRealizations=3, seed=2)
    assert [len(t) for t in res] == [0, 0, 0]


def test_stepping_and_quitting_returns_the_events_shown(
        scripted: Callable[[list[str]], None]) -> None:
    ''' ENTER three times, then q: the first four events'''
    full = iNHPP(seed=8675309, plot=False)
    scripted(['enter', 'enter', 'enter', 'q'])
    got = iNHPP(seed=8675309, plotDelay=-1)
    assert got == full[:4]


def test_end_returns_everything_and_jump_goes_ahead(
        scripted: Callable[[list[str]], None]) -> None:
    ''' e runs to the end; j 5 shows step 5, so q then returns the
    realizations through the one showing, cut at its fifth event'''
    full = iNHPP(numRealizations=2, seed=8675309, plot=False)
    scripted(['e'])
    assert iNHPP(numRealizations=2, seed=8675309, plotDelay=-1) == full
    scripted(['j', '5', 'enter', 'q'])
    got = iNHPP(numRealizations=2, seed=8675309, plotDelay=-1)
    assert got == [full[0][:5]]


def test_latest_prints_the_latest_inversion(
        monkeypatch: pytest.MonkeyPatch) -> None:
    ''' The terminal's "latest" tells the E and t of the current step'''
    said: list[str] = []
    players: list[pl.Player] = []
    orig = pl.Player.__init__

    def patched(self: pl.Player, *a: Any, **kw: Any) -> None:
        ''' Player.__init__ with scripted keys, collecting its messages'''
        kw['print_fn'] = said.append
        orig(self, *a, **kw, key_source=['enter', 'q'])
        players.append(self)

    monkeypatch.setattr(pl.Player, '__init__', patched)
    iNHPP(seed=8675309, plotDelay=-1)
    players[0].handle_terminal('latest')
    first = iNHPP(seed=8675309, plot=False)
    assert said[-1].startswith('\tMapped E = ')
    assert f'{first[1]:.3f}' in said[-1]


def test_progress_bar_only_for_many_unplotted_realizations(monkeypatch):
    from pysimed.montecarlo import _common
    shown = []
    real = _common.Bar

    class Spy(real):
        def __init__(self, nrep, show):
            shown.append((nrep, show))
            super().__init__(nrep, show)
    monkeypatch.setattr(_common, 'Bar', Spy)
    iNHPP(numRealizations=6, plot=False, seed=1)
    iNHPP(numRealizations=5, plot=False, seed=1)
    iNHPP(numRealizations=6, plot=False, seed=1, showProgress=False)
    assert shown == [(6, True), (5, False), (6, False)]
    with pytest.raises(TypeError):
        iNHPP(plot=False, showProgress='yes')
