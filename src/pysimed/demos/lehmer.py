''' Lehmer (multiplicative linear congruential) generator and animation.

    X_{k+1} = a * X_k  (mod m)

Lehmer, D.H. (1951). Mathematical Models in Large-Scale Computing Units.
Ann. Comput. Lab. Harvard University, 26, 141-146.
'''
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial

from pysimed.utils._error_checks import is_num, validate


MAX_M: int = 1000         # m must be less than this: the whole period is found
MAX_STEPS: int = 10000    # most steps (ten times the longest possible cycle)


################################################################################
def _lehmer_period(a:    int,
                   m:    int,
                   seed: int
                  ) -> tuple[list[int], list[int], int | None]:
    ''' Find the cycle reached from a seed

    Parameters:
        a:    the multiplier
        m:    the modulus
        seed: the initial value X_0
    Returns:
        (cycle, clock, seed_idx): cycle in generation order (cycle[0] is the
        seed when the seed is in the cycle); clock is the same cycle rotated
        so that 1, if present, is first; seed_idx is the 0-based position of
        the seed in clock, or None if the seed is not part of the cycle, as
        in a=12, m=20, seed=7 (tuple of list, list and int or None)
    '''
    seen = [seed]
    xc = seed
    seen_set = {seed}
    while True:
        xn = (a * xc) % m
        if xn == seed or xn == xc or xn in seen_set:
            break
        seen.append(xn)
        seen_set.add(xn)
        xc = xn

    if xn == xc:                      # fixed point: period 1
        cycle = [xn]
    else:
        cycle = seen[seen.index(xn):]

    if 1 in cycle and cycle[0] != 1:
        k = cycle.index(1)
        clock = cycle[k:] + cycle[:k]
    else:
        clock = list(cycle)
    seed_idx = clock.index(seed) if seed in clock else None
    return cycle, clock, seed_idx


@dataclass
class LehmerState:
    ''' Snapshot handed to the panels for one animation step

    Parameters:
        step:         1-based step number
        a:            the multiplier
        m:            the modulus
        seed:         the initial value X_0
        cycle:        the cycle in clock order
        seed_idx:     position of the seed in cycle, or None if absent
        cur_idx:      position of the current value in cycle
        xc:           the previous value
        xn:           the newest value
        plotted:      the cycle's values in the order generated (seed last)
        where:        inclusive index in plotted of the newest value
        newest_color: color for the newest dot on the number line
    '''
    step:         int
    a:            int
    m:            int
    seed:         int
    cycle:        list[int]
    seed_idx:     int | None
    cur_idx:      int
    xc:           int
    xn:           int
    plotted:      list[int]
    where:        int
    newest_color: str


################################################################################
def _lehmer_state(i:           int,
                  a:           int,
                  m:           int,
                  seed:        int,
                  cycle:       list[int],
                  clock:       list[int],
                  seed_idx:    int | None,
                  plotted:     list[int],
                  seed_color:  str,
                  other_color: str
                 ) -> LehmerState:
    ''' Build the state shown at one animation step

    Parameters:
        i:           the 1-based step number
        a:           the multiplier
        m:           the modulus
        seed:        the initial value X_0
        cycle:       the cycle in generation order
        clock:       the cycle in clock order
        seed_idx:    position of the seed in clock, or None if absent
        plotted:     the cycle's values in the order generated (seed last)
        seed_color:  dot color used when the newest value is the seed
        other_color: dot color used for every other newest value
    Returns:
        the snapshot the panels draw from (LehmerState)
    '''
    n = len(cycle)
    xc, xn = cycle[(i - 1) % n], cycle[i % n]
    is_seed = seed_idx is not None and xn == seed
    return LehmerState(i, a, m, seed, clock, seed_idx, clock.index(xn),
                       xc, xn, plotted, plotted.index(xn),
                       seed_color if is_seed else other_color)


################################################################################
def lehmer(a:         int = 13,
           m:         int = 31,
           seed:      int = 1,
           animate:   bool = True,
           numSteps:  int | None = None,
           title:     str | None = None,
           showTitle: bool = True,
           plotDelay: float = -1
          ) -> list[int]:
    ''' Generate (and optionally animate) a Lehmer pseudo-random sequence

    The generator is X_{k+1} = a * X_k mod m. The entire period is found,
    returned and drawn, so m must be less than 1000. A prime modulus is
    suggested: m must be prime, and a a primitive root of m, to get the full
    period of m - 1. The visualization does not require it and works for
    any m, including cycles that do not contain the seed.

    Parameters:
        a:         multiplier in [1, m-1]
        m:         modulus, less than 1000; a prime is suggested
        seed:      initial seed X_0 in [1, m-1]
        animate:   display the visualization
        numSteps:  steps to generate and animate, at most 10000; defaults to
                   unbounded in interactive mode (plotDelay == -1, still
                   limited to 10000 steps), otherwise one full period
        title:     custom plot title; None uses the default title
        showTitle: whether to show a title at all
        plotDelay: seconds between frames; -1 for interactive stepping (keys in
                   the plot window, or commands typed in the terminal); 0 plots
                   only the final step
    Returns:
        the values generated over numSteps steps, cycling through the
        period (list of int)
    Examples:
        >>> from pysimed import lehmer
        >>> lehmer(plotDelay=0, numSteps=16)   # default a, m, seed = 13, 31, 1
        Period found to be 30
        [13, 14, 27, 10, 6, 16, 22, 7, 29, 5, 3, 8, 11, 19, 30, 18]
        >>> lehmer(animate=False, numSteps=5)  # no plot, just the values
        Period found to be 30
        [13, 14, 27, 10, 6]
        >>> # animate with a pause between steps, or step by hand (keys in the
        >>> # window or commands typed in the terminal)
        >>> lehmer(numSteps=10, plotDelay=0.1)  # doctest: +SKIP
        >>> lehmer(plotDelay=-1)  # doctest: +SKIP
        >>> # a multiplier with a period of 5, from different seeds
        >>> lehmer(a=8, m=31, seed=1, numSteps=5, plotDelay=0)
        Period found to be 5
        [8, 2, 16, 4, 1]
        >>> lehmer(a=8, m=31, seed=24, numSteps=5, plotDelay=0)
        Period found to be 5
        [6, 17, 12, 3, 24]
        >>> # degenerate cases where the seed is not in the period
        >>> lehmer(a=12, m=20, seed=7, numSteps=4, plotDelay=0)
        Period found to be 4
        Warning: initial seed not in resulting period
        [4, 8, 16, 12]
        >>> lehmer(a=4, m=6, seed=1, numSteps=1, plotDelay=0)
        Period found to be 1
        Warning: initial seed not in resulting period
        [4]
    '''
    m = validate(m, 'm', type_=int, min_=1)
    if m >= MAX_M:
        raise ValueError(f"'m' must be less than {MAX_M} (the entire period "
                         'is found, returned and drawn)')
    a = validate(a, 'a', type_=int, min_=1, max_=m - 1)
    seed = validate(seed, 'seed', type_=int, min_=1, max_=m - 1)
    num_steps = validate(numSteps, 'numSteps', type_=int, min_=1,
                         allow_none=True)
    if num_steps is not None and num_steps > MAX_STEPS:
        raise ValueError(f"'numSteps' must be at most {MAX_STEPS} (the "
                         'cycle repeats every period)')
    if m % a == 0:
        raise ValueError("'a' cannot be a factor of 'm'")
    validate(animate, 'animate', type_=bool)
    validate(title, 'title', type_=str, allow_none=True)
    validate(showTitle, 'showTitle', type_=bool)
    if not is_num(plotDelay) or (plotDelay < 0 and plotDelay != -1):
        raise ValueError("'plotDelay' must be a numeric value (in secs) "
                         ">= 0 or -1 (interactive mode)")
    if plotDelay > 10:
        print(f"'plotDelay' of {plotDelay}s may give undesirably long "
              'time between plots')

    cycle, clock, seed_idx = _lehmer_period(a, m, seed)
    period = len(cycle)
    print(f'Period found to be {period}')
    if seed_idx is None:
        print('Warning: initial seed not in resulting period')
    if 0 in cycle:
        print('Warning: degrades to zero')

    # generation order: the seed is not the first number generated
    plotted = cycle[1:] + cycle[:1] if period >= 2 else list(cycle)
    n = period

    steps: float
    if num_steps is None:
        steps = math.inf if (animate and plotDelay == -1) else period
    else:
        steps = num_steps

    if animate:
        # matplotlib is imported only when a visualization is requested
        from pysimed.demos._cycle_clock import CycleClockPanel
        from pysimed.viz.panels import EquationPanel, NumberLinePanel
        from pysimed.viz.player import Player
        from pysimed.viz.scene import Scene

        scene = Scene([
            CycleClockPanel(
                (110, 190, 62, 172),
                title=f'Generation Circle (Period = {len(clock)})'),
            EquationPanel((10, 90, 62, 172)),
            NumberLinePanel((10, 190, 26, 56), border=False),
        ])
        frame = partial(_lehmer_state, a=a, m=m, seed=seed, cycle=cycle,
                        clock=clock, seed_idx=seed_idx, plotted=plotted,
                        seed_color=scene.theme.seed,
                        other_color=scene.theme.result)
        if showTitle:
            scene.set_title(title if title is not None else
                            f'Multiplicative Lehmer Generator(a = {a}, '
                            f'm = {m}, $x_0$ = {seed})')
        player = Player(scene, frame, plot_delay=plotDelay, period=period,
                        step_cap=MAX_STEPS, show_counter=False,
                        announce=False)
        steps = player.run(steps)

    # the seed is not the first number generated, so it goes last
    seq = plotted if seed == cycle[0] else cycle
    full, rem = divmod(int(steps), n)
    return seq * full + seq[:rem]
