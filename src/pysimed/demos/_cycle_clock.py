''' CycleClockPanel: values of a cycle placed around a clock face'''
from __future__ import annotations

import math
from typing import Protocol

import numpy as np
from matplotlib.axes import Axes

from pysimed.viz import primitives as P
from pysimed.viz.panels.base import Panel


class CycleClockState(Protocol):
    ''' Attributes CycleClockPanel reads from a state'''
    cycle:    list[int]
    cur_idx:  int
    seed_idx: int | None
    m:        int


################################################################################
def label_slots(t: int) -> list[int]:
    ''' Choose which clock slots get a printed value (at most ~20 labels)

    Parameters:
        t: number of slots on the clock (the period)
    Returns:
        the 0-based slot numbers to label (list of int)
    '''
    if t < 50:
        interval = math.ceil(t / 20)
        return [k * interval for k in range(t // interval)]
    n = math.ceil(t / math.ceil(t / 20))
    slots = np.round(np.linspace(1, t + 1, n)).astype(int)
    return [int(s) - 1 for s in slots if s <= t]


class CycleClockPanel(Panel):
    ''' A circle with the cycle's values around it and a hand on the current'''

    ############################################################################
    def draw(self, ax: Axes, state: CycleClockState) -> None:
        ''' Draw the clock: labels, seed in red, current in yellow, hand, u

        Parameters:
            ax:    the Axes for this panel
            state: an object with cycle, cur_idx, seed_idx (None if the seed is
                   not in the cycle) and m
        '''
        th = self.theme
        assert self.xlim is not None and self.ylim is not None
        P.blank_axes(ax, self.xlim, self.ylim)
        cycle, t = state.cycle, len(state.cycle)
        rad = 60 if t < 11 else 70
        small = th.font_small if t < 11 else th.font_small - 2
        c = 100

        P.circle(ax, c, c, rad, color=th.fill)

        def box_w(value: int) -> float:
            ''' Half-width of a label box for a value

            Parameters:
                value: the number shown in the box
            Returns:
                the half-width in data units (float)
            '''
            return 4.5 * max(len(str(value)), 2)

        def box_at(idx: int) -> tuple[float, float]:
            ''' Center of the label box for a clock slot

            Parameters:
                idx: 0-based slot number
            Returns:
                the (x, y) center just outside the circle (tuple of floats)
            '''
            ang = P.clock_angle(idx, t)
            return (c + 1.25 * rad * math.cos(ang),
                    c + 1.2 * rad * math.sin(ang))

        hx, hy = P.polar_point(c, c, 1.1 * rad,
                               P.clock_angle(state.cur_idx, t))
        P.segment(ax, c, c, hx, hy)

        for idx in label_slots(t):
            ang = P.clock_angle(idx, t)
            x0, y0 = P.polar_point(c, c, 0.9 * rad, ang)
            x1, y1 = P.polar_point(c, c, rad, ang)
            P.segment(ax, x0, y0, x1, y1)
            bx, by = box_at(idx)
            P.text_box(ax, str(cycle[idx]), bx, by, box_w(cycle[idx]), 10,
                       size=small, color=th.text)

        if state.seed_idx is not None:
            bx, by = box_at(state.seed_idx)
            P.text_box(ax, str(cycle[state.seed_idx]), bx, by,
                       box_w(cycle[state.seed_idx]), 10, bg=th.seed,
                       color=th.seed_text, size=small)

        bx, by = box_at(state.cur_idx)
        P.text_box(ax, str(cycle[state.cur_idx]), bx, by,
                   box_w(cycle[state.cur_idx]), 10, bg=th.highlight,
                   size=small)

        P.text_box(ax, f'{cycle[state.cur_idx] / state.m:.3f}', c, c, 50, 20,
                   bg=th.result, size=th.font_medium)
