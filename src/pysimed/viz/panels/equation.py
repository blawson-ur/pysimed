''' EquationPanel: the recurrence relation with current values plugged in'''
from __future__ import annotations

from typing import Protocol

from matplotlib.axes import Axes

from pysimed.viz import primitives as P
from pysimed.viz.panels.base import Panel


class EquationState(Protocol):
    ''' Attributes EquationPanel reads from a state'''
    step: int
    a:    int
    m:    int
    xc:   int
    xn:   int


class EquationPanel(Panel):
    ''' Shows X_k = a * X_{k-1} mod m, the same with values, then X_k / m'''

    ############################################################################
    def draw(self, ax: Axes, state: EquationState) -> None:
        ''' Draw the recurrence and the normalization for the current step

        Parameters:
            ax:    the Axes for this panel
            state: an object with step, a, m, xc and xn
        '''
        th = self.theme
        assert self.xlim is not None and self.ylim is not None
        P.blank_axes(ax, self.xlim, self.ylim)
        k = state.step
        P.text_box(ax, rf'$X_{{{k}}} = a \cdot X_{{{k - 1}}}\ '
                       rf'\mathrm{{mod}}\ m$',
                   100, 170, 100, 30, size=th.font_medium)

        h, s = 15, th.font_small

        def hw(text: str, default: float) -> float:
            ''' Widen a box if its text would not fit

            Parameters:
                text:    the text going in the box
                default: the half-width to use when the text is short
            Returns:
                the half-width to draw (float)
            '''
            return max(default, 3.6 * len(text) + 6)

        xn, xc = str(state.xn), str(state.xc)
        u = f'{state.xn / state.m:.3f}'
        P.text_box(ax, xn, 12, 120, hw(xn, 16), h, size=s, bg=th.highlight)
        P.text_box(ax, f'= {state.a} •', 61, 120, 29, h, size=s)
        P.text_box(ax, xc, 107, 120, hw(xc, 17), h, size=s, bg=th.previous)
        P.text_box(ax, f'mod {state.m}', 162, 120, 38, h, size=s)

        P.segment(ax, 20, 85, 180, 85)

        P.segment(ax, 65, 40, 75, 60)
        P.text_box(ax, xn, 35, 50, hw(xn, 16), h, size=s, bg=th.highlight)
        P.text_box(ax, f'{state.m} = ', 95, 50, 29, h, size=s)
        P.text_box(ax, u, 155, 50, 24, h, size=s, bg=th.result)
