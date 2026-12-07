''' Panel: one rectangular region of a Scene that renders from a state'''
from __future__ import annotations

from typing import Any

from matplotlib.axes import Axes

from pysimed.viz.theme import DEFAULT_THEME, Theme


class Panel:
    ''' Base class for one region of a Scene; subclass and implement draw().

    A panel must be a pure function of its state so that any frame can be
    jumped to. Subclasses declare the attributes they read from the state,
    typically with a typing.Protocol.

    Parameters:
        rect:   (xmin, xmax, ymin, ymax) in a canvas Scene's units (not
                needed in a GridScene)
        border: draw a background card behind the panel; None keeps default
        title:  optional static title drawn above the panel
        theme:  colors and font sizes
    '''

    # data limits seen by draw(); None lets draw() set its own
    xlim:   tuple[float, float] | None = (0, 200)
    ylim:   tuple[float, float] | None = (0, 200)
    border: bool = True

    ############################################################################
    def __init__(self,
                 rect:   tuple[float, float, float, float] | None = None,
                 *,
                 border: bool | None = None,
                 title:  str | None = None,
                 theme:  Theme = DEFAULT_THEME
                ) -> None:
        self.rect:  tuple[float, float, float, float] | None = rect
        self.title: str | None = title
        if border is not None:
            self.border = border
        self.theme: Theme = theme

    ############################################################################
    def draw(self, ax: Axes, state: Any) -> None:
        ''' Draw this panel for one state

        Parameters:
            ax:    the Axes for this panel, cleared and set to xlim/ylim
            state: an object with the attributes this panel reads
        '''
        raise NotImplementedError
