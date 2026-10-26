''' Colors and font sizes shared by all panels'''
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Theme:
    ''' Named colors and font sizes (points, at the Scene's base size)

    Parameters:
        highlight:   color for the current or newest value
        seed:        color for the initial seed
        seed_text:   text color drawn on top of the seed color
        result:      color for a derived value, e.g., the uniform u
        previous:    color for the previous value
        fill:        color for main shapes such as the cycle circle
        border_edge: edge color of a panel's background card
        border_face: fill color of a panel's background card
        point:       color of already-plotted points
        text:        default text color
        font_small:  size of small labels
        font_medium: size of medium labels
        font_large:  size of large labels
        title_size:  size of the figure title
    '''
    highlight:   str = 'yellow'
    seed:        str = 'red'
    seed_text:   str = 'white'
    result:      str = '#98F5FF'
    previous:    str = 'lightgrey'
    fill:        str = 'lightgreen'
    border_edge: str = 'grey'
    border_face: str = 'white'
    point:       str = 'grey'
    text:        str = 'black'
    font_small:  float = 11.0
    font_medium: float = 14.0
    font_large:  float = 20.0
    title_size:  float = 13.0


DEFAULT_THEME: Theme = Theme()
