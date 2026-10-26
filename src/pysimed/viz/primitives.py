''' Small drawing helpers operating in a panel's abstract data coordinates.

Every helper takes a matplotlib Axes whose limits are the panel's data
limits (by convention 0..200 on both axes), so positions are resolution
independent and new panels never need raw matplotlib calls.
'''
from __future__ import annotations

import math

from matplotlib.axes import Axes
from matplotlib.patches import Ellipse, Rectangle


def blank_axes(ax:   Axes,
               xlim: tuple[float, float] = (0, 200),
               ylim: tuple[float, float] = (0, 200)
              ) -> None:
    ''' Reset an Axes to an empty, frameless coordinate system

    Parameters:
        ax:   the Axes to reset
        xlim: (min, max) data limits for the x axis
        ylim: (min, max) data limits for the y axis
    '''
    ax.clear()
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_axis_off()
    ax.patch.set_alpha(0)


def text_box(ax:    Axes,
             text:  str,
             mw:    float,
             mh:    float,
             hw:    float,
             hh:    float,
             *,
             bg:    str | None = None,
             color: str = 'black',
             size:  float = 11.0,
             limit: float | None = 200
            ) -> None:
    ''' Draw centered text in a box; a box with a background is outlined

    Parameters:
        ax:    the Axes to draw on
        text:  the text to display (mathtext allowed)
        mw:    x coordinate of the box midpoint
        mh:    y coordinate of the box midpoint
        hw:    half the box width
        hh:    half the box height
        bg:    background color, or None for text only with no outline
        color: text color
        size:  font size in points
        limit: the box is shifted to stay inside [0, limit] on both axes
               (None for no shifting)
    '''
    if limit is not None:
        mw = max(min(mw, limit - hw), hw)
        mh = max(min(mh, limit - hh), hh)
    if bg is not None:
        ax.add_patch(Rectangle((mw - hw, mh - hh), 2 * hw, 2 * hh,
                               facecolor=bg, edgecolor='black',
                               linewidth=0.8, clip_on=False, zorder=3))
    ax.text(mw, mh, text, ha='center', va='center', color=color,
            fontsize=size, zorder=4)


def circle(ax:    Axes,
           cx:    float,
           cy:    float,
           r:     float,
           *,
           color: str = 'lightgreen',
           edge:  str = 'black'
          ) -> None:
    ''' Draw a filled circle (an Ellipse with equal axes in data units)

    Parameters:
        ax:    the Axes to draw on
        cx:    x coordinate of the center
        cy:    y coordinate of the center
        r:     radius
        color: fill color
        edge:  outline color
    '''
    ax.add_patch(Ellipse((cx, cy), 2 * r, 2 * r,
                         facecolor=color, edgecolor=edge))


def segment(ax:    Axes,
            x0:    float,
            y0:    float,
            x1:    float,
            y1:    float,
            *,
            color: str = 'black',
            lw:    float = 1.0
           ) -> None:
    ''' Draw a straight line segment

    Parameters:
        ax:    the Axes to draw on
        x0:    x coordinate of the start
        y0:    y coordinate of the start
        x1:    x coordinate of the end
        y1:    y coordinate of the end
        color: line color
        lw:    line width in points
    '''
    ax.plot([x0, x1], [y0, y1], color=color, linewidth=lw,
            solid_capstyle='butt')


def clock_angle(index: int, count: int) -> float:
    ''' Angle of a clock slot; slot 0 is at 12 o'clock, running clockwise

    Parameters:
        index: 0-based slot number
        count: total number of slots
    Returns:
        the angle in radians, counterclockwise from the +x axis (float)
    '''
    return math.pi / 2 - 2 * math.pi * index / count


def polar_point(cx:    float,
                cy:    float,
                r:     float,
                angle: float
               ) -> tuple[float, float]:
    ''' Convert polar coordinates around a center into x, y coordinates

    Parameters:
        cx:    x coordinate of the center
        cy:    y coordinate of the center
        r:     distance from the center
        angle: angle in radians, counterclockwise from the +x axis
    Returns:
        the (x, y) point (tuple of two floats)
    '''
    return cx + r * math.cos(angle), cy + r * math.sin(angle)
