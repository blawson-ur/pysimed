''' Small drawing helpers operating in a panel's abstract data coordinates.

Every helper takes a matplotlib Axes whose limits are the panel's data
limits (by convention 0..200 on both axes), so positions are resolution
independent and new panels never need raw matplotlib calls.
'''
from __future__ import annotations

import math

from matplotlib.axes import Axes
from matplotlib.patches import Ellipse, Polygon, Rectangle


################################################################################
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


################################################################################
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
             limit: float | None = 200,
             va:    str = 'center',
             weight: str = 'normal',
             style: str = 'normal'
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
        va:    vertical alignment of the text ('center_baseline' looks
               centered for digits, which have no descenders)
        weight: font weight ('normal' or 'bold')
        style:  font style ('normal' or 'italic')
    '''
    if limit is not None:
        mw = max(min(mw, limit - hw), hw)
        mh = max(min(mh, limit - hh), hh)
    if bg is not None:
        ax.add_patch(Rectangle((mw - hw, mh - hh), 2 * hw, 2 * hh,
                               facecolor=bg, edgecolor='black',
                               linewidth=0.8, clip_on=False, zorder=3))
    ax.text(mw, mh, text, ha='center', va=va, color=color,
            fontsize=size, zorder=4, fontweight=weight, fontstyle=style)


################################################################################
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


################################################################################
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


################################################################################
def _curved_head() -> list[tuple[float, float]]:
    ''' The outline of the "curved" arrow head of R's shape package, in units
    of arrow length (x) and half width (y), with the arrow's point at x = 0.5

    Returns:
        the points (list of (x, y) tuples)
    '''
    npoint, rad, span = 5, 0.7, 0.25 * math.pi
    start = 1.5 * math.pi
    angles = [start + span - span * k / (npoint - 1) for k in range(npoint)]
    upper = [(-rad * math.cos(t), rad + rad * math.sin(t)) for t in angles]
    lower = [(-rad * math.cos(t), -rad - rad * math.sin(t))
             for t in reversed(angles)]
    points = upper + lower
    mid_x, depth = points[-1][0], points[0][1]
    for k in range(3 * npoint):
        t = math.pi / 2 + math.pi * k / (3 * npoint - 1)
        points.append((mid_x - depth * 0.25 * math.cos(t),
                       -depth * math.sin(t)))
    points = [(x * 2.6, y * 3.45) for x, y in points]
    shift = min(x for x, _ in points) / 2          # arr.adj = 0.5
    return [(x - shift, y) for x, y in points]


################################################################################
def polyline(ax:     Axes,
             points: list[tuple[float, float]],
             *,
             color:  str = 'black',
             lw:     float = 1.0
            ) -> None:
    ''' Draw connected line segments, with mitered (square) joins at the
    corners

    Parameters:
        ax:     the Axes to draw on
        points: the (x, y) vertices, in order
        color:  line color
        lw:     line width in points
    '''
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, linewidth=lw, solid_joinstyle='miter',
            solid_capstyle='butt')


################################################################################
def arrow(ax:      Axes,
          x0:      float,
          y0:      float,
          x1:      float,
          y1:      float,
          *,
          per_cm:  tuple[float, float],
          length:  float = 0.4,
          color:   str = 'black',
          lw:      float = 0.75,
          zorder:  float | None = None
         ) -> None:
    ''' Draw a line from (x0, y0) to (x1, y1) with a curved head, as R's
    shape::Arrows does

    The head is sized in centimeters on the page (R's arr.length 0.4 and
    arr.width half of that), so it is stretched to the axes' units, and is
    centered on the end point.

    Parameters:
        ax:     the Axes to draw on
        x0:     x coordinate of the start
        y0:     y coordinate of the start
        x1:     x coordinate of the end
        y1:     y coordinate of the end
        per_cm: (x units, y units) in one centimeter of the printed plot
        length: the head's length in centimeters
        color:  line and head color
        lw:     line width in points
        zorder: drawing order of the line and head (default: the line
                below shapes, the head above)
    '''
    sx, sy = per_cm
    line = ax.plot([x0, x1], [y0, y1], color=color, linewidth=lw,
                   solid_capstyle='butt', clip_on=False)[0]
    if zorder is not None:
        line.set_zorder(zorder)
    angle = math.atan2((y1 - y0) * sx, (x1 - x0) * sy)
    cosa, sina = math.cos(angle), math.sin(angle)
    points = []
    for hx, hy in _curved_head():
        dx, dy = hx * length, hy * length / 2
        points.append((x1 + (cosa * dx - sina * dy) * sx,
                       y1 + (sina * dx + cosa * dy) * sy))
    ax.add_patch(Polygon(points, closed=True, facecolor=color,
                         edgecolor=color, linewidth=lw, clip_on=False,
                         zorder=3 if zorder is None else zorder))


################################################################################
def roundrect(ax:     Axes,
              mid_x:  float,
              mid_y:  float,
              radx:   float,
              rady:   float,
              rx:     float,
              *,
              color:  str,
              lw:     float = 1.5
             ) -> None:
    ''' Draw a box whose left and right ends are half-ellipses, as R's
    shape::roundrect does

    The flat top and bottom run between mid_x - radx and mid_x + radx; the
    ends bulge another rx beyond them.

    Parameters:
        ax:    the Axes to draw on
        mid_x: x coordinate of the middle
        mid_y: y coordinate of the middle
        radx:  half the length of the flat top and bottom
        rady:  half the height
        rx:    how far each end bulges out (the ellipse's x radius)
        color: fill color
        lw:    line width in points
    '''
    steps = 100
    left = [(mid_x - radx + rx * math.cos(math.pi / 2 + math.pi * k / steps),
             mid_y + rady * math.sin(math.pi / 2 + math.pi * k / steps))
            for k in range(steps + 1)]
    right = [(mid_x + radx + rx * math.cos(-math.pi / 2 + math.pi * k / steps),
              mid_y + rady * math.sin(-math.pi / 2 + math.pi * k / steps))
             for k in range(steps + 1)]
    ax.add_patch(Polygon(left + right, closed=True, facecolor=color,
                         edgecolor='black', linewidth=lw, clip_on=False,
                         zorder=2))


################################################################################
def clock_angle(index: int, count: int) -> float:
    ''' Angle of a clock slot; slot 0 is at 12 o'clock, running clockwise

    Parameters:
        index: 0-based slot number
        count: total number of slots
    Returns:
        the angle in radians, counterclockwise from the +x axis (float)
    '''
    return math.pi / 2 - 2 * math.pi * index / count


################################################################################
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
