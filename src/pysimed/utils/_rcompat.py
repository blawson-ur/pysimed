''' R behaviors reproduced for visual parity: pretty(), hist(), colors'''
from __future__ import annotations

import math
import re
import sys

import numpy as np

DBL_EPS: float = sys.float_info.epsilon
DBL_MIN: float = sys.float_info.min


################################################################################
def r_pretty(lo:    float,
             hi:    float,
             n:     int = 5,
             min_n: int | None = None
            ) -> np.ndarray:
    ''' Equally spaced "nice" values covering [lo, hi], as R's pretty()

    Parameters:
        lo:    the lower end of the range
        hi:    the upper end of the range
        n:     the desired number of intervals
        min_n: the minimum number of intervals (default n // 3)
    Returns:
        the break points (array of float)
    '''
    h, h5, f_min, shrink = 1.5, 0.5 + 1.5 * 1.5, 2.0 ** -20, 0.75
    min_n = n // 3 if min_n is None else min_n
    dx = hi - lo
    if dx == 0 and hi == 0:
        cell, i_small = 1.0, True
    else:
        cell = max(abs(lo), abs(hi))
        u = 1 + (1 / (1 + h) if h5 >= 1.5 * h + 0.5 else 1.5 / (1 + h5))
        u *= max(1, n) * DBL_EPS
        i_small = dx < cell * u * 3
    if i_small:
        if cell > 10:
            cell = 9 + cell / 10
        cell *= shrink
        if min_n > 1:
            cell /= min_n
    else:
        cell = dx / n if n > 1 else dx
    cell = max(cell, f_min * DBL_MIN)
    base = 10.0 ** math.floor(math.log10(cell))
    unit = base
    if 2 * base - cell < h * (cell - unit):
        unit = 2 * base
        if 5 * base - cell < h5 * (cell - unit):
            unit = 5 * base
            if 10 * base - cell < h * (cell - unit):
                unit = 10 * base
    eps = 1e-10
    ns = math.floor(lo / unit + eps)
    nu = math.ceil(hi / unit - eps)
    while ns * unit > lo + eps * unit:
        ns -= 1
    while nu * unit < hi - eps * unit:
        nu += 1
    k = int(0.5 + nu - ns)
    if k < min_n:
        k = min_n - k
        if ns >= 0:
            nu += k // 2
            ns -= k // 2 + k % 2
        else:
            ns -= k // 2
            nu += k // 2 + k % 2
        ndiv = min_n
    else:
        ndiv = k
    values = np.linspace(ns * unit, nu * unit, ndiv + 1)
    delta = (values[-1] - values[0]) / ndiv if ndiv else 1.0
    values[np.abs(values) < 1e-14 * delta] = 0.0
    return values


################################################################################
def axis_ticks(lo: float, hi: float) -> np.ndarray:
    ''' Tick values within [lo, hi] chosen like R's axis would

    Parameters:
        lo: the lower end of the plotted range
        hi: the upper end of the plotted range
    Returns:
        the tick positions (array of float)
    '''
    ticks = r_pretty(lo, hi, 5)
    pad = 1e-9 * (hi - lo)
    return ticks[(ticks >= lo - pad) & (ticks <= hi + pad)]


################################################################################
def _nclass(x: np.ndarray, rule: str) -> int:
    ''' Number of classes by R's nclass.FD / scott / Sturges rule

    Parameters:
        x:    the data
        rule: 'fd', 'scott' or 'sturges'
    Returns:
        the number of classes (int); raises ValueError if undefined
    '''
    n = len(x)
    span = float(x.max() - x.min())
    if rule == 'sturges':
        return math.ceil(math.log2(n) + 1)
    if rule == 'scott':
        h = 3.5 * float(np.std(x, ddof=1)) * n ** (-1 / 3) if n > 1 \
            else float('nan')
    else:
        q75, q25 = np.percentile(x, [75, 25])
        h = 2 * (q75 - q25) * n ** (-1 / 3)
        if h == 0:
            mad = 2 * float(np.median(np.abs(x - np.median(x))))
            h = 2 * mad * n ** (-1 / 3)
            if h == 0:
                return 1
    if not math.isfinite(h) or h <= 0 or not math.isfinite(span / h):
        raise ValueError('invalid number of breaks')
    return max(1, math.ceil(span / h))


################################################################################
def _hist(x: np.ndarray, rule: str) -> tuple[np.ndarray, np.ndarray]:
    ''' Histogram like R's hist(x, breaks = rule, plot = FALSE)

    Parameters:
        x:    the data
        rule: 'fd', 'scott' or 'sturges'
    Returns:
        the break points and the densities (tuple of two arrays)
    '''
    breaks = r_pretty(float(x.min()), float(x.max()), _nclass(x, rule), 1)
    diddle = 1e-7 * float(np.median(np.diff(breaks)))
    fuzzy = breaks + np.r_[-diddle, np.full(len(breaks) - 1, diddle)]
    idx = np.clip(np.searchsorted(fuzzy, x, side='left') - 1,
                  0, len(breaks) - 2)
    counts = np.bincount(idx, minlength=len(breaks) - 1)
    return breaks, counts / (len(x) * np.diff(breaks))


################################################################################
def make_hist(x: np.ndarray, max_bins: int = 500
             ) -> tuple[np.ndarray, np.ndarray]:
    ''' Histogram of variates, trying fd, then scott, then sturges

    Mirrors the R code: fd is skipped when it would need more than
    max_bins bins, and each rule falls through to the next on failure.

    Parameters:
        x:        the data (at least one value)
        max_bins: the most bins that are acceptable
    Returns:
        the break points and the densities (tuple of two arrays)
    '''
    x = np.asarray(x, dtype=float)
    n = len(x)
    q75, q25 = np.percentile(x, [75, 25])
    fd_size = 2 * (q75 - q25) / n ** (1 / 3)
    fd_bins = (x.max() - x.min()) / fd_size if fd_size > 0 else math.inf
    info = None
    if fd_size > 0 and fd_bins <= max_bins:
        try:
            info = _hist(x, 'fd')
        except ValueError:
            info = None
    if info is None or len(info[0]) > max_bins:
        try:
            info = _hist(x, 'scott')
        except ValueError:
            info = None
    if info is None:
        info = _hist(x, 'sturges')
    if len(info[0]) > max_bins:
        raise ValueError(f'more than {max_bins} histogram bins needed')
    return info


_X11_BASE: dict[str, tuple[int, int, int]] = {
    'red': (255, 0, 0), 'green': (0, 255, 0), 'blue': (0, 0, 255),
    'yellow': (255, 255, 0), 'cyan': (0, 255, 255),
    'magenta': (255, 0, 255), 'orange': (255, 165, 0),
}
_X11_SHADE: dict[str, float] = {'1': 1.0, '2': 0.932, '3': 0.804, '4': 0.545}


################################################################################
def r_color(name: str) -> str:
    ''' Translate an R color name that matplotlib does not know

    Handles R's grey/gray (a light #BEBEBE) and greyN/grayN grey levels,
    and the numbered shades of a few base colors (red1 through red4, ...).
    Any other name is returned unchanged for matplotlib to interpret.

    Parameters:
        name: a color name, hex string, or matplotlib color
    Returns:
        a color string matplotlib understands (str)
    '''
    if not isinstance(name, str):
        return name
    key = name.lower().replace(' ', '')
    if key in ('grey', 'gray'):
        return '#BEBEBE'
    m = re.fullmatch(r'gr[ae]y(\d{1,3})', key)
    if m and int(m[1]) <= 100:
        v = int(int(m[1]) * 2.55 + 0.5)    # R's table: gray50 = 127
        return f'#{v:02X}{v:02X}{v:02X}'
    m = re.fullmatch(r'([a-z]+)([1-4])', key)
    if m and m[1] in _X11_BASE:
        r, g, b = (round(c * _X11_SHADE[m[2]]) for c in _X11_BASE[m[1]])
        return f'#{r:02X}{g:02X}{b:02X}'
    return name
