''' The piecewise-linear intensity function behind iNHPP'''
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

# the points defining the intensity function, and the realizations drawn
# (the current one in sampleColor, each earlier one in its own color)
MAX_POINTS:       int = 25
MAX_REALIZATIONS: int = 5

# the Okabe-Ito colorblind-friendly colors an earlier realization may use,
# in order of preference
CANDIDATES: tuple[str, ...] = ('#0072B2',    # blue
                               '#E69F00',    # orange
                               '#009E73',    # bluish green
                               '#CC79A7',    # reddish purple
                               '#56B4E9',    # sky blue
                               '#D55E00')    # vermillion


################################################################################
def as_table(intensityFcn: Any) -> tuple[list[Any], list[Any]]:
    ''' The two columns (times, rates) of what the user gave for iNHPP's
    intensityFcn

    Parameters:
        intensityFcn: a dict of two sequences (times, then rates), a
                      sequence of (time, rate) pairs, an array with two
                      columns, or a DataFrame with two columns
    Returns:
        the times and the rates, each a list
    Raises:
        TypeError: if it is not a table of two columns
    '''
    message = ("'intensityFcn' must be a table of two columns (time, rate): "
               'a dict of two lists, a list of (time, rate) pairs, an array '
               'with two columns, or a DataFrame')
    if hasattr(intensityFcn, 'to_numpy'):               # a DataFrame
        intensityFcn = intensityFcn.to_numpy()
    if isinstance(intensityFcn, dict):
        if len(intensityFcn) != 2:
            raise TypeError(message)
        columns = list(intensityFcn.values())
    elif isinstance(intensityFcn, (Sequence, np.ndarray)) \
            and not isinstance(intensityFcn, str):
        rows = list(intensityFcn)
        if any(isinstance(r, (str, bytes)) or not hasattr(r, '__len__')
               or len(r) != 2 for r in rows):
            raise TypeError(message)
        columns = [[r[0] for r in rows], [r[1] for r in rows]]
    else:
        raise TypeError(message)
    if any(isinstance(c, str) or not hasattr(c, '__len__') for c in columns) \
            or len(columns[0]) != len(columns[1]):
        raise TypeError(message)
    return list(columns[0]), list(columns[1])


################################################################################
class PwlIntensity:
    ''' A piecewise-linear intensity function, its cumulative intensity
    function Lambda (measured from the first time) and Lambda's exact inverse

    On each segment with initial rate a and slope m, Lambda is the quadratic
    L0 + a s + m s^2 / 2 (s the time since the start of the segment), which
    is inverted using s = 2 d / (a + sqrt(a^2 + 2 m d)), with d = y - L0;
    this form is stable when the slope is zero.

    Parameters:
        intensityFcn: the table of times and rates (see as_table); the times
                      must be strictly increasing, the rates non-negative
                      with at least one positive, and there must be 2 to
                      MAX_POINTS rows
    Raises:
        TypeError:  if intensityFcn is not a table of two columns of numbers
        ValueError: if the times or rates are not as above
    '''

    ############################################################################
    def __init__(self, intensityFcn: Any) -> None:
        times, rates = as_table(intensityFcn)
        k = len(times)
        if any(isinstance(v, bool) or not isinstance(v, (int, float,
                                                         np.number))
               for v in times + rates) \
                or not all(math.isfinite(v) for v in times + rates):
            raise ValueError("'intensityFcn' times and rates must be finite "
                             'numeric values')
        if k < 2:
            raise ValueError("'intensityFcn' must have at least 2 rows")
        if k > MAX_POINTS:
            raise ValueError(f"'intensityFcn' must have at most {MAX_POINTS} "
                             'rows')
        self.x: np.ndarray = np.asarray(times, float)
        self.y: np.ndarray = np.asarray(rates, float)
        if np.any(np.diff(self.x) <= 0):
            raise ValueError("'intensityFcn' times must be strictly "
                             'increasing')
        if np.any(self.y < 0):
            raise ValueError("'intensityFcn' rates must be non-negative")
        length = np.diff(self.x)
        self.slope: np.ndarray = np.diff(self.y) / length
        self.L: np.ndarray = np.concatenate(
            ([0.0], np.cumsum(length * (self.y[:-1] + self.y[1:]) / 2)))
        self.total: float = float(self.L[-1])     # Lambda at the last time
        if self.total <= 0:
            raise ValueError("'intensityFcn' must have at least one "
                             'positive rate')

    ############################################################################
    def Lambda(self, t: Any) -> np.ndarray:
        ''' The cumulative intensity function

        Parameters:
            t: time(s)
        Returns:
            Lambda(t), from the first time (array of float)
        '''
        t = np.asarray(t, float)
        i = np.clip(np.searchsorted(self.x, t, side='right') - 1, 0,
                    len(self.x) - 2)
        s = t - self.x[i]
        return self.L[i] + self.y[i] * s + self.slope[i] * s * s / 2

    ############################################################################
    def LambdaInv(self, e: Any) -> np.ndarray:
        ''' The inverse of the cumulative intensity function

        Parameters:
            e: value(s) of Lambda, from 0 to the total
        Returns:
            the time(s) at which Lambda takes those values (array of float)
        '''
        e = np.asarray(e, float)
        i = np.clip(np.searchsorted(self.L, e, side='right') - 1, 0,
                    len(self.x) - 2)
        d = e - self.L[i]
        denom = self.y[i] + np.sqrt(np.maximum(
            self.y[i] ** 2 + 2 * self.slope[i] * d, 0))
        s = np.where(denom == 0, 0.0,
                     2 * d / np.where(denom == 0, 1.0, denom))
        return self.x[i] + s


################################################################################
def _lab(color: Any) -> np.ndarray:
    ''' A color in CIELAB (D65), as R's convertColor gives from sRGB

    Parameters:
        color: any color matplotlib understands
    Returns:
        (L, a, b) (array)
    '''
    from matplotlib.colors import to_rgb
    c = np.asarray(to_rgb(color))
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = np.array([[0.4124564, 0.3575761, 0.1804375],
                    [0.2126729, 0.7151522, 0.0721750],
                    [0.0193339, 0.1191920, 0.9503041]]) @ c
    t = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(t > (6 / 29) ** 3, np.cbrt(t), t / (3 * (6 / 29) ** 2)
                 + 4 / 29)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]),
                     200 * (f[1] - f[2])])


################################################################################
def previous_colors(sample_color: str,
                    n:            int = MAX_REALIZATIONS - 1,
                    candidates:   Sequence[str] = CANDIDATES
                   ) -> list[str]:
    ''' The colors of the previous realizations in the realization plot

    The candidates are from the Okabe-Ito colorblind-friendly palette; any
    candidate too close to sample_color (CIE76 Delta-E below 30, in CIELAB)
    is skipped, so that the earlier realizations are distinguishable from the
    current one. If skipping leaves fewer than n, the skipped candidates
    farthest from sample_color are used to fill out the n.

    Parameters:
        sample_color: color of the current realization
        n:            number of colors to return
        candidates:   the colors to choose from, in order of preference
    Returns:
        n colors, in order (list of str)
    '''
    target = _lab(sample_color)
    dist = [float(np.linalg.norm(_lab(c) - target)) for c in candidates]
    keep = [k for k, d in enumerate(dist) if d >= 30]
    if len(keep) < n:           # add the farthest of those skipped
        skipped = sorted((k for k in range(len(candidates)) if k not in keep),
                         key=lambda k: -dist[k])
        keep += skipped
    return [candidates[k] for k in keep[:n]]
