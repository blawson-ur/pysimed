''' Mean, standard deviation and quantiles of time-persistent statistics

A time-persistent statistic (e.g., the number in a system) is a step function
of time. It is given as the times at which it changed and its values; the
lengths of the two sequences are equal, or `times` has one more entry than
`numbers` (interval endpoints vs. interval values).
'''
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from pysimed.utils._error_checks import validate


################################################################################
def _check_tps(times:   Any,
               numbers: Any
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ''' Validate time-persistent data, as R's meanTPS, sdTPS and quantileTPS do

    Parameters:
        times:   the (non-decreasing) times at which the statistic changed
        numbers: the values of the statistic
    Returns:
        the times, the time spent at each value (padded with a final 0 when
        times and numbers have equal length), and the values (all arrays of
        float)
    '''
    def as_vector(value: Any, name: str) -> np.ndarray:
        ''' Convert a numeric sequence to a float array, or raise

        Parameters:
            value: the sequence to convert
            name:  the argument name, used in error messages
        Returns:
            the values (array of float)
        '''
        try:
            arr = np.asarray(value)
            numeric = arr.ndim == 1 and arr.dtype.kind in 'iuf'
        except (TypeError, ValueError):
            numeric = False
        if value is None or not numeric or len(arr) <= 1:
            raise TypeError(f"'{name}' must be a sequence of two or more "
                            'numeric values')
        if np.isnan(arr).any():
            raise ValueError(f"'{name}' must not contain any missing values "
                             '(NaN)')
        return arr.astype(float)

    t = as_vector(times, 'times')
    n = as_vector(numbers, 'numbers')
    if len(t) not in (len(n), len(n) + 1):
        raise ValueError("'numbers' must be equal in length to, or at most "
                         "one fewer in length than, 'times'")
    intervals = np.diff(t)
    if (intervals < 0).any():
        raise ValueError("'times' must be non-decreasing numeric values")
    if len(n) == len(t):
        intervals = np.append(intervals, 0.0)
    return t, intervals, n


################################################################################
def meanTPS(times:   Sequence[float],
            numbers: Sequence[float]
           ) -> float:
    ''' Mean of a time-persistent statistic

    The mean is the area under the step function given by `numbers`, between
    the first and last of `times`, divided by the length of that period. The
    lengths of `times` and `numbers` are the same, or `times` has one more
    entry than `numbers` (interval endpoints vs. interval values).

    Parameters:
        times:   non-decreasing times at which the statistic changed
        numbers: the values of the time-persistent statistic
    Returns:
        the time-weighted sample mean (float; NaN if the period has length 0)

    Examples:
        >>> times  = [1, 2, 3, 4, 5]
        >>> counts = [1, 2, 1, 1, 2]
        >>> meanTPS(times, counts)
        1.25
    '''
    t, intervals, n = _check_tps(times, numbers)
    with np.errstate(invalid='ignore', divide='ignore'):
        return float(np.sum(intervals * n) / (t[-1] - t[0]))


################################################################################
def sdTPS(times:   Sequence[float],
          numbers: Sequence[float]
         ) -> float:
    ''' Standard deviation of a time-persistent statistic

    The variance is the area under the square of the step function given by
    `numbers`, divided by the length of the observation period, less the
    square of the mean. The lengths of `times` and `numbers` are the same, or
    `times` has one more entry than `numbers`.

    Parameters:
        times:   non-decreasing times at which the statistic changed
        numbers: the values of the time-persistent statistic
    Returns:
        the time-weighted sample standard deviation (float; NaN if the period
        has length 0)

    Examples:
        >>> times  = [1, 2, 3, 4, 5]
        >>> counts = [1, 2, 1, 1, 2]
        >>> round(sdTPS(times, counts), 6)
        0.433013
    '''
    t, intervals, n = _check_tps(times, numbers)
    period = t[-1] - t[0]
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = np.sum(intervals * n) / period
        # R's "mean of squares less square of mean" loses digits to rounding
        # (a constant can get an sd of 6e-8, or NaN); this is the same value
        # without the cancellation, and is never negative
        variance = np.sum(intervals * (n - mean) ** 2) / period
    return float(np.sqrt(variance)) if period > 0 else float('nan')


################################################################################
def quantileTPS(times:   Sequence[float],
                numbers: Sequence[float],
                probs:   Sequence[float] = (0, 0.25, 0.5, 0.75, 1.0)
               ) -> dict[str, float]:
    ''' Quantiles of a time-persistent statistic

    The time spent at each value is found and the values are sorted; the
    quantiles are then computed as for a discrete probability distribution
    whose probabilities are the fractions of the observation period spent at
    each value. The lengths of `times` and `numbers` are the same, or `times`
    has one more entry than `numbers`.

    Parameters:
        times:   non-decreasing times at which the statistic changed
        numbers: the values of the time-persistent statistic
        probs:   probabilities, each in [0, 1], none repeated
    Returns:
        the quantile for each probability, keyed by its label such as '25%'
        (as R names them: 100 * p as R's paste writes it, then '%')
        (dict of str to float)
    Raises:
        ValueError: if a probability is out of range or repeated (a dict
                    cannot hold the same label twice)

    Examples:
        >>> times  = [1, 2, 3, 4, 5]
        >>> counts = [1, 2, 1, 1, 2]
        >>> quantileTPS(times, counts)
        {'0%': 1.0, '25%': 1.0, '50%': 1.0, '75%': 1.0, '100%': 2.0}
    '''
    t, intervals, n = _check_tps(times, numbers)
    if np.isscalar(probs):
        probs = [probs]
    for p in probs:
        validate(p, 'probs', type_=float, min_=0, max_=1)
    # R's names: paste(probs * 100, "%"), i.e., as.character (15 significant
    # digits, scientific where narrower: 1e-04%)
    from pysimed.utils._rcompat import r_str
    labels = [f'{r_str(p * 100)}%' for p in probs]
    # a repeated label would silently overwrite the earlier entry (R keeps
    # both, but can only reach the first by name)
    repeated = sorted({lab for lab in labels if labels.count(lab) > 1})
    if repeated:
        raise ValueError(f"'probs' must not repeat a probability: "
                         f"{', '.join(repeated)}")
    period = t[-1] - t[0]
    # as R does, drop the last number when times and numbers are of equal
    # length: it is the value after the last time, so lasts for no time
    n, intervals = n[:len(t) - 1], intervals[:len(t) - 1]
    order = np.argsort(n, kind='stable')
    cumulative = np.cumsum(intervals[order])
    cumulative[-1] = period           # not the cumsum, for exact last entry
    idx = np.searchsorted(cumulative, np.asarray(probs, dtype=float) * period,
                          side='left')
    values = n[order][np.minimum(idx, len(cumulative) - 1)]
    return {lab: float(v) for lab, v in zip(labels, values)}
