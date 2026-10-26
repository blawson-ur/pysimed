''' Argument validation helpers (replace R's checkVal / isValNum)'''
from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Any


def check_int(value:   Any,
              name:    str,
              *,
              min:     int | None = None,
              max:     int | None = None,
              none_ok: bool = False
             ) -> None:
    ''' Validate that a value is an integer within optional bounds

    Parameters:
        value:   the value to check
        name:    the argument name, used in error messages
        min:     smallest allowed value, or None for no lower bound
        max:     largest allowed value, or None for no upper bound
        none_ok: if True, None passes the check
    Returns:
        None; raises TypeError for a non-integer, ValueError if out of range
    '''
    if value is None:
        if none_ok:
            return
        raise TypeError(f"'{name}' must not be None")
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"'{name}' must be an integer")
    if min is not None and value < min:
        raise ValueError(f"'{name}' must be >= {min}")
    if max is not None and value > max:
        raise ValueError(f"'{name}' must be <= {max}")


def check_bool(value: Any, name: str) -> None:
    ''' Validate that a value is a bool

    Parameters:
        value: the value to check
        name:  the argument name, used in error messages
    Returns:
        None; raises TypeError if the value is not a bool
    '''
    if not isinstance(value, bool):
        raise TypeError(f"'{name}' must be a bool")


def check_str(value: Any, name: str, *, none_ok: bool = False) -> None:
    ''' Validate that a value is a string

    Parameters:
        value:   the value to check
        name:    the argument name, used in error messages
        none_ok: if True, None passes the check
    Returns:
        None; raises TypeError if the value is not a string
    '''
    if value is None and none_ok:
        return
    if not isinstance(value, str):
        raise TypeError(f"'{name}' must be a string")


def is_num(value: Any) -> bool:
    ''' Test whether a value is a real number (not a bool and not NaN)

    Parameters:
        value: the value to test
    Returns:
        True if the value is a real, non-NaN number, else False (bool)
    '''
    return (isinstance(value, Real) and not isinstance(value, bool)
            and not math.isnan(value))


def check_real(value:  Any,
               name:   str,
               *,
               min:    float | None = None,
               max:    float | None = None,
               minex:  float | None = None,
               maxex:  float | None = None,
               define: str = ''
              ) -> None:
    ''' Validate that a value is a real number within optional bounds

    Parameters:
        value:  the value to check
        name:   the argument name, used in error messages
        min:    inclusive lower bound, or None
        max:    inclusive upper bound, or None
        minex:  exclusive lower bound, or None
        maxex:  exclusive upper bound, or None
        define: extra text describing the argument, shown in the message
    Returns:
        None; raises TypeError for a non-number, ValueError if out of range
    '''
    ok = is_num(value)
    if ok:
        ok = (not (min is not None and value < min)
              and not (minex is not None and value <= minex)
              and not (max is not None and value > max)
              and not (maxex is not None and value >= maxex))
    if ok:
        return
    bound = ''
    if (min is not None and min > 0) or (minex is not None and minex >= 0):
        bound = 'positive '
    elif min is not None and min == 0:
        bound = 'non-negative '
    if (max is not None and max <= 0) or (maxex is not None and maxex <= 0):
        bound = 'negative '
    lo = min if min is not None else minex
    hi = max if max is not None else maxex
    lb = '[' if min is not None else '('
    ub = ']' if max is not None else ')'
    if lo is None and hi is None:
        relat = ''
    elif lo is None or (maxex is not None and maxex == 0):
        relat = f' less than {"or equal to " if ub == "]" else ""}{hi}'
    elif hi is None or (minex is not None and minex == 0):
        relat = f' greater than {"or equal to " if lb == "[" else ""}{lo}'
    else:
        relat = f' in {lb}{lo}, {hi}{ub}'
    extra = f' ({define})' if define else ''
    error = TypeError if not is_num(value) else ValueError
    raise error(f"'{name}'{extra} must be {bound}numeric value{relat}, "
                f'not {value}')


def check_quants(q1:    Any,
                 q2:    Any,
                 name1: str,
                 name2: str,
                 *,
                 min:   float | None = 0,
                 max:   float | None = 1,
                 minex: float | None = None,
                 maxex: float | None = None
                ) -> None:
    ''' Validate a pair of plotting quantiles, requiring q1 < q2

    Parameters:
        q1:    the minimum quantile
        q2:    the maximum quantile
        name1: the argument name for q1
        name2: the argument name for q2
        min:   inclusive lower bound of the quantiles
        max:   inclusive upper bound of the quantiles
        minex: exclusive lower bound of the quantiles
        maxex: exclusive upper bound of the quantiles
    Returns:
        None; raises an error describing the first problem found
    '''
    check_real(q1, name1, min=min, minex=minex,
               maxex=maxex if max is None else max)
    check_real(q2, name2, max=max, maxex=maxex,
               minex=minex if min is None else min)
    if q1 >= q2:
        raise ValueError(f"'{name1}' must be less than '{name2}'")


def check_color(value: Any, name: str) -> None:
    ''' Validate that a value is a color matplotlib understands

    Parameters:
        value: the value to check
        name:  the argument name, used in error messages
    Returns:
        None; raises ValueError if the value is not a valid color
    '''
    from matplotlib.colors import is_color_like
    from pysimed._rcompat import r_color
    if not is_color_like(r_color(value)):
        raise ValueError(f"'{name}' must be a valid color")


def check_u(u: Any) -> list[float] | None:
    ''' Normalize and validate uniform(0,1) values

    Parameters:
        u: a number, a sequence of numbers, or None
    Returns:
        the values as a list of float, or None when u is None or empty
        (list of float or None)
    '''
    if u is None:
        return None
    values = [float(v) for v in ([u] if is_num(u) else u)]
    if len(values) == 0:
        return None
    if min(values) <= 0 or max(values) >= 1:
        raise ValueError('must have 0 < u < 1')
    return values
