''' Argument checks in the manner of R's checkVal (validate), and the
plotting-quantile, color and u checks built on them'''
from __future__ import annotations

import math
from numbers import Real
from typing import Any, TypeVar, cast

import numpy

T = TypeVar('T', bool, int, float, str)

################################################################################
def is_num(value: Any) -> bool:
    ''' Test whether a value is a real number (not a bool and not NaN)

    Parameters:
        value: the value to test
    Returns:
        True if the value is a real, non-NaN number, else False (bool)
    '''
    return (isinstance(value, Real) and not isinstance(value, bool)
            and not math.isnan(value))


################################################################################
def _within(value:         float,
            min_:          float | None,
            max_:          float | None,
            min_exclusive: float | None,
            max_exclusive: float | None
           ) -> bool:
    ''' Test whether a number meets every bound that was given

    Parameters:
        value:         the number
        min_:          inclusive lower bound, or None
        max_:          inclusive upper bound, or None
        min_exclusive: exclusive lower bound, or None
        max_exclusive: exclusive upper bound, or None
    Returns:
        True if the value is within all the bounds (bool)
    '''
    return (not (min_ is not None and value < min_)
            and not (min_exclusive is not None and value <= min_exclusive)
            and not (max_ is not None and value > max_)
            and not (max_exclusive is not None and value >= max_exclusive))


################################################################################
def _range_message(name:          str,
                   kind:          str,
                   value:         Any,
                   min_:          float | None,
                   max_:          float | None,
                   min_exclusive: float | None,
                   max_exclusive: float | None
                  ) -> str:
    ''' Describe what a number must be, in the wording of R's checkVal

    For example, "'sd' must be positive numeric value, not -1".

    Parameters:
        name:          the argument name
        kind:          'numeric' or 'integer'
        value:         the offending value
        min_:          inclusive lower bound, or None
        max_:          inclusive upper bound, or None
        min_exclusive: exclusive lower bound, or None
        max_exclusive: exclusive upper bound, or None
    Returns:
        the error message (str)
    '''
    bound = ''
    if ((min_ is not None and min_ > 0)
            or (min_exclusive is not None and min_exclusive >= 0)):
        bound = 'positive '
    elif min_ is not None and min_ == 0:
        bound = 'non-negative '
    if ((max_ is not None and max_ <= 0)
            or (max_exclusive is not None and max_exclusive <= 0)):
        bound = 'negative '
    lo = min_ if min_ is not None else min_exclusive
    hi = max_ if max_ is not None else max_exclusive
    lb = '[' if min_ is not None else '('
    ub = ']' if max_ is not None else ')'
    if lo is None and hi is None:
        relat = ''
    elif lo is None or (max_exclusive is not None and max_exclusive == 0):
        relat = f' less than {"or equal to " if ub == "]" else ""}{hi}'
    elif hi is None or (min_exclusive is not None and min_exclusive == 0):
        relat = f' greater than {"or equal to " if lb == "[" else ""}{lo}'
    else:
        relat = f' in {lb}{lo}, {hi}{ub}'
    return f"'{name}' must be {bound}{kind} value{relat}, not {value}"


################################################################################
def validate(value:         Any,
             name:          str,
             *,
             type_:         type[T],
             min_:          float | None = None,
             max_:          float | None = None,
             min_exclusive: float | None = None,
             max_exclusive: float | None = None,
             allow_inf:     bool = False,
             allow_none:    bool = False
            ) -> T:
    ''' Validate an argument's type and, for numbers, its range

    Call it with type_ spelled out, e.g.
        max_time = validate(maxTime, 'maxTime', type_=float, min_exclusive=0,
                            allow_inf=True)
    The type is bool, int, float or str. As in R, an int is any whole number,
    so 1e5 is accepted (and returned as 100000); a float accepts any real
    number, an int included. Booleans are not numbers, and NaN is never
    accepted. Infinity is accepted only with allow_inf, and is then still
    subject to the bounds.

    Parameters:
        value:         the value to check
        name:          the argument name, used in error messages
        type_:         bool, int, float or str
        min_:          inclusive lower bound (int and float only), or None
        max_:          inclusive upper bound (int and float only), or None
        min_exclusive: exclusive lower bound (int and float only), or None
        max_exclusive: exclusive upper bound (int and float only), or None
        allow_inf:     if True, infinity passes the type check
        allow_none:    if True, None passes the check
    Returns:
        the value as type_ (an int, or math.inf, for int); None only if
        allow_none is True and the value is None. Raises TypeError for a
        value of the wrong type and ValueError for one out of range
    '''
    if value is None:
        if allow_none:
            return cast(T, None)
        raise TypeError(f"'{name}' must not be None")

    if type_ is bool:
        if not isinstance(value, (bool, numpy.bool_)):
            raise TypeError(f"'{name}' must be a bool")
        return cast(T, bool(value))
    if type_ is str:
        if not isinstance(value, str):
            raise TypeError(f"'{name}' must be a string")
        return cast(T, str(value))
    if type_ not in (int, float):
        raise TypeError('type_ must be bool, int, float or str')

    kind = 'integer' if type_ is int else 'numeric'
    bounds = (min_, max_, min_exclusive, max_exclusive)
    if not is_num(value):
        raise TypeError(_range_message(name, kind, value, *bounds))
    if math.isinf(value):
        if not allow_inf:
            raise ValueError(f"'{name}' must be finite, not {value}")
        result: float = float(value)
    elif type_ is int:
        if value != int(value):
            raise ValueError(_range_message(name, kind, value, *bounds))
        result = int(value)
    else:
        result = float(value)
    if not _within(result, *bounds):
        raise ValueError(_range_message(name, kind, value, *bounds))
    return cast(T, result)


################################################################################
def check_quants(q1:            Any,
                 q2:            Any,
                 name1:         str,
                 name2:         str,
                 *,
                 min_:          float | None = 0,
                 max_:          float | None = 1,
                 min_exclusive: float | None = None,
                 max_exclusive: float | None = None
                ) -> None:
    ''' Validate a pair of plotting quantiles, requiring q1 < q2

    Parameters:
        q1:            the minimum quantile
        q2:            the maximum quantile
        name1:         the argument name for q1
        name2:         the argument name for q2
        min_:          inclusive lower bound of the quantiles
        max_:          inclusive upper bound of the quantiles
        min_exclusive: exclusive lower bound of the quantiles
        max_exclusive: exclusive upper bound of the quantiles
    Returns:
        None; raises an error describing the first problem found
    '''
    validate(q1, name1, type_=float, min_=min_, min_exclusive=min_exclusive,
             max_exclusive=max_exclusive if max_ is None else max_)
    validate(q2, name2, type_=float, max_=max_, max_exclusive=max_exclusive,
             min_exclusive=min_exclusive if min_ is None else min_)
    if q1 >= q2:
        raise ValueError(f"'{name1}' must be less than '{name2}'")


################################################################################
def check_color(value: Any, name: str) -> None:
    ''' Validate that a value is a color matplotlib understands

    Parameters:
        value: the value to check
        name:  the argument name, used in error messages
    Returns:
        None; raises ValueError if the value is not a valid color
    '''
    from matplotlib.colors import is_color_like
    from pysimed.utils._rcompat import r_color
    if not is_color_like(r_color(value)):
        raise ValueError(f"'{name}' must be a valid color")


################################################################################
def check_u(u: Any) -> list[float] | None:
    ''' Normalize and validate uniform(0,1) values

    Parameters:
        u: a number, a sequence of numbers, or None
    Returns:
        the values as a list of float, or None when u is None or empty
        (list of float or None)
    Raises:
        ValueError: if any value is NaN or not strictly between 0 and 1
    '''
    if u is None:
        return None
    values = [float(v) for v in ([u] if isinstance(u, Real) else u)]
    if len(values) == 0:
        return None
    # NaN fails no comparison, so min and max would let it through (R stops
    # with "missing value where TRUE/FALSE needed")
    if any(math.isnan(v) for v in values):
        raise ValueError("'u' must not contain NaN")
    if min(values) <= 0 or max(values) >= 1:
        raise ValueError('must have 0 < u < 1')
    return values
