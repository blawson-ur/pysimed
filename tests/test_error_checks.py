''' Tests for the generic type and range checks'''
import math

import numpy as np
import pytest

from pysimed.utils._error_checks import check_range, check_type, validate


################################################################################
@pytest.mark.parametrize('value, type_', [
    (5, int), (3.14, float), (3, float), ('test', str), ([1, 2, 3], list),
    (np.int64(3), int), (np.float64(2.5), float), (3, int | float),
    ('one', bool | str),
])
def test_check_type_accepts(value: object, type_: type) -> None:
    ''' Matching types pass, numpy numbers standing in for Python ones'''
    check_type(value, type_)


################################################################################
@pytest.mark.parametrize('value, type_', [
    ('5', int), (3, str), ([1, 2, '3'], tuple), (True, int), (True, float),
    ('one', int | float),
])
def test_check_type_rejects(value: object, type_: type) -> None:
    ''' Wrong types raise a TypeError naming the caller and the types'''
    with pytest.raises(TypeError, match='requires type'):
        check_type(value, type_)


################################################################################
@pytest.mark.parametrize('value, kwargs', [
    (5, dict(min_=0, max_=10)), (3.14, dict(min_=1.0, max_=3.2)),
    (0, dict(min_=0, max_=0)),
])
def test_check_range_accepts(value: float, kwargs: dict[str, float]) -> None:
    ''' Values inside the (inclusive) bounds pass'''
    check_range(value, **kwargs)


################################################################################
@pytest.mark.parametrize('value, kwargs', [
    (5, dict(min_=0.0, max_=1.0)), (-5, dict(min_=0, max_=1)),
    (0, dict(min_=0, max_=0, include_min=False, include_max=False)),
])
def test_check_range_rejects(value: float, kwargs: dict[str, float]) -> None:
    ''' Values outside the bounds raise a ValueError'''
    with pytest.raises(ValueError, match='requires'):
        check_range(value, **kwargs)


################################################################################
def test_check_range_uses_the_given_message() -> None:
    ''' A message given by the caller replaces the default one'''
    with pytest.raises(ValueError, match='nope'):
        check_range(5, min_=0, max_=1, msg='nope')


################################################################################
@pytest.mark.parametrize('value, type_, expected', [
    (True, bool, True), (np.bool_(False), bool, False), ('x', str, 'x'),
    (5, int, 5), (1e5, int, 100000), (np.int64(7), int, 7), (3.0, int, 3),
    (2, float, 2.0), (0.5, float, 0.5), (np.float64(1.5), float, 1.5),
])
def test_value_accepted_and_normalized(value: object, type_: type,
                                       expected: object) -> None:
    ''' The right types pass, and what is returned is of the asked type'''
    got = validate(value, 'x', type_=type_)
    assert got == expected and type(got) is type_


################################################################################
@pytest.mark.parametrize('value, type_', [
    ('a', int), ('a', float), (True, int), (True, float), (None, int),
    (3, bool), (1, bool), (5, str), (b'x', str), (float('nan'), float),
    (float('nan'), int), ([1], int),
])
def test_wrong_type_raises_type_error(value: object, type_: type) -> None:
    ''' Wrong types raise TypeError (None only when allowed)'''
    with pytest.raises(TypeError):
        validate(value, 'x', type_=type_)


################################################################################
def test_none_is_allowed_on_request() -> None:
    ''' allow_none lets None through, returned as None'''
    assert validate(None, 'x', type_=int, allow_none=True) is None


################################################################################
@pytest.mark.parametrize('value', [2.5, -0.5, 1e5 + 0.5])
def test_int_must_be_a_whole_number(value: float) -> None:
    ''' A fractional value is not an integer, as in R (ValueError)'''
    with pytest.raises(ValueError, match='integer'):
        validate(value, 'x', type_=int)


################################################################################
@pytest.mark.parametrize('kwargs', [
    dict(min_=0), dict(min_exclusive=0), dict(max_=-2), dict(max_exclusive=-1),
    dict(min_=0, max_=10), dict(min_exclusive=0, max_exclusive=10),
])
def test_bounds_are_enforced_and_worded_as_in_r(
        kwargs: dict[str, float]) -> None:
    ''' Out-of-range values raise ValueError naming the argument'''
    with pytest.raises(ValueError, match="'x' must be"):
        validate(-1, 'x', type_=float, **kwargs)


################################################################################
def test_exclusive_bounds_exclude_the_bound() -> None:
    ''' 0 passes min_ = 0 but not min_exclusive = 0'''
    assert validate(0, 'x', type_=int, min_=0) == 0
    with pytest.raises(ValueError, match='positive integer value'):
        validate(0, 'x', type_=int, min_exclusive=0)
    with pytest.raises(ValueError, match='less than 3'):
        validate(3, 'x', type_=int, max_exclusive=3)


################################################################################
def test_message_matches_r() -> None:
    ''' The wording is R's checkVal wording'''
    with pytest.raises(ValueError) as err:
        validate(-1, 'sd', type_=float, min_exclusive=0)
    assert str(err.value) == ("'sd' must be positive numeric value greater "
                              'than 0, not -1')
    with pytest.raises(ValueError) as err:
        validate(2.5, 'k', type_=int, min_=1)
    assert str(err.value) == ("'k' must be positive integer value greater "
                              'than or equal to 1, not 2.5')


################################################################################
def test_infinity_needs_permission_and_still_meets_bounds() -> None:
    ''' inf is refused unless allow_inf; then it is returned, bounds apply'''
    with pytest.raises(ValueError, match='finite'):
        validate(math.inf, 'x', type_=int, min_=1)
    assert validate(math.inf, 'x', type_=int, min_=1,
                    allow_inf=True) == math.inf
    assert validate(math.inf, 'x', type_=float, allow_inf=True) == math.inf
    with pytest.raises(ValueError):
        validate(math.inf, 'x', type_=float, max_=10, allow_inf=True)
    with pytest.raises(ValueError):
        validate(-math.inf, 'x', type_=float, min_=0, allow_inf=True)


################################################################################
def test_unsupported_type_is_a_programming_error() -> None:
    ''' Only bool, int, float and str can be checked'''
    with pytest.raises(TypeError, match='type_ must be'):
        validate(1, 'x', type_=list)  # type: ignore[type-var]
