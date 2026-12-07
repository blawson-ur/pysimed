''' sample: random samples drawn with the package's random number streams'''
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, cast

import numpy as np

from .generators import _generate_uniforms
from .rng_mt19937 import rng
from ..utils._error_checks import validate


################################################################################
def _population(x: Any) -> list[Any]:
    ''' The items to choose from, as R's sample reads its x

    A whole number of 1 or more stands for 1, 2, ..., x. Any other single
    number or a string is the one item. A list, tuple, range or 1-D array is
    its items. A dict stands for its keys.

    Parameters:
        x: what was passed to sample
    Returns:
        the items (list)
    Raises:
        TypeError: if x is neither
    '''
    if isinstance(x, (bool, np.bool_)):
        raise TypeError("'x' must be a positive integer or a sequence of one "
                        'or more elements from which to choose')
    if isinstance(x, (int, float, np.integer, np.floating)):
        if float(x) == math.floor(x) and x >= 1:
            return list(range(1, int(x) + 1))
        return [x]
    if isinstance(x, str):
        return [x]
    if isinstance(x, dict):
        return list(x)                         # its keys; sample picks pairs
    if isinstance(x, (Sequence, np.ndarray)):
        if isinstance(x, np.ndarray) and x.ndim != 1:
            raise TypeError("'x' must be a one-dimensional array")
        return list(x)
    raise TypeError("'x' must be a positive integer or a sequence (list, "
                    'tuple, range, array or dict) of one or more elements '
                    f'from which to choose, not {type(x).__name__}')


################################################################################
def sample(x:          Any,
           size:       int | None = None,
           replace:    bool = False,
           prob:       Sequence[float] | None = None,
           stream:     int = 0,
           antithetic: bool = False
          ) -> Any:
    ''' Random Samples

    sample takes a sample of the specified size from the elements of x,
    either with or without replacement, and with capability to use
    independent streams and antithetic variates in the draws.

    The sample is generated using the vunif variate generator (a stream is
    always used, with a default of 0).

    If x has length 1 and is numeric, sampling takes place from 1, ..., x
    only if x is a positive integer; otherwise, sampling takes place using
    the single value of x provided (either a floating-point value or a
    non-positive integer). Otherwise x can be a valid Python list, tuple,
    range, array, or dict from which to sample.

    The default for size is the number of items inferred from x, so that
    sample(x, stream=m) generates a random permutation of the elements of x
    (or 1, ..., x) using random number stream m.

    It is allowed to ask for size = 0 samples (and only then is a zero-length
    x permitted), in which case an empty result of the correct type is
    returned.

    The optional prob argument can be used to give a list of probabilities
    for obtaining the elements of the list being sampled. The weights must
    sum to one (within 1e-9). If replace is False, these probabilities are
    applied successively; that is the probability of choosing the next item
    is proportional to the weights among the remaining items. The number of
    nonzero probabilities must be at least size in this case.

    Parameters:
        x:          either a list of one or more elements from which to
                    choose, or a positive integer
        size:       a non-negative integer giving the number of items to
                    choose
        replace:    if False (default), sampling is without replacement;
                    otherwise, sample is with replacement
        prob:       a list of probability weights for obtaining the elements
                    of the list being sampled
        stream:     an integer in [0,127] indicating the rng stream used to
                    generate the sample
        antithetic: if False (default), uses u = U(0,1) variate(s) to
                    generate the sample; otherwise, uses 1 - u
    Returns:
        if x is a single positive integer, a list drawn from the integers
        1, ..., x; otherwise, a list, array, or dict consistent with the
        type of x. When size is given as 1, the one item itself is returned,
        not a list of it (except from a dict, which gives a dict of that one
        pair)
    Raises:
        ValueError: if x is a dict and replace is True (a dict cannot hold
                    a pair twice)

    Examples:
        >>> from pysimed import sample, set_seed
        >>> set_seed(8675309)
        >>> sorted(sample(5))     # a permutation of 1, 2, 3, 4, 5 (stream 0)
        [1, 2, 3, 4, 5]
        >>> sample(867.5309, size=3, replace=True)
        [867.5309, 867.5309, 867.5309]
        >>> picks = sample(['x', 'y', 'z'], size=10, replace=True, stream=1)
        >>> len(picks), set(picks) <= {'x', 'y', 'z'}
        (10, True)
        >>> set_seed(8675309)
        >>> first = sample(7, size=3, stream=2)
        >>> set_seed(8675309)
        >>> sample(7, size=3, stream=2) == first      # the same stream
        True
        >>> set_seed(8675309)
        >>> plain = sample(6, size=3, replace=True)
        >>> set_seed(8675309)
        >>> sample(6, size=3, replace=True, antithetic=True) == [
        ...     7 - v for v in plain]            # 1 - u mirrors each draw
        True
        >>> sample([10, 20, 30], size=1) in (10, 20, 30)   # the item itself
        True
        >>> sample({'a': 1, 'b': 2, 'c': 3}, size=2, stream=3).keys() <= {
        ...     'a', 'b', 'c'}
        True
    '''
    # error checking
    items = _population(x)
    is_dict = isinstance(x, dict)
    if is_dict and replace is True:
        raise ValueError("cannot sample a dict 'x' with 'replace = True': a "
                         'pair would appear more than once')
    if size is not None:
        size = validate(size, 'size', type_=int, min_=0)
    if size == 0:
        return (np.array([], dtype=x.dtype) if isinstance(x, np.ndarray)
                else {} if is_dict else [])
    if not items:
        raise ValueError("'x' must be a positive integer or a sequence of "
                         'one or more elements from which to choose')
    explicit_size = size is not None
    if size is None:
        size = len(items)
    validate(replace, 'replace', type_=bool)
    if not replace and size > len(items):
        raise ValueError("cannot take a sample larger than the population "
                         "when 'replace = False'")
    validate(stream, 'stream', type_=int, min_=0, max_=rng.num_streams() - 1)
    validate(antithetic, 'antithetic', type_=bool)

    weights: list[float] | None = None
    if prob is not None:
        weights = [float(p) for p in prob]
        if len(weights) != len(items):
            raise ValueError('incorrect number of probabilities')
        if (any(math.isnan(p) or p < 0 for p in weights)
                or not math.isclose(math.fsum(weights), 1.0, abs_tol=1e-9)):
            raise ValueError("'prob' must be a list of non-negative real "
                             'values that sum to 1')
        if not replace and sum(p > 0 for p in weights) < size:
            raise ValueError('too few positive probabilities')

    # the cumulative probabilities, for finding the first one with value >= u
    def cumulative(w: list[float]) -> np.ndarray:
        ''' Running sums of the weights, the last exactly 1 (just in case
        of roundoff error)'''
        sums = np.cumsum(w)
        sums[-1] = 1.0
        return sums

    sums = cumulative(weights) if weights is not None else np.empty(0)
    chosen: list[Any] = []
    for _ in range(size):
        u = float(cast(float, _generate_uniforms(1, stream, antithetic)))
        if weights is not None:
            # find 1st index with cumsum value >= u
            idx = int(np.searchsorted(sums, u))
        else:
            # o/w, map u uniformly across the range
            idx = min(int(len(items) * u), len(items) - 1)
        chosen.append(items[idx])
        if not replace:
            del items[idx]                  # remove the entry at position idx
            if weights is not None:
                # update the probabilities appropriately by removing the
                # corresponding probability, and then accounting for its
                # removal (need to scale the remaining probs)
                p = weights.pop(idx)
                if weights and p < 1:
                    weights = [w / (1 - p) for w in weights]
                if weights:
                    sums = cumulative(weights)
    if is_dict:
        return {k: x[k] for k in chosen}
    if size == 1 and explicit_size:
        return chosen[0]
    if isinstance(x, np.ndarray):
        return np.array(chosen, dtype=x.dtype)
    return chosen
