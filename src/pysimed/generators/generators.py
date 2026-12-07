from typing import Any

import numpy

from .rng_mt19937 import rng
from ..utils._error_checks import validate

# the smallest and largest values a U(0,1) variate may take: draws are
# multiples of 2**-53, so these are the closest representable values to 0 and 1
_U_MIN: float = 2.0 ** -53
_U_MAX: float = 1.0 - 2.0 ** -53

################################################################################
def set_seed(seed: int | None = None) -> None:
    ''' function to set the state of the MT19937 generator and its streams
    Parameters:
        seed: a positive whole number (as R's set.seed requires for the simEd
              streams; a whole float such as 1e6 is accepted), or None for
              system-supplied state
    Raises:
        TypeError or ValueError, from validate, for any other seed
    '''
    seed = validate(seed, 'seed', type_=int, min_exclusive=0, allow_none=True)
    rng.set_seed(seed)

################################################################################
def _check_common(n:          Any,
                  stream:     Any,
                  antithetic: Any,
                  asDict:     Any
                 ) -> tuple[int, int]:
    ''' private function validating the arguments every v* generator has, as
        R's checkVal does (n > 0 and stream in range, both whole numbers)
    Parameters:
        n:          number of variates to generate
        stream:     the stream to draw from
        antithetic: whether to use 1 - u
        asDict:     whether to return the uniforms with the variates
    Returns:
        n and stream as ints (a whole float such as 2.0 is accepted, as in R)
    Raises:
        TypeError or ValueError, from validate, for a bad argument
    '''
    n = validate(n, 'n', type_=int, min_exclusive=0)
    stream = validate(stream, 'stream', type_=int, min_=0,
                      max_=rng.num_streams() - 1)
    validate(antithetic, 'antithetic', type_=bool)
    validate(asDict, 'asDict', type_=bool)
    return n, stream

################################################################################
def _generate_uniforms(n:          int,
                       stream:     int  = 0,
                       antithetic: bool = False
                      ) -> float | list[float]:
    ''' private method for generating scalar or vector of U(0,1) variates
    Parameters:
        n: number of variates to generate
        stream: integer stream in [0,127]
        antithetic: if True, uses 1-u
    Returns:
        a scalar (n == 1) or list of U(0,1) variates so generated, all
        strictly between 0 and 1 so that inversion is always finite
    '''
    # generate all n variates at once (identical values to n separate draws)
    u: numpy.ndarray = rng.uniforms(n, stream)
    if antithetic: u = 1 - u

    # the draws can be exactly 0 (and, reflected, exactly 1), where inversion
    # gives -inf, a count of -1, etc.; like R's generator, never return either
    u = numpy.clip(u, _U_MIN, _U_MAX)

    return float(u[0]) if n == 1 else u.tolist()
