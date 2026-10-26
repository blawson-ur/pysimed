import numpy

from .rng_mt19937 import rng
from ..utils._error_checks import _check_type

# the smallest and largest values a U(0,1) variate may take: draws are
# multiples of 2**-53, so these are the closest representable values to 0 and 1
_U_MIN: float = 2.0 ** -53
_U_MAX: float = 1.0 - 2.0 ** -53

################################################################################
def set_seed(seed: int | None = None) -> None:
    ''' function to set the state of the MT19937 generator and its streams
    Parameters:
        seed: an integer initial seed, or None for system-supplied state
    '''
    if seed is not None: _check_type(seed, int)
    rng.set_seed(seed)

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
