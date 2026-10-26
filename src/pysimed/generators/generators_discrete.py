# use scipy for R-style quantile inversion via ppf function
# https://docs.scipy.org/doc/scipy/reference/stats.html#discrete-distributions
from scipy.stats import binom, \
                        geom, \
                        nbinom, \
                        poisson

from .generators import rng, _generate_uniforms
from ..utils._error_checks import _check_type, _check_range

################################################################################
def vbinom(n:          int, 
           size:       int,
           prob:       float,
           stream:     int   = 0,
           antithetic: bool  = False,
           asDict:     bool  = False,
        ) -> int | list[int] | dict[str, float | int | list[float] | list[int]]:
    ''' variate generator for the binomial distribution
    Parameters:
        n:          number of observations
        size:       number of trials (zero or more)
        prob:       probability of success on each trial (0 <= prob <= 1)
        stream:     an integer in [0,127] indicating the rng stream to use
        antithetic: if False (default), inverts u = U(0,1) variate(s);
            otherwise, uses 1 - u
        asDict:     if False (default) return only the generated random
            variates; otherwise, return a dictionary with components suitable
            for visualizing inversion: "u" is a list of generated U(0,1)
            variates, and "x" is a list of inverted binom(size,prob) variates
    Returns:
        a single generated binomial variate, or a list of such variates, or
        a dictionary with keys "u" and "x" whose values are lists corresponding
        to the generated U(0,1) variates and the inverted binomial variates
        with corresponding size and probability
    '''
    for _ in [n, size, stream]: _check_type(_, int)
    _check_type(prob, float)
    for _ in [antithetic, asDict]: _check_type(_, bool)

    max_stream = rng.num_streams() - 1
    _check_range(n,      min_ = 1,                    msg = f"vbinom: must generate at least one variate")
    _check_range(size,   min_ = 0,                    msg = f"vbinom: number of trials must be >= 0")
    _check_range(prob,   min_ = 0, max_ = 1,          msg = f"vbinom: must have 0 <= prob <= 1")
    _check_range(stream, min_ = 0, max_ = max_stream, msg = f"vbinom: stream must be in [0,{max_stream}]")

    # generate the scalar or list of U(0,1) variates for inverting
    u: float | list[float] = _generate_uniforms(n, stream, antithetic)

    # use scipy.stat's binom.ppf (percent point function) a la R's qunif:
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binom.html
    # "binom takes n and p and as shape parameters, where p is the probability
    #  of a single success and 1-p is the probability of a single failure."
    #
    # NB: if u is scalar, numpy's tolist() defaults to int
    x: int | list[int] = binom.ppf(u, n = size, p = prob).astype('int').tolist()

    # return a dictionary of u and x variates;
    if asDict: return {"u":u, "x":x}

    # otherwise, return the x variates only
    return x

