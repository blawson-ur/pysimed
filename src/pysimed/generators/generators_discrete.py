# use scipy for R-style quantile inversion via ppf function
# https://docs.scipy.org/doc/scipy/reference/stats.html#discrete-distributions
#
# scipy is NOT imported at the top of this module: each generator imports the
# distribution it needs when it is called (loading scipy.stats takes about
# 0.3 s). The scipy names of R's distributions are:
#       R's binom, geom, nbinom, pois -> binom, geom, nbinom, poisson
# (scipy's geom counts trials, so vgeom uses geom(p, loc = -1) to match R's
# qgeom)

from .generators import rng, _generate_uniforms
from ..utils._error_checks import check_type, check_range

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
    for _ in [n, size, stream]: check_type(_, int)
    check_type(prob, float)
    for _ in [antithetic, asDict]: check_type(_, bool)

    max_stream = rng.num_streams() - 1
    check_range(n,      min_ = 1,                    msg = f"vbinom: must generate at least one variate")
    check_range(size,   min_ = 0,                    msg = f"vbinom: number of trials must be >= 0")
    check_range(prob,   min_ = 0, max_ = 1,          msg = f"vbinom: must have 0 <= prob <= 1")
    check_range(stream, min_ = 0, max_ = max_stream, msg = f"vbinom: stream must be in [0,{max_stream}]")

    # generate the scalar or list of U(0,1) variates for inverting
    u: float | list[float] = _generate_uniforms(n, stream, antithetic)

    # scipy is imported here, only when a variate is actually inverted: loading
    # it takes about 0.3 s, which seeding and drawing U(0,1) values don't need
    from scipy.stats import binom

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


################################################################################
def vgeom(n:          int,
          prob:       float,
          stream:     int = 0,
          antithetic: bool = False,
          asDict:     bool = False,
         ) -> int | list[int] | dict[str, float | int | list[float] | list[int]]:
    ''' variate generator for the geometric distribution
    Parameters:
        n:          number of observations
        prob:       probability of success on each trial (0 < prob < 1)
        stream:     an integer in [0,127] indicating the rng stream to use
        antithetic: if False (default), inverts u = U(0,1) variate(s);
            otherwise, uses 1 - u
        asDict:     if False (default) return only the generated random
            variates; otherwise, return a dictionary with components suitable
            for visualizing inversion: "u" is a list of generated U(0,1)
            variates, and "x" is a list of inverted geometric(prob) variates
    Returns:
        a single generated geometric variate, or a list of such variates, or
        a dictionary with keys "u" and "x" whose values are lists corresponding
        to the generated U(0,1) variates and the inverted geometric variates
    '''
    check_type(n, int); check_type(stream, int)
    check_type(prob, float | int)
    for _ in [antithetic, asDict]: check_type(_, bool)

    max_stream = rng.num_streams() - 1
    check_range(n,      min_ = 1, msg = f"vgeom: must generate at least one variate")
    check_range(prob, min_ = 0, max_ = 1, include_min = False, include_max = False, msg = "vgeom: must have 0 < prob < 1")
    check_range(stream, min_ = 0, max_ = max_stream, msg = f"vgeom: stream must be in [0,{max_stream}]")

    # generate the scalar or list of U(0,1) variates for inverting
    u: float | list[float] = _generate_uniforms(n, stream, antithetic)

    # scipy is imported here, only when a variate is actually inverted: loading
    # it takes about 0.3 s, which seeding and drawing U(0,1) values don't need
    from scipy.stats import geom

    # use scipy.stat's geom.ppf (percent point function) a la R's qgeom:
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.geom.html
    # scipy's geom counts trials (1, 2, ...) while R's counts failures before
    # the first success (0, 1, ...), hence loc = -1
    #
    # NB: if u is scalar, numpy's tolist() defaults to int
    x: int | list[int] = geom.ppf(u, prob, loc = -1).astype('int').tolist()

    # return a dictionary of u and x variates;
    if asDict: return {"u":u, "x":x}

    # otherwise, return the x variates only
    return x


################################################################################
def vnbinom(n:          int,
            size:       float,
            prob:       float | None = None,
            mu:         float | None = None,
            stream:     int          = 0,
            antithetic: bool         = False,
            asDict:     bool         = False,
           ) -> int | list[int] | dict[str, float | int | list[float] | list[int]]:
    ''' variate generator for the negative binomial distribution
    Parameters:
        n:          number of observations
        size:       target number of successes, or dispersion parameter
            (positive, need not be an integer)
        prob:       probability of success on each trial (0 < prob < 1)
        mu:         alternative parameterization via mean (positive), in place
            of prob
        stream:     an integer in [0,127] indicating the rng stream to use
        antithetic: if False (default), inverts u = U(0,1) variate(s);
            otherwise, uses 1 - u
        asDict:     if False (default) return only the generated random
            variates; otherwise, return a dictionary with components suitable
            for visualizing inversion: "u" is a list of generated U(0,1)
            variates, and "x" is a list of inverted negative binomial(size,prob or
            mu) variates
    Returns:
        a single generated negative binomial variate, or a list of such
        variates, or
        a dictionary with keys "u" and "x" whose values are lists corresponding
        to the generated U(0,1) variates and the inverted negative binomial
        variates
    '''
    check_type(n, int); check_type(stream, int)
    check_type(size, float | int)
    if prob is not None: check_type(prob, float | int)
    if mu is not None: check_type(mu, float | int)
    for _ in [antithetic, asDict]: check_type(_, bool)

    max_stream = rng.num_streams() - 1
    check_range(n,      min_ = 1, msg = f"vnbinom: must generate at least one variate")
    check_range(size, min_ = 0, include_min = False, msg = "vnbinom: must have size > 0")
    if prob is not None: check_range(prob, min_ = 0, max_ = 1, include_min = False, include_max = False, msg = "vnbinom: must have 0 < prob < 1")
    if mu is not None: check_range(mu, min_ = 0, include_min = False, msg = "vnbinom: must have mu > 0")
    check_range(stream, min_ = 0, max_ = max_stream, msg = f"vnbinom: stream must be in [0,{max_stream}]")

    # as in R, exactly one of prob and mu must be given
    if prob is not None and mu is not None: raise ValueError("vnbinom: only one of 'prob' and 'mu' is allowed")
    if prob is None and mu is None:         raise ValueError("vnbinom: one of 'prob' and 'mu' is required")

    # generate the scalar or list of U(0,1) variates for inverting
    u: float | list[float] = _generate_uniforms(n, stream, antithetic)

    # scipy is imported here, only when a variate is actually inverted: loading
    # it takes about 0.3 s, which seeding and drawing U(0,1) values don't need
    from scipy.stats import nbinom

    # use scipy.stat's nbinom.ppf (percent point function) a la R's qnbinom:
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.nbinom.html
    # (the number of failures before size successes, as in R); with mu, the
    # probability of success is size / (size + mu), as in R
    #
    # NB: if u is scalar, numpy's tolist() defaults to int
    x: int | list[int] = nbinom.ppf(u, size, prob if mu is None else size / (size + mu)).astype('int').tolist()

    # return a dictionary of u and x variates;
    if asDict: return {"u":u, "x":x}

    # otherwise, return the x variates only
    return x


################################################################################
def vpois(n:          int,
          lambda_:    float,
          stream:     int = 0,
          antithetic: bool = False,
          asDict:     bool = False,
         ) -> int | list[int] | dict[str, float | int | list[float] | list[int]]:
    ''' variate generator for the Poisson distribution
    Parameters:
        n:          number of observations
        lambda_:    rate (the mean) of the distribution, positive (R's lambda,
            a Python keyword)
        stream:     an integer in [0,127] indicating the rng stream to use
        antithetic: if False (default), inverts u = U(0,1) variate(s);
            otherwise, uses 1 - u
        asDict:     if False (default) return only the generated random
            variates; otherwise, return a dictionary with components suitable
            for visualizing inversion: "u" is a list of generated U(0,1)
            variates, and "x" is a list of inverted Poisson(lambda_) variates
    Returns:
        a single generated Poisson variate, or a list of such variates, or
        a dictionary with keys "u" and "x" whose values are lists corresponding
        to the generated U(0,1) variates and the inverted Poisson variates
    '''
    check_type(n, int); check_type(stream, int)
    check_type(lambda_, float | int)
    for _ in [antithetic, asDict]: check_type(_, bool)

    max_stream = rng.num_streams() - 1
    check_range(n,      min_ = 1, msg = f"vpois: must generate at least one variate")
    check_range(lambda_, min_ = 0, include_min = False, msg = "vpois: must have lambda_ > 0")
    check_range(stream, min_ = 0, max_ = max_stream, msg = f"vpois: stream must be in [0,{max_stream}]")

    # generate the scalar or list of U(0,1) variates for inverting
    u: float | list[float] = _generate_uniforms(n, stream, antithetic)

    # scipy is imported here, only when a variate is actually inverted: loading
    # it takes about 0.3 s, which seeding and drawing U(0,1) values don't need
    from scipy.stats import poisson

    # use scipy.stat's poisson.ppf (percent point function) a la R's qpois:
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.poisson.html
    #
    # NB: if u is scalar, numpy's tolist() defaults to int
    x: int | list[int] = poisson.ppf(u, lambda_).astype('int').tolist()

    # return a dictionary of u and x variates;
    if asDict: return {"u":u, "x":x}

    # otherwise, return the x variates only
    return x
