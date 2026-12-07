# use scipy for R-style quantile inversion via ppf function
# https://docs.scipy.org/doc/scipy/reference/stats.html#discrete-distributions
#
# scipy is NOT imported at the top of this module: each generator imports the
# distribution it needs when it is called (loading scipy.stats takes about
# 0.3 s). The scipy names of R's distributions are:
#       R's binom, geom, nbinom, pois -> binom, geom, nbinom, poisson
# (scipy's geom counts trials, so vgeom uses geom(p, loc = -1) to match R's
# qgeom)

from .generators import _check_common, _generate_uniforms
from ..utils._error_checks import validate
from ..utils._rcompat import r_discrete_ppf, r_geom_ppf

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
        size:       number of trials (one or more, as in R)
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
    n, stream = _check_common(n, stream, antithetic, asDict)
    size = validate(size, 'size', type_=int, min_exclusive=0)
    prob = validate(prob, 'prob', type_=float, min_=0, max_=1)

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
    # R's fuzz: a u at a jump F(k) gives k (r_discrete_ppf)
    x: int | list[int] = r_discrete_ppf(binom(size, prob), u).astype('int').tolist()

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
    n, stream = _check_common(n, stream, antithetic, asDict)
    prob = validate(prob, 'prob', type_=float, min_exclusive=0, max_exclusive=1)

    # generate the scalar or list of U(0,1) variates for inverting
    u: float | list[float] = _generate_uniforms(n, stream, antithetic)

    # invert u by R's qgeom, a closed form (r_geom_ppf) that needs no scipy;
    # it counts failures before the first success (0, 1, ...), as R does
    #
    # NB: if u is scalar, numpy's tolist() defaults to int
    x: int | list[int] = r_geom_ppf(u, prob).astype('int').tolist()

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
    n, stream = _check_common(n, stream, antithetic, asDict)
    size = validate(size, 'size', type_=float, min_exclusive=0)

    # as in R, exactly one of prob and mu must be given
    if prob is not None and mu is not None:
        raise ValueError("only one of 'prob' and 'mu' is allowed")
    if prob is None and mu is None:
        raise ValueError("one of 'prob' and 'mu' is required")
    if prob is not None:
        prob = validate(prob, 'prob', type_=float, min_exclusive=0, max_exclusive=1)
    if mu is not None:
        mu = validate(mu, 'mu', type_=float, min_exclusive=0)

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
    # R's fuzz: a u at a jump F(k) gives k (r_discrete_ppf)
    x: int | list[int] = r_discrete_ppf(nbinom(size, prob if mu is None else size / (size + mu)), u).astype('int').tolist()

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
    n, stream = _check_common(n, stream, antithetic, asDict)
    lambda_ = validate(lambda_, 'lambda_', type_=float, min_exclusive=0)

    # generate the scalar or list of U(0,1) variates for inverting
    u: float | list[float] = _generate_uniforms(n, stream, antithetic)

    # scipy is imported here, only when a variate is actually inverted: loading
    # it takes about 0.3 s, which seeding and drawing U(0,1) values don't need
    from scipy.stats import poisson

    # use scipy.stat's poisson.ppf (percent point function) a la R's qpois:
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.poisson.html
    #
    # NB: if u is scalar, numpy's tolist() defaults to int
    # R's fuzz: a u at a jump F(k) gives k (r_discrete_ppf)
    x: int | list[int] = r_discrete_ppf(poisson(lambda_), u).astype('int').tolist()

    # return a dictionary of u and x variates;
    if asDict: return {"u":u, "x":x}

    # otherwise, return the x variates only
    return x
