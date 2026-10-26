# use scipy for R-style quantile inversion via ppf function
# https://docs.scipy.org/doc/scipy/reference/stats.html#continuous-distributions
#
# scipy is NOT imported at the top of this module: each generator imports the
# distribution it needs when it is called (loading scipy.stats takes about
# 0.3 s). For the generators still to be written, the scipy names are:
#       R's beta, cauchy, chisq, exp, gamma, lnorm, logis, norm, t, unif,
#       weibull
#       -> beta, cauchy, chi2, expon, gamma, lognorm, logistic, norm, t,
#          uniform, weibull_min

from .generators import rng, _generate_uniforms
from ..utils._error_checks import _check_type, _check_range

################################################################################
def vunif(n:          int, 
          min_:       float = 0.0, 
          max_:       float = 1.0,
          stream:     int   = 0,
          antithetic: bool  = False,
          asDict:     bool  = False,
         ) -> float | list[float] | dict[str, float | list[float]]:
    ''' variate generator for the uniform distribution
    Parameters:
        n:          number of observations
        min_:       lower limit of distribution (default 0)
        max_:       upper limit of distribution (default 1)
        stream:     an integer in [0,127] indicating the rng stream to use
        antithetic: if False (default), inverts u = U(0,1) variate(s);
            otherwise, uses 1 - u
        asDict:     if False (default) return only the generated random
            variates; otherwise, return a dictionary with components suitable
            for visualizing inversion: "u" is a list of generated U(0,1)
            variates, and "x" is a list of inverted U(min_,max_) variates
    Returns:
        a single U(min_,max_) generated variate, or a list of such variates, or
        a dictionary with keys "u" and "x" whose values are lists corresponding
        to the generated U(0,1) variates and the inverted U(min_,max_) variates
    '''
    for _ in [n, stream]:  _check_type(_, int)
    for _ in [min_, max_]: _check_type(_, float)
    for _ in [antithetic, asDict]: _check_type(_, bool)

    max_stream = rng.num_streams() - 1
    _check_range(n,      min_ = 1,                       msg = f"vunif: must generate at least one variate")
    _check_range(max_,   min_ = min_,                    msg = f"vunif: must have min_ <= max_")
    _check_range(stream, min_ = 0,    max_ = max_stream, msg = f"vunif: stream must be in [0,{max_stream}]")

    # generate the scalar or list of U(0,1) variates for inverting
    u: float | list[float] = _generate_uniforms(n, stream, antithetic)

    # scipy is imported here, only when a variate is actually inverted: loading
    # it takes about 0.3 s, which seeding and drawing U(0,1) values don't need
    from scipy.stats import uniform

    # use scipy.stat's uniform.ppf (percent point function) a la R's qunif to
    # invert u:
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.uniform.html
    # "Using the parameters loc and scale, one obtains the uniform distribution
    #  on [loc, loc + scale]." <-- a bit odd for uniform, but oh well
    #
    # NB: if u is scalar, numpy's tolist() defaults to float 
    x: float | list[float] = uniform.ppf(u, loc = min_, scale = max_ - min_).tolist()

    # return a dictionary of u and x variates;
    if asDict: return {"u":u, "x":x}

    # otherwise, return the x variates only
    return x


################################################################################
def vexp(n:          int, 
         rate:       float = 1.0, 
         stream:     int   = 0,
         antithetic: bool  = False,
         asDict:     bool  = False,
        ) -> float | list[float] | dict[str, float | list[float]]:
    ''' variate generator for the exponential distribution
    Parameters:
        n:          number of observations
        rate:       rate of distribution (default 1)
        stream:     an integer in [0,127] indicating the rng stream to use
        antithetic: if False (default), inverts u = U(0,1) variate(s);
            otherwise, uses 1 - u
        asDict:     if False (default) return only the generated random
            variates; otherwise, return a dictionary with components suitable
            for visualizing inversion: "u" is a list of generated U(0,1)
            variates, and "x" is a list of inverted exp(rate) variates
    Returns:
        a single generated exponential variate, or a list of such variates, or
        a dictionary with keys "u" and "x" whose values are lists corresponding
        to the generated U(0,1) variates and the inverted exponential variates
        with corresponding rate
    '''
    for _ in [n, stream]:  _check_type(_, int)
    _check_type(rate, float | int)
    for _ in [antithetic, asDict]: _check_type(_, bool)

    max_stream = rng.num_streams() - 1
    _check_range(n,      min_ = 1, msg = f"vexp: must generate at least one variate")
    _check_range(rate,   min_ = 0, msg = f"vexp: must have rate > 0", include_min = False)
    _check_range(stream, min_ = 0, max_ = max_stream, msg = f"vexp: stream must be in [0,{max_stream}]")

    # generate the scalar or list of U(0,1) variates for inverting
    u: float | list[float] = _generate_uniforms(n, stream, antithetic)

    # scipy is imported here, only when a variate is actually inverted: loading
    # it takes about 0.3 s, which seeding and drawing U(0,1) values don't need
    from scipy.stats import expon

    # use scipy.stat's expon.ppf (percent point function) a la R's qunif:
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.expon.html
    # "A common parameterization for expon is in terms of the rate parameter
    #  lambda, such that pdf = lambda * exp(-lambda * x). This parameterization
    #  corresponds to using scale = 1 / lambda.
    # "Using the parameters loc and scale, one obtains the uniform distribution
    #  on [loc, loc + scale]." <-- a bit odd for uniform, but oh well
    #
    # NB: if u is scalar, numpy's tolist() defaults to float 
    x: float | list[float] = expon.ppf(u, scale = 1 / rate).tolist()

    # return a dictionary of u and x variates;
    if asDict: return {"u":u, "x":x}

    # otherwise, return the x variates only
    return x


