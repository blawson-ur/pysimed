# use scipy for R-style quantile inversion via ppf function
# https://docs.scipy.org/doc/scipy/reference/stats.html#continuous-distributions
#
# scipy is NOT imported at the top of this module: each generator imports the
# distribution it needs when it is called (loading scipy.stats takes about
# 0.3 s). The scipy names of R's distributions are:
#       R's beta, cauchy, chisq, exp, gamma, lnorm, logis, norm, t, unif,
#       weibull
#       -> beta, cauchy, chi2, expon, gamma, lognorm, logistic, norm, t,
#          uniform, weibull_min
#       (and ncx2, ncf, nct for the non-central chisq, F and t)

from .generators import rng, _generate_uniforms
from ..utils._error_checks import check_type, check_range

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
    for _ in [n, stream]:  check_type(_, int)
    for _ in [min_, max_]: check_type(_, float)
    for _ in [antithetic, asDict]: check_type(_, bool)

    max_stream = rng.num_streams() - 1
    check_range(n,      min_ = 1,                       msg = f"vunif: must generate at least one variate")
    check_range(max_,   min_ = min_,                    msg = f"vunif: must have min_ <= max_")
    check_range(stream, min_ = 0,    max_ = max_stream, msg = f"vunif: stream must be in [0,{max_stream}]")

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
    for _ in [n, stream]:  check_type(_, int)
    check_type(rate, float | int)
    for _ in [antithetic, asDict]: check_type(_, bool)

    max_stream = rng.num_streams() - 1
    check_range(n,      min_ = 1, msg = f"vexp: must generate at least one variate")
    check_range(rate,   min_ = 0, msg = f"vexp: must have rate > 0", include_min = False)
    check_range(stream, min_ = 0, max_ = max_stream, msg = f"vexp: stream must be in [0,{max_stream}]")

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


################################################################################
def vbeta(n:          int,
          shape1:     float,
          shape2:     float,
          ncp:        float | None = None,
          stream:     int          = 0,
          antithetic: bool         = False,
          asDict:     bool         = False,
         ) -> float | list[float] | dict[str, float | list[float]]:
    ''' variate generator for the beta distribution
    Parameters:
        n:          number of observations
        shape1:     first shape parameter (alpha), positive
        shape2:     second shape parameter (beta), positive
        ncp:        non-centrality parameter (>= 0); omit for the central beta
        stream:     an integer in [0,127] indicating the rng stream to use
        antithetic: if False (default), inverts u = U(0,1) variate(s);
            otherwise, uses 1 - u
        asDict:     if False (default) return only the generated random
            variates; otherwise, return a dictionary with components suitable
            for visualizing inversion: "u" is a list of generated U(0,1)
            variates, and "x" is a list of inverted beta(shape1,shape2[,ncp])
            variates
    Returns:
        a single generated beta variate, or a list of such variates, or
        a dictionary with keys "u" and "x" whose values are lists corresponding
        to the generated U(0,1) variates and the inverted beta variates
    '''
    check_type(n, int); check_type(stream, int)
    check_type(shape1, float | int)
    check_type(shape2, float | int)
    if ncp is not None: check_type(ncp, float | int)
    for _ in [antithetic, asDict]: check_type(_, bool)

    max_stream = rng.num_streams() - 1
    check_range(n,      min_ = 1, msg = f"vbeta: must generate at least one variate")
    check_range(shape1, min_ = 0, include_min = False, msg = "vbeta: must have shape1 > 0")
    check_range(shape2, min_ = 0, include_min = False, msg = "vbeta: must have shape2 > 0")
    if ncp is not None: check_range(ncp, min_ = 0, msg = "vbeta: must have ncp >= 0")
    check_range(stream, min_ = 0, max_ = max_stream, msg = f"vbeta: stream must be in [0,{max_stream}]")

    # generate the scalar or list of U(0,1) variates for inverting
    u: float | list[float] = _generate_uniforms(n, stream, antithetic)

    # scipy is imported here, only when a variate is actually inverted: loading
    # it takes about 0.3 s, which seeding and drawing U(0,1) values don't need
    from scipy.stats import beta, ncf

    # use scipy.stat's beta.ppf (percent point function) a la R's qbeta:
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.beta.html
    # scipy has no noncentral beta, so (as R defines it) it is built from the
    # noncentral F: if F is ncf(2a, 2b, ncp), then aF / (aF + b) is noncentral
    # beta(a, b)
    #
    # NB: if u is scalar, numpy's tolist() defaults to float
    if ncp is None:
        x: float | list[float] = beta.ppf(u, shape1, shape2).tolist()
    else:
        f = ncf.ppf(u, 2 * shape1, 2 * shape2, ncp)
        x = (shape1 * f / (shape1 * f + shape2)).tolist()

    # return a dictionary of u and x variates;
    if asDict: return {"u":u, "x":x}

    # otherwise, return the x variates only
    return x


################################################################################
def vcauchy(n:          int,
            location:   float = 0.0,
            scale:      float = 1.0,
            stream:     int   = 0,
            antithetic: bool  = False,
            asDict:     bool  = False,
           ) -> float | list[float] | dict[str, float | list[float]]:
    ''' variate generator for the Cauchy distribution
    Parameters:
        n:          number of observations
        location:   location parameter (default 0)
        scale:      scale parameter (default 1)
        stream:     an integer in [0,127] indicating the rng stream to use
        antithetic: if False (default), inverts u = U(0,1) variate(s);
            otherwise, uses 1 - u
        asDict:     if False (default) return only the generated random
            variates; otherwise, return a dictionary with components suitable
            for visualizing inversion: "u" is a list of generated U(0,1)
            variates, and "x" is a list of inverted Cauchy(location,scale)
            variates
    Returns:
        a single generated Cauchy variate, or a list of such variates, or
        a dictionary with keys "u" and "x" whose values are lists corresponding
        to the generated U(0,1) variates and the inverted Cauchy variates
    '''
    check_type(n, int); check_type(stream, int)
    check_type(location, float | int)
    check_type(scale, float | int)
    for _ in [antithetic, asDict]: check_type(_, bool)

    max_stream = rng.num_streams() - 1
    check_range(n,      min_ = 1, msg = f"vcauchy: must generate at least one variate")
    check_range(scale, min_ = 0, include_min = False, msg = "vcauchy: must have scale > 0")
    check_range(stream, min_ = 0, max_ = max_stream, msg = f"vcauchy: stream must be in [0,{max_stream}]")

    # generate the scalar or list of U(0,1) variates for inverting
    u: float | list[float] = _generate_uniforms(n, stream, antithetic)

    # scipy is imported here, only when a variate is actually inverted: loading
    # it takes about 0.3 s, which seeding and drawing U(0,1) values don't need
    from scipy.stats import cauchy

    # use scipy.stat's cauchy.ppf (percent point function) a la R's qcauchy:
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.cauchy.html
    #
    # NB: if u is scalar, numpy's tolist() defaults to float
    x: float | list[float] = cauchy.ppf(u, loc = location, scale = scale).tolist()

    # return a dictionary of u and x variates;
    if asDict: return {"u":u, "x":x}

    # otherwise, return the x variates only
    return x


################################################################################
def vchisq(n:          int,
           df:         float,
           ncp:        float | None = None,
           stream:     int          = 0,
           antithetic: bool         = False,
           asDict:     bool         = False,
          ) -> float | list[float] | dict[str, float | list[float]]:
    ''' variate generator for the chi-squared distribution
    Parameters:
        n:          number of observations
        df:         degrees of freedom (positive, but can be non-integer)
        ncp:        non-centrality parameter (>= 0); omit for the central
            chi-squared
        stream:     an integer in [0,127] indicating the rng stream to use
        antithetic: if False (default), inverts u = U(0,1) variate(s);
            otherwise, uses 1 - u
        asDict:     if False (default) return only the generated random
            variates; otherwise, return a dictionary with components suitable
            for visualizing inversion: "u" is a list of generated U(0,1)
            variates, and "x" is a list of inverted chi-squared(df[,ncp])
            variates
    Returns:
        a single generated chi-squared variate, or a list of such variates, or
        a dictionary with keys "u" and "x" whose values are lists corresponding
        to the generated U(0,1) variates and the inverted chi-squared variates
    '''
    check_type(n, int); check_type(stream, int)
    check_type(df, float | int)
    if ncp is not None: check_type(ncp, float | int)
    for _ in [antithetic, asDict]: check_type(_, bool)

    max_stream = rng.num_streams() - 1
    check_range(n,      min_ = 1, msg = f"vchisq: must generate at least one variate")
    check_range(df, min_ = 0, include_min = False, msg = "vchisq: must have df > 0")
    if ncp is not None: check_range(ncp, min_ = 0, msg = "vchisq: must have ncp >= 0")
    check_range(stream, min_ = 0, max_ = max_stream, msg = f"vchisq: stream must be in [0,{max_stream}]")

    # generate the scalar or list of U(0,1) variates for inverting
    u: float | list[float] = _generate_uniforms(n, stream, antithetic)

    # scipy is imported here, only when a variate is actually inverted: loading
    # it takes about 0.3 s, which seeding and drawing U(0,1) values don't need
    from scipy.stats import chi2, ncx2

    # use scipy.stat's chi2.ppf (percent point function) a la R's qchisq, and
    # ncx2.ppf if there is a non-centrality parameter:
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.chi2.html
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ncx2.html
    #
    # NB: if u is scalar, numpy's tolist() defaults to float
    x: float | list[float] = (chi2.ppf(u, df) if ncp is None else ncx2.ppf(u, df, ncp)).tolist()

    # return a dictionary of u and x variates;
    if asDict: return {"u":u, "x":x}

    # otherwise, return the x variates only
    return x


################################################################################
def vfd(n:          int,
        df1:        float,
        df2:        float,
        ncp:        float | None = None,
        stream:     int          = 0,
        antithetic: bool         = False,
        asDict:     bool         = False,
       ) -> float | list[float] | dict[str, float | list[float]]:
    ''' variate generator for the F distribution
    Parameters:
        n:          number of observations
        df1:        numerator degrees of freedom (positive)
        df2:        denominator degrees of freedom (positive)
        ncp:        non-centrality parameter (>= 0); omit for the central F
        stream:     an integer in [0,127] indicating the rng stream to use
        antithetic: if False (default), inverts u = U(0,1) variate(s);
            otherwise, uses 1 - u
        asDict:     if False (default) return only the generated random
            variates; otherwise, return a dictionary with components suitable
            for visualizing inversion: "u" is a list of generated U(0,1)
            variates, and "x" is a list of inverted F(df1,df2[,ncp]) variates
    Returns:
        a single generated F variate, or a list of such variates, or
        a dictionary with keys "u" and "x" whose values are lists corresponding
        to the generated U(0,1) variates and the inverted F variates
    '''
    check_type(n, int); check_type(stream, int)
    check_type(df1, float | int)
    check_type(df2, float | int)
    if ncp is not None: check_type(ncp, float | int)
    for _ in [antithetic, asDict]: check_type(_, bool)

    max_stream = rng.num_streams() - 1
    check_range(n,      min_ = 1, msg = f"vfd: must generate at least one variate")
    check_range(df1, min_ = 0, include_min = False, msg = "vfd: must have df1 > 0")
    check_range(df2, min_ = 0, include_min = False, msg = "vfd: must have df2 > 0")
    if ncp is not None: check_range(ncp, min_ = 0, msg = "vfd: must have ncp >= 0")
    check_range(stream, min_ = 0, max_ = max_stream, msg = f"vfd: stream must be in [0,{max_stream}]")

    # generate the scalar or list of U(0,1) variates for inverting
    u: float | list[float] = _generate_uniforms(n, stream, antithetic)

    # scipy is imported here, only when a variate is actually inverted: loading
    # it takes about 0.3 s, which seeding and drawing U(0,1) values don't need
    from scipy.stats import f, ncf

    # use scipy.stat's f.ppf (percent point function) a la R's qf, and ncf.ppf
    # if there is a non-centrality parameter:
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.f.html
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ncf.html
    #
    # NB: if u is scalar, numpy's tolist() defaults to float
    x: float | list[float] = (f.ppf(u, df1, df2) if ncp is None else ncf.ppf(u, df1, df2, ncp)).tolist()

    # return a dictionary of u and x variates;
    if asDict: return {"u":u, "x":x}

    # otherwise, return the x variates only
    return x


################################################################################
def vgamma(n:          int,
           shape:      float,
           rate:       float | None = None,
           scale:      float | None = None,
           stream:     int          = 0,
           antithetic: bool         = False,
           asDict:     bool         = False,
          ) -> float | list[float] | dict[str, float | list[float]]:
    ''' variate generator for the gamma distribution
    Parameters:
        n:          number of observations
        shape:      shape parameter (positive)
        rate:       rate parameter, an alternative to scale (positive)
        scale:      scale parameter (positive); default is 1 (or 1 / rate)
        stream:     an integer in [0,127] indicating the rng stream to use
        antithetic: if False (default), inverts u = U(0,1) variate(s);
            otherwise, uses 1 - u
        asDict:     if False (default) return only the generated random
            variates; otherwise, return a dictionary with components suitable
            for visualizing inversion: "u" is a list of generated U(0,1)
            variates, and "x" is a list of inverted gamma(shape,scale) variates
    Returns:
        a single generated gamma variate, or a list of such variates, or
        a dictionary with keys "u" and "x" whose values are lists corresponding
        to the generated U(0,1) variates and the inverted gamma variates
    '''
    check_type(n, int); check_type(stream, int)
    check_type(shape, float | int)
    if rate is not None: check_type(rate, float | int)
    if scale is not None: check_type(scale, float | int)
    for _ in [antithetic, asDict]: check_type(_, bool)

    max_stream = rng.num_streams() - 1
    check_range(n,      min_ = 1, msg = f"vgamma: must generate at least one variate")
    check_range(shape, min_ = 0, include_min = False, msg = "vgamma: must have shape > 0")
    if rate is not None: check_range(rate, min_ = 0, include_min = False, msg = "vgamma: must have rate > 0")
    if scale is not None: check_range(scale, min_ = 0, include_min = False, msg = "vgamma: must have scale > 0")
    check_range(stream, min_ = 0, max_ = max_stream, msg = f"vgamma: stream must be in [0,{max_stream}]")

    # as in R, rate and scale are alternatives (and must agree if both given)
    if rate is not None and scale is not None and rate != 1 / scale:
        raise ValueError("vgamma: specify 'rate' or 'scale' but not both")
    if scale is None: scale = 1.0 if rate is None else 1 / rate

    # generate the scalar or list of U(0,1) variates for inverting
    u: float | list[float] = _generate_uniforms(n, stream, antithetic)

    # scipy is imported here, only when a variate is actually inverted: loading
    # it takes about 0.3 s, which seeding and drawing U(0,1) values don't need
    from scipy.stats import gamma

    # use scipy.stat's gamma.ppf (percent point function) a la R's qgamma:
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gamma.html
    # "gamma takes a as a shape parameter" and scale = 1 / rate
    #
    # NB: if u is scalar, numpy's tolist() defaults to float
    x: float | list[float] = gamma.ppf(u, shape, scale = scale).tolist()

    # return a dictionary of u and x variates;
    if asDict: return {"u":u, "x":x}

    # otherwise, return the x variates only
    return x


################################################################################
def vlnorm(n:          int,
           meanlog:    float = 0.0,
           sdlog:      float = 1.0,
           stream:     int   = 0,
           antithetic: bool  = False,
           asDict:     bool  = False,
          ) -> float | list[float] | dict[str, float | list[float]]:
    ''' variate generator for the lognormal distribution
    Parameters:
        n:          number of observations
        meanlog:    mean of the distribution on the log scale (default 0)
        sdlog:      standard deviation on the log scale (default 1)
        stream:     an integer in [0,127] indicating the rng stream to use
        antithetic: if False (default), inverts u = U(0,1) variate(s);
            otherwise, uses 1 - u
        asDict:     if False (default) return only the generated random
            variates; otherwise, return a dictionary with components suitable
            for visualizing inversion: "u" is a list of generated U(0,1)
            variates, and "x" is a list of inverted lognormal(meanlog,sdlog)
            variates
    Returns:
        a single generated lognormal variate, or a list of such variates, or
        a dictionary with keys "u" and "x" whose values are lists corresponding
        to the generated U(0,1) variates and the inverted lognormal variates
    '''
    check_type(n, int); check_type(stream, int)
    check_type(meanlog, float | int)
    check_type(sdlog, float | int)
    for _ in [antithetic, asDict]: check_type(_, bool)

    max_stream = rng.num_streams() - 1
    check_range(n,      min_ = 1, msg = f"vlnorm: must generate at least one variate")
    check_range(sdlog, min_ = 0, include_min = False, msg = "vlnorm: must have sdlog > 0")
    check_range(stream, min_ = 0, max_ = max_stream, msg = f"vlnorm: stream must be in [0,{max_stream}]")

    # generate the scalar or list of U(0,1) variates for inverting
    u: float | list[float] = _generate_uniforms(n, stream, antithetic)

    # scipy is imported here, only when a variate is actually inverted: loading
    # it takes about 0.3 s, which seeding and drawing U(0,1) values don't need
    import math
    from scipy.stats import lognorm

    # use scipy.stat's lognorm.ppf (percent point function) a la R's qlnorm:
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.lognorm.html
    # "A common parametrization for a lognormal random variable Y is in terms of
    #  the mean, mu, and standard deviation, sigma, of the unique normally
    #  distributed random variable X such that exp(X) = Y. This parametrization
    #  corresponds to setting s = sigma and scale = exp(mu)."
    #
    # NB: if u is scalar, numpy's tolist() defaults to float
    x: float | list[float] = lognorm.ppf(u, sdlog, scale = math.exp(meanlog)).tolist()

    # return a dictionary of u and x variates;
    if asDict: return {"u":u, "x":x}

    # otherwise, return the x variates only
    return x


################################################################################
def vlogis(n:          int,
           location:   float = 0.0,
           scale:      float = 1.0,
           stream:     int   = 0,
           antithetic: bool  = False,
           asDict:     bool  = False,
          ) -> float | list[float] | dict[str, float | list[float]]:
    ''' variate generator for the logistic distribution
    Parameters:
        n:          number of observations
        location:   location parameter (default 0)
        scale:      scale parameter (default 1)
        stream:     an integer in [0,127] indicating the rng stream to use
        antithetic: if False (default), inverts u = U(0,1) variate(s);
            otherwise, uses 1 - u
        asDict:     if False (default) return only the generated random
            variates; otherwise, return a dictionary with components suitable
            for visualizing inversion: "u" is a list of generated U(0,1)
            variates, and "x" is a list of inverted logistic(location,scale)
            variates
    Returns:
        a single generated logistic variate, or a list of such variates, or
        a dictionary with keys "u" and "x" whose values are lists corresponding
        to the generated U(0,1) variates and the inverted logistic variates
    '''
    check_type(n, int); check_type(stream, int)
    check_type(location, float | int)
    check_type(scale, float | int)
    for _ in [antithetic, asDict]: check_type(_, bool)

    max_stream = rng.num_streams() - 1
    check_range(n,      min_ = 1, msg = f"vlogis: must generate at least one variate")
    check_range(scale, min_ = 0, include_min = False, msg = "vlogis: must have scale > 0")
    check_range(stream, min_ = 0, max_ = max_stream, msg = f"vlogis: stream must be in [0,{max_stream}]")

    # generate the scalar or list of U(0,1) variates for inverting
    u: float | list[float] = _generate_uniforms(n, stream, antithetic)

    # scipy is imported here, only when a variate is actually inverted: loading
    # it takes about 0.3 s, which seeding and drawing U(0,1) values don't need
    from scipy.stats import logistic

    # use scipy.stat's logistic.ppf (percent point function) a la R's qlogis:
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.logistic.html
    #
    # NB: if u is scalar, numpy's tolist() defaults to float
    x: float | list[float] = logistic.ppf(u, loc = location, scale = scale).tolist()

    # return a dictionary of u and x variates;
    if asDict: return {"u":u, "x":x}

    # otherwise, return the x variates only
    return x


################################################################################
def vnorm(n:          int,
          mean:       float = 0.0,
          sd:         float = 1.0,
          stream:     int   = 0,
          antithetic: bool  = False,
          asDict:     bool  = False,
         ) -> float | list[float] | dict[str, float | list[float]]:
    ''' variate generator for the normal distribution
    Parameters:
        n:          number of observations
        mean:       mean of the distribution (default 0)
        sd:         standard deviation of the distribution (default 1)
        stream:     an integer in [0,127] indicating the rng stream to use
        antithetic: if False (default), inverts u = U(0,1) variate(s);
            otherwise, uses 1 - u
        asDict:     if False (default) return only the generated random
            variates; otherwise, return a dictionary with components suitable
            for visualizing inversion: "u" is a list of generated U(0,1)
            variates, and "x" is a list of inverted normal(mean,sd) variates
    Returns:
        a single generated normal variate, or a list of such variates, or
        a dictionary with keys "u" and "x" whose values are lists corresponding
        to the generated U(0,1) variates and the inverted normal variates
    '''
    check_type(n, int); check_type(stream, int)
    check_type(mean, float | int)
    check_type(sd, float | int)
    for _ in [antithetic, asDict]: check_type(_, bool)

    max_stream = rng.num_streams() - 1
    check_range(n,      min_ = 1, msg = f"vnorm: must generate at least one variate")
    check_range(sd, min_ = 0, include_min = False, msg = "vnorm: must have sd > 0")
    check_range(stream, min_ = 0, max_ = max_stream, msg = f"vnorm: stream must be in [0,{max_stream}]")

    # generate the scalar or list of U(0,1) variates for inverting
    u: float | list[float] = _generate_uniforms(n, stream, antithetic)

    # scipy is imported here, only when a variate is actually inverted: loading
    # it takes about 0.3 s, which seeding and drawing U(0,1) values don't need
    from scipy.stats import norm

    # use scipy.stat's norm.ppf (percent point function) a la R's qnorm:
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.norm.html
    #
    # NB: if u is scalar, numpy's tolist() defaults to float
    x: float | list[float] = norm.ppf(u, loc = mean, scale = sd).tolist()

    # return a dictionary of u and x variates;
    if asDict: return {"u":u, "x":x}

    # otherwise, return the x variates only
    return x


################################################################################
def vt(n:          int,
       df:         float,
       ncp:        float | None = None,
       stream:     int          = 0,
       antithetic: bool         = False,
       asDict:     bool         = False,
      ) -> float | list[float] | dict[str, float | list[float]]:
    ''' variate generator for the Student's t distribution
    Parameters:
        n:          number of observations
        df:         degrees of freedom (positive)
        ncp:        non-centrality parameter, in [-37.62, 37.62]; omit for
            the central t
        stream:     an integer in [0,127] indicating the rng stream to use
        antithetic: if False (default), inverts u = U(0,1) variate(s);
            otherwise, uses 1 - u
        asDict:     if False (default) return only the generated random
            variates; otherwise, return a dictionary with components suitable
            for visualizing inversion: "u" is a list of generated U(0,1)
            variates, and "x" is a list of inverted t(df[,ncp]) variates
    Returns:
        a single generated Student's t variate, or a list of such variates, or
        a dictionary with keys "u" and "x" whose values are lists corresponding
        to the generated U(0,1) variates and the inverted Student's t variates
    '''
    check_type(n, int); check_type(stream, int)
    check_type(df, float | int)
    if ncp is not None: check_type(ncp, float | int)
    for _ in [antithetic, asDict]: check_type(_, bool)

    max_stream = rng.num_streams() - 1
    check_range(n,      min_ = 1, msg = f"vt: must generate at least one variate")
    check_range(df, min_ = 0, include_min = False, msg = "vt: must have df > 0")
    if ncp is not None: check_range(ncp, min_ = -37.62, max_ = 37.62, msg = "vt: must have -37.62 <= ncp <= 37.62")
    check_range(stream, min_ = 0, max_ = max_stream, msg = f"vt: stream must be in [0,{max_stream}]")

    # generate the scalar or list of U(0,1) variates for inverting
    u: float | list[float] = _generate_uniforms(n, stream, antithetic)

    # scipy is imported here, only when a variate is actually inverted: loading
    # it takes about 0.3 s, which seeding and drawing U(0,1) values don't need
    from scipy.stats import nct, t

    # use scipy.stat's t.ppf (percent point function) a la R's qt, and nct.ppf
    # if there is a non-centrality parameter:
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.t.html
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.nct.html
    #
    # NB: if u is scalar, numpy's tolist() defaults to float
    x: float | list[float] = (t.ppf(u, df) if ncp is None else nct.ppf(u, df, ncp)).tolist()

    # return a dictionary of u and x variates;
    if asDict: return {"u":u, "x":x}

    # otherwise, return the x variates only
    return x


################################################################################
def vweibull(n:          int,
             shape:      float,
             scale:      float = 1.0,
             stream:     int   = 0,
             antithetic: bool  = False,
             asDict:     bool  = False,
            ) -> float | list[float] | dict[str, float | list[float]]:
    ''' variate generator for the Weibull distribution
    Parameters:
        n:          number of observations
        shape:      shape parameter (positive)
        scale:      scale parameter (default 1)
        stream:     an integer in [0,127] indicating the rng stream to use
        antithetic: if False (default), inverts u = U(0,1) variate(s);
            otherwise, uses 1 - u
        asDict:     if False (default) return only the generated random
            variates; otherwise, return a dictionary with components suitable
            for visualizing inversion: "u" is a list of generated U(0,1)
            variates, and "x" is a list of inverted Weibull(shape,scale)
            variates
    Returns:
        a single generated Weibull variate, or a list of such variates, or
        a dictionary with keys "u" and "x" whose values are lists corresponding
        to the generated U(0,1) variates and the inverted Weibull variates
    '''
    check_type(n, int); check_type(stream, int)
    check_type(shape, float | int)
    check_type(scale, float | int)
    for _ in [antithetic, asDict]: check_type(_, bool)

    max_stream = rng.num_streams() - 1
    check_range(n,      min_ = 1, msg = f"vweibull: must generate at least one variate")
    check_range(shape, min_ = 0, include_min = False, msg = "vweibull: must have shape > 0")
    check_range(scale, min_ = 0, include_min = False, msg = "vweibull: must have scale > 0")
    check_range(stream, min_ = 0, max_ = max_stream, msg = f"vweibull: stream must be in [0,{max_stream}]")

    # generate the scalar or list of U(0,1) variates for inverting
    u: float | list[float] = _generate_uniforms(n, stream, antithetic)

    # scipy is imported here, only when a variate is actually inverted: loading
    # it takes about 0.3 s, which seeding and drawing U(0,1) values don't need
    from scipy.stats import weibull_min

    # use scipy.stat's weibull_min.ppf (percent point function) a la R's
    # qweibull:
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.weibull_min.html
    #
    # NB: if u is scalar, numpy's tolist() defaults to float
    x: float | list[float] = weibull_min.ppf(u, shape, scale = scale).tolist()

    # return a dictionary of u and x variates;
    if asDict: return {"u":u, "x":x}

    # otherwise, return the x variates only
    return x
