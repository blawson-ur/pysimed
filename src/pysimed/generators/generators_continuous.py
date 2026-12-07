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

from .generators import _check_common, _generate_uniforms
from ..utils._error_checks import validate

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
    n, stream = _check_common(n, stream, antithetic, asDict)
    min_ = validate(min_, 'min_', type_=float)
    max_ = validate(max_, 'max_', type_=float)
    if min_ >= max_:
        raise ValueError("'min_' and 'max_' must each be numeric values such "
                         "that 'min_' < 'max_'")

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
    n, stream = _check_common(n, stream, antithetic, asDict)
    rate = validate(rate, 'rate', type_=float, min_exclusive=0)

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
    n, stream = _check_common(n, stream, antithetic, asDict)
    shape1 = validate(shape1, 'shape1', type_=float, min_exclusive=0)
    shape2 = validate(shape2, 'shape2', type_=float, min_exclusive=0)
    if ncp is not None:
        ncp = validate(ncp, 'ncp', type_=float, min_=0)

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
    n, stream = _check_common(n, stream, antithetic, asDict)
    location = validate(location, 'location', type_=float)
    scale = validate(scale, 'scale', type_=float, min_exclusive=0)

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
    n, stream = _check_common(n, stream, antithetic, asDict)
    df = validate(df, 'df', type_=float, min_exclusive=0)
    if ncp is not None:
        ncp = validate(ncp, 'ncp', type_=float, min_=0)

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
    n, stream = _check_common(n, stream, antithetic, asDict)
    df1 = validate(df1, 'df1', type_=float, min_exclusive=0)
    df2 = validate(df2, 'df2', type_=float, min_exclusive=0)
    if ncp is not None:
        ncp = validate(ncp, 'ncp', type_=float, min_=0)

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
    n, stream = _check_common(n, stream, antithetic, asDict)
    shape = validate(shape, 'shape', type_=float, min_exclusive=0)
    if rate is not None:
        rate = validate(rate, 'rate', type_=float, min_exclusive=0)
    if scale is not None:
        scale = validate(scale, 'scale', type_=float, min_exclusive=0)

    # as in R, rate and scale are alternatives (and must agree if both given)
    if rate is not None and scale is not None and rate != 1 / scale:
        raise ValueError("specify 'rate' or 'scale' but not both")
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
    n, stream = _check_common(n, stream, antithetic, asDict)
    meanlog = validate(meanlog, 'meanlog', type_=float)
    sdlog = validate(sdlog, 'sdlog', type_=float, min_exclusive=0)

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
    n, stream = _check_common(n, stream, antithetic, asDict)
    location = validate(location, 'location', type_=float)
    scale = validate(scale, 'scale', type_=float, min_exclusive=0)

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
    n, stream = _check_common(n, stream, antithetic, asDict)
    mean = validate(mean, 'mean', type_=float)
    sd = validate(sd, 'sd', type_=float, min_exclusive=0)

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
    n, stream = _check_common(n, stream, antithetic, asDict)
    df = validate(df, 'df', type_=float, min_exclusive=0)
    if ncp is not None:
        ncp = validate(ncp, 'ncp', type_=float, min_=-37.62, max_=37.62)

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
    n, stream = _check_common(n, stream, antithetic, asDict)
    shape = validate(shape, 'shape', type_=float, min_exclusive=0)
    scale = validate(scale, 'scale', type_=float, min_exclusive=0)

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
