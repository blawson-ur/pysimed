''' Distribution specifications consumed by the inversion engine'''
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Distribution:
    ''' What the inversion engine needs to know about a distribution

    Parameters:
        name:  the distribution's name, e.g., 'normal'
        kind:  'continuous' or 'discrete'
        pdf:   density (continuous) or mass (discrete) function of x
        cdf:   cumulative distribution function of x
        ppf:   quantile function (inverse cdf) of u in (0, 1)
        title: plot title; mathtext is allowed
    '''
    name:  str
    kind:  str
    pdf:   Callable[[Any], Any]
    cdf:   Callable[[Any], Any]
    ppf:   Callable[[Any], Any]
    title: str


################################################################################
def fmt(value: float) -> str:
    ''' Format a parameter for a title, as R's round(x, 3) would print it

    Parameters:
        value: the parameter value
    Returns:
        the value rounded to 3 places as R's round, written as R's paste
        writes it (so 1234567, not 1.23457e+06) (str)
    '''
    from pysimed.utils._rcompat import r_round, r_str
    return r_str(r_round(float(value), 3))


################################################################################
def norm_distribution(mean: float, sd: float) -> Distribution:
    ''' The normal distribution, via scipy.stats

    Parameters:
        mean: the mean
        sd:   the standard deviation
    Returns:
        the specification for Normal(mean, sd) (Distribution)
    '''
    from scipy.stats import norm
    frozen = norm(loc=mean, scale=sd)
    return Distribution(
        'normal', 'continuous', frozen.pdf, frozen.cdf, frozen.ppf,
        rf'Normal ($\mu$ = {fmt(mean)}, $\sigma$ = {fmt(sd)})')


################################################################################
def _continuous(name: str, frozen: Any, title: str) -> Distribution:
    ''' A continuous distribution from a frozen scipy.stats distribution

    Parameters:
        name:   the distribution's name, e.g., 'gamma'
        frozen: the frozen scipy.stats distribution
        title:  plot title; mathtext is allowed
    Returns:
        the specification (Distribution)
    '''
    return Distribution(name, 'continuous', frozen.pdf, frozen.cdf,
                        frozen.ppf, title)


################################################################################
def beta_distribution(shape1: float,
                      shape2: float,
                      ncp:    float | None = None
                     ) -> Distribution:
    ''' The beta distribution, noncentral if ncp is given

    scipy has no noncentral beta, so it is built from the noncentral F: if F
    is noncentral F(2a, 2b) with parameter ncp, then aF / (aF + b) is
    noncentral beta(a, b), as R defines it.

    Parameters:
        shape1: the first shape parameter, alpha
        shape2: the second shape parameter, beta
        ncp:    the noncentrality parameter, or None for the central beta
    Returns:
        the specification for Beta(shape1, shape2[, ncp]) (Distribution)
    '''
    import numpy as np
    from scipy.stats import beta, ncf
    title = (rf'Beta ($\alpha$ = {fmt(shape1)}, $\beta$ = {fmt(shape2)}'
             + ('' if ncp is None else rf', $\Delta$ = {fmt(ncp)}') + ')')
    if ncp is None:
        return _continuous('beta', beta(shape1, shape2), title)
    a, b = shape1, shape2
    frozen = ncf(2 * a, 2 * b, ncp)
    # at the ends the transformed density below is wrong (0 * inf at x = 1,
    # and scipy's ncf density at 0 is 0 even where the limit is not); the
    # limits, as R's dbeta gives them, are those of the Poisson(ncp / 2)
    # mixture of beta(a + j, b) densities:
    #   x = 0: 0, b * exp(-ncp / 2) (the j = 0 term) or infinite, as a is
    #          above, at or below 1
    #   x = 1: 0, a + ncp / 2 (the mean of a + j) or infinite, as b is above,
    #          at or below 1
    at_zero = 0.0 if a > 1 else (b * np.exp(-ncp / 2) if a == 1 else np.inf)
    at_one  = 0.0 if b > 1 else (a + ncp / 2 if b == 1 else np.inf)

    def pdf(x: Any) -> Any:
        ''' Density at x (array)'''
        x = np.asarray(x, float)
        with np.errstate(divide='ignore', invalid='ignore'):
            f = b * x / (a * (1 - x))
            inside = frozen.pdf(f) * b / (a * (1 - x) ** 2)
        return np.where(x == 0, at_zero, np.where(x == 1, at_one, inside))

    def cdf(x: Any) -> Any:
        ''' Distribution function at x (array)'''
        x = np.asarray(x, float)
        with np.errstate(divide='ignore', invalid='ignore'):
            return frozen.cdf(b * x / (a * (1 - x)))

    def ppf(q: Any) -> Any:
        ''' Quantile function at q (array)'''
        f = frozen.ppf(np.asarray(q, float))
        with np.errstate(invalid='ignore'):
            return np.where(np.isinf(f), 1.0, a * f / (a * f + b))

    return Distribution('beta', 'continuous', pdf, cdf, ppf, title)


################################################################################
def cauchy_distribution(location: float, scale: float) -> Distribution:
    ''' The Cauchy distribution, via scipy.stats

    Parameters:
        location: the location, x0
        scale:    the scale, gamma
    Returns:
        the specification for Cauchy(location, scale) (Distribution)
    '''
    from scipy.stats import cauchy
    return _continuous(
        'cauchy', cauchy(loc=location, scale=scale),
        rf'Cauchy ($x_0$ = {fmt(location)}, $\gamma$ = {fmt(scale)})')


################################################################################
def chisq_distribution(df: float, ncp: float | None = None) -> Distribution:
    ''' The chi-squared distribution, noncentral if ncp is given

    Parameters:
        df:  the degrees of freedom
        ncp: the noncentrality parameter, or None for the central form
    Returns:
        the specification for Chi-Squared(df[, ncp]) (Distribution)
    '''
    from scipy.stats import chi2, ncx2
    title = (f'Chi-Squared (n = {fmt(df)}'
             + ('' if ncp is None else rf', $\lambda$ = {fmt(ncp)}') + ')')
    return _continuous('chi-squared',
                       chi2(df) if ncp is None else ncx2(df, ncp), title)


################################################################################
def exp_distribution(rate: float) -> Distribution:
    ''' The exponential distribution, via scipy.stats

    Parameters:
        rate: the rate, lambda
    Returns:
        the specification for Exponential(rate) (Distribution)
    '''
    from scipy.stats import expon
    return _continuous('exponential', expon(scale=1 / rate),
                       rf'Exponential ($\lambda$ = {fmt(rate)})')


################################################################################
def f_distribution(df1:  float,
                   df2:  float,
                   ncp:  float | None = None
                  ) -> Distribution:
    ''' The F distribution, noncentral if ncp is given

    Parameters:
        df1: the numerator degrees of freedom
        df2: the denominator degrees of freedom
        ncp: the noncentrality parameter, or None for the central form
    Returns:
        the specification for F(df1, df2[, ncp]) (Distribution)
    '''
    from scipy.stats import f, ncf
    title = (rf'F ($n_1$ = {fmt(df1)}, $n_2$ = {fmt(df2)}'
             + ('' if ncp is None else rf', $\lambda$ = {fmt(ncp)}') + ')')
    return _continuous('F', f(df1, df2) if ncp is None
                       else ncf(df1, df2, ncp), title)


################################################################################
def gamma_distribution(shape: float,
                       scale: float,
                       rate:  float | None = None
                      ) -> Distribution:
    ''' The gamma distribution, via scipy.stats

    The title uses k and theta for a scale parameterization (rate is None)
    and alpha and beta for a rate one. (R's title shows the scale as beta
    even then.)

    Parameters:
        shape: the shape, k or alpha
        scale: the scale, theta
        rate:  the rate, beta, if the user specified it
    Returns:
        the specification for Gamma(shape, scale) (Distribution)
    '''
    from scipy.stats import gamma
    title = (rf'Gamma (k = {fmt(shape)}, $\theta$ = {fmt(scale)})'
             if rate is None else
             rf'Gamma ($\alpha$ = {fmt(shape)}, $\beta$ = {fmt(rate)})')
    return _continuous('gamma', gamma(shape, scale=scale), title)


################################################################################
def lnorm_distribution(meanlog: float, sdlog: float) -> Distribution:
    ''' The lognormal distribution, via scipy.stats

    Parameters:
        meanlog: the mean of the logarithm
        sdlog:   the standard deviation of the logarithm
    Returns:
        the specification for Lognormal(meanlog, sdlog) (Distribution)
    '''
    import math

    from scipy.stats import lognorm
    return _continuous(
        'lognormal', lognorm(sdlog, scale=math.exp(meanlog)),
        rf'Lognormal ($\mu$ = {fmt(meanlog)}, $\sigma$ = {fmt(sdlog)})')


################################################################################
def logis_distribution(location: float, scale: float) -> Distribution:
    ''' The logistic distribution, via scipy.stats

    Parameters:
        location: the location, mu
        scale:    the scale, s
    Returns:
        the specification for Logistic(location, scale) (Distribution)
    '''
    from scipy.stats import logistic
    return _continuous(
        'logistic', logistic(loc=location, scale=scale),
        rf'Logistic ($\mu$ = {fmt(location)}, s = {fmt(scale)})')


################################################################################
def t_distribution(df: float, ncp: float | None = None) -> Distribution:
    ''' Student's t distribution, noncentral if ncp is given

    Parameters:
        df:  the degrees of freedom
        ncp: the noncentrality parameter, or None for the central form
    Returns:
        the specification for t(df[, ncp]) (Distribution)
    '''
    import math

    import numpy as np
    from scipy.stats import nct, t
    title = (rf"Student's t ($\nu$ = {fmt(df)}"
             + ('' if ncp is None else rf', $\mu$ = {fmt(ncp)}') + ')')
    if ncp is not None:
        return _continuous('t', nct(df, ncp), title)
    frozen = t(df)
    # far in the tails scipy's quantile can fail (+inf for df = 5 at 1e-300,
    # a false plateau of -4.7e153 for df = 0.5 at 1e-100); there
    # F(t) = K |t|^-df / df to double precision (the next term is relative
    # 1/t^2), so |t| = (K / (df p))^(1 / df), which gives R's qt (to its own
    # accuracy). It replaces scipy's value only where that does not give p
    # back, and only where |t| > 1e8
    log_k = (math.lgamma((df + 1) / 2) - math.lgamma(df / 2)
             - 0.5 * math.log(df * math.pi) + (df + 1) / 2 * math.log(df))

    def ppf(q: Any) -> Any:
        ''' Quantile function, with the tail expansion where scipy fails

        Parameters:
            q: probabilities in [0, 1]
        Returns:
            the quantiles (array)
        '''
        q = np.asarray(q, float)
        x = np.asarray(frozen.ppf(q), float)
        tail = np.minimum(q, 1 - q)
        with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
            back = np.where(q < 0.5, frozen.cdf(x), frozen.sf(x))
            wrong = ~np.isfinite(x) | (np.abs(back - tail) > 1e-6 * tail)
            log_t = (log_k - math.log(df) - np.log(tail)) / df
            size = np.exp(log_t)                   # inf where it overflows
        use = wrong & (tail > 0) & (log_t > math.log(1e8))
        return np.where(use, np.where(q < 0.5, -size, size), x)

    return Distribution('t', 'continuous', frozen.pdf, frozen.cdf, ppf, title)


################################################################################
def unif_distribution(min: float, max: float) -> Distribution:
    ''' The uniform distribution, via scipy.stats

    Parameters:
        min: the lower limit
        max: the upper limit
    Returns:
        the specification for Uniform(min, max) (Distribution)
    '''
    from scipy.stats import uniform
    return _continuous('uniform', uniform(loc=min, scale=max - min),
                       f'Uniform (a = {fmt(min)}, b = {fmt(max)})')


################################################################################
def weibull_distribution(shape: float, scale: float) -> Distribution:
    ''' The Weibull distribution, via scipy.stats

    Parameters:
        shape: the shape, k
        scale: the scale, lambda
    Returns:
        the specification for Weibull(shape, scale) (Distribution)
    '''
    from scipy.stats import weibull_min
    return _continuous(
        'weibull', weibull_min(shape, scale=scale),
        rf'Weibull (k = {fmt(shape)}, $\lambda$ = {fmt(scale)})')


################################################################################
def _discrete(name:      str,
              frozen:    Any,
              title:     str,
              geom_prob: float | None = None
             ) -> Distribution:
    ''' A discrete distribution on 0, 1, 2, ... from a frozen scipy.stats one

    The quantile function is R's (r_discrete_ppf, or qgeom's closed form for
    the geometric): R's at 0 is the smallest value, 0, and R's fuzz makes a
    u at a jump F(k) give k, where scipy's ppf can give k + 1.

    Parameters:
        name:      the distribution's name, e.g., 'poisson'
        frozen:    the frozen scipy.stats distribution
        title:     plot title; mathtext is allowed
        geom_prob: for the geometric, its probability (R's qgeom is used)
    Returns:
        the specification (Distribution)
    '''
    from pysimed.utils._rcompat import r_discrete_ppf, r_geom_ppf

    def ppf(q: Any) -> Any:
        ''' Quantile function with R's value at 0

        Parameters:
            q: probabilities in [0, 1]
        Returns:
            the smallest x with F(x) >= q (as R finds it), and 0 where q
            is 0 (array)
        '''
        if geom_prob is not None:
            return r_geom_ppf(q, geom_prob)
        return r_discrete_ppf(frozen, q)

    return Distribution(name, 'discrete', frozen.pmf, frozen.cdf, ppf, title)


################################################################################
def binom_distribution(size: int, prob: float) -> Distribution:
    ''' The binomial distribution, via scipy.stats

    Parameters:
        size: the number of trials
        prob: the probability of success on each trial
    Returns:
        the specification for Binomial(size, prob) (Distribution)
    '''
    from scipy.stats import binom
    return _discrete('binomial', binom(n=size, p=prob),
                     f'Binomial (n = {fmt(size)}, p = {fmt(prob)})')


################################################################################
def geom_distribution(prob: float) -> Distribution:
    ''' The geometric distribution (failures before the first success, so
    starting at 0 as in R; scipy's geom starts at 1, so this is a negative
    binomial with size 1)

    Parameters:
        prob: the probability of success on each trial
    Returns:
        the specification for Geometric(prob) (Distribution)
    '''
    from scipy.stats import nbinom
    return _discrete('geometric', nbinom(1, prob),
                     f'Geometric (p = {fmt(prob)})', geom_prob=prob)


################################################################################
def nbinom_distribution(size: float,
                        prob: float | None = None,
                        mu:   float | None = None
                       ) -> Distribution:
    ''' The negative binomial distribution (failures before size successes)

    With mu the success probability is size / (size + mu), as in R.

    Parameters:
        size: the target number of successes (need not be an integer)
        prob: the probability of success on each trial, or None
        mu:   the mean, in place of prob, or None
    Returns:
        the specification for NegativeBinomial(size, prob or mu) (Distribution)
    '''
    from scipy.stats import nbinom
    if mu is None:
        assert prob is not None
        return _discrete(
            'negative binomial', nbinom(size, prob),
            f'Negative Binomial (n = {fmt(size)}, p = {fmt(prob)})')
    return _discrete(
        'negative binomial', nbinom(size, size / (size + mu)),
        rf'Negative Binomial (n = {fmt(size)}, $\mu$ = {fmt(mu)})')


################################################################################
def pois_distribution(lam: float) -> Distribution:
    ''' The Poisson distribution, via scipy.stats

    Parameters:
        lam: the rate (mean), lambda
    Returns:
        the specification for Poisson(lam) (Distribution)
    '''
    from scipy.stats import poisson
    return _discrete('poisson', poisson(lam),
                     rf'Poisson ($\lambda$ = {fmt(lam)})')
