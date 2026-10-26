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


def fmt(value: float) -> str:
    ''' Format a parameter for a title, as R's round(x, 3) would print it

    Parameters:
        value: the parameter value
    Returns:
        the value rounded to 3 places without trailing zeros (str)
    '''
    return f'{round(float(value), 3):g}'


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
def binom_distribution(size: int, prob: float) -> Distribution:
    ''' The binomial distribution, via scipy.stats

    R's qbinom(0, ...) is 0, while scipy's ppf(0) is -1 (one below the
    support), so the quantile function is clamped there.

    Parameters:
        size: the number of trials
        prob: the probability of success on each trial
    Returns:
        the specification for Binomial(size, prob) (Distribution)
    '''
    import numpy as np
    from scipy.stats import binom
    frozen = binom(n=size, p=prob)

    def ppf(q: Any) -> Any:
        ''' Quantile function with R's value at 0

        Parameters:
            q: probabilities in [0, 1]
        Returns:
            the smallest x with F(x) >= q, and 0 where q is 0 (array)
        '''
        q = np.asarray(q, float)
        return np.where(q <= 0, 0.0, frozen.ppf(q))

    return Distribution(
        'binomial', 'discrete', frozen.pmf, frozen.cdf, ppf,
        f'Binomial (n = {fmt(size)}, p = {fmt(prob)})')
