''' i* functions: inversion visualizations for discrete distributions'''
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pysimed.utils._error_checks import check_quants, check_u, validate
from pysimed.variates._distributions import (Distribution, binom_distribution,
                                             geom_distribution,
                                             nbinom_distribution,
                                             pois_distribution)
from pysimed.variates._docs import inversion_docs
from pysimed.variates._inversion import (DRAW, InversionResult, need,
                                         resolve_u, run_inversion)


################################################################################
@inversion_docs('pmf', 'ibinom', 'size=7, prob=0.4', '10, 0.3')
def ibinom(u:                 float | Sequence[float] | None | Any = DRAW,
           size:              int | None = None,
           prob:              float | None = None,
           minPlotQuantile:   float = 0,
           maxPlotQuantile:   float = 1,
           plot:              bool = True,
           showCDF:           bool = True,
           showPMF:           bool = True,
           showECDF:          bool = True,
           show:              int | Sequence[int] | None = None,
           maxInvPlotted:     int = 50,
           plotDelay:         float = 0,
           sampleColor:       str = 'red3',
           populationColor:   str = 'grey',
           showTitle:         bool = True,
           axes:              Sequence[Any] | None = None
          ) -> InversionResult:
    ''' Visualize random variate generation for the binomial distribution

    Generates binomial variates by inversion. Optionally graphs the
    population cdf with the transformation of each u into a variate, the
    population pmf with the relative frequencies of the variates, and the
    empirical cdf against the population cdf. The variates are synchronized
    and monotone in u.

    Parameters:
        {shared}
        size:            number of trials, a positive integer
        prob:            probability of success on each trial, in [0, 1]
    Returns:
        the binomial variates, with attributes fig, ax_cdf, ax_pdf (the pmf
        plot) and ax_ecdf for drawing on the plots afterward (InversionResult,
        a list)
    Examples:
        {examples}
    '''
    u = check_u(resolve_u(u))
    for name, value in (('size', size), ('prob', prob)):
        if value is None:
            raise TypeError(f"ibinom() missing required argument: '{name}'")
    size = validate(size, 'size', type_=int, min_exclusive=0)
    prob = validate(prob, 'prob', type_=float, min_=0, max_=1)
    check_quants(minPlotQuantile, maxPlotQuantile, 'minPlotQuantile',
                 'maxPlotQuantile', min_=0, max_=1)
    return run_inversion(
        binom_distribution(size, prob), u,
        min_plot_quantile=minPlotQuantile,
        max_plot_quantile=maxPlotQuantile, plot=plot, show_cdf=showCDF,
        show_pdf=showPMF, show_ecdf=showECDF, show=show,
        max_inv_plotted=maxInvPlotted, plot_delay=plotDelay,
        sample_color=sampleColor, population_color=populationColor,
        show_title=showTitle, axes=axes)


################################################################################
def _run(dist:            Distribution,
         u:               Any,
         minPlotQuantile: float,
         maxPlotQuantile: float,
         plot:            bool,
         showCDF:         bool,
         showPMF:         bool,
         showECDF:        bool,
         show:            int | Sequence[int] | None,
         maxInvPlotted:   int,
         plotDelay:       float,
         sampleColor:     str,
         populationColor: str,
         showTitle:       bool,
         axes:            Sequence[Any] | None
        ) -> InversionResult:
    ''' Run the inversion for a discrete distribution (what igeom, inbinom
    and ipois do once their own arguments are checked)

    Parameters:
        dist:  the distribution
        u:     the validated u values, or None for the population plots
        (the rest are the i* functions' shared arguments)
    Returns:
        the variates, with the plot handles (InversionResult)
    '''
    return run_inversion(
        dist, u, min_plot_quantile=minPlotQuantile,
        max_plot_quantile=maxPlotQuantile, plot=plot, show_cdf=showCDF,
        show_pdf=showPMF, show_ecdf=showECDF, show=show,
        max_inv_plotted=maxInvPlotted, plot_delay=plotDelay,
        sample_color=sampleColor, population_color=populationColor,
        show_title=showTitle, axes=axes)


################################################################################
@inversion_docs('pmf', 'igeom', 'prob=0.25', '0.4')
def igeom(u:               float | Sequence[float] | None | Any = DRAW,
          prob:            float | None = None,
          minPlotQuantile: float = 0,
          maxPlotQuantile: float = 0.95,
          plot:            bool = True,
          showCDF:         bool = True,
          showPMF:         bool = True,
          showECDF:        bool = True,
          show:            int | Sequence[int] | None = None,
          maxInvPlotted:   int = 50,
          plotDelay:       float = 0,
          sampleColor:     str = 'red3',
          populationColor: str = 'grey',
          showTitle:       bool = True,
          axes:            Sequence[Any] | None = None
         ) -> InversionResult:
    ''' Visualize random variate generation for the geometric distribution

    Generates geometric variates (the number of failures before the first
    success) by inversion. Optionally graphs the population cdf with the
    transformation of each u into a variate, the population pmf with the
    relative frequencies of the variates, and the empirical cdf against the
    population cdf. The variates are synchronized and monotone in u.

    Parameters:
        {shared}
        prob:            probability of success on each trial, in (0, 1)
    Returns:
        the geometric variates, with attributes fig, ax_cdf, ax_pdf (the pmf
        plot) and ax_ecdf for drawing on the plots afterward (InversionResult,
        a list)
    Examples:
        {examples}
    '''
    u = check_u(resolve_u(u))
    need('igeom', prob=prob)
    prob = validate(prob, 'prob', type_=float, min_exclusive=0,
                    max_exclusive=1)
    check_quants(minPlotQuantile, maxPlotQuantile, 'minPlotQuantile',
                 'maxPlotQuantile', min_=0, max_=None, max_exclusive=1)
    return _run(geom_distribution(prob), u, minPlotQuantile, maxPlotQuantile,
                plot, showCDF, showPMF, showECDF, show, maxInvPlotted,
                plotDelay, sampleColor, populationColor, showTitle, axes)


################################################################################
@inversion_docs('pmf', 'inbinom', 'size=10, mu=10', '10, 0.25')
def inbinom(u:               float | Sequence[float] | None | Any = DRAW,
            size:            float | None = None,
            prob:            float | None = None,
            mu:              float | None = None,
            minPlotQuantile: float = 0,
            maxPlotQuantile: float = 0.95,
            plot:            bool = True,
            showCDF:         bool = True,
            showPMF:         bool = True,
            showECDF:        bool = True,
            show:            int | Sequence[int] | None = None,
            maxInvPlotted:   int = 50,
            plotDelay:       float = 0,
            sampleColor:     str = 'red3',
            populationColor: str = 'grey',
            showTitle:       bool = True,
            axes:            Sequence[Any] | None = None
           ) -> InversionResult:
    ''' Visualize random variate generation for the negative binomial
    distribution

    Generates negative binomial variates (the number of failures before a
    target number of successes) by inversion. Optionally graphs the
    population cdf with the transformation of each u into a variate, the
    population pmf with the relative frequencies of the variates, and the
    empirical cdf against the population cdf. The variates are synchronized
    and monotone in u.

    Parameters:
        {shared}
        size:            target number of successes, or the dispersion
                         parameter; positive, need not be an integer
        prob:            probability of success on each trial, in (0, 1)
        mu:              the mean, an alternative to prob; positive
    Returns:
        the negative binomial variates, with attributes fig, ax_cdf, ax_pdf
        (the pmf plot) and ax_ecdf for drawing on the plots afterward
        (InversionResult, a list)
    Examples:
        {examples}
    '''
    u = check_u(resolve_u(u))
    need('inbinom', size=size)
    size = validate(size, 'size', type_=float, min_exclusive=0)
    if prob is not None and mu is not None:
        raise ValueError("only one of 'prob' and 'mu' is allowed")
    if prob is None and mu is None:
        raise ValueError("one of 'prob' and 'mu' is required")
    if prob is not None:
        prob = validate(prob, 'prob', type_=float, min_exclusive=0,
                        max_exclusive=1)
    if mu is not None:
        mu = validate(mu, 'mu', type_=float, min_exclusive=0)
    check_quants(minPlotQuantile, maxPlotQuantile, 'minPlotQuantile',
                 'maxPlotQuantile', min_=0, max_=None, max_exclusive=1)
    return _run(nbinom_distribution(size, prob, mu), u, minPlotQuantile,
                maxPlotQuantile, plot, showCDF, showPMF, showECDF, show,
                maxInvPlotted, plotDelay, sampleColor, populationColor,
                showTitle, axes)


################################################################################
@inversion_docs('pmf', 'ipois', 'lambda_=5', '3')
def ipois(u:               float | Sequence[float] | None | Any = DRAW,
          lambda_:         float | None = None,
          minPlotQuantile: float = 0,
          maxPlotQuantile: float = 0.95,
          plot:            bool = True,
          showCDF:         bool = True,
          showPMF:         bool = True,
          showECDF:        bool = True,
          show:            int | Sequence[int] | None = None,
          maxInvPlotted:   int = 50,
          plotDelay:       float = 0,
          sampleColor:     str = 'red3',
          populationColor: str = 'grey',
          showTitle:       bool = True,
          axes:            Sequence[Any] | None = None
         ) -> InversionResult:
    ''' Visualize random variate generation for the Poisson distribution

    Generates Poisson variates by inversion. Optionally graphs the
    population cdf with the transformation of each u into a variate, the
    population pmf with the relative frequencies of the variates, and the
    empirical cdf against the population cdf. The variates are synchronized
    and monotone in u.

    Parameters:
        {shared}
        lambda_:         rate (the mean), positive; R's `lambda`, which is a
                         Python keyword
    Returns:
        the Poisson variates, with attributes fig, ax_cdf, ax_pdf (the pmf
        plot) and ax_ecdf for drawing on the plots afterward (InversionResult,
        a list)
    Examples:
        {examples}
    '''
    u = check_u(resolve_u(u))
    need('ipois', lambda_=lambda_)
    lam = validate(lambda_, 'lambda_', type_=float, min_exclusive=0)
    check_quants(minPlotQuantile, maxPlotQuantile, 'minPlotQuantile',
                 'maxPlotQuantile', min_=0, max_=None, max_exclusive=1)
    return _run(pois_distribution(lam), u, minPlotQuantile, maxPlotQuantile,
                plot, showCDF, showPMF, showECDF, show, maxInvPlotted,
                plotDelay, sampleColor, populationColor, showTitle, axes)
