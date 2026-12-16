''' i* functions: inversion visualizations for continuous distributions'''
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pysimed.utils._error_checks import check_quants, check_u, validate
from pysimed.variates import _distributions as dists
from pysimed.variates._distributions import Distribution
from pysimed.variates._docs import inversion_docs
from pysimed.variates._inversion import (DRAW, InversionResult, need,
                                         resolve_u, run_inversion)


################################################################################
def _run(dist:            Distribution,
         u:               Any,
         minPlotQuantile: float,
         maxPlotQuantile: float,
         plot:            bool,
         showCDF:         bool,
         showPDF:         bool,
         showECDF:        bool,
         show:            int | Sequence[int] | None,
         maxInvPlotted:   int,
         plotDelay:       float,
         sampleColor:     str,
         populationColor: str,
         showTitle:       bool,
         axes:            Sequence[Any] | None
        ) -> InversionResult:
    ''' Run the inversion for a continuous distribution (what every i*
    function below does once its own arguments are checked)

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
        show_pdf=showPDF, show_ecdf=showECDF, show=show,
        max_inv_plotted=maxInvPlotted, plot_delay=plotDelay,
        sample_color=sampleColor, population_color=populationColor,
        show_title=showTitle, axes=axes)

################################################################################
@inversion_docs('pdf', 'ibeta', 'shape1=3, shape2=1, ncp=2', '3, 1')
def ibeta(u:               float | Sequence[float] | None | Any = DRAW,
          shape1:          float | None = None,
          shape2:          float | None = None,
          ncp:             float | None = None,
          minPlotQuantile: float = 0.01,
          maxPlotQuantile: float = 0.95,
          plot:            bool = True,
          showCDF:         bool = True,
          showPDF:         bool = True,
          showECDF:        bool = True,
          show:            int | Sequence[int] | None = None,
          maxInvPlotted:   int = 50,
          plotDelay:       float = 0,
          sampleColor:     str = 'red3',
          populationColor: str = 'grey',
          showTitle:       bool = True,
          axes:            Sequence[Any] | None = None
         ) -> InversionResult:
    ''' Visualize random variate generation for the beta distribution

    Generates beta variates by inversion. Optionally graphs the
    population cdf with the transformation of each u into a variate, the
    population pdf with a histogram of the variates, and the empirical cdf
    against the population cdf. The variates are synchronized and
    monotone in u.

    Parameters:
        {shared}
        shape1:          first shape parameter (alpha), positive
        shape2:          second shape parameter (beta), positive
        ncp:             non-centrality parameter, non-negative; omit for the
                         central beta
    Returns:
        the beta variates, with attributes fig, ax_cdf, ax_pdf and
        ax_ecdf for drawing on the plots afterward (InversionResult, a
        list)
    Examples:
        {examples}
    '''
    u = check_u(resolve_u(u))
    need('ibeta', shape1=shape1, shape2=shape2)
    shape1 = validate(shape1, 'shape1', type_=float, min_exclusive=0)
    shape2 = validate(shape2, 'shape2', type_=float, min_exclusive=0)
    if ncp is not None:
        ncp = validate(ncp, 'ncp', type_=float, min_=0)
    check_quants(minPlotQuantile, maxPlotQuantile, 'minPlotQuantile',
                 'maxPlotQuantile', min_=0, max_=1)
    dist = dists.beta_distribution(shape1, shape2, ncp)
    return _run(dist, u, minPlotQuantile, maxPlotQuantile, plot, showCDF,
                showPDF, showECDF, show, maxInvPlotted, plotDelay,
                sampleColor, populationColor, showTitle, axes)


################################################################################
@inversion_docs('pdf', 'icauchy', 'location=3, scale=1', '0, 3')
def icauchy(u:               float | Sequence[float] | None | Any = DRAW,
            location:        float = 0,
            scale:           float = 1,
            minPlotQuantile: float = 0.05,
            maxPlotQuantile: float = 0.95,
            plot:            bool = True,
            showCDF:         bool = True,
            showPDF:         bool = True,
            showECDF:        bool = True,
            show:            int | Sequence[int] | None = None,
            maxInvPlotted:   int = 50,
            plotDelay:       float = 0,
            sampleColor:     str = 'red3',
            populationColor: str = 'grey',
            showTitle:       bool = True,
            axes:            Sequence[Any] | None = None
           ) -> InversionResult:
    ''' Visualize random variate generation for the Cauchy distribution

    Generates Cauchy variates by inversion. Optionally graphs the
    population cdf with the transformation of each u into a variate, the
    population pdf with a histogram of the variates, and the empirical cdf
    against the population cdf. The variates are synchronized and
    monotone in u.

    Parameters:
        {shared}
        location:        location parameter (x0)
        scale:           scale parameter (gamma), positive
    Returns:
        the Cauchy variates, with attributes fig, ax_cdf, ax_pdf and
        ax_ecdf for drawing on the plots afterward (InversionResult, a
        list)
    Examples:
        {examples}
    '''
    u = check_u(resolve_u(u))
    location = validate(location, 'location', type_=float)
    scale = validate(scale, 'scale', type_=float, min_exclusive=0)
    check_quants(minPlotQuantile, maxPlotQuantile, 'minPlotQuantile',
                 'maxPlotQuantile', min_=None, max_=None,
                 min_exclusive=0, max_exclusive=1)
    dist = dists.cauchy_distribution(location, scale)
    return _run(dist, u, minPlotQuantile, maxPlotQuantile, plot, showCDF,
                showPDF, showECDF, show, maxInvPlotted, plotDelay,
                sampleColor, populationColor, showTitle, axes)


################################################################################
@inversion_docs('pdf', 'ichisq', 'df=3, ncp=2', '3')
def ichisq(u:               float | Sequence[float] | None | Any = DRAW,
           df:              float | None = None,
           ncp:             float | None = None,
           minPlotQuantile: float = 0.01,
           maxPlotQuantile: float = 0.99,
           plot:            bool = True,
           showCDF:         bool = True,
           showPDF:         bool = True,
           showECDF:        bool = True,
           show:            int | Sequence[int] | None = None,
           maxInvPlotted:   int = 50,
           plotDelay:       float = 0,
           sampleColor:     str = 'red3',
           populationColor: str = 'grey',
           showTitle:       bool = True,
           axes:            Sequence[Any] | None = None
          ) -> InversionResult:
    ''' Visualize random variate generation for the chi-squared distribution

    Generates chi-squared variates by inversion. Optionally graphs the
    population cdf with the transformation of each u into a variate, the
    population pdf with a histogram of the variates, and the empirical cdf
    against the population cdf. The variates are synchronized and
    monotone in u.

    Parameters:
        {shared}
        df:              degrees of freedom, positive (need not be an integer)
        ncp:             non-centrality parameter, non-negative; omit for the
                         central chi-squared
    Returns:
        the chi-squared variates, with attributes fig, ax_cdf, ax_pdf and
        ax_ecdf for drawing on the plots afterward (InversionResult, a
        list)
    Examples:
        {examples}
    '''
    u = check_u(resolve_u(u))
    need('ichisq', df=df)
    df = validate(df, 'df', type_=float, min_exclusive=0)
    if ncp is not None:
        ncp = validate(ncp, 'ncp', type_=float, min_=0)
    check_quants(minPlotQuantile, maxPlotQuantile, 'minPlotQuantile',
                 'maxPlotQuantile', min_=None, max_=None,
                 min_exclusive=0, max_exclusive=1)
    dist = dists.chisq_distribution(df, ncp)
    return _run(dist, u, minPlotQuantile, maxPlotQuantile, plot, showCDF,
                showPDF, showECDF, show, maxInvPlotted, plotDelay,
                sampleColor, populationColor, showTitle, axes)


################################################################################
@inversion_docs('pdf', 'iexp', 'rate=3', '2')
def iexp(u:               float | Sequence[float] | None | Any = DRAW,
         rate:            float = 1,
         minPlotQuantile: float = 0,
         maxPlotQuantile: float = 0.99,
         plot:            bool = True,
         showCDF:         bool = True,
         showPDF:         bool = True,
         showECDF:        bool = True,
         show:            int | Sequence[int] | None = None,
         maxInvPlotted:   int = 50,
         plotDelay:       float = 0,
         sampleColor:     str = 'red3',
         populationColor: str = 'grey',
         showTitle:       bool = True,
         axes:            Sequence[Any] | None = None
        ) -> InversionResult:
    ''' Visualize random variate generation for the exponential distribution

    Generates exponential variates by inversion. Optionally graphs the
    population cdf with the transformation of each u into a variate, the
    population pdf with a histogram of the variates, and the empirical cdf
    against the population cdf. The variates are synchronized and
    monotone in u.

    Parameters:
        {shared}
        rate:            rate of the distribution (lambda), positive
    Returns:
        the exponential variates, with attributes fig, ax_cdf, ax_pdf and
        ax_ecdf for drawing on the plots afterward (InversionResult, a
        list)
    Examples:
        {examples}
        >>> # draw on the plots afterward: mark the Kolmogorov-Smirnov
        >>> # statistic D, the biggest vertical gap between the ecdf and the
        >>> # cdf, with segments of that height where it occurs (after R's
        >>> # ks.test example, which used a fixed range of x for its own
        >>> # random numbers)
        >>> import numpy as np
        >>> from scipy.stats import kstest, expon
        >>> set_seed(54321)
        >>> vals = iexp(vunif(10), 2, showECDF=True)
        >>> ks = kstest(vals, expon(scale=1 / 2).cdf)
        >>> D = ks.statistic_sign * ks.statistic    # + if the ecdf is above
        >>> x = ks.statistic_location + np.arange(-0.2, 0.205, 0.05)
        >>> y = expon(scale=1 / 2).cdf(x)
        >>> _ = vals.ax_ecdf.vlines(x, y, y + D, color='darkgreen',
        ...                         linewidth=2, clip_on=False, zorder=10)
    '''
    u = check_u(resolve_u(u))
    rate = validate(rate, 'rate', type_=float, min_exclusive=0)
    check_quants(minPlotQuantile, maxPlotQuantile, 'minPlotQuantile',
                 'maxPlotQuantile', min_=0, max_=None, max_exclusive=1)
    dist = dists.exp_distribution(rate)
    return _run(dist, u, minPlotQuantile, maxPlotQuantile, plot, showCDF,
                showPDF, showECDF, show, maxInvPlotted, plotDelay,
                sampleColor, populationColor, showTitle, axes)


################################################################################
@inversion_docs('pdf', 'ifd', 'df1=1, df2=2, ncp=10', '5, 5')
def ifd(u:               float | Sequence[float] | None | Any = DRAW,
        df1:             float | None = None,
        df2:             float | None = None,
        ncp:             float | None = None,
        minPlotQuantile: float = 0.01,
        maxPlotQuantile: float = 0.99,
        plot:            bool = True,
        showCDF:         bool = True,
        showPDF:         bool = True,
        showECDF:        bool = True,
        show:            int | Sequence[int] | None = None,
        maxInvPlotted:   int = 50,
        plotDelay:       float = 0,
        sampleColor:     str = 'red3',
        populationColor: str = 'grey',
        showTitle:       bool = True,
        axes:            Sequence[Any] | None = None
       ) -> InversionResult:
    ''' Visualize random variate generation for the F distribution

    Generates F variates by inversion. Optionally graphs the
    population cdf with the transformation of each u into a variate, the
    population pdf with a histogram of the variates, and the empirical cdf
    against the population cdf. The variates are synchronized and
    monotone in u.

    Parameters:
        {shared}
        df1:             numerator degrees of freedom, positive
        df2:             denominator degrees of freedom, positive
        ncp:             non-centrality parameter, non-negative; omit for the
                         central F
    Returns:
        the F variates, with attributes fig, ax_cdf, ax_pdf and
        ax_ecdf for drawing on the plots afterward (InversionResult, a
        list)
    Examples:
        {examples}
    '''
    u = check_u(resolve_u(u))
    need('ifd', df1=df1, df2=df2)
    df1 = validate(df1, 'df1', type_=float, min_exclusive=0)
    df2 = validate(df2, 'df2', type_=float, min_exclusive=0)
    if ncp is not None:
        ncp = validate(ncp, 'ncp', type_=float, min_=0)
    check_quants(minPlotQuantile, maxPlotQuantile, 'minPlotQuantile',
                 'maxPlotQuantile', min_=None, max_=None,
                 min_exclusive=0, max_exclusive=1)
    dist = dists.f_distribution(df1, df2, ncp)
    return _run(dist, u, minPlotQuantile, maxPlotQuantile, plot, showCDF,
                showPDF, showECDF, show, maxInvPlotted, plotDelay,
                sampleColor, populationColor, showTitle, axes)


################################################################################
@inversion_docs('pdf', 'igamma', 'shape=5, scale=3', '3, 2')
def igamma(u:               float | Sequence[float] | None | Any = DRAW,
           shape:           float | None = None,
           rate:            float | None = None,
           scale:           float | None = None,
           minPlotQuantile: float = 0,
           maxPlotQuantile: float = 0.95,
           plot:            bool = True,
           showCDF:         bool = True,
           showPDF:         bool = True,
           showECDF:        bool = True,
           show:            int | Sequence[int] | None = None,
           maxInvPlotted:   int = 50,
           plotDelay:       float = 0,
           sampleColor:     str = 'red3',
           populationColor: str = 'grey',
           showTitle:       bool = True,
           axes:            Sequence[Any] | None = None
          ) -> InversionResult:
    ''' Visualize random variate generation for the gamma distribution

    Generates gamma variates by inversion. Optionally graphs the
    population cdf with the transformation of each u into a variate, the
    population pdf with a histogram of the variates, and the empirical cdf
    against the population cdf. The variates are synchronized and
    monotone in u.

    Parameters:
        {shared}
        shape:           shape parameter (k or alpha), positive
        rate:            rate parameter (beta), positive; an alternative to
                         scale
        scale:           scale parameter (theta), positive; the default is 1
                         (or 1 / rate)
    Returns:
        the gamma variates, with attributes fig, ax_cdf, ax_pdf and
        ax_ecdf for drawing on the plots afterward (InversionResult, a
        list)
    Examples:
        {examples}
        >>> # draw on the plots afterward: mark the Kolmogorov-Smirnov
        >>> # statistic D, the biggest vertical gap between the ecdf and the
        >>> # cdf, with segments of that height where it occurs (after R's
        >>> # ks.test example, which used a fixed range of x for its own
        >>> # random numbers)
        >>> import numpy as np
        >>> from scipy.stats import kstest, gamma
        >>> set_seed(54321)
        >>> vals = igamma(vunif(10), 3, 2, showECDF=True)
        >>> ks = kstest(vals, gamma(3, scale=1 / 2).cdf)
        >>> D = ks.statistic_sign * ks.statistic    # + if the ecdf is above
        >>> x = ks.statistic_location + np.arange(-0.2, 0.205, 0.05)
        >>> y = gamma(3, scale=1 / 2).cdf(x)
        >>> _ = vals.ax_ecdf.vlines(x, y, y + D, color='darkgreen',
        ...                         linewidth=2, clip_on=False, zorder=10)
    '''
    u = check_u(resolve_u(u))
    need('igamma', shape=shape)
    shape = validate(shape, 'shape', type_=float, min_exclusive=0)
    if rate is not None:
        rate = validate(rate, 'rate', type_=float, min_exclusive=0)
    if scale is not None:
        scale = validate(scale, 'scale', type_=float, min_exclusive=0)
    if rate is not None and scale is not None and rate != 1 / scale:
        raise ValueError("specify 'rate' or 'scale' but not both")
    if scale is None:
        scale = 1.0 if rate is None else 1 / rate
    check_quants(minPlotQuantile, maxPlotQuantile, 'minPlotQuantile',
                 'maxPlotQuantile', min_=0, max_=None, max_exclusive=1)
    dist = dists.gamma_distribution(shape, scale, rate)
    return _run(dist, u, minPlotQuantile, maxPlotQuantile, plot, showCDF,
                showPDF, showECDF, show, maxInvPlotted, plotDelay,
                sampleColor, populationColor, showTitle, axes)


################################################################################
@inversion_docs('pdf', 'ilnorm', 'meanlog=5, sdlog=0.5', '8, 2')
def ilnorm(u:               float | Sequence[float] | None | Any = DRAW,
           meanlog:         float = 0,
           sdlog:           float = 1,
           minPlotQuantile: float = 0,
           maxPlotQuantile: float = 0.95,
           plot:            bool = True,
           showCDF:         bool = True,
           showPDF:         bool = True,
           showECDF:        bool = True,
           show:            int | Sequence[int] | None = None,
           maxInvPlotted:   int = 50,
           plotDelay:       float = 0,
           sampleColor:     str = 'red3',
           populationColor: str = 'grey',
           showTitle:       bool = True,
           axes:            Sequence[Any] | None = None
          ) -> InversionResult:
    ''' Visualize random variate generation for the lognormal distribution

    Generates lognormal variates by inversion. Optionally graphs the
    population cdf with the transformation of each u into a variate, the
    population pdf with a histogram of the variates, and the empirical cdf
    against the population cdf. The variates are synchronized and
    monotone in u.

    Parameters:
        {shared}
        meanlog:         mean of the distribution on the log scale
        sdlog:           standard deviation of the distribution on the log
                         scale, positive
    Returns:
        the lognormal variates, with attributes fig, ax_cdf, ax_pdf and
        ax_ecdf for drawing on the plots afterward (InversionResult, a
        list)
    Examples:
        {examples}
    '''
    u = check_u(resolve_u(u))
    meanlog = validate(meanlog, 'meanlog', type_=float)
    sdlog = validate(sdlog, 'sdlog', type_=float, min_exclusive=0)
    check_quants(minPlotQuantile, maxPlotQuantile, 'minPlotQuantile',
                 'maxPlotQuantile', min_=0, max_=None, max_exclusive=1)
    dist = dists.lnorm_distribution(meanlog, sdlog)
    return _run(dist, u, minPlotQuantile, maxPlotQuantile, plot, showCDF,
                showPDF, showECDF, show, maxInvPlotted, plotDelay,
                sampleColor, populationColor, showTitle, axes)


################################################################################
@inversion_docs('pdf', 'ilogis', 'location=5, scale=0.5', '5, 1.5')
def ilogis(u:               float | Sequence[float] | None | Any = DRAW,
           location:        float = 0,
           scale:           float = 1,
           minPlotQuantile: float = 0.01,
           maxPlotQuantile: float = 0.99,
           plot:            bool = True,
           showCDF:         bool = True,
           showPDF:         bool = True,
           showECDF:        bool = True,
           show:            int | Sequence[int] | None = None,
           maxInvPlotted:   int = 50,
           plotDelay:       float = 0,
           sampleColor:     str = 'red3',
           populationColor: str = 'grey',
           showTitle:       bool = True,
           axes:            Sequence[Any] | None = None
          ) -> InversionResult:
    ''' Visualize random variate generation for the logistic distribution

    Generates logistic variates by inversion. Optionally graphs the
    population cdf with the transformation of each u into a variate, the
    population pdf with a histogram of the variates, and the empirical cdf
    against the population cdf. The variates are synchronized and
    monotone in u.

    Parameters:
        {shared}
        location:        location parameter (mu)
        scale:           scale parameter (s), positive
    Returns:
        the logistic variates, with attributes fig, ax_cdf, ax_pdf and
        ax_ecdf for drawing on the plots afterward (InversionResult, a
        list)
    Examples:
        {examples}
    '''
    u = check_u(resolve_u(u))
    location = validate(location, 'location', type_=float)
    scale = validate(scale, 'scale', type_=float, min_exclusive=0)
    check_quants(minPlotQuantile, maxPlotQuantile, 'minPlotQuantile',
                 'maxPlotQuantile', min_=None, max_=None,
                 min_exclusive=0, max_exclusive=1)
    dist = dists.logis_distribution(location, scale)
    return _run(dist, u, minPlotQuantile, maxPlotQuantile, plot, showCDF,
                showPDF, showECDF, show, maxInvPlotted, plotDelay,
                sampleColor, populationColor, showTitle, axes)


################################################################################
@inversion_docs('pdf', 'inorm', 'mean=3, sd=1', '10, 2')
def inorm(u:               float | Sequence[float] | None | Any = DRAW,
          mean:            float = 0,
          sd:              float = 1,
          minPlotQuantile: float = 0.01,
          maxPlotQuantile: float = 0.99,
          plot:            bool = True,
          showCDF:         bool = True,
          showPDF:         bool = True,
          showECDF:        bool = True,
          show:            int | Sequence[int] | None = None,
          maxInvPlotted:   int = 50,
          plotDelay:       float = 0,
          sampleColor:     str = 'red3',
          populationColor: str = 'grey',
          showTitle:       bool = True,
          axes:            Sequence[Any] | None = None
         ) -> InversionResult:
    ''' Visualize random variate generation for the normal distribution

    Generates normal variates by inversion. Optionally graphs the
    population cdf with the transformation of each u into a variate, the
    population pdf with a histogram of the variates, and the empirical cdf
    against the population cdf. The variates are synchronized and
    monotone in u.

    Parameters:
        {shared}
        mean:            mean of the distribution
        sd:              standard deviation of the distribution, positive
    Returns:
        the normal variates, with attributes fig, ax_cdf, ax_pdf and
        ax_ecdf for drawing on the plots afterward (InversionResult, a
        list)
    Examples:
        {examples}
        >>> # draw on the plots afterward: mark the Kolmogorov-Smirnov
        >>> # statistic D, the biggest vertical gap between the ecdf and the
        >>> # cdf, with segments of that height where it occurs (after R's
        >>> # ks.test example, which used a fixed range of x for its own
        >>> # random numbers)
        >>> import numpy as np
        >>> from scipy.stats import kstest, norm
        >>> set_seed(54321)
        >>> vals = inorm(vunif(10), 10, 2, showECDF=True)
        >>> ks = kstest(vals, norm(10, 2).cdf)
        >>> D = ks.statistic_sign * ks.statistic    # + if the ecdf is above
        >>> x = ks.statistic_location + np.arange(-0.5, 0.51, 0.1)
        >>> y = norm(10, 2).cdf(x)
        >>> _ = vals.ax_ecdf.vlines(x, y, y + D, color='darkgreen',
        ...                         linewidth=2, clip_on=False, zorder=10)
    '''
    u = check_u(resolve_u(u))
    mean = validate(mean, 'mean', type_=float)
    sd = validate(sd, 'sd', type_=float, min_exclusive=0)
    check_quants(minPlotQuantile, maxPlotQuantile, 'minPlotQuantile',
                 'maxPlotQuantile', min_=None, max_=None,
                 min_exclusive=0, max_exclusive=1)
    dist = dists.norm_distribution(mean, sd)
    return _run(dist, u, minPlotQuantile, maxPlotQuantile, plot, showCDF,
                showPDF, showECDF, show, maxInvPlotted, plotDelay,
                sampleColor, populationColor, showTitle, axes)


################################################################################
@inversion_docs('pdf', 'it', 'df=5, ncp=10', '4')
def it(u:               float | Sequence[float] | None | Any = DRAW,
       df:              float | None = None,
       ncp:             float | None = None,
       minPlotQuantile: float = 0.01,
       maxPlotQuantile: float = 0.99,
       plot:            bool = True,
       showCDF:         bool = True,
       showPDF:         bool = True,
       showECDF:        bool = True,
       show:            int | Sequence[int] | None = None,
       maxInvPlotted:   int = 50,
       plotDelay:       float = 0,
       sampleColor:     str = 'red3',
       populationColor: str = 'grey',
       showTitle:       bool = True,
       axes:            Sequence[Any] | None = None
      ) -> InversionResult:
    ''' Visualize random variate generation for the Student's t distribution

    Generates Student's t variates by inversion. Optionally graphs the
    population cdf with the transformation of each u into a variate, the
    population pdf with a histogram of the variates, and the empirical cdf
    against the population cdf. The variates are synchronized and
    monotone in u.

    Parameters:
        {shared}
        df:              degrees of freedom, positive
        ncp:             non-centrality parameter (delta), between -37.62 and
                         37.62; omit for the central t
    Returns:
        the Student's t variates, with attributes fig, ax_cdf, ax_pdf and
        ax_ecdf for drawing on the plots afterward (InversionResult, a
        list)
    Examples:
        {examples}
    '''
    u = check_u(resolve_u(u))
    need('it', df=df)
    df = validate(df, 'df', type_=float, min_exclusive=0)
    if ncp is not None:
        ncp = validate(ncp, 'ncp', type_=float, min_=-37.62, max_=37.62)
    check_quants(minPlotQuantile, maxPlotQuantile, 'minPlotQuantile',
                 'maxPlotQuantile', min_=None, max_=None,
                 min_exclusive=0, max_exclusive=1)
    dist = dists.t_distribution(df, ncp)
    return _run(dist, u, minPlotQuantile, maxPlotQuantile, plot, showCDF,
                showPDF, showECDF, show, maxInvPlotted, plotDelay,
                sampleColor, populationColor, showTitle, axes)


################################################################################
@inversion_docs('pdf', 'iunif', 'min=-10, max=10', '0, 10')
def iunif(u:               float | Sequence[float] | None | Any = DRAW,
          min:             float = 0,
          max:             float = 1,
          minPlotQuantile: float = 0,
          maxPlotQuantile: float = 1,
          plot:            bool = True,
          showCDF:         bool = True,
          showPDF:         bool = True,
          showECDF:        bool = True,
          show:            int | Sequence[int] | None = None,
          maxInvPlotted:   int = 50,
          plotDelay:       float = 0,
          sampleColor:     str = 'red3',
          populationColor: str = 'grey',
          showTitle:       bool = True,
          axes:            Sequence[Any] | None = None
         ) -> InversionResult:
    ''' Visualize random variate generation for the uniform distribution

    Generates uniform variates by inversion. Optionally graphs the
    population cdf with the transformation of each u into a variate, the
    population pdf with a histogram of the variates, and the empirical cdf
    against the population cdf. The variates are synchronized and
    monotone in u.

    Parameters:
        {shared}
        min:             lower limit of the distribution
        max:             upper limit of the distribution
    Returns:
        the uniform variates, with attributes fig, ax_cdf, ax_pdf and
        ax_ecdf for drawing on the plots afterward (InversionResult, a
        list)
    Examples:
        {examples}
        >>> # draw on the plots afterward: mark the Kolmogorov-Smirnov
        >>> # statistic D, the biggest vertical gap between the ecdf and the
        >>> # cdf, with segments of that height where it occurs (after R's
        >>> # ks.test example, which used a fixed range of x for its own
        >>> # random numbers)
        >>> import numpy as np
        >>> from scipy.stats import kstest, uniform
        >>> set_seed(54321)
        >>> vals = iunif(vunif(10), 0, 10, showECDF=True)
        >>> ks = kstest(vals, uniform(0, 10).cdf)
        >>> D = ks.statistic_sign * ks.statistic    # + if the ecdf is above
        >>> x = ks.statistic_location + np.arange(-1.0, 1.01, 0.1)
        >>> y = uniform(0, 10).cdf(x)
        >>> _ = vals.ax_ecdf.vlines(x, y, y + D, color='darkgreen',
        ...                         linewidth=2, clip_on=False, zorder=10)
    '''
    u = check_u(resolve_u(u))
    min = validate(min, 'min', type_=float)
    max = validate(max, 'max', type_=float)
    if min >= max:
        raise ValueError("'min' and 'max' must each be numeric values such "
                         "that 'min' < 'max'")
    check_quants(minPlotQuantile, maxPlotQuantile, 'minPlotQuantile',
                 'maxPlotQuantile', min_=0, max_=1)
    dist = dists.unif_distribution(min, max)
    return _run(dist, u, minPlotQuantile, maxPlotQuantile, plot, showCDF,
                showPDF, showECDF, show, maxInvPlotted, plotDelay,
                sampleColor, populationColor, showTitle, axes)


################################################################################
@inversion_docs('pdf', 'iweibull', 'shape=2, scale=0.5', '1, 2')
def iweibull(u:               float | Sequence[float] | None | Any = DRAW,
             shape:           float | None = None,
             scale:           float = 1,
             minPlotQuantile: float = 0.01,
             maxPlotQuantile: float = 0.99,
             plot:            bool = True,
             showCDF:         bool = True,
             showPDF:         bool = True,
             showECDF:        bool = True,
             show:            int | Sequence[int] | None = None,
             maxInvPlotted:   int = 50,
             plotDelay:       float = 0,
             sampleColor:     str = 'red3',
             populationColor: str = 'grey',
             showTitle:       bool = True,
             axes:            Sequence[Any] | None = None
            ) -> InversionResult:
    ''' Visualize random variate generation for the Weibull distribution

    Generates Weibull variates by inversion. Optionally graphs the
    population cdf with the transformation of each u into a variate, the
    population pdf with a histogram of the variates, and the empirical cdf
    against the population cdf. The variates are synchronized and
    monotone in u.

    Parameters:
        {shared}
        shape:           shape parameter (k), positive
        scale:           scale parameter (lambda), positive
    Returns:
        the Weibull variates, with attributes fig, ax_cdf, ax_pdf and
        ax_ecdf for drawing on the plots afterward (InversionResult, a
        list)
    Examples:
        {examples}
    '''
    u = check_u(resolve_u(u))
    need('iweibull', shape=shape)
    shape = validate(shape, 'shape', type_=float, min_exclusive=0)
    scale = validate(scale, 'scale', type_=float, min_exclusive=0)
    check_quants(minPlotQuantile, maxPlotQuantile, 'minPlotQuantile',
                 'maxPlotQuantile', min_=None, max_=None,
                 min_exclusive=0, max_exclusive=1)
    dist = dists.weibull_distribution(shape, scale)
    return _run(dist, u, minPlotQuantile, maxPlotQuantile, plot, showCDF,
                showPDF, showECDF, show, maxInvPlotted, plotDelay,
                sampleColor, populationColor, showTitle, axes)
