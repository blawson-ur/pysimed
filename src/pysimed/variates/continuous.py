''' i* functions: inversion visualizations for continuous distributions'''
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pysimed.utils._error_checks import check_quants, check_u, validate
from pysimed.variates._distributions import norm_distribution
from pysimed.variates._docs import inversion_docs
from pysimed.variates._inversion import (DRAW, InversionResult, resolve_u,
                                         run_inversion)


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

    Generates normal variates by inversion. Optionally graphs the population
    cdf with the transformation of each u into a variate, the population
    pdf with a histogram of the variates, and the empirical cdf against the
    population cdf. The variates are synchronized and monotone in u.

    Parameters:
        {shared}
        mean:            mean of the distribution
        sd:              standard deviation of the distribution
    Returns:
        the normal variates, with attributes fig, ax_cdf, ax_pdf and ax_ecdf
        for drawing on the plots afterward (InversionResult, a list)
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
        >>> y = norm.cdf(x, 10, 2)
        >>> _ = vals.ax_ecdf.vlines(x, y, y + D, color='darkgreen',
        ...                         linewidth=2, clip_on=False)
    '''
    u = check_u(resolve_u(u))
    mean = validate(mean, 'mean', type_=float)
    sd = validate(sd, 'sd', type_=float, min_exclusive=0)
    check_quants(minPlotQuantile, maxPlotQuantile, 'minPlotQuantile',
                 'maxPlotQuantile', min_exclusive=0, max_exclusive=1)
    return run_inversion(
        norm_distribution(mean, sd), u,
        min_plot_quantile=minPlotQuantile,
        max_plot_quantile=maxPlotQuantile, plot=plot, show_cdf=showCDF,
        show_pdf=showPDF, show_ecdf=showECDF, show=show,
        max_inv_plotted=maxInvPlotted, plot_delay=plotDelay,
        sample_color=sampleColor, population_color=populationColor,
        show_title=showTitle, axes=axes)
