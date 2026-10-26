''' i* functions: inversion visualizations for discrete distributions'''
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pysimed._validate import check_quants, check_real, check_u
from pysimed.variates._distributions import binom_distribution
from pysimed.variates._docs import inversion_docs
from pysimed.variates._inversion import (DRAW, InversionResult, resolve_u,
                                         run_inversion)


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
    check_real(size, 'size', minex=0)
    if size != int(size):
        raise ValueError(f"'size' must be positive integer value, "
                         f'not {size}')
    size = int(size)
    check_real(prob, 'prob', min=0, max=1)
    check_quants(minPlotQuantile, maxPlotQuantile, 'minPlotQuantile',
                 'maxPlotQuantile', min=0, max=1)
    return run_inversion(
        binom_distribution(size, prob), u,
        min_plot_quantile=minPlotQuantile,
        max_plot_quantile=maxPlotQuantile, plot=plot, show_cdf=showCDF,
        show_pdf=showPMF, show_ecdf=showECDF, show=show,
        max_inv_plotted=maxInvPlotted, plot_delay=plotDelay,
        sample_color=sampleColor, population_color=populationColor,
        show_title=showTitle, axes=axes)
