''' i* functions: inversion visualizations for continuous distributions'''
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pysimed._validate import check_quants, check_real, check_u
from pysimed.variates._distributions import norm_distribution
from pysimed.variates._docs import inversion_docs
from pysimed.variates._inversion import (DRAW, InversionResult, resolve_u,
                                         run_inversion)


@inversion_docs('pdf')
def inorm(u:                 float | Sequence[float] | None | Any = DRAW,
          mean:              float = 0,
          sd:                float = 1,
          min_plot_quantile: float = 0.01,
          max_plot_quantile: float = 0.99,
          plot:              bool = True,
          show_cdf:          bool = True,
          show_pdf:          bool = True,
          show_ecdf:         bool = True,
          show:              int | Sequence[int] | None = None,
          max_inv_plotted:   int = 50,
          plot_delay:        float = 0,
          sample_color:      str = 'red3',
          population_color:  str = 'grey',
          show_title:        bool = True,
          axes:              Sequence[Any] | None = None
         ) -> InversionResult:
    ''' Visualize random variate generation for the normal distribution

    Generates normal variates by inversion. Optionally graphs the population
    cdf with the transformation of each u into a variate, the population
    pdf with a histogram of the variates, and the empirical cdf against the
    population cdf. The variates are synchronized and monotone in u.

    Parameters:
        {shared}
        mean:              mean of the distribution
        sd:                standard deviation of the distribution
    Returns:
        the normal variates, with attributes fig, ax_cdf, ax_pdf and ax_ecdf
        for drawing on the plots afterward (InversionResult, a list)
    '''
    u = check_u(resolve_u(u))
    check_real(mean, 'mean')
    check_real(sd, 'sd', minex=0)
    check_quants(min_plot_quantile, max_plot_quantile, 'min_plot_quantile',
                 'max_plot_quantile', minex=0, maxex=1)
    return run_inversion(
        norm_distribution(mean, sd), u,
        min_plot_quantile=min_plot_quantile,
        max_plot_quantile=max_plot_quantile, plot=plot, show_cdf=show_cdf,
        show_pdf=show_pdf, show_ecdf=show_ecdf, show=show,
        max_inv_plotted=max_inv_plotted, plot_delay=plot_delay,
        sample_color=sample_color, population_color=population_color,
        show_title=show_title, axes=axes)
