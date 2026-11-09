''' Setup of the inversion plots for discrete distributions (e.g., ibinom)'''
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pysimed.variates._distributions import Distribution
from pysimed.variates._inversion import Setup


@dataclass
class DiscreteState:
    ''' Snapshot the discrete inversion panels draw from

    Parameters:
        i:                step number: the first i variates are shown
        u:                all u values
        x:                all variates (integers)
        ppf:              the quantile function
        cdf:              the cumulative distribution function
        has_variates:     False for the population-only display
        n_plots:          how many plots share the window
        from_x:           smallest value plotted (the minimum quantile)
        to_x:             largest value plotted (the maximum quantile)
        axis_lo:          left end of the horizontal axis
        axis_hi:          right end of the horizontal axis
        x_ticks:          where the horizontal axis has ticks
        min_q:            minimum plotted quantile
        max_q:            maximum plotted quantile
        xs:               the integers from from_x to to_x
        cdf_vals:         the cdf at those integers
        pmf_vals:         the pmf at those integers
        from_y:           the cdf just below from_x
        to_y:             the cdf at to_x
        pmf_ymax:         top of the pmf plot
        max_count:        most variates sharing one value, over all of them
        max_inv_plotted:  inversions drawn before switching to quartiles
        sample_color:     color of the random sample
        population_color: color of the population
    '''
    i:                int
    u:                Any
    x:                Any
    ppf:              Any
    cdf:              Any
    has_variates:     bool
    n_plots:          int
    from_x:           int
    to_x:             int
    axis_lo:          float
    axis_hi:          float
    x_ticks:          Any
    min_q:            float
    max_q:            float
    xs:               Any
    cdf_vals:         Any
    pmf_vals:         Any
    from_y:           float
    to_y:             float
    pmf_ymax:         float
    max_count:        int
    max_inv_plotted:  int
    sample_color:     str
    population_color: str


################################################################################
def setup_discrete(dist:             Distribution,
                   uu:               Any,
                   xx:               Any,
                   from_x:           float,
                   to_x:             float,
                   min_q:            float,
                   max_q:            float,
                   max_inv_plotted:  int,
                   sample_color:     str,
                   population_color: str,
                   n_plots:          int
                  ) -> Setup:
    ''' Set up the plots for a discrete distribution, as R's PlotDiscrete

    Parameters:
        dist:             the distribution
        uu:               the u values (an empty array for population-only)
        xx:               the variates (an empty array for population-only)
        from_x:           smallest value plotted
        to_x:             largest value plotted
        min_q:            minimum plotted quantile
        max_q:            maximum plotted quantile
        max_inv_plotted:  inversions drawn before switching to quartiles
        sample_color:     color of the random sample
        population_color: color of the population
        n_plots:          how many plots share the window
    Returns:
        the frame function, the panel classes and a formatter (Setup)
    '''
    import numpy as np

    from pysimed.utils._rcompat import axis_ticks
    from pysimed.viz.panels.cdf_inversion import layout_cex
    from pysimed.viz.panels.discrete import (DiscreteCdfPanel,
                                             DiscreteEcdfPanel, PmfPanel)
    lo, hi = int(from_x), int(to_x)
    xs = np.arange(lo, hi + 1)
    cdf_vals = np.asarray(dist.cdf(xs), float)
    pmf_vals = np.asarray(dist.pdf(xs), float)
    from_y = float(dist.cdf(lo - 1))          # just below the first value
    to_y = float(cdf_vals[-1])
    span = hi - lo
    # R pads the axis by 2% only where the cdf does not start at 0 or end at 1
    axis_lo = lo - 0.02 * span if from_y > 0 else float(lo)
    axis_hi = hi + 0.02 * span if to_y < 1 else float(hi)
    ticks = xs if span <= 5 else axis_ticks(lo, hi)
    ticks = ticks[ticks == np.round(ticks)]
    has_variates = len(xx) > 0
    if has_variates:
        counts = np.unique(xx, return_counts=True)[1]
        est_max = counts.max() / len(xx)
        pmf_ymax = max(pmf_vals.max(), est_max)
        if est_max > 1.5 * pmf_vals.max():
            pmf_ymax = 1.5 * pmf_vals.max()
        max_count = int(counts.max())
    else:
        pmf_ymax, max_count = float(pmf_vals.max()), 0
    base = dict(u=uu, x=xx, ppf=dist.ppf, cdf=dist.cdf,
                has_variates=has_variates, n_plots=n_plots, from_x=lo,
                to_x=hi, axis_lo=axis_lo, axis_hi=axis_hi, x_ticks=ticks,
                min_q=min_q, max_q=max_q, xs=xs, cdf_vals=cdf_vals,
                pmf_vals=pmf_vals, from_y=from_y, to_y=to_y,
                pmf_ymax=float(pmf_ymax), max_count=max_count,
                max_inv_plotted=max_inv_plotted, sample_color=sample_color,
                population_color=population_color)

    def frame(i: int) -> DiscreteState:
        ''' State for the first i variates

        Parameters:
            i: the step number
        Returns:
            the snapshot the panels draw from (DiscreteState)
        '''
        return DiscreteState(i=i, **base)

    # the tallest stack under the cdf axis, in inches: up to 18 dots, 3.4
    # points apart (see DiscreteCdfPanel), at R's size for this many plots
    stack = (min(max_count, 18) * 3.4 * layout_cex(n_plots) / 72
             if has_variates else 0.0)
    return Setup(frame, (DiscreteCdfPanel, PmfPanel, DiscreteEcdfPanel),
                 lambda v: f'{int(v)}', stack)
