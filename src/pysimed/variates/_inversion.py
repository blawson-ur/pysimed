''' The inversion engine behind the i* functions (shared by all families)'''
from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pysimed._api import public
from pysimed._rcompat import make_hist, r_color
from pysimed._validate import (check_bool, check_color, check_int, check_real,
                               is_num)
from pysimed.variates._distributions import Distribution
from pysimed.variates._show import parse_show


class _Draw:
    ''' Marker for "no u given": one uniform is drawn, as R's runif(1)'''

    def __repr__(self) -> str:
        ''' Describe the default in help() output (str)'''
        return 'one uniform(0,1) draw'


DRAW: _Draw = _Draw()


def resolve_u(u: Any) -> Any:
    ''' Replace the DRAW marker with one U(0,1) value from the package RNG

    This is R's default u = runif(1), drawn here from stream 0 of the
    package's generator (see set_seed), so it is reproducible once seeded.

    Parameters:
        u: the user's argument
    Returns:
        the argument, or [vunif(1)] if u is DRAW (list or the input)
    '''
    if isinstance(u, _Draw):
        from pysimed.generators import vunif
        return [vunif(1)]
    return u


################################################################################
@public
class InversionResult(list):
    ''' The variates (a plain list) plus handles to the plot

    Parameters:
        values:  the generated variates
        scene:   the scene that was drawn, or None if nothing was plotted
        ax_cdf:  the cdf Axes (None if not shown)
        ax_pdf:  the pdf or pmf Axes (None if not shown)
        ax_ecdf: the ecdf Axes (None if not shown)
    '''

    def __init__(self,
                 values:  Sequence[float],
                 scene:   Any = None,
                 ax_cdf:  Any = None,
                 ax_pdf:  Any = None,
                 ax_ecdf: Any = None
                ) -> None:
        super().__init__(values)
        self.scene = scene
        self.ax_cdf, self.ax_pdf, self.ax_ecdf = ax_cdf, ax_pdf, ax_ecdf

    @property
    def fig(self) -> Any:
        ''' The matplotlib Figure, or None if nothing was plotted'''
        return None if self.scene is None else self.scene.fig


@dataclass
class InversionState:
    ''' Snapshot the inversion panels draw from

    Parameters:
        i:                step number: the first i variates are shown
        u:                all u values
        x:                all variates
        ppf:              the quantile function
        has_variates:     False for the population-only display
        grid_x:           x grid for drawing the cdf
        grid_cdf:         the cdf on grid_x
        pdf_x:            x grid for drawing the pdf
        pdf_y:            the pdf on pdf_x
        pdf_ymax:         top of the pdf plot
        from_x:           left plot limit
        to_x:             right plot limit
        min_q:            minimum plotted quantile
        max_q:            maximum plotted quantile
        hist_edges:       histogram breaks of the first i variates
        hist_density:     histogram densities of the first i variates
        max_inv_plotted:  inversions drawn before switching to quartiles
        sample_color:     color of the random sample
        population_color: color of the population
        n_plots:          how many plots share the window
    '''
    i:                int
    u:                Any
    x:                Any
    ppf:              Any
    has_variates:     bool
    grid_x:           Any
    grid_cdf:         Any
    pdf_x:            Any
    pdf_y:            Any
    pdf_ymax:         float
    from_x:           float
    to_x:             float
    min_q:            float
    max_q:            float
    hist_edges:       Any
    hist_density:     Any
    max_inv_plotted:  int
    sample_color:     str
    population_color: str
    n_plots:          int


################################################################################
def run_inversion(dist:              Distribution,
                  u:                 list[float] | None,
                  *,
                  min_plot_quantile: float,
                  max_plot_quantile: float,
                  plot:              bool,
                  show_cdf:          bool,
                  show_pdf:          bool,
                  show_ecdf:         bool,
                  show:              int | Sequence[int] | None,
                  max_inv_plotted:   int,
                  plot_delay:        float,
                  sample_color:      str,
                  population_color:  str,
                  show_title:        bool,
                  axes:              Sequence[Any] | None
                 ) -> InversionResult:
    ''' Generate variates by inversion and (optionally) animate it

    Parameters:
        dist:              the distribution to invert
        u:                 validated uniform(0,1) values, or None for the
                           population plots only
        min_plot_quantile: minimum quantile to plot
        max_plot_quantile: maximum quantile to plot
        plot:              whether to plot at all
        show_cdf:          show the cdf with the inversions
        show_pdf:          show the pdf (or pmf) with a histogram
        show_ecdf:         show the ecdf with the cdf
        show:              compact alternative to the three flags
        max_inv_plotted:   inversions drawn before switching to quartiles
        plot_delay:        seconds between steps, -1 interactive, 0 final
        sample_color:      color of the random sample
        population_color:  color of the population
        show_title:        whether to show a title
        axes:              caller-supplied Axes, one per plot shown
    Returns:
        the variates, with handles to the figure and axes (InversionResult)
    '''
    for flag, name in ((plot, 'plot'), (show_cdf, 'showCDF'),
                       (show_pdf, 'showPDF'), (show_ecdf, 'showECDF'),
                       (show_title, 'showTitle')):
        check_bool(flag, name)
    check_int(max_inv_plotted, 'maxInvPlotted', min=3)
    if not is_num(plot_delay) or (plot_delay < 0 and plot_delay != -1):
        raise ValueError("'plotDelay' must be a numeric value (in secs) "
                         '>= 0 or -1')
    if plot_delay > 5:
        warnings.warn(f"'plotDelay' of {plot_delay}s may give undesirably "
                      'long time between plots', stacklevel=3)
    if plot:                 # matplotlib is only needed when plotting
        check_color(sample_color, 'sampleColor')
        check_color(population_color, 'populationColor')
    sample_color, population_color = r_color(sample_color), \
        r_color(population_color)

    import numpy as np

    x = None if u is None else np.asarray(dist.ppf(np.asarray(u)), float)
    cdf_on, pdf_on, ecdf_on = parse_show([show_cdf, show_pdf, show_ecdf],
                                         show)
    if u is None:
        if not plot:
            warnings.warn('ignoring plot = False since u is None, indicating '
                          'distribution plot(s)', stacklevel=3)
            plot = True
        cdf_on, ecdf_on = False, cdf_on   # the cdf shows via the ecdf plot
        plot_delay = 0
    values = [] if x is None else x.tolist()
    if not plot:
        return InversionResult(values)
    if not (cdf_on or pdf_on or ecdf_on):
        warnings.warn('ignoring plot since showCDF, showPDF and showECDF '
                      'are all False', stacklevel=3)
        return InversionResult(values)

    from_x = float(dist.ppf(min_plot_quantile))
    to_x = float(dist.ppf(max_plot_quantile))
    if not (math.isfinite(from_x) and math.isfinite(to_x)):
        raise ValueError('the plotting quantiles must give finite limits')
    if round(from_x, 7) == round(to_x, 7):
        warnings.warn('politely declining to plot: essentially equal '
                      'min/max quantile values', stacklevel=3)
        return InversionResult(values)

    grid_x = np.linspace(from_x, to_x, 1001)
    pdf_x = np.linspace(from_x, to_x, 101)
    pdf_y = np.asarray(dist.pdf(pdf_x), float)
    if x is None:
        pdf_ymax = float(np.max(dist.pdf(grid_x)))
    else:
        pdf_ymax = float(max(1.75 * pdf_y.max(), make_hist(x)[1].max()))
    base = dict(ppf=dist.ppf, has_variates=x is not None, grid_x=grid_x,
                grid_cdf=np.asarray(dist.cdf(grid_x), float), pdf_x=pdf_x,
                pdf_y=pdf_y, pdf_ymax=pdf_ymax, from_x=from_x, to_x=to_x,
                min_q=min_plot_quantile, max_q=max_plot_quantile,
                max_inv_plotted=max_inv_plotted, sample_color=sample_color,
                population_color=population_color,
                n_plots=int(cdf_on) + int(pdf_on) + int(ecdf_on))
    uu = np.asarray([] if u is None else u, float)
    xx = np.asarray([] if x is None else x, float)

    def frame(i: int) -> InversionState:
        ''' State for the first i variates

        Parameters:
            i: the step number
        Returns:
            the snapshot the panels draw from (InversionState)
        '''
        edges, dens = make_hist(xx[:i]) if i > 0 else (None, None)
        return InversionState(i=i, u=uu, x=xx, hist_edges=edges,
                              hist_density=dens, **base)

    import matplotlib.pyplot as plt

    from pysimed.viz.gridscene import GridScene
    from pysimed.viz.panels import (CdfInversionPanel, EcdfPanel,
                                    HistPdfPanel)
    from pysimed.viz.player import Player

    shown = [(name, panel) for name, panel, on in (
        ('cdf', CdfInversionPanel(), cdf_on),
        ('pdf', HistPdfPanel(), pdf_on),
        ('ecdf', EcdfPanel(), ecdf_on)) if on]
    scene = GridScene(
        [p for _, p in shown],
        title=dist.title if show_title else None,
        subtitle='random variate generation'
        if show_title and x is not None and axes is None else None,
        axes=axes, controls=plot_delay != 0)
    where = {name: ax for (name, _), ax in zip(shown, scene.axes)}
    if x is None:
        scene.render(frame(0))
        plt.show(block=False)
        reached = 0
    else:
        def status(i: int) -> str:
            ''' Text for the status line at step i

            Parameters:
                i: the step number
            Returns:
                how u mapped to x at this step (str)
            '''
            return f'u = {uu[i - 1]:.3f} → x = {xx[i - 1]:.3f}'

        player = Player(scene, frame, plot_delay=plot_delay,
                        status_fn=status)
        reached = player.run(len(uu))
        values = values[:reached]
    return InversionResult(values, scene, where.get('cdf'),
                           where.get('pdf'), where.get('ecdf'))
