''' Shared docstring text for the i* inversion functions

The R package builds these help pages from roxygen templates; here a
decorator fills the shared Parameters entries into each wrapper's docstring.
'''
from __future__ import annotations

import textwrap
from collections.abc import Callable
from typing import Any, TypeVar

F = TypeVar('F', bound=Callable[..., Any])

NAME_WIDTH: int = 19      # len('min_plot_quantile:') + 1: the shared column

SHARED_PARAMS: list[tuple[str, str]] = [
    ('u', 'uniform(0,1) value or sequence of values to invert; None shows '
          'the population plots only, and one uniform is drawn if omitted'),
    ('min_plot_quantile', 'minimum quantile to plot'),
    ('max_plot_quantile', 'maximum quantile to plot'),
    ('plot', 'if True, one or more plots appear (see the show arguments); '
             'otherwise no plots appear'),
    ('show_cdf', 'if True, the cdf plot with the inversions appears'),
    ('show_{pxf}', 'if True, the {pxf} plot (with a histogram of the '
                   'variates) appears'),
    ('show_ecdf', 'if True, the ecdf plot (with the cdf) appears'),
    ('show', 'integer in [0, 7] read like Unix chmod (4: cdf, 2: {pxf}, '
             '1: ecdf, summed for a combination) or a binary sequence of '
             'length 3; takes precedence over the show_ arguments'),
    ('max_inv_plotted', 'number of inversions to draw across the cdf before '
                        'switching to quartile lines only'),
    ('plot_delay', 'seconds between steps; -1 steps interactively with the '
                   'keyboard, and 0 shows only the final plot'),
    ('sample_color', 'color of the random sample'),
    ('population_color', 'color of the population'),
    ('show_title', 'if True, display a title above the first plot'),
    ('axes', 'existing matplotlib Axes to draw into, one per plot shown (cdf, '
             '{pxf}, ecdf order), instead of creating a figure'),
]


def shared_lines(pxf: str, indent: int = 8) -> str:
    ''' Format the shared Parameters entries, wrapped at 79 columns

    Parameters:
        pxf:    'pdf' or 'pmf', substituted into the text
        indent: spaces before each parameter name
    Returns:
        the entries, one block per parameter (str)
    '''
    col = indent + NAME_WIDTH
    out = []
    for name, text in SHARED_PARAMS:
        name, text = name.format(pxf=pxf), text.format(pxf=pxf)
        lines = textwrap.wrap(text, width=79 - col, break_long_words=False)
        out.append(' ' * indent + f'{name + ":":<{NAME_WIDTH}}' + lines[0])
        out.extend(' ' * col + extra for extra in lines[1:])
    return '\n'.join(out)


def inversion_docs(pxf: str = 'pdf') -> Callable[[F], F]:
    ''' Decorator: fill {shared} in a docstring with the shared Parameters

    Parameters:
        pxf: 'pdf' for continuous or 'pmf' for discrete distributions
    Returns:
        the decorator (callable)
    '''
    def decorate(fn: F) -> F:
        ''' Fill in the docstring of one function

        Parameters:
            fn: the function to document
        Returns:
            the same function (callable)
        '''
        fn.__doc__ = (fn.__doc__ or '').replace('{shared}',
                                                shared_lines(pxf).lstrip())
        return fn
    return decorate
