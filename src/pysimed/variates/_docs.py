''' Shared docstring text for the i* inversion functions

The R package builds these help pages from roxygen templates; here a
decorator fills the shared Parameters entries into each wrapper's docstring.
'''
from __future__ import annotations

import re
import textwrap
from collections.abc import Callable
from typing import Any, TypeVar

F = TypeVar('F', bound=Callable[..., Any])

NAME_WIDTH: int = 17      # len('minPlotQuantile:') + 1: the shared column

SHARED_PARAMS: list[tuple[str, str]] = [
    ('u', 'uniform(0,1) value or sequence of values to invert; None shows '
          'the population plots only, and one uniform is drawn if omitted'),
    ('minPlotQuantile', 'minimum quantile to plot'),
    ('maxPlotQuantile', 'maximum quantile to plot'),
    ('plot', 'if True, one or more plots appear (see the show arguments); '
             'otherwise no plots appear'),
    ('showCDF', 'if True, the cdf plot with the inversions appears'),
    ('show{PXF}', 'if True, the {pxf} plot (with a histogram of the '
                  'variates) appears'),
    ('showECDF', 'if True, the ecdf plot (with the cdf) appears'),
    ('show', 'integer in [0, 7] read like Unix chmod (4: cdf, 2: {pxf}, '
             '1: ecdf, summed for a combination) or a binary sequence of '
             'length 3; takes precedence over the show arguments above'),
    ('maxInvPlotted', 'number of inversions to draw across the cdf before '
                        'switching to quartile lines only'),
    ('plotDelay', 'seconds between steps; -1 steps interactively with the '
                   'keyboard, and 0 shows only the final plot'),
    ('sampleColor', 'color of the random sample'),
    ('populationColor', 'color of the population'),
    ('showTitle', 'if True, display a title above the first plot'),
    ('axes', 'existing matplotlib Axes to draw into, one per plot shown (cdf, '
             '{pxf}, ecdf order), instead of creating a figure'),
]


################################################################################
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
        name = name.format(PXF=pxf.upper())
        text = text.format(pxf=pxf)
        lines = textwrap.wrap(text, width=79 - col, break_long_words=False)
        out.append(' ' * indent + f'{name + ":":<{NAME_WIDTH}}' + lines[0])
        out.extend(' ' * col + extra for extra in lines[1:])
    return '\n'.join(out)


################################################################################
def example_lines(name:     str,
                  arglong:  str,
                  argshort: str,
                  pxf:      str,
                  indent:   int = 8
                 ) -> str:
    ''' Build the Examples block shared by the i* functions

    These are the examples from R's i-cont and i-disc help templates, written
    as doctests: the ones that run are checked by pytest, and the ones that
    wait for the keyboard or take time are skipped.

    Parameters:
        name:     the function's name, e.g., 'inorm'
        arglong:  example distribution arguments, with names
        argshort: example distribution arguments, without names
        pxf:      'pdf' or 'pmf'
        indent:   spaces before each line
    Returns:
        the lines, ready to place under "Examples:" (str)
    '''
    show = f'show{pxf.upper()}'
    skip = '  # doctest: +SKIP'
    call = f'vals = {name}'
    steps = [
        (f'from pysimed import {name}, set_seed, vunif', ''),
        (f'{call}(0.5, {arglong})', ''),
        ('set_seed(8675309)', ''),
        (f'{call}(vunif(10), {argshort}, {show}=True)', ''),
        (f'{call}(vunif(10), {argshort}, showECDF=True)', ''),
        (f"{call}(vunif(10), {argshort}, {show}=True, showECDF=True,", ''),
        ("...     sampleColor='blue3')", ''),
        (f'{call}(vunif(10), {argshort}, {show}=True, showCDF=False)', ''),
        (f'{call}(vunif(100), {argshort}, {show}=True,', ''),
        ('...     minPlotQuantile=0.02, maxPlotQuantile=0.98)', ''),
        ('# plot the ' + pxf + ' and cdf without any variates', None),
        (f'{call}(None, {argshort}, {show}=True, showCDF=True)', ''),
        ('# choose the plots with show: cdf and ' + pxf + ', or cdf and ecdf',
         None),
        (f'{call}(vunif(10), {argshort}, show=[1, 1, 0])', ''),
        (f'{call}(vunif(10), {argshort}, show=6)', ''),
        (f'{call}(vunif(10), {argshort}, show=[1, 0, 1])', ''),
        (f'{call}(vunif(10), {argshort}, show=5)', ''),
        ('# all three, and the result: variates plus the plots drawn', None),
        (f'{call}(vunif(10), {argshort}, show=7)', ''),
        ('len(vals)', '10'),
        ('vals.fig is not None', 'True'),
        ('# the result also holds the plots drawn (ax_cdf, ax_pdf for the '
         + pxf + ', ax_ecdf), in data units, so you can draw on them', None),
        ("# give what you draw a zorder above 5 (the plots' own lines and",
         None),
        ('# points use up to 5), or it can be hidden beneath them', None),
        ("_ = vals.ax_cdf.axhline(0.5, color='gray', linestyle=':', "
         'zorder=10)', ''),
        ('# draw into your own axes (one per plot shown)', None),
        ('import matplotlib.pyplot as plt', ''),
        ('fig, axs = plt.subplots(1, 3)', ''),
        (f'{call}(vunif(20), {argshort}, axes=list(axs))', ''),
        ('# animate with a pause between steps, or step by hand', None),
        (f'{call}(vunif(10), {argshort}, show=7, plotDelay=0.1)', skip),
        (f'{call}(vunif(10), {argshort}, show=7, plotDelay=-1)', skip),
    ]
    out = []
    for text, result in steps:
        if result is None:
            out.append(f'>>> {text}')
        elif text.startswith('...'):
            out.append(text)
        else:
            tag = result if result == skip else ''
            out.append(f'>>> {text}{tag}')
            if result and result != skip:
                out.append(result)
    pad = ' ' * indent
    return '\n'.join(pad + line for line in out).lstrip()


################################################################################
def inversion_docs(pxf:      str = 'pdf',
                   name:     str = '',
                   arglong:  str = '',
                   argshort: str = ''
                  ) -> Callable[[F], F]:
    ''' Decorator: fill {shared} and {examples} in a docstring

    Parameters:
        pxf:      'pdf' for continuous or 'pmf' for discrete distributions
        name:     the function's name, for the examples
        arglong:  example distribution arguments, with names
        argshort: example distribution arguments, without names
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
        doc = fn.__doc__ or ''
        for key, build in (
                ('{shared}', lambda n: shared_lines(pxf, n)),
                ('{examples}', lambda n: example_lines(
                    name or fn.__name__, arglong, argshort, pxf, n))):
            found = re.search(rf'^( *){re.escape(key)}', doc, re.M)
            if found:         # Python 3.13+ dedents docstrings, so measure
                doc = doc.replace(key, build(len(found[1])).lstrip())
        fn.__doc__ = doc
        return fn
    return decorate
