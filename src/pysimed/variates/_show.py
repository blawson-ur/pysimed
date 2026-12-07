''' Parsing of the show argument shared by the i* functions'''
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast
from numbers import Integral


################################################################################
def parse_show(show_bools: Sequence[bool],
               show:       int | Sequence[int] | None
              ) -> list[bool]:
    ''' Combine individual show flags with the compact show argument

    A valid show takes precedence over the individual flags. It is either an
    integer in [0, 7] read like Unix chmod (4 = first flag, 2 = second,
    1 = third), or a binary sequence with one 0/1 entry per flag.

    Parameters:
        show_bools: the individual flags, e.g., (showCDF, showPDF, showECDF)
        show:       None to keep the flags, an integer, or a binary sequence
    Returns:
        the flags to use (list of bool)
    '''
    flags = list(show_bools)
    n = len(flags)
    top = 2 ** n - 1
    if show is None or isinstance(show, bool):
        return flags
    values: list[Any] = [show] if isinstance(show, (Integral, float)) \
        else list(cast(Sequence[int], show))
    if len(values) not in (1, n) or any(isinstance(v, bool) for v in values):
        raise ValueError(f"'show' must be a single integer in [0, {top}] "
                         f'a la Unix chmod, or a binary sequence of '
                         f'length {n}')
    if any(v != int(v) for v in values):
        raise ValueError("'show' cannot contain non-integer values")
    if len(values) == 1:
        v = int(values[0])
        if v < 0 or v > top:
            raise ValueError(f"'show' must be a single integer in [0, {top}]"
                             f' a la Unix chmod')
        return [bool(v & (1 << (n - 1 - k))) for k in range(n)]
    if min(values) < 0 or max(values) > 1:
        raise ValueError("when 'show' is a binary sequence, components "
                         'must be 0 or 1')
    return [bool(v) for v in values]
