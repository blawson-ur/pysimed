''' Marker objects used as argument defaults'''
from __future__ import annotations


class _Current:
    ''' Marker for "keep the random number generator's current state"

    The analog of R's seed = NA: the generator is neither reseeded from the
    system (seed = None) nor set to a given integer seed.
    '''

    def __repr__(self) -> str:
        ''' Name the default in help() output (str)'''
        return 'CURRENT'


CURRENT: _Current = _Current()
