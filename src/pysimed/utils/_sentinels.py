''' Marker objects used as argument defaults'''
from __future__ import annotations

from typing import TypeAlias


class _CurrentState:
    ''' Marker for "keep the random number generator's current state"

    The analog of R's seed = NA: the generator is neither reseeded from the
    system (seed = None) nor set to a given integer seed.
    '''

    ############################################################################
    def __repr__(self) -> str:
        ''' Name the default in help() output (str)'''
        return 'CURRENT_STATE'


CURRENT_STATE: _CurrentState = _CurrentState()

# what a function's seed argument accepts: a positive integer, None (seed from
# the system) or CURRENT_STATE
Seed: TypeAlias = int | None | _CurrentState
