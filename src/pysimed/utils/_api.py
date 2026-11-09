''' Helpers for building the package's public API'''
from __future__ import annotations

from typing import TypeVar

T = TypeVar('T', bound=type)


################################################################################
def public(cls: T) -> T:
    ''' Class decorator: give a class the top-level package as its public home

    Classes that users receive or may name (e.g., the value inorm returns) are
    defined in private modules, but should show up as pysimed.Name in type(),
    help(), pickles and documentation. To publish a class:
      1. decorate it with @public where it is defined,
      2. import it in pysimed/__init__.py (and in its subpackage's
         __init__.py) and list it in __all__.
    A test checks that every class in pysimed.__all__ was decorated.

    Parameters:
        cls: the class to publish
    Returns:
        the same class, with __module__ set to 'pysimed' (class)
    '''
    cls.__module__ = 'pysimed'
    return cls
