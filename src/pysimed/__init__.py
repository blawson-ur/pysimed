''' pysimed: discrete-event simulation tools with animated visualizations'''
from typing import Any

from pysimed.utils._sentinels import CURRENT_STATE
from pysimed.models import msq, ssq
from pysimed.rng.lehmer import lehmer
from pysimed.stats import meanTPS, quantileTPS, sdTPS
from pysimed.variates import InversionResult, ibinom, inorm

# loaded on first use: importing them seeds the random number streams and
# loads scipy, which a plain `import pysimed` should not pay for
_GENERATORS: tuple[str, ...] = ('set_seed', 'vbinom', 'vexp', 'vunif')

# a class users receive is defined in a private module, marked @public (see
# pysimed/utils/_api.py), imported here, and listed in __all__ so that it is
# pysimed.Name everywhere
__all__ = ['CURRENT_STATE', 'InversionResult', 'ibinom', 'inorm', 'lehmer',
           'meanTPS', 'msq', 'quantileTPS', 'sdTPS', 'ssq', *_GENERATORS]
__version__ = '0.1.0'


################################################################################
def __getattr__(name: str) -> Any:
    ''' Load a random variate generator the first time it is asked for

    Parameters:
        name: the attribute being looked up on the package
    Returns:
        the generator function (callable)
    '''
    if name in _GENERATORS:
        from pysimed import generators
        return getattr(generators, name)
    raise AttributeError(f"module 'pysimed' has no attribute '{name}'")


################################################################################
def __dir__() -> list[str]:
    ''' List the package's public names, including the lazy generators'''
    return sorted(set(globals()) | set(_GENERATORS))
