''' pysimed: discrete-event simulation tools with animated visualizations'''
from typing import Any

from pysimed.utils._sentinels import CURRENT_STATE
from pysimed.models import msq, ssq, ssqvis
from pysimed.demos.lehmer import lehmer
from pysimed.stats import meanTPS, quantileTPS, sdTPS
from pysimed.utils.oBatch import oBatch
from pysimed.variates import (InversionResult, NhppResult, iNHPP, ibeta,
                              ibinom, icauchy, ichisq, iexp, ifd, igamma,
                              igeom, ilnorm, ilogis, inbinom, inorm, ipois,
                              it, iunif, iweibull)

# loaded on first use: importing them seeds the random number streams and
# loads scipy, which a plain `import pysimed` should not pay for
_DATASETS: tuple[str, ...] = ('queueTrace', 'tylersGrill')    # likewise
_MONTECARLO: tuple[str, ...] = ('craps', 'galileo')           # likewise
_GENERATORS: tuple[str, ...] = (
    'sample', 'set_seed', 'vbeta', 'vbinom', 'vcauchy', 'vchisq', 'vexp',
    'vfd', 'vgamma', 'vgeom', 'vlnorm', 'vlogis', 'vnbinom', 'vnorm', 'vpois',
    'vt', 'vunif', 'vweibull')

# a class users receive is defined in a private module, marked @public (see
# pysimed/utils/_api.py), imported here, and listed in __all__ so that it is
# pysimed.Name everywhere
__all__ = ['CURRENT_STATE', 'InversionResult', 'NhppResult', 'iNHPP', 'ibeta',
           'ibinom', 'icauchy', 'ichisq', 'iexp', 'ifd', 'igamma', 'igeom',
           'ilnorm', 'ilogis', 'inbinom', 'inorm', 'ipois', 'it', 'iunif',
           'iweibull', 'lehmer', 'meanTPS', 'msq', 'oBatch', 'quantileTPS',
           'sdTPS', 'ssq', 'ssqvis',
           *_DATASETS, *_MONTECARLO, *_GENERATORS]
__version__ = '0.1.0'


################################################################################
def __getattr__(name: str) -> Any:
    ''' Load a random variate generator or a data set the first time it is
    asked for

    Parameters:
        name: the attribute being looked up on the package
    Returns:
        the generator function (callable), or the data set (dict)
    '''
    if name in _GENERATORS:
        from pysimed import generators
        return getattr(generators, name)
    if name in _DATASETS:
        from pysimed.data import load
        return load(name)
    if name in _MONTECARLO:
        from pysimed import montecarlo
        return getattr(montecarlo, name)
    raise AttributeError(f"module 'pysimed' has no attribute '{name}'")


################################################################################
def __dir__() -> list[str]:
    ''' List the package's public names, including the lazy generators'''
    return sorted(set(globals()) | set(_GENERATORS) | set(_DATASETS)
                  | set(_MONTECARLO))
