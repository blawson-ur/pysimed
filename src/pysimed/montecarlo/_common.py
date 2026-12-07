''' Shared by the Monte Carlo simulations: argument checks, bar and dice'''
from __future__ import annotations

from typing import Any

from pysimed.generators.rng_mt19937 import BENCHMARK, rng
from pysimed.models._helpers import interactive
from pysimed.utils._error_checks import validate
from pysimed.utils._sentinels import CURRENT_STATE, Seed


################################################################################
def check_arguments(nrep:         Any,
                    seed:         Any,
                    showProgress: Any
                   ) -> tuple[int, Seed, bool]:
    ''' Check the arguments the Monte Carlo functions share

    Parameters:
        nrep:         the number of replications
        seed:         CURRENT_STATE, None or a positive integer
        showProgress: whether to show a progress bar
    Returns:
        the checked values (tuple)
    '''
    nrep = validate(nrep, 'nrep', type_=int, min_=1)
    if seed is not CURRENT_STATE:
        seed = validate(seed, 'seed', type_=int, min_=1, allow_none=True)
    validate(showProgress, 'showProgress', type_=bool)
    return nrep, seed, showProgress


################################################################################
class Bar:
    ''' A progress bar over replications, shown only at a terminal

    Parameters:
        nrep: the number of replications
        show: whether a bar was asked for
    '''

    ############################################################################
    def __init__(self, nrep: int, show: bool) -> None:
        self._bar: Any = None
        self._step: int = max(1, nrep // 1000)
        self._pending: int = 0
        if show and interactive():
            from tqdm import tqdm
            self._bar = tqdm(total=nrep, desc='Replications', ncols=80,
                             bar_format='{desc}: {percentage:3.0f}% |{bar}|')

    ############################################################################
    def update(self) -> None:
        ''' Count one replication'''
        if self._bar is not None:
            self._pending += 1
            if self._pending >= self._step:
                self._bar.update(self._pending)
                self._pending = 0

    ############################################################################
    def close(self) -> None:
        ''' Run the bar through the end and close it'''
        if self._bar is not None:
            self._bar.update(self._pending)
            self._bar.close()


################################################################################
def rollDie() -> int:
    ''' Roll one fair die: stream 0 supplies the number, as 1 + floor(6 u)
    (under BENCHMARK, R's base::sample(1:6, 1), which these R functions use)

    Returns:
        the face (int, 1 to 6)
    '''
    if BENCHMARK:
        import rpy2.robjects as robjects
        return int(robjects.r("base::sample(1:6, 1)")[0])
    return 1 + int(6 * rng.uniform(0.0, 1.0, 0))
