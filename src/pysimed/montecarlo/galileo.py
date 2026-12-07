''' galileo: a Monte Carlo simulation of Galileo's three dice'''
from __future__ import annotations

import math

from typing import cast

from pysimed.generators import set_seed
from pysimed.montecarlo._common import Bar, check_arguments, rollDie
from pysimed.utils._sentinels import CURRENT_STATE, Seed


################################################################################
def galileo(nrep:         int = 1000,
            seed:         Seed = CURRENT_STATE,
            showProgress: bool = True
           ) -> list[float]:
    ''' A Monte Carlo simulation of Galileo's Dice

    A Monte Carlo simulation of the Galileo's Dice problem. Returns a list
    containing point estimates of the probabilities of the sum of three fair
    dice for sums 3, 4, ..., 18. Note that a sum of 9 occurs with probability
    25/216 ~= 0.116 whereas a sum of 10 occurs with probability
    27/216 = 1/8 = 0.125.

    The simulation involves nrep replications of rolling three dice and
    summing the up-faces, and computing point estimates of the probabilities
    of each possible sum 3, 4, ..., 18.

    Note: When the value of nrep is large, the function will execute
    noticeably faster when showProgress is set to False.

    Parameters:
        nrep:         number of replications (rolls of the three dice)
        seed:         initial seed to the random number generator
                      (CURRENT_STATE, the default, uses the current state of
                      the random number generator; None seeds using the
                      system clock)
        showProgress: if True, displays a progress bar on screen during
                      execution
    Returns:
        an 18-element list of point estimates of the probabilities (because a
        sum of 1 or 2 is not possible, the corresponding entries in the
        returned list have value nan)

    Examples:
        >>> from pysimed import galileo
        >>> probs = galileo(2000, seed=8675309)
        >>> len(probs), math.isnan(probs[0]), math.isnan(probs[1])
        (18, True, True)
        >>> abs(sum(probs[2:]) - 1) < 1e-9
        True
        >>> probs[2] < probs[9]       # a sum of 3 is rarer than a sum of 10
        True
    '''
    nrep, seed, showProgress = check_arguments(nrep, seed, showProgress)
    if seed is not CURRENT_STATE:
        set_seed(cast('int | None', seed))

    # progress bar to keep the user updated
    bar = Bar(nrep, showProgress)

    counts = [0] * 19     # histogram, indexed by the sum (0-2 unused)

    for _ in range(nrep):
        die1 = rollDie()
        die2 = rollDie()
        die3 = rollDie()
        counts[die1 + die2 + die3] += 1

        # update the progress bar as appropriate
        bar.update()

    # ensure progress bar runs through end
    bar.close()

    # estimate probabilities; sums of 1, 2 are not possible using three dice
    return [math.nan, math.nan] + [c / nrep for c in counts[3:]]
