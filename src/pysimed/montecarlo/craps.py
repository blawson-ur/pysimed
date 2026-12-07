''' craps: a Monte Carlo simulation of the dice game craps'''
from __future__ import annotations

from typing import cast

from pysimed.generators import set_seed
from pysimed.montecarlo._common import Bar, check_arguments, rollDie
from pysimed.utils._sentinels import CURRENT_STATE, Seed


################################################################################
def craps(nrep:         int = 1000,
          seed:         Seed = CURRENT_STATE,
          showProgress: bool = True
         ) -> float:
    ''' A Monte Carlo simulation of the dice game "craps"

    Returns a point estimate of the probability of winning craps using fair
    dice. Note that the axiomatic probability of winning is 244/495 ~= 0.493.

    Implements a Monte Carlo simulation of the dice game craps played with
    fair dice. A single play of the game proceeds as follows:
      - Two fair dice are rolled. If the sum is 7 or 11, the player wins
        immediately; if the sum is 2, 3, or 12, the player loses immediately.
        Otherwise the sum becomes the point.
      - The two dice continue to be rolled until either a sum of 7 is rolled
        (in which case the player loses) or a sum equal to the point is
        rolled (in which case the player wins).
    The simulation involves nrep replications of the game.

    Note: When the value of nrep is large, the function will execute
    noticeably faster when showProgress is set to False.

    Parameters:
        nrep:         number of replications (plays of a single game of craps)
        seed:         initial seed to the random number generator
                      (CURRENT_STATE, the default, uses the current state of
                      the random number generator; None seeds using the
                      system clock)
        showProgress: if True, displays a progress bar on screen during
                      execution
    Returns:
        point estimate of the probability of winning at craps (a float)

    Examples:
        >>> from pysimed import craps, set_seed
        >>> set_seed(8675309)
        >>> p = craps()                 # nrep = 1000, using the current state
        >>> 0.4 < p < 0.6
        True
        >>> craps(seed=8675309) == craps(seed=8675309)    # seeded in the call
        True
        >>> abs(craps(20000, 8675309) - 244 / 495) < 0.03
        True
    '''
    nrep, seed, showProgress = check_arguments(nrep, seed, showProgress)
    if seed is not CURRENT_STATE:
        set_seed(cast('int | None', seed))

    # progress bar to keep the user updated
    bar = Bar(nrep, showProgress)

    wins = 0                           # to store the number of wins
    for _ in range(nrep):              # do nrep Monte Carlo replications
        point = rollDie() + rollDie()  # the initial (come out) roll
        if point in (7, 11):           # 7 or 11 is an immediate win
            wins += 1
        elif point not in (2, 3, 12):  # 2, 3 or 12 is an immediate loss;
            # any other sum becomes the point: roll until a 7 is obtained
            # (a loss) or until the point is made (a win)
            total = rollDie() + rollDie()
            while total != point and total != 7:
                total = rollDie() + rollDie()
            wins += total == point

        # update the progress bar as appropriate
        bar.update()

    # ensure progress bar runs through end
    bar.close()
    return wins / nrep
