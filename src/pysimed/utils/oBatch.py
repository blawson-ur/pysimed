from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from pysimed.utils._error_checks import validate

################################################################################
def oBatch(y:          Sequence[float] | None = None,
           theta:      Callable | str = np.mean,
           alpha:      float | None = None,
           q:          float | None = None,  # used if CIs on quantiles
           d:          int = 1,
           conf_level: float | None = None,  # optional instead of alpha
         ) -> dict[str, Any]:
    ''' implements Su,Pasupathy,Yeh,Glynn (2024) approach for general purpose
        confidence intervals for statistical functionals constructed using data
        from a stationary time series
    Parameters:
        y:  a numeric Sequence of 10 or more observations, in the order
            generated (e.g., wait times from ssq or msq)
        theta: the measure of performance: np.mean (default) or np.quantile.
            May be given as a function or as a string ("mean" or "quantile").
            Currently accepts np.mean and np.quantile only.
        alpha: significance level for the confidence interval.  Default is
            None.  (Currently alpha is not used and the confidence interval
            critical value is fixed consistent with OB-I (see Su et al. 2024).
            Any value other than None is ignored, with a warning; however, the
            parameter is being retained for a future software extension.)
        q:  the quantile to estimate, with 0 < q < 1.  Required when
            theta is np.quantile; ignored (with a warning) when theta is
            np.mean.
        d:  positive integer offset (in observations) between the starts of
            successive batches.  Default is 1.  Smaller values use more batches
            (and therefore take longer to compute); larger values use fewer,
            less overlapping batches.
        conf_level: confidence level of the interval (equivalently,
            1 - alpha); if both are given, alpha is used.  Default is None.
            (Like alpha, conf_level is currently not used, and a value other
            than None is ignored, with a warning.  See the note under alpha
            above RE the fixed critical value.)
    Returns:
        a dict containing
            estimate:       the point estimate, computed from all of y
            standard_error: the estimated standard error of the point estimate
            conf_int:       a tuple of the lower and upper limits of the
                            confidence interval
    Examples:
        >>> from pysimed import oBatch, ssq
        >>> # confidence interval for the mean of 1000 waiting times from an
        >>> # M/M/1 queue
        >>> output = ssq(maxArrivals = 1000, seed = 54321, saveAllStats = True,
        ...              showOutput = False)
        >>> ci = oBatch(output['waitTimes'])
        >>> sorted(ci)
        ['conf_int', 'estimate', 'standard_error']
        >>> # same data, using a larger offset between batches (fewer batches)
        >>> ci = oBatch(output['waitTimes'], d = 10)
        >>> # point estimate and confidence interval for the 90th percentile
        >>> ci = oBatch(output['waitTimes'], theta = np.quantile, q = 0.9)
    '''
    # as in R, y must be a vector of at least 10 numbers, none missing
    bad_y = "'y' must be a vector of 10 or more numeric values"
    if y is None:
        raise ValueError(bad_y)
    data = np.asarray(y)
    if data.ndim != 1 or data.dtype.kind not in 'iuf' or len(data) < 10 \
            or np.isnan(data).any():
        raise ValueError(bad_y)
    data = data.astype(float)

    # the user may pass np.mean, np.quantile, "mean" or "quantile"
    if theta is np.mean or theta == 'mean':
        if q is not None:
            warnings.warn("'q' ignored when 'theta' is mean")
        def theta_func(values: np.ndarray) -> float:
            return float(np.mean(values))
    elif theta is np.quantile or theta == 'quantile':
        # only need q if using quantile
        q = validate(q, 'q', type_=float, min_exclusive=0, max_exclusive=1)
        # np.quantile's default (linear) is R's quantile type = 7
        def theta_func(values: np.ndarray) -> float:
            return float(np.quantile(values, q))
    else:
        raise ValueError("'theta' must be either mean or quantile")

    if alpha is not None:
        warnings.warn("'alpha' value is being ignored, but the parameter is " +
                      "retained for future function extensions")
    if conf_level is not None:
        warnings.warn("'conf_level' value is being ignored, but the parameter is " +
                      "retained for future function extensions")

    d = validate(d, 'd', type_=int, min_=1)

    n:    int   = len(data)
    beta: float = 0.2                   # default value via Raghu
    m_n:  int   = int(beta * n)         # batch size (floor)
    d_n:  int   = d                     # batch offset (for overlapping)
    b_n:  int   = (n - m_n) // d_n + 1  # number of batches
    if b_n < 2:
        raise ValueError(f"For given 'y' and 'd', number of batches is {b_n}."
                         " Must have at least two batches.")

    # batch estimators; batch i (0-based) is data[i*d_n : i*d_n + m_n]
    thetas = np.array([theta_func(data[i * d_n : i * d_n + m_n])
                       for i in range(b_n)])

    # compute grand estimator (of all data)
    theta_n: float = theta_func(data)

    # compute standard error
    std_err: float = float(np.sqrt((m_n / (b_n * (n - m_n)))
                                   * np.sum((thetas - theta_n) ** 2)))

    crit:  float = 2.822                # hard-coded for OB-I
    half:  float = crit * std_err

    return {"estimate":       theta_n,
            "standard_error": std_err,
            "conf_int":       (theta_n - half, theta_n + half)}
