''' R behaviors reproduced for visual parity: pretty(), hist(), colors'''
from __future__ import annotations

import math
import re
import sys
from typing import Any

import numpy as np

DBL_EPS: float = sys.float_info.epsilon
DBL_MIN: float = sys.float_info.min


################################################################################
def _round_half_even(v: float) -> float:
    ''' C's nearbyint in the default rounding mode (ties to even)'''
    return float(round(v))


################################################################################
def r_round(x: float, digits: int = 0) -> float:
    ''' R's round(x, digits) for digits >= 0, as R 4's private_round does it

    The two candidates floor(x * 10^d) / 10^d and ceil(x * 10^d) / 10^d are
    compared with x in double precision and the nearer kept (the even one
    on a tie); so 56.7605 rounds to R's 56.76, where Python's round, which
    rounds the exact binary value, gives 56.761.

    Parameters:
        x:      the number
        digits: the number of decimal places (0 or more)
    Returns:
        the rounded number (float)
    '''
    x = float(x)
    if not math.isfinite(x) or x == 0:
        return x
    if x < 0:
        return -r_round(-x, digits)
    if digits == 0:
        return _round_half_even(x)
    # so many digits that no rounding is needed (R: l10x + dig > DBL_DIG)
    if math.log10(2) * (0.5 + math.floor(math.log2(x))) + digits > 15:
        return x
    pow10 = 10.0 ** digits
    x10 = pow10 * x
    i10 = math.floor(x10)
    xd = i10 / pow10
    xu = math.ceil(x10) / pow10
    du, dd = xu - x, x - xd
    return xu if du < dd or (du == dd and i10 % 2 == 1) else xd


################################################################################
def r_signif(x: Any, digits: int) -> Any:
    ''' R's signif: round to a number of significant digits

    As R's fprec does it: scale by a power of 10 in double precision, round
    half to even, and scale back (so a near-tie such as 13.1865 to 5 digits
    gives R's 13.186, where Python's own formatting gives 13.187).

    Parameters:
        x:      a number or an array of numbers
        digits: the number of significant digits (at least 1)
    Returns:
        the rounded value(s), a float or an array like x
    '''
    dig = max(1, int(math.floor(digits + 0.5)))

    def one(v: float) -> float:
        ''' Round one value (0, NaN and infinities are left alone)'''
        if v == 0 or not math.isfinite(v):
            return v
        sgn = -1.0 if v < 0 else 1.0
        v = abs(v)
        l10 = math.log10(v)
        e10 = int(dig - 1 - math.floor(l10))
        if abs(l10) < 306:
            p10 = 1.0
            if e10 > 308:
                p10 = 10.0 ** (e10 - 308)
                e10 = 308
            if e10 > 0:
                pow10 = 10.0 ** e10
                return sgn * (_round_half_even(v * pow10 * p10) / pow10) / p10
            pow10 = 10.0 ** -e10
            return sgn * _round_half_even(v / pow10) * pow10
        # very large or very small: R's own branch is a corner case; the
        # correctly rounded value is used instead
        return sgn * float(f'{v:.{dig}g}')

    if np.ndim(x) == 0:
        return one(float(x))
    return np.vectorize(one, otypes=[float])(np.asarray(x, dtype=float))


################################################################################
def r_str(x: float) -> str:
    ''' A number as R's as.character (or paste) writes it

    As R's formatReal with 15 digits (on a platform whose long double is a
    double, as on arm64): the significant digits are found by scaling to 15
    digits and rounding half to even, trailing zeros are dropped, and fixed
    notation is used unless scientific is narrower (so 1e+06 and 1e-04, but
    123456 and 0.001); the number itself is then printed with that many
    digits, as C's printf would.

    Parameters:
        x: the number
    Returns:
        the text (str), with 'NaN', 'Inf' and '-Inf' as in R
    '''
    digits = 15
    x = float(x)
    if math.isnan(x):
        return 'NaN'
    if math.isinf(x):
        return 'Inf' if x > 0 else '-Inf'
    if x == 0:
        return '0'
    neg = 1 if x < 0 else 0
    r = abs(x)
    # R's scientific(): kp such that 10^(kp + digits - 1) <= r < 10^(kp + digits)
    kp = math.floor(math.log10(r)) - digits + 1
    if abs(kp) < 10:
        r_prec = r / 10.0 ** kp if kp > 0 else r * 10.0 ** -kp
    elif kp <= -308:
        r_prec = (r * 1e303) / 10.0 ** (kp + 303)
    else:
        r_prec = r / 10.0 ** kp
    if r_prec < 10.0 ** (digits - 1):
        r_prec *= 10.0
        kp -= 1
    alpha = _round_half_even(r_prec)
    nsig = digits
    for _ in range(digits):
        alpha /= 10.0
        if alpha == math.floor(alpha):
            nsig -= 1
        else:
            break
    if nsig == 0:
        nsig = 1
        kp += 1
    kpower = kp + digits - 1
    # rounding to the digits can carry into a new place (9.99... to 10)
    rgt_w = min(max(digits - kpower, 0), 22)
    widens = 0 < kpower <= 22 and r < 10.0 ** kpower - 0.5 / 10.0 ** rgt_w
    # R's formatReal: fixed notation unless scientific is narrower
    left = kpower + 1 - (1 if widens else 0)
    right = max(0, nsig - left)
    fixed_width = neg + (left if left > 0 else 1) + right + (1 if right else 0)
    e_width = 2 if abs(kpower) >= 100 else 1
    sci_width = neg + (1 if nsig > 1 else 0) + (nsig - 1) + 4 + e_width
    if fixed_width <= sci_width:
        return f'{x:.{right}f}'
    mantissa, exp_text = f'{x:.{nsig - 1}e}'.split('e')
    return f'{mantissa}e{exp_text[0]}{abs(int(exp_text)):0{e_width + 1}d}'


################################################################################
def r_pretty(lo:    float,
             hi:    float,
             n:     int = 5,
             min_n: int | None = None
            ) -> np.ndarray:
    ''' Equally spaced "nice" values covering [lo, hi], as R's pretty()

    Parameters:
        lo:    the lower end of the range
        hi:    the upper end of the range
        n:     the desired number of intervals
        min_n: the minimum number of intervals (default n // 3)
    Returns:
        the break points (array of float)
    '''
    h, h5, f_min, shrink = 1.5, 0.5 + 1.5 * 1.5, 2.0 ** -20, 0.75
    min_n = n // 3 if min_n is None else min_n
    dx = hi - lo
    if dx == 0 and hi == 0:
        cell, i_small = 1.0, True
    else:
        cell = max(abs(lo), abs(hi))
        u = 1 + (1 / (1 + h) if h5 >= 1.5 * h + 0.5 else 1.5 / (1 + h5))
        u *= max(1, n) * DBL_EPS
        i_small = dx < cell * u * 3
    if i_small:
        if cell > 10:
            cell = 9 + cell / 10
        cell *= shrink
        if min_n > 1:
            cell /= min_n
    else:
        cell = dx / n if n > 1 else dx
    cell = max(cell, f_min * DBL_MIN)
    base = 10.0 ** math.floor(math.log10(cell))
    unit = base
    if 2 * base - cell < h * (cell - unit):
        unit = 2 * base
        if 5 * base - cell < h5 * (cell - unit):
            unit = 5 * base
            if 10 * base - cell < h * (cell - unit):
                unit = 10 * base
    eps = 1e-10
    ns = math.floor(lo / unit + eps)
    nu = math.ceil(hi / unit - eps)
    while ns * unit > lo + eps * unit:
        ns -= 1
    while nu * unit < hi - eps * unit:
        nu += 1
    k = int(0.5 + nu - ns)
    if k < min_n:
        k = min_n - k
        if ns >= 0:
            nu += k // 2
            ns -= k // 2 + k % 2
        else:
            ns -= k // 2
            nu += k // 2 + k % 2
        ndiv = min_n
    else:
        ndiv = k
    values = np.linspace(ns * unit, nu * unit, ndiv + 1)
    delta = (values[-1] - values[0]) / ndiv if ndiv else 1.0
    values[np.abs(values) < 1e-14 * delta] = 0.0
    return values


################################################################################
def axis_ticks(lo: float, hi: float) -> np.ndarray:
    ''' Tick values within [lo, hi] chosen like R's axis would

    Parameters:
        lo: the lower end of the plotted range
        hi: the upper end of the plotted range
    Returns:
        the tick positions (array of float)
    '''
    ticks = r_pretty(lo, hi, 5)
    pad = 1e-9 * (hi - lo)
    return ticks[(ticks >= lo - pad) & (ticks <= hi + pad)]


################################################################################
def r_discrete_ppf(frozen: Any, q: Any) -> np.ndarray:
    ''' R's quantile function for a discrete distribution on 0, 1, 2, ...
    (qbinom, qpois, qnbinom), from a frozen scipy.stats distribution

    R (4.2 and later, q_DISCRETE_BODY) first lowers p by a relative fuzz of
    8 * DBL_EPSILON, "to ensure left continuity", and then finds the smallest
    x with F(x) >= p. So a u at, or a few ulps above, a jump F(k) gives k,
    where scipy's ppf of the exact value can give k + 1. scipy's ppf of the
    fuzzed p is then corrected by a step where its own search disagrees with
    its cdf (it gives 0 for binom(1000, 0.5) at 1e-300, though F(0) is
    9.3e-302).

    Parameters:
        frozen: the frozen scipy.stats distribution
        q:      probabilities in [0, 1]
    Returns:
        the quantiles, as floats; as R's R_Q_P01_boundaries, 0 where q is 0
        and the top of the support (n, or inf) where q is 1 (array)
    '''
    q = np.asarray(q, dtype=float)
    p = q * (1 - 8 * DBL_EPS)
    x = np.asarray(frozen.ppf(p), dtype=float)
    for _ in range(4):                 # one step is all that is ever needed
        ok = np.isfinite(x)
        down = ok & (x > 0) & (np.asarray(frozen.cdf(x - 1)) >= p)
        up = ok & ~down & (np.asarray(frozen.cdf(x)) < p)
        if not (down.any() or up.any()):
            break
        x = np.where(down, x - 1, np.where(up, x + 1, x))
    top = float(frozen.ppf(1.0))       # scipy's top: n for binom, else inf
    return np.where(q <= 0, 0.0, np.where(q >= 1, top, x))


################################################################################
def r_geom_ppf(q: Any, prob: float) -> np.ndarray:
    ''' R's qgeom: the number of failures before the first success, by
    R's closed form, max(0, ceiling(log1p(-p) / log1p(-prob) - 1 - 1e-12))

    Parameters:
        q:    probabilities in [0, 1]
        prob: the probability of success, in (0, 1]
    Returns:
        the quantiles, as floats (inf where q is 1) (array)
    '''
    q = np.asarray(q, dtype=float)
    if prob == 1:
        return np.zeros_like(q)
    with np.errstate(divide='ignore'):
        x = np.ceil(np.log1p(-q) / math.log1p(-prob) - 1 - 1e-12)
    return np.where(q >= 1, np.inf, np.maximum(0.0, x))


################################################################################
def _nclass(x: np.ndarray, rule: str) -> int:
    ''' Number of classes by R's nclass.FD / scott / Sturges rule (R 4.6)

    Parameters:
        x:    the data
        rule: 'fd', 'scott' or 'sturges'
    Returns:
        the number of classes (int); raises ValueError where R's hist stops
        (a NaN spread, as for a single value, or an infinite count)
    '''
    n = len(x)
    span = float(x.max() - x.min())
    if rule == 'sturges':
        return math.ceil(math.log2(n) + 1)
    with np.errstate(invalid='ignore', divide='ignore'):
        sd = float(np.std(x, ddof=1)) if n > 1 else math.nan
        if rule == 'scott':
            h = 3.5 * sd * n ** (-1 / 3)
            count = max(1.0, math.ceil(span / h)) if h > 0 else 1.0
        else:
            # R's nclass.FD: the interquartile range of the data rounded to
            # 5 significant digits; if that is 0, ever wider central ranges
            # (1/8 to 7/8, ..., 1/512 to 511/512), then 3.5 standard deviations
            rounded = r_signif(x, 5)
            q75, q25 = np.percentile(rounded, [75, 25])
            h = 2 * float(q75 - q25)
            al = 1 / 4
            while h == 0 and (al := al / 2) >= 1 / 512:
                lo, hi = np.quantile(rounded, [al, 1 - al])
                h = float(hi - lo) / (1 - 2 * al)
            if h == 0:
                h = 3.5 * sd
            count = math.ceil(span / h * n ** (1 / 3)) if h > 0 else 1.0
    if math.isnan(h) or not math.isfinite(count):
        raise ValueError('invalid number of breaks')
    return int(count)


################################################################################
def _hist(x: np.ndarray, rule: str) -> tuple[np.ndarray, np.ndarray]:
    ''' Histogram like R's hist(x, breaks = rule, plot = FALSE)

    Parameters:
        x:    the data
        rule: 'fd', 'scott' or 'sturges'
    Returns:
        the break points and the densities (tuple of two arrays)
    '''
    breaks = r_pretty(float(x.min()), float(x.max()), _nclass(x, rule), 1)
    diddle = 1e-7 * float(np.median(np.diff(breaks)))
    fuzzy = breaks + np.r_[-diddle, np.full(len(breaks) - 1, diddle)]
    idx = np.clip(np.searchsorted(fuzzy, x, side='left') - 1,
                  0, len(breaks) - 2)
    counts = np.bincount(idx, minlength=len(breaks) - 1)
    return breaks, counts / (len(x) * np.diff(breaks))


################################################################################
def make_hist(x: np.ndarray, max_bins: int = 500
             ) -> tuple[np.ndarray, np.ndarray]:
    ''' Histogram of variates, trying fd, then scott, then sturges

    Mirrors the R code: fd is skipped when it would need more than
    max_bins bins, and each rule falls through to the next on failure.

    Parameters:
        x:        the data (at least one value)
        max_bins: the most bins that are acceptable
    Returns:
        the break points and the densities (tuple of two arrays)
    '''
    x = np.asarray(x, dtype=float)
    n = len(x)
    q75, q25 = np.percentile(x, [75, 25])
    fd_size = 2 * (q75 - q25) / n ** (1 / 3)
    fd_bins = (x.max() - x.min()) / fd_size if fd_size > 0 else math.inf
    info = None
    if fd_size > 0 and fd_bins <= max_bins:
        try:
            info = _hist(x, 'fd')
        except ValueError:
            info = None
    if info is None or len(info[0]) > max_bins:
        try:
            info = _hist(x, 'scott')
        except ValueError:
            info = None
    if info is None:
        info = _hist(x, 'sturges')
    if len(info[0]) > max_bins:
        raise ValueError(f'more than {max_bins} histogram bins needed')
    return info


_X11_BASE: dict[str, tuple[int, int, int]] = {
    'red': (255, 0, 0), 'green': (0, 255, 0), 'blue': (0, 0, 255),
    'yellow': (255, 255, 0), 'cyan': (0, 255, 255),
    'magenta': (255, 0, 255), 'orange': (255, 165, 0),
}
_X11_SHADE: dict[str, float] = {'1': 1.0, '2': 0.932, '3': 0.804, '4': 0.545}


################################################################################
def r_color(name: str) -> str:
    ''' Translate an R color name that matplotlib does not know

    Handles R's grey/gray (a light #BEBEBE) and greyN/grayN grey levels,
    and the numbered shades of a few base colors (red1 through red4, ...).
    Any other name is returned unchanged for matplotlib to interpret.

    Parameters:
        name: a color name, hex string, or matplotlib color
    Returns:
        a color string matplotlib understands (str)
    '''
    if not isinstance(name, str):
        return name
    key = name.lower().replace(' ', '')
    if key in ('grey', 'gray'):
        return '#BEBEBE'
    m = re.fullmatch(r'gr[ae]y(\d{1,3})', key)
    if m and int(m[1]) <= 100:
        v = int(int(m[1]) * 2.55 + 0.5)    # R's table: gray50 = 127
        return f'#{v:02X}{v:02X}{v:02X}'
    m = re.fullmatch(r'([a-z]+)([1-4])', key)
    if m and m[1] in _X11_BASE:
        r, g, b = (round(c * _X11_SHADE[m[2]]) for c in _X11_BASE[m[1]])
        return f'#{r:02X}{g:02X}{b:02X}'
    return name
