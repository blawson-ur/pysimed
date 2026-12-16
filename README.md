# pysimed (Simulation Education)

This package contains various functions to be used for simulation
education, including: simple Monte Carlo simulation functions; queueing
simulation functions with optional animation; variate generation
functions capable of producing independent streams and antithetic
variates; separate functions for visualizing/animating (a) event-driven
simulation details of a single-server queue model, (b) a Lehmer
random-number generator, (c) generation of a non-homogeneous Poisson
process via inversion, and (d) random variate generation for various
discrete and continuous distributions; and functions to compute
time-persistent statistics. The package also contains an implementation of
the overlapping batches technique (Su et al., 2024) for constructing
general purpose confidence intervals, even in the presence of correlated
data.  The package also contains two queueing data sets (one fabricated, one
real-world) to facilitate input modeling.

pysimed is a Python port of the R package
[simEd](https://CRAN.R-project.org/package=simEd). As of this version, the R
package's acceptance-rejection (`accrej`) and thinning (`thinning`)
visualizations are not yet included.

## Example

The following example demonstrates use of the `ssq` function, which simulates
an M/M/1 queue with arrival rate λ = 1 and service rate μ = 10/9.    In this way, a
user can begin to experiment with a queueing model immediately, focusing on
higher-level simulation concepts like the impact of number of replications or
choice of initial seed.

```python
from pysimed import ssq

for num in (100, 1000, 10000, 100000):
    output = ssq(maxArrivals=num, seed=8675309, 
                 saveSojournTimes=True, showOutput=False, showProgress=False)
    times = output['sojournTimes']
    avg = sum(times)/len(times)
    print(f"For {num} arrivals, average sojourn is {avg:.3f} (expected: 9)")
```

## Installation

Install the current version of `pysimed` from PyPI using
`pip install pysimed` (Python 3.11 or later).

Note that `pysimed` uses NumPy's implementation of the Mersenne Twister
(MT19937), with streams 2^128 draws apart, to provide independent streams
of uniform(0,1) random numbers (numbered 0 to 127, whereas simEd's are
numbered from 1). It also depends on SciPy for the quantile functions
used in inversion; on Matplotlib for plots and animations; and on tqdm
for progress bars. If any of these is not already installed, the previous
step will install it automatically.

## More examples

The following example demonstrates custom service functions that depend on
simulation state, passed to `msq` simulating a single-queue multiple-server
system.  (By default, the arrival and service processes for both `ssq` and
`msq` use different streams of random numbers, based on the implementation of
the `vexp` variate generator.  In this way, the system sees exactly the same
sequence of arrivals even in the presence of different service models.)

```python
from pysimed import msq, vexp
import numpy as np
import matplotlib.pyplot as plt

def myService(time) -> float:
    if time < 500:
        return vexp(1, rate=0.5, stream=1)
    else:
        return vexp(1, rate=2.0, stream=1)

output = msq(maxTime=1000, seed=8675309, serviceFcn=myService,
             saveAllStats=True, showOutput=False, showProgress=False)
starts = output['startTimes']
services = output['serviceTimes']

# use np.array to get R-like vector abilities
before = np.array(services)[np.array(starts) < 500]
after  = np.array(services)[np.array(starts) >= 500]
print(f"mean before: {np.mean(before):.3f}  mean after: {np.mean(after):.3f}")

# plot the service times based on start time
colors = ['blue' if s < 500 else 'red' for s in starts]
plt.scatter(starts, services, c=colors, s=2)
plt.xlabel("simulation time"); plt.ylabel("service time")
plt.show()

```

<p align="center">
  <img src="https://raw.githubusercontent.com/blawson-ur/pysimed/v0.1.3/docs/images/msq_times.png"
       width="500" alt="Plot of service time vs. simulation time for msq">
</p>

The `oBatch` function implements the overlapping batches technique described
by Su, Pasupathy, Yeh, and Glynn (2024), which allows for general-purpose
confidence interval construction even in the presence of autocorrelated data.
The following example provides an experiment similar to that presented in
Figures 5 and 8 from Chiang et al. (2026).

```python
from pysimed import oBatch, set_seed, ssq
import matplotlib.pyplot as plt
from scipy import stats

set_seed(8675309)
obatch = {'estimate':[], 'lower':[], 'upper':[]}
ttest  = {'estimate':[], 'lower':[], 'upper':[]}
n_vals = list(range(100, 100000, 5000))

for n in n_vals:
    output = ssq(maxArrivals=n, saveSojournTimes=True,
                 showOutput=False, showProgress=True)
    sojourns = output["sojournTimes"]

    # use oBatch to compute confidence interval
    ci = oBatch(sojourns, d=50)
    obatch['estimate'].append(ci['estimate'])
    obatch['lower'].append(ci['conf_int'][0])
    obatch['upper'].append(ci['conf_int'][1])

    # use approach similar to R's t.test (which assumes iid)
    est = sum(sojourns) / len(sojourns)  # mean
    lo, hi = stats.t.interval(0.95, df=len(sojourns) - 1, loc=est,
                              scale=stats.sem(sojourns))
    ttest['estimate'].append(est)
    ttest['lower'].append(lo)
    ttest['upper'].append(hi)

# plot the results -- t-test on the left, oBatch on the right
fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(10, 4))

left.vlines(n_vals, ttest['lower'], ttest['upper'], color="blue", linewidth=1)
left.scatter(n_vals, ttest['estimate'], color="red", s=3)
left.set_title("t-test")

right.vlines(n_vals, obatch['lower'], obatch['upper'], color="blue", linewidth=1)
right.scatter(n_vals, obatch['estimate'], color="red", s=3)
right.set_title("oBatch")

for ax in (left, right):
    ax.axhline(y=9.0, color="black", linewidth=1)   # expected value
    ax.set_xlabel("data size (n)")

left.set_ylabel("mean sojourn time")
plt.show()
```

None of the 20 t-test intervals contains the expected mean sojourn time of 9,
failing in the presence of autocorrelated data (sojourn times).
oBatch is able to handle the autocorrelated data, in general improving as n
(data size) gets larger.

<p align="center">
  <img src="https://raw.githubusercontent.com/blawson-ur/pysimed/v0.1.3/docs/images/ssq_ttest_obatch.png"
       width="700" alt="Confidence intervals via t-test and oBatch for mean sojourn time from ssq">
</p>


Variate inversion can be visualized for several different continuous and
discrete distributions, using static or animated graphics or by stepping
through interactively.

```python
from pysimed import ibinom, inorm, set_seed, vunif
import matplotlib.pyplot as plt

# inversion for the normal
plt.ion()  # matplotlib interactive mode, for drawing on top
vals = inorm([0.1, 0.5, 0.9], mean=10, sd=2)
vals.ax_ecdf.plot([10, 10], [0.2, 0.8], c="green", zorder=10)  # draw on top

# and for the binomial, animated
set_seed(12345)
ibinom(vunif(10), size=7, prob=0.4, plotDelay=0.1)

# ...or interactively
set_seed(12345)
ibinom(vunif(10), size=7, prob=0.4, plotDelay=-1)
```

<p align="center">
  <img src="https://raw.githubusercontent.com/blawson-ur/pysimed/v0.1.3/docs/images/inorm.png"
       width="360" alt="Visualization of normal variate generation">
  <img src="https://raw.githubusercontent.com/blawson-ur/pysimed/v0.1.3/docs/images/ibinom.png"
       width="360" alt="Visualization of binomial variate generation">
</p>

The plots (`vals.ax_cdf`, `vals.ax_pdf`, `vals.ax_ecdf`) are ordinary
Matplotlib axes in data units, so you can draw on them afterward. Two
things to know:

- Give what you draw a high `zorder`, such as `zorder=10`. pysimed's own
  lines and points are drawn at zorders below 10. Otherwise, your drawing
  may be hidden beneath the existing plot drawings.
- In the python interpreter, Matplotlib's interactive mode is off, so the
  window is not automatically redrawn when you draw on it.  Either turn on
  interactive mode first using `plt.ion()` (as in the example above), or
  call `plt.show()` (blocking) or `plt.pause(0.5)` (non-blocking) after drawing.

Non-homogeneous Poisson processes are generated by inverting a unit stationary
Poisson process across the NHPP's cumulative intensity function.  An example
of the inversion visualized:

```python
from pysimed import iNHPP

# visualize using the default trapezoidal intensity
times = iNHPP(seed=8675309)

# visualize using a custom piecewise-linear intensity with "lunch break"
day = {'x': [8, 10, 12, 14, 16, 18, 20, 22],
       'y': [1,  4,  2,  0,  0,  6,  3,  1]}
iNHPP(day, numRealizations=3, plotDelay=-1) # interactive, 3 realizations
```

<p align="center">
  <img src="https://raw.githubusercontent.com/blawson-ur/pysimed/v0.1.3/docs/images/inhpp_default.png"
       width="360" alt="Visualization of default NHPP generation">
  <img src="https://raw.githubusercontent.com/blawson-ur/pysimed/v0.1.3/docs/images/inhpp_custom.png"
       width="360" alt="Visualization of custom NHPP generation">
</p>

Two simple Monte Carlo simulation models are provided:

```python
from pysimed import craps, galileo

craps(10000, seed=8675309)  # estimate of P(win) = 244/495 ~= 0.493

galileo(10000)              # P(sum = 3, ..., 18); first two are nan
```

Two data sets come with the package, loaded on first use:

```python
from pysimed import queueTrace, tylersGrill   # dicts of arrays

queueTrace['arrivalTimes'], queueTrace['serviceTimes']   # 1000 jobs
tylersGrill['arrivalTimes'], tylersGrill['serviceTimes'] # 1434 and 110 times
```

See [`DEVIATIONS.md`](https://github.com/blawson-ur/pysimed/blob/main/DEVIATIONS.md)
for where the port intentionally differs from R.

Every function's help (`help(inorm)`) has an `Examples:` section written as
doctests; `pytest` runs them (with the plots drawn headlessly).
Examples that wait for the keyboard are marked `# doctest: +SKIP`.

## References

Chiang, D., B. Lawson, L. Leemis, and R. Pasupathy (2026). pysimed: A Python
Package for Simulation Education with General-Purpose Confidence Interval
Construction Using oBatch. In *2026 Winter Simulation Conference (WSC)*, Glasgow,
Scotland.

Kudlay, V., B. Lawson, and L. Leemis (2020). Animation for Simulation
Education in R. In *2020 Winter Simulation Conference (WSC)*, Orlando, FL, pp.
3260-3271. https://doi.org/10.1109/WSC48552.2020.9384010.

Lawson, B., and L. Leemis (2017). An R Package for Simulation Education. In
*2017 Winter Simulation Conference (WSC)*, Las Vegas, NV, pp. 4175-4186.
https://doi.org/10.1109/WSC.2017.8248124.

Lawson, B., and L. Leemis (2021). Structuring a Simulation Course Around the
simEd Package for R. In *2021 Winter Simulation Conference (WSC)*, Phoenix, AZ,
pp. 1-12. https://doi.org/10.1109/WSC52266.2021.9715299.

Su, Z., R. Pasupathy, Y. Yeh, and P. W. Glynn (2024). Overlapping Batch
Confidence Intervals on Statistical Functionals Constructed from Time Series:
Application to Quantiles, Optimization, and Estimation. *ACM Transactions on
Modeling and Computer Simulation* 34(2):1-43.
https://dl.acm.org/doi/10.1145/3649437
