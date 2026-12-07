# pysimed

Discrete-event simulation tools with animated visualizations.

```python
from pysimed import ibinom, inorm, lehmer, vunif

lehmer(a=13, m=31, seed=1, plotDelay=-1)     # step with the keyboard

vals = inorm([0.1, 0.5, 0.9], mean=10, sd=2)  # inversion for the normal
vals.ax_ecdf.plot([10, 10], [0.4, 0.6])       # draw on the plots afterward

ibinom(vunif(10), size=7, prob=0.4)           # ... and for the binomial
```

In an interactive plot press `h` for the keys: arrows or ENTER to step,
`j` to jump, `e` for the end, `q` to quit. The terminal works too: type
`b`, `j 12`, `e`, `q`, ... and press ENTER (ENTER alone steps forward).

Monte Carlo simulations and sampling use the same streams:

```python
from pysimed import craps, galileo, sample

craps(10000, seed=8675309)             # estimate of P(win) = 244/495
galileo(10000)                         # P(sum = 3, ..., 18); first two are nan
sample(5, stream=1)                    # a permutation of 1, ..., 5
```

Two data sets come with the package, loaded on first use:

```python
from pysimed import queueTrace, tylersGrill   # dicts of arrays

queueTrace['arrivalTimes'], queueTrace['serviceTimes']   # 1000 jobs
tylersGrill['arrivalTimes'], tylersGrill['serviceTimes'] # 1434 and 110 times
```

See `DEVIATIONS.md` for where the port intentionally differs from R.

Every function's help (`help(inorm)`) has an `Examples:` section written as
doctests; `pytest` runs them (with the plots drawn headlessly), so they stay
correct. Examples that wait for the keyboard are marked `# doctest: +SKIP`.
