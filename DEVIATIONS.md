# Deliberate deviations from the R package

Where the Python port differs from the R code, and why.

## Bugs fixed in the port
- `lehmer`: for a period-1 generator whose seed is the fixed point, R's
  `Xs[2:length(Xs)]` returns `NA`; the port returns the seed.
- `lehmer`: the width of the current-position box used a stale loop variable
  in R; the port uses the current position.
- `checkQuants`: R's error message names `q1` twice ("'x' must be less than
  'x'"); the port names both arguments.
- `igamma` (when built): R labels the second title parameter beta with
  `scale`, but beta is the rate; the port will label it correctly.
- Discrete counts (when built): R sizes count arrays with `getQuantile(0.999)`,
  which an unbounded distribution's sample can exceed; the port uses
  dictionaries.
- `sdTPS`: R computes the variance as the mean of squares less the square of
  the mean, which rounding can push slightly negative (giving `NaN`) or leave
  slightly positive for a constant (about 6e-8); the port uses the equivalent
  two-pass formula, which avoids the cancellation and is never negative.
- `quantileTPS`: R overwrites the last cumulative time with `times[nt]`, which
  is the observation period only when the first time is 0; the port uses the
  period itself. Probabilities outside [0, 1] raise an error (R returns `NA`).
  The result is a dict keyed by label (`'25%'`) in place of a named vector.
- `msq`: R reports `sojournTimes` as the wait plus service of the first jobs
  *started*, one per departure, which are not the jobs that *departed* when a
  later job finishes first (several servers); the port reports the jobs that
  departed, in order of starting (identical for one server).
- `ssq`: with no departures R's `[1:numDepartures]` is `[1:0]`, which selects
  the first job, so `avgSojourn` is that job's sojourn time (verified); the
  port gives `NaN` and an empty `sojournTimes`. For a run ended by `maxTime`,
  R's `numInSystemN` comes up one entry short of `numInSystemT` (a lazily
  evaluated argument, as in `msq`); the port keeps them equal.
- `msq`: R's per-server status series (`serverStatusT`/`N`) begin with a
  duplicate (0, 0) point; the port has one. For a run ended by `maxTime`, R's
  `numInSystemN` and `numInQueueN` come out one entry shorter than their times
  (it reads `numsInSys[timesPos]` after incrementing `timesPos`, getting `NA`,
  which is dropped); the port keeps each series as long as its times (the
  averages are the same).
- `msq`, `serverSelection = "RAN"` with one server: R's random draw comes from
  the service stream, so it changes the service times; the port makes no draw.

## R plumbing that does nothing, so was dropped
- `hasCDF`, `hasPDF`, `hasECDF` and `ignoreBools`: computed in R but never
  used by `ParseShow`.
- `restorePar`: matplotlib has no global `par` state to restore.
- `...` and the `maxPlotTime` deprecation check.

## New limits
- `msq`: `numServers` is at most 24 (as in R, whose 25 streams include one for
  random server selection). Times returned by a user's interarrival or service
  function must be finite and non-negative (R does not check).
- `lehmer`: `m` must be less than 1000. R has no limit, but the entire
  period is found, returned and drawn, so very large moduli are not useful.
  A prime `m` is suggested (it is needed, along with a primitive-root `a`,
  for a period of `m - 1`) but not required.
- `lehmer`: `num_steps` may be at most 10000 (ten times the longest possible
  cycle); an unbounded interactive run stops at 10000 steps.

## Names
- Parameters of the user-facing simEd-like functions use R's camelCase names
  (`numSteps`, `plotDelay`, `minPlotQuantile`, `showCDF`, ...); internal and
  private functions use snake_case. `respectLayout` is replaced by `axes`.

- The generators' `asDict` argument (returns the uniforms with the variates, for
  visualizing inversion) corresponds to `asList` in R's simEd; a Python dict
  is returned in place of an R list.

## Discrete i* functions (`ibinom`)
- With many `u` values R's final-only plot is incomplete: it jumps straight to
  the last step and so misses the variate dots drawn at earlier steps. Here
  every step is drawn from its own state, so the final plot always shows all
  the dots.
- Stacks of equal variates are counted with dictionaries; R sizes arrays from
  `qbinom(0.999)`, which an unbounded distribution's sample can exceed.
- The dashed vertical stops at the bottom of the step's riser, F(x - 1), for
  every minimum plotted value; R's index for it is only right when the
  minimum is 0.
- The ecdf is extended to the right end of the axis at its own last level; R's
  extension segment used the largest variate (not 1) as its height.
- R's odd `clip(-20, 1, ...)` before the variate stack is not reproduced.
- `populationColor` defaults to `grey`, as in `ibinom`, not `PlotDiscrete`'s
  `grey3`; `animateAll`, which nothing uses, is dropped.
- `size` and `prob` follow `u` in R's argument order but are required, which
  Python cannot express after a default, so they default to `None` and a
  missing one raises `TypeError`.
- The i* windows open larger the more plots they hold (5 x 6 inches for one,
  5.4 x 7 for two, 5.8 x 8 for three); R always opens 5 x 6. Spacing (the
  margins, header, gaps, legend) is in inches, so it does not stretch.
- The plots are spaced so the stack of variate dots fits (a wider gap under
  the cdf plot, or more room below it when it is the last plot).
- The pmf plot's axes are `vals.ax_pdf`, shared with the continuous
  functions' pdf plot.
- Titles read `Binomial (n = 7, p = 0.4)`, without R's spaces inside the
  parentheses (as for `inorm`).

## Different mechanism, same intent
- `respectLayout` becomes `axes=`: pass one Axes per plot shown.
- The console prompt becomes keys pressed in the plot window: next,
  **back** (new), jump, end, help, quit. The terminal still works too, as in
  R: type a command and press ENTER (`ENTER`/`n` next, `b` back, `j N`
  jump, `e` end, `h` help, `q` quit); each step is reported there. The R
  `latest` command is replaced by a status line showing `u -> x`, and the R
  console progress bar is dropped.
- Default `u`: one value of `vunif(1)` (stream 0 of the package's generator,
  reproducible after `set_seed`); R uses `runif(1)` from its own generator.
- R color names (`red3`, `grey`, `gray50`, ...) are translated for matplotlib.
- Histogram breaks reproduce R's `hist` rules (`fd`, then `scott`, then
  `sturges`, with `pretty()` break points) so plots look familiar.
- `plot_delay > 5` warns through `warnings` instead of `message`.

## Not yet ported
- `inorm` darkens dashed lines where many `u` values pile up (more than 100
  values); omitted for now.
- The histogram of variates under the cdf axis is drawn in axes-fraction
  units rather than R's `strheight`-based stacking.
- `msq`: the animation (`animate`, `showQueue`, `showSkyline*`, `plotDelay`,
  `jobImage`, `plotQueueFcn`, `plotSkylineFcn`, `axes`) is accepted and checked
  as in R, but only warns that it is not yet available; the simulation runs.

## Argument checks
- Every argument is checked by one function, `validate` (a port
  of R's `checkVal`, with the type named in the call). The wording of the
  range errors is R's.
- Infinity is refused unless the argument may be infinite (`maxTime`,
  `maxArrivals`, `maxDepartures`, `maxInSystem`). R's `checkVal` lets `Inf`
  through for any number, so `inorm(mean = Inf)` passes its check and fails
  later; the port refuses it at once.
- An integer argument takes any whole number, as in R: `seed = 1e6` and
  `m = 1e3` are accepted and used as integers (an earlier version of the
  port refused a float for `lehmer` and the seeds).
- R's `checkVal` has a `define` argument that is passed at some call sites
  but never reaches the message; the port has no equivalent.
