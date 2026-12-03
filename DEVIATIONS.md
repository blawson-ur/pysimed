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
- `ssq`: R 2.1.0 fixed the zero-departure `avgSojourn` and the sojourn
  statistics, and the port follows 2.1.0 (completed jobs only, `numRejections`,
  the per-job lists, `NaN` for an average over no departures). For a run ended
  by `maxTime`, R's `numInSystemN` comes up one entry short of `numInSystemT`
  (a lazily evaluated argument, as in `msq`); the port keeps them equal.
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

## State-aware interarrival and service functions (`ssq`, `msq`)
- As in R 2.1.0, a user's function may take parameters named `time` (or `t`),
  `numInSystem` (or `numInSys`, `numSys`), `numInQueue` (or `numQueue`) and
  `numRejections` (or `rejections`, `numRejects`, `rejects`), matched by name.
  pysimed also accepts the snake_case spellings (`num_in_system`,
  `num_in_sys`, `num_sys`, `num_in_queue`, `num_queue`, `num_rejections`,
  `num_rejects`).
- An unsupported required parameter, or two names for one quantity, raises a
  `TypeError` (R uses `stop`). A positional-only parameter cannot be matched
  by name, so it is treated as unsupported.
- R guesses the queue notation ("M", "G", "D") by reading the first line of
  the function's source; pysimed does not read source, so a long one-line
  function cannot make it fail (see the R bug log).

## The animation of `ssq`
- It is drawn with matplotlib and follows `defaultPlotSSQ` and
  `defaultPlotSkyline` (positions, colors, text, the rejection path, the
  progress bar, `shape`'s curved arrow heads and rounded server). The fonts
  differ, since R and matplotlib use different ones.
- The window is larger than R's (5.5 by 6 inches): the picture is 7.5 by 6.8
  inches, shown 1.1 times larger, with a strip below it for the status line
  and key legend. The width gives long job numbers room, and the height keeps
  R's proportions (`WIDTH`, `HEIGHT` and `ZOOM` in `_ssq_animation.py`).
- Job boxes are taller than R's (half-height 11, R's is 8.25), and a box is
  widened for a long number (R's lets a number of five or more digits touch its
  sides); the font is never shrunk, as in R.
- Jobs waiting in the queue are drawn with an even gap between them (R's touch
  for single digits, and are further apart for two digits).
- The corners of the queue outline are drawn as one mitered line, so they are
  filled (R's separate segments leave a notch).
- The skyline uses R's plot region (the data's range plus 4% each side) and
  R's axis positions, with two changes. The vertical axis stands a little left
  of the data (0.14 inch into the region) so the lines do not run into it, and
  the horizontal axis runs from it to the end of the region. And `y = 0` is
  kept a fixed height above the horizontal axis; R's lower limit
  (`-0.3 * max`) lets `y = 0` sink onto the axis, so the curve crosses it,
  whenever the averages stretch the range (an R bug).
- Stepping is by keys in the window as well as by commands typed in the
  terminal (`n`, `b`, `jump N`, `e`, `q`, `h` and `job N`); R only reads the
  terminal. As in R, `jump N` goes to the arrival of job N, `e` runs to the end
  (with a progress bar), and `q` stops the simulation where it is, the
  statistics being those of the run so far. Closing the window is a `q`.
- The skyline legend always lists "Avg". R's legend leaves it out when the
  system skyline is off (a logical index recycled by `[show]`), although the
  dashed averages are drawn.
- The queue title closes its parenthesis when only `maxInSystem` is finite
  (`M / M / 1  (K = 4)`); R leaves it open.
- `maxEventsPerSkyline` sets how many events the skyline shows (R accepts it
  but does not use it).
- Not provided: `plotQueueFcn`, `plotSkylineFcn` and `respectLayout` (use
  matplotlib directly for other drawings), and `jobImage`, which warns and is
  ignored.
