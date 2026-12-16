# Deliberate deviations from the R package

Where the Python port differs from the R code, and why.

## Bugs fixed in the port
- `lehmer`: for a period-1 generator whose seed is the fixed point, R's
  `Xs[2:length(Xs)]` returns `NA`; the port returns the seed.
- `lehmer`: the width of the current-position box used a stale loop variable
  in R; the port uses the current position.
- `ibeta`, `ifd`, `it` and their `v*` generators, with `ncp`: R's non-central
  quantiles come from root-finding on a distribution function that is exact
  only to about 1e-9 in probability, so they differ slightly from the exact
  quantile (checked against the Poisson-mixture distribution function): by
  about 1e-7 in relative terms in the body of the distribution, and up to
  8e-4 in the far tail (`ifd` at u = 1 - 1e-6). The port gets them from scipy,
  which is exact there, so the two differ by those amounts. `it` with `ncp`
  differs more in the lower tail: in relative terms 1e-8 at u = 1e-6, 3e-5 at
  u = 1e-9 and 3e-3 at u = 1e-11 (for `qt(u, 5, 3)`). `ichisq` and `vchisq`
  with an explicit `ncp` (0 included) differ from R by about 5e-14 in the
  body and up to 6e-6 at u = 1 - 1e-12.
- `checkQuants`: R's error message names `q1` twice ("'x' must be less than
  'x'"); the port names both arguments.
- `igamma`: when `rate` is given, R labels the title's beta with `scale`, but
  beta is the rate; the port shows the rate.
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
  The result is a dict keyed by label (`'25%'`) in place of a named vector;
  the labels are R's names (`100 * p` to 15 significant digits, then `%`).
  A repeated probability raises an error, since a dict cannot hold a label
  twice (R returns both, though only the first can be reached by name).
- `msq`: R 2.1.0 fixed the sojourn statistics (earlier versions took the wait
  plus service of the first jobs *started*, not those that *departed*), and
  the port follows 2.1.0: completed jobs only (found, as in R, by `start +
  service <= end time`, with R's warning when that disagrees with
  `numDepartures` because completions tie at the end), `numRejections`,
  `rejected` and `startTimes`, `NaN` averages when no job completed, and
  `serverShare` over the completed jobs. The result names are R 2.1.0's
  (`numArrivals`, `numDepartures`; `entryTimes` is gone and `balked` is now
  `rejected`).
- `ssq`: R 2.1.0 fixed the zero-departure `avgSojourn` and the sojourn
  statistics, and the port follows 2.1.0 (completed jobs only, `numRejections`,
  the per-job lists, `NaN` for an average over no departures). For a run ended
  by `maxTime`, R's `numInSystemN`, `numInQueueN` and `serverStatusN` each
  come up one entry short of their times (a lazily evaluated argument, as in
  `msq`); the port keeps each series as long as its times.
- `msq`: R's per-server status series (`serverStatusT`/`N`) begin with a
  duplicate (0, 0) point; the port has a single one. For a run ended by `maxTime`, R's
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

## Discrete quantiles (`ibinom`, `igeom`, `inbinom`, `ipois` and their `v*` generators)
- The quantile function is R's: R lowers p by a relative fuzz of
  8 * DBL_EPSILON before searching, so a `u` at (or up to 8 ulps above) a
  jump F(k) gives k, and `qgeom` is R's closed form. The geometric agrees
  with R everywhere; for the others, a `u` within a few ulps of R's switch
  point (within about 80 for `binom(1000, 0.5)` far in its tails) can still
  give a value one apart from R's, since scipy's distribution functions and
  R's differ in their last bits there. A drawn `u` is never that close.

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

## Continuous i* functions (`ibeta`, `icauchy`, `ichisq`, `iexp`, `ifd`, `igamma`, `ilnorm`, `ilogis`, `inorm`, `it`, `iunif`, `iweibull`)
- Parameters R leaves without a default (`shape1`, `df`, `shape`, ...) must
  follow `u`, which has one; Python cannot express that, so they default to
  `None` and a missing one raises `TypeError`. The same goes for `ncp`
  (R tests `missing(ncp)`): `None` is the central distribution. `iunif`'s
  `min` and `max` keep R's names, shadowing the builtins inside the function.
- `ncp` must be non-negative for `ibeta` and `ifd`; R has no check there and
  returns `NaN`. (`ichisq` and `it` check it, as in R.)
- scipy has no noncentral beta; it is built from the noncentral F, and agrees
  with R's `dbeta`/`pbeta`/`qbeta` with `ncp` to about 1e-7 (the quantiles
  of `it` with `ncp` differ more in the lower tail; see "Bugs fixed in the
  port").
- `igamma`: `rate` and `scale` are alternatives, as in R (both must agree,
  tested exactly as R does: `rate != 1 / scale`).
- `it` (central): far in the tails, where scipy's quantile is wrong (+inf for
  `df = 5` at `u = 1e-300`, a false plateau of -4.7e153 for `df = 0.5`), the
  tail expansion F(t) = K |t|^-df / df, exact to double precision there, is
  used instead, giving R's values. R's own `qt` is slightly off at the very
  extremes (about 1e-5 relative for `df = 2.5` at `u = 1e-300`, and for
  `df = 0.5` at `u = 1 - 1e-12`); those are not reproduced.
- R stops with "need finite 'ylim' values" when the density is infinite at a
  plotted limit (e.g., `igamma(shape = 0.5)` or `ibeta` with shapes below 1,
  whose default or chosen quantile is 0 or 1); the port raises a `ValueError`
  that says so.
- Titles are as R's, with mathtext for the Greek letters, e.g.
  `Student's t ($\nu$ = 5, $\mu$ = 10)`.

## Discrete i* functions (`igeom`, `inbinom`, `ipois`)
- `ipois`'s parameter is `lambda_`: R's `lambda` is a Python keyword.
- `inbinom`: `size` must be positive (R's check allows 0, though its help says
  strictly positive, and a size of 0 cannot be plotted). With `mu` the success
  probability is `size / (size + mu)`, as in R.
- `igeom` counts failures before the first success (from 0, as R does); it is
  built on scipy's negative binomial with size 1, since scipy's `geom` starts
  at 1. `prob` of exactly 1 is refused, as R's `checkVal` does.
- Everything said above for `ibinom` applies: dictionaries for counts, the
  dashed vertical stopping at the riser's bottom, the window sizes, and so on.

## The other v* generators
- Following `vunif`, `vexp` and `vbinom`: `stream` defaults to 0 (R's default,
  `NULL`, draws from R's own generator), and `asDict` gives `u` and `x` (R's
  list also holds a `quantile` function and a `text` title).
- As in the i* functions, `ncp` (`vbeta`, `vchisq`, `vfd`, `vt`), `rate` and
  `scale` (`vgamma`), and `prob` and `mu` (`vnbinom`) default to `None`, which
  stands for R's `missing()`; an explicit `ncp = 0` takes the noncentral
  path, as in R. `vpois`'s parameter is `lambda_` (a Python keyword).
- `vnbinom`: `size` must be positive (R's check allows 0).
- `vbeta`: the noncentral beta is built from scipy's noncentral F, as for
  `ibeta`.

## oBatch
- Written after R 2.1.0's `oBatch` (and checked against it: the estimate, the
  standard error and the interval agree to rounding error). `theta` is
  `np.mean`, `np.quantile`, `"mean"` or `"quantile"` (R: `mean`, `quantile`,
  or those names); the result is a dict with `estimate`, `standard_error` and
  `conf_int` (a tuple), where R has `estimate`, `standard.error` and
  `conf.int`. The checks and their messages are R's; a bad `q` or `d` raises
  the same kind of error as the other functions (`TypeError`/`ValueError`).
- `conf_level` is an addition (R 2.1.0's `oBatch` has no such argument), named
  in the WSC 2026 paper as the alternative to `alpha` (1 - `alpha`). Like
  `alpha`, it is not used yet: the critical value is fixed for OB-I, and a
  value other than `None` is ignored, with a warning.

## ssqvis
- The simulation is R's event loop, written as a generator that yields the
  whole window (a `VisFrame`) at each of R's pauses (`PauseCurrPlot`): a run
  with 4 arrivals has the same 58 pauses as R's, plus a final "Execution
  Finished" picture. Its results equal `ssq`'s for the same seed (same streams
  and draws), including the series (see the next item), and it is checked
  against `ssq` rather than against R's own `ssqvis` output.
- As for `ssq`, the series of a run ended by `maxTime` are extended to
  `maxTime` and equal in length (R's `numInSystemN` is one short and its
  skyline stops at the last event); the tables' time averages cover the same
  series. A run quit before anything happened reports 0 for the time averages
  (as R) and `NaN` for `avgWait` and `avgSojourn` (R gives 0 or the wait of a
  job still in service).
- `seed` must be a positive integer (R's `ssqvis` check is `minex = 1`, which
  refuses `seed = 1`; `ssq` uses `minex = 0`).
- The window is 7.2 by 7.85 inches (R's is 5.5 by 6, with the same
  proportions) with a strip below for the status line; fonts are somewhat
  smaller relative to the boxes, as matplotlib's default font is wider than
  R's. The skyline is `SkylinePanel` (shared with `ssq`), so its y range,
  legend and axes differ a little from R's `PlotSkyline`.
- The title of the inversion plot reads `Exp (λ = 1)`; R prints the raw
  expression (`"Exp (" ~ lambda ~ "=" ~ 1 ~ ")\n"`). "Mininum" in R's chyron
  is spelled "Minimum".
- The calendar time shown is the exact value (R makes it a rounded string with
  `pround`, and later compares such strings: `arr1 < cmp1` for the next event
  is a text comparison); the next event is encircled by the numeric comparison.
- Stepping: `jump N` goes to the first step of the Nth arrival, `e` runs to
  the end and `q` stops where it is, as in R. After `e` or a jump, the steps
  skipped are not built, so going back from there shows the step before the
  skip. "Back" (new) otherwise works as in `ssq`.
- The number of slots in the queue follows the width of the newest job's box
  (7 until a number has 4 digits, then fewer). R takes one slot away at each
  power of ten (at job 10, 100, ...), which respaces the whole queue as job 10
  arrives although the boxes have not changed.
- The inversion plot and the timeline use one horizontal width for the
  interarrival and the service time (the widest of the two processes' 0.01 to
  0.99 quantile ranges), so the scale does not change from one to the other;
  R uses each process's own range.
- The final window's time-persistent statistics run to the end of the
  simulation, so they agree with the returned and printed statistics. R's
  final table, for a run that ends at `maxTime`, stops at the last event
  before it (`drawCurrStatsTable` backs `timesPos` up by one), so it differs
  slightly from R's own summary (e.g., 5.850 against 5.849 for
  `maxTime=100, seed=12345`); an R bug, reported separately.
- The timeline's dots are teal for arrivals and orange for completions (R's
  new and old times are white and grey), and the window is laid out wider than
  R's, with the top pane and the queue stretched to R's pixel proportions.
- Not provided: custom interarrival and service functions, `maxInSystem` and
  the `D` type (as in R's `ssqvis`), and `jobImage` (warns and is ignored).
- New `showProgress` (default `True`), as in `ssq` and `msq`: a progress bar
  while the simulation runs to its end (after `e` or a jump, or with
  `plotDelay=0`); R's `ssqvis` has no such argument.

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
  `sturges`, with `pretty()` break points) so plots look familiar; the class
  counts are R 4.6's `nclass.FD` (on the data rounded to 5 significant
  digits) and `nclass.scott`.
- The printed summary of `ssq`, `msq` and `ssqvis` has R's digits
  (`signif(x, 5)`, and the end time `round(t, 5)`, written as R's `paste`
  writes them), as `name: value` lines on standard output; R's `message`
  writes `$name [1] value` to standard error.
- `plot_delay > 5` warns through `warnings` instead of `message`.

## Not yet ported
- `accrej` (acceptance-rejection) and `thinning` (a non-homogeneous Poisson
  process by thinning), and saving an animation to a GIF or MP4 file (which
  R does not have either), are not in the first release.
- `inorm` darkens dashed lines where many `u` values pile up (more than 100
  values); omitted for now.
- The histogram of variates under the cdf axis is drawn in axes-fraction
  units rather than R's `strheight`-based stacking.
- `msq`: `plotQueueFcn`, `plotSkylineFcn` and `axes` (and `jobImage`, as in
  `ssq`) are accepted and checked, but warn that they are not yet available
  and are ignored.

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
- `msq`'s `serverSelection` takes a unique prefix of a code (`'LR'`, `'C'`),
  as R's `match.arg` does, but in either case (R's is case-sensitive, so it
  refuses `"lru"`).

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
- An `interarrivalFcn` or `serviceFcn` that is not a function raises a
  `TypeError`; R checks `typeof(...) != "closure"` and silently uses the
  default distribution instead.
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
  R's proportions (`WIDTH`, `HEIGHT` and `ZOOM` in `_queue_common.py`).
- The server shows the completion time as well as the service time (`s_i`
  above the job in service and `c_i` below it, as in `ssqvis`), and is taller
  (half-height 40, R's is 30) and wider (its left end stays beside the queue,
  its right end moves from 170 to 171, and the departure path moves with it, ending at 193.2 so the gap from its tip to the border equals the gap from the border to the entering job). The queue and the server stand 9 units left of R's, which leaves room for the job that has just left to sit beside the server with the arrowhead showing beyond it, even for a 4-digit number
  so that a long completion time such as `c_9945 = 10000.234` stays inside.
  R shows only `s_i`.
- The progress bar sits at the bottom of the panel (its bottom just inside the
  border), where R's is 10 units up, and the clock is lowered (to 159.43, R's
  is 165) so that the room above it equals the room between the "n(t)" text
  and the bar. (`msq` too: R's clock is at 160 there, and R's bar touches the
  lowest of four servers.)
- Job boxes are taller than R's (half-height 11, R's is 8.25), and a box is
  widened for a long number (R's lets a number of five or more digits touch its
  sides); the font is never shrunk, as in R.
- Jobs waiting in the queue are drawn with a gap between them (R's touch for
  single digits). All the boxes are as wide as the newest job's number needs
  (at least 5.4 either side), and the number of slots follows from that width
  (8 for numbers up to 3 digits, then fewer). R takes a slot away at each
  power of ten (at job 10, 100, ...), which respaces the whole queue as job 10
  arrives although the boxes need be no wider. (`msq` does the same.)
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
- The skyline's horizontal axis leaves off a last tick (and number) beyond the
  data, and is labeled `t` just beyond its right end, as in `ssqvis`; the axis
  always ends where the curves stop drawing, so its length does not change
  from frame to frame. (`msq` too.)
- The skyline's vertical axis is placed so that the white space from the
  window's left edge to the left of its numbers equals that from where the
  curves stop to the window's right edge; the curves therefore start a little
  to the right of the axis, further in than the queue picture's left border.
  (`msq` too.)
- The skyline's horizontal axis line begins at 0 while 0 is the first time
  shown (it extends left, to the vertical axis, only once the times have
  shifted), and a time and tick left of where the line begins is not drawn. A
  skyline with nothing plotted yet has a vertical axis labeled 0 and 1. (R
  draws the axis line from the left of the plot, and its tick labels, even
  where they stand alone.) Applies to `ssq`, `msq` and `ssqvis`.
- The skyline legend always lists "Avg". R's legend leaves it out when the
  system skyline is off (a logical index recycled by `[show]`), although the
  dashed averages are drawn.
- The queue title closes its parenthesis when only `maxInSystem` is finite
  (`M / M / 1  (K = 4)`); R leaves it open.
- Not provided: `plotQueueFcn`, `plotSkylineFcn` and `respectLayout` (use
  matplotlib directly for other drawings), and `jobImage`, which warns and is
  ignored.

## The animation of `msq`
- It follows `defaultPlotMSQ` (stacked servers with their nested outlines, the
  job and completion time `c_i = t` in each, the smaller progress bar for more
  than six servers) and shares the window, the recorder, the stepping
  commands, the skyline and the changes listed for `ssq`. The skyline's
  "Server" line is the number of busy servers.
- A long queue shows its first waiting jobs, "...", and the newest job. R
  decides a queue is too long by comparing the length of the whole system with
  the number of slots, but counts the slots from the first *waiting* job, so
  with several servers it draws the dots (and loses a job) while the queue
  still fits, and can leave out the newest job; the port compares the number
  of jobs waiting.
- The text in the servers is 1.25 times R's sizes (R's leave the boxes looking
  empty); the job number is scaled down for 24 or so servers, whose boxes are
  short.
- With 4 servers the boxes fill the stack's height, as R's formula does from
  5 servers on (R's own for 4 leaves them short, with a wide white gap between).
- The servers' outlines end at x=180 (R's: 184), and the job that has just left
  sits just right of the servers' boxes (x of at least 182.5 for a short
  number; with one or three servers a server box is at its height), so it
  touches neither a server nor the arrowhead, and the departure arrow starts at their right
  side, not inside them as R's does (so that it crossed the outline), and the queue
  shows at most 7 jobs (R's 8 hang out of the queue's lines on the left once
  the job numbers have 3 digits).
- Not provided: `plotQueueFcn`, `plotSkylineFcn`, `axes` and `jobImage`; each
  warns and is ignored.

## Data sets
- `queueTrace` and `tylersGrill` are loaded on first use from
  `from pysimed import queueTrace, tylersGrill` (as the `v*` generators are).
  Each is a dict with the keys `'arrivalTimes'` and `'serviceTimes'` (R's `$`
  becomes brackets) holding read-only NumPy arrays; R's `queueTrace` is a data
  frame (though its help says a list), here a dict like `tylersGrill`, whose two
  vectors have different lengths. `tylersGrill`'s times are integers, as in R.
- R's help example for `queueTrace` returns the first time on every call (it
  assigns with `<-` inside the function); the port's example returns each time
  in turn, starting over at the end.

## `sample`, `craps` and `galileo`
- `sample` has `stream` default 0 and no `NULL` (R's `NULL` calls
  `base::sample`, with base R's generator), as for the `v*` generators: the
  variates always come from a stream (0 to 127; R has 25, numbered 1 to 25,
  though its help says 1 to 100). `antithetic` therefore always applies.
  Under `BENCHMARK=TRUE` the streams are R's, so a stream is 0 to 24 there,
  and the results equal R's for the same seed and stream (R's stream k is
  k - 1 here).
- `sample`'s `x` is a positive whole number (the items 1..x), any other single
  number or a string (the one item), or a list, tuple, range, 1-D array or
  dict; there are no R data frames (a DataFrame is refused). An array in
  gives an array out, a dict in gives a dict of the chosen pairs (its `prob`
  follow its keys' order; `replace=True` is refused, as a dict cannot hold a
  pair twice), otherwise a list. With `size=1` given explicitly the item
  itself is returned, not a one-item list (R returns a length-1 vector, which
  is the same thing in R).
- `sample` accepts `prob` summing to 1 within 1e-9; R tests the sum exactly
  (`sum(prob) != 1`) and so refuses valid weights such as ten values of 0.1.
  R leaves the last running sum as rounded at the start, so a draw beyond it
  gives `NA`; the port makes it 1. Removing an item with weight 1 does not
  divide by zero.
- `craps` and `galileo` roll their dice with stream 0 (R uses `base::sample`,
  with base R's generator). Under `BENCHMARK=TRUE` they call R's
  `base::sample(1:6, 1)`, so a seed gives R's numbers. `galileo` returns a
  list of 18 floats with `nan` for the two impossible sums, as R's `NA`.


## `iNHPP`
- `intensityFcn` is a table of two columns given as a dict of two lists, a
  list of `(time, rate)` pairs, an array with two columns, or a DataFrame
  (anything with `to_numpy`; pandas is not a dependency). R takes a
  `data.frame`. The default is the dict `dict(x=(0, 2, 4, 6), y=(0, 2, 2, 0))`.
- `respectLayout` and `restorePar` (R's `par` plumbing) are replaced by `axes`,
  as in the `i*` functions; `...` is replaced by Python's own refusal of an
  unknown argument (a `TypeError`, where R stops with "Unknown argument").
- New `showProgress` (default `True`): a progress bar over the realizations
  when `plot=False` and `numRealizations` is more than 5 (R has none).
- The Exp(1) variates come from stream 0, R's stream 1 (the streams are
  0-based here). Under `BENCHMARK=TRUE` the event times equal R's.
- The result is a list (of times, or of such lists) that also has the
  attributes `fig`, `ax_if`, `ax_inversion` and `ax_realization`
  (`NhppResult`), as the `i*` functions' `InversionResult` does.
- `maxInvPlotted` must be at least 3 (as in the `i*` functions); R's check is
  "greater than 2", the same.
- The subtitle's size shrinks so that the longest one fits the window; R's
  has a fixed size (smaller only with three plots).
- The message about a long run (more than 500 steps) goes to standard error
  through `print`; `plotDelay > 5` warns through `warnings`.
- The header is drawn by the window (as for the `i*` functions), and changes
  with the step.
