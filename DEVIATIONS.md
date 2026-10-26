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

## R plumbing that does nothing, so was dropped
- `hasCDF`, `hasPDF`, `hasECDF` and `ignoreBools`: computed in R but never
  used by `ParseShow`.
- `restorePar`: matplotlib has no global `par` state to restore.
- `...` and the `maxPlotTime` deprecation check.

## New limits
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
