# Make tests/data/parity_r_cases.json: what R 2.1.0's simEd gives for a grid of
# calls, which tests/test_parity.py compares with pysimed's results.
#
#   Rscript tests/data/make_parity_cases.R        (from the repository root)
#
# Streams are R's (1-based); the test converts to pysimed's (0-based).

suppressMessages({library(simEd); library(jsonlite)})
pdf(NULL)                       # no plot files

cases <- list()
add <- function(kind, id, spec, result) {
  cases[[length(cases) + 1]] <<- list(kind = kind, id = id, spec = spec,
                                      result = result)
}

##########################################################################
# v* generators: seeded, then drawn from a stream (compared only when
# pysimed uses R's generator, BENCHMARK=TRUE)
V <- list(
  list("vunif",    list(min = -2, max = 5)),
  list("vexp",     list(rate = 0.3)),
  list("vnorm",    list(mean = 3, sd = 2)),
  list("vbeta",    list(shape1 = 2, shape2 = 5)),
  list("vbeta",    list(shape1 = 3, shape2 = 1, ncp = 2)),
  list("vcauchy",  list(location = 1, scale = 2)),
  list("vchisq",   list(df = 4)),
  list("vchisq",   list(df = 3, ncp = 2)),
  list("vfd",      list(df1 = 5, df2 = 7)),
  list("vfd",      list(df1 = 1, df2 = 2, ncp = 10)),
  list("vgamma",   list(shape = 3, rate = 2)),
  list("vgamma",   list(shape = 5, scale = 3)),
  list("vlnorm",   list(meanlog = 1, sdlog = 0.4)),
  list("vlogis",   list(location = 2, scale = 0.7)),
  list("vt",       list(df = 6)),
  list("vt",       list(df = 5, ncp = 3)),
  list("vweibull", list(shape = 2, scale = 0.5)),
  list("vbinom",   list(size = 12, prob = 0.3)),
  list("vgeom",    list(prob = 0.2)),
  list("vnbinom",  list(size = 10, prob = 0.25)),
  list("vnbinom",  list(size = 10, mu = 10)),
  list("vpois",    list(lambda = 7))
)
for (v in V) {
  for (variant in list(list(stream = 1, anti = FALSE, aslist = FALSE),
                       list(stream = 4, anti = TRUE,  aslist = FALSE),
                       list(stream = 2, anti = FALSE, aslist = TRUE))) {
    seed <- 20260101
    set.seed(seed)
    args <- c(list(n = 6), v[[2]], list(stream = variant$stream,
                                       antithetic = variant$anti,
                                       asList = variant$aslist))
    res <- do.call(v[[1]], args)
    if (variant$aslist) res <- list(u = res$u, x = res$x)
    add("v", paste0(v[[1]], "-", paste(names(v[[2]]), collapse = "+"), "-s",
                    variant$stream, if (variant$anti) "-anti" else "",
                    if (variant$aslist) "-list" else ""),
        list(fn = v[[1]], args = v[[2]], n = 6, seed = seed,
             stream = variant$stream, antithetic = variant$anti,
             aslist = variant$aslist), res)
  }
}

##########################################################################
# i* functions: variates for given u (R's quantile function, exactly)
U <- c(1e-6, 0.001, 0.01, 0.2, 0.5, 0.77, 0.99, 0.999, 1 - 1e-6)
I <- list(
  list("iunif",    list(min = -10, max = 10)),
  list("iexp",     list(rate = 3)),
  list("inorm",    list(mean = 3, sd = 2)),
  list("ibeta",    list(shape1 = 2, shape2 = 5)),
  list("ibeta",    list(shape1 = 3, shape2 = 1, ncp = 2)),
  list("icauchy",  list(location = 3, scale = 1)),
  list("ichisq",   list(df = 3)),
  list("ichisq",   list(df = 3, ncp = 2)),
  list("ifd",      list(df1 = 5, df2 = 5)),
  list("ifd",      list(df1 = 1, df2 = 2, ncp = 10)),
  list("igamma",   list(shape = 5, scale = 3)),
  list("igamma",   list(shape = 2, rate = 4)),
  list("ilnorm",   list(meanlog = 5, sdlog = 0.5)),
  list("ilogis",   list(location = 5, scale = 0.5)),
  list("it",       list(df = 4)),
  list("it",       list(df = 5, ncp = 10)),
  list("iweibull", list(shape = 2, scale = 0.5)),
  list("ibinom",   list(size = 10, prob = 0.3)),
  list("igeom",    list(prob = 0.25)),
  list("inbinom",  list(size = 10, prob = 0.25)),
  list("inbinom",  list(size = 10, mu = 10)),
  list("inbinom",  list(size = 2.5, prob = 0.4)),
  list("ipois",    list(lambda = 5))
)
for (i in I) {
  res <- do.call(i[[1]], c(list(u = U), i[[2]], list(plot = FALSE)))
  add("i", paste0(i[[1]], "-", paste(names(i[[2]]), collapse = "+")),
      list(fn = i[[1]], args = i[[2]], u = U), res)
}

# i* functions, seeded: R's default u is runif(1), but u = vunif(1) (R's
# stream 1) is what pysimed uses, so give R that; two calls in a row continue
# the stream (compared only when pysimed uses R's generator, BENCHMARK=TRUE)
for (i in I) {
  seed <- 20260102
  set.seed(seed)
  res <- c(do.call(i[[1]], c(list(u = vunif(1, stream = 1)), i[[2]],
                             list(plot = FALSE))),
           do.call(i[[1]], c(list(u = vunif(1, stream = 1)), i[[2]],
                             list(plot = FALSE))))
  add("iseed", paste0(i[[1]], "-", paste(names(i[[2]]), collapse = "+")),
      list(fn = i[[1]], args = i[[2]], seed = seed), res)
}

##########################################################################
# oBatch on random series
for (k in 1:4) {
  set.seed(100 + k)
  n <- c(10, 37, 100, 1000)[k]
  y <- if (k %% 2) rexp(n) else cumsum(rnorm(n)) / 10 + rnorm(n)
  for (opt in list(list(), list(d = 2), list(d = 5),
                   list(theta = "quantile", q = 0.5),
                   list(theta = "quantile", q = 0.9, d = 3))) {
    args <- opt
    if (!is.null(args$theta)) args$theta <- quantile
    if (k == 1 && !is.null(opt$d) && opt$d > 2) next  # too few for batching
    res <- tryCatch(do.call(oBatch, c(list(y = y), args)),
                    error = function(e) NULL)
    if (is.null(res)) next
    add("oBatch", paste0("k", k, "-", length(cases)),
        list(y = y, opt = opt), res)
  }
}

##########################################################################
# time-persistent statistics
for (k in 1:5) {
  set.seed(200 + k)
  m <- c(2, 5, 20, 100, 1000)[k]
  times <- c(0, cumsum(rexp(m - 1)))
  numbers <- sample(0:6, m, replace = TRUE)
  probs <- list(c(0, 0.25, 0.5, 0.75, 1), c(0.1, 0.9), c(0.5), c(0, 1))
  add("tps", paste0("k", k),
      list(times = times, numbers = numbers, probs = probs),
      list(mean = meanTPS(times, numbers), sd = sdTPS(times, numbers),
           quantile = lapply(probs, function(p)
             as.numeric(quantileTPS(times, numbers, probs = p)))))
}

##########################################################################
# lehmer: the period found, including the degenerate generators
L <- list(c(13, 31, 1), c(13, 31, 7), c(3, 16, 5), c(12, 20, 7), c(4, 6, 1),
          c(6, 9, 3), c(8, 30, 7), c(7, 11, 1), c(2, 11, 1), c(16, 31, 3),
          c(5, 8, 2), c(10, 17, 1), c(21, 100, 9))
for (l in L) {
  res <- suppressMessages(lehmer(a = l[1], m = l[2], seed = l[3],
                                 animate = FALSE))
  add("lehmer", paste(l, collapse = "-"), list(a = l[1], m = l[2], seed = l[3]),
      as.numeric(res))
}

##########################################################################
# the numbers the i* plots are built on: pretty() and hist()
set.seed(300)
for (k in 1:8) {
  lo <- c(0, -3.7, 12, 0.001, -100, 5, 0, 1e-4)[k]
  hi <- c(1, 4.2, 12.9, 0.0087, 250, 5.5, 1e5, 3e-4)[k]
  add("pretty", paste0("k", k), list(lo = lo, hi = hi),
      pretty(c(lo, hi), n = 5))
}
for (k in 1:6) {
  n <- c(5, 12, 40, 100, 300, 1000)[k]
  x <- switch((k %% 3) + 1, rnorm(n), rexp(n), runif(n, 2, 3))
  for (rule in c("FD", "scott", "Sturges")) {
    h <- tryCatch(hist(x, breaks = rule, plot = FALSE), error = function(e) NULL)
    if (is.null(h)) next
    add("hist", paste0("k", k, "-", rule), list(x = x, rule = rule),
        list(breaks = h$breaks, density = h$density))
  }
}

write_json(cases, "tests/data/parity_r_cases.json", digits = NA, auto_unbox = TRUE,
           null = "null", na = "string")
cat(length(cases), "cases written\n")
