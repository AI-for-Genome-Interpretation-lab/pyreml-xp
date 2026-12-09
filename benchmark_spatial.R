#!/usr/bin/env Rscript
# =============================================================================
# spaMM benchmark: Matern(nu = 0.5) == exp(-rho * d), the exact counterpart of
# pyreml's right_hand = "eucl".
#
# Consumes the csv files dumped by the pyreml script (bench_spatial/data_<trait>.csv),
# fits one model per trait, and writes bench_spatial/bench_spatial_spamm.csv with
# the same schema as the pyreml side.
#
# No prediction, no plots: fit + variance extraction only.
# =============================================================================

library(spaMM)


# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
N_THREADS <- 64L

RESPONSES <- c("DTF1", "DTF2", "DTF3", "CL", "Diameter", "Length", "RBN", "RL")

OUT <- "bench_spatial"

# BLAS/OpenMP: match the pyreml side.
Sys.setenv(OMP_NUM_THREADS = N_THREADS)
Sys.setenv(MKL_NUM_THREADS = N_THREADS)
Sys.setenv(OPENBLAS_NUM_THREADS = N_THREADS)

# spaMM's own intra-fit OpenMP control (distinct from nb_cores, which only
# drives post-fit bootstraps). Documented to help mainly for geostatistical
# models with many locations -- i.e. exactly this case -- though the gains are
# acknowledged to be moderate since the slowest steps are not parallelized.
spaMM.options(nb_cores = 1L)

DEVICE <- paste0("CPU (", N_THREADS, ")")

# ---------------------------------------------------------------------------
# bench table
# ---------------------------------------------------------------------------
rows <- list()

for (y in RESPONSES) {

  data_path <- file.path(OUT, paste0("data_", y, ".csv"))
  df <- read.csv(data_path)

  # the response column is named after the trait; no filtering, no scaling:
  # the csv is consumed exactly as pyreml consumed it.
  form <- as.formula(
    paste0(y, " ~ 1 + Matern(1 | latitude + longitude)")
  )

  t0 <- Sys.time()

  fit <- tryCatch(
    fitme(
      form,
      data         = df,
      family       = gaussian(),
      method       = "REML",
      fixed        = list(nu = 0.5),   # nu free by default -> pin it to exponential
      control.HLfit = list(NbThreads = N_THREADS)
    ),
    error = function(e) e
  )

  elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

  if (inherits(fit, "error")) {

    rows[[length(rows) + 1L]] <- data.frame(
      trait       = y,
      solver      = "spaMM",
      device      = DEVICE,
      n_obs       = nrow(df),
      n_levels    = NA_integer_,
      conv        = FALSE,
      rho         = NA_real_,
      var_spatial = NA_real_,
      var_resid   = NA_real_,
      intercept   = NA_real_,
      launch      = format(t0, "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"),
      time        = elapsed,
      stringsAsFactors = FALSE
    )
    message("FAILED: ", y, " -- ", conditionMessage(fit))
    next
  }

  # --- extraction ---------------------------------------------------------
  # rho scales the distance (correlation = exp(-rho * d) at nu = 0.5), so it is
  # directly comparable to pyreml's rho: no reciprocal, no rescaling.
  ranpars <- get_ranPars(fit, which = "corrPars")[["1"]]
  rho <- as.numeric(ranpars$rho)

  # 4.x: get_ranPars(which="lambda") returns a named vector indexed by the
  # random-effect name, not by "1". Single ranef here -> take the first element.
  lam <- get_ranPars(fit, which = "lambda")
  var_spatial <- as.numeric(unlist(lam))[1L]

  # phi: scalar residual variance (no resid.model here)
  var_resid <- as.numeric(fit$phi)[1L]

  # fixed intercept: degenerate rho (K -> J) makes the spatial ranef collapse
  # onto a random intercept, confounded with this one. Must be compared.
  intercept <- as.numeric(fixef(fit))[1L]

  n_levels <- nrow(unique(df[, c("latitude", "longitude")]))

  # spaMM exposes no single 'converged' flag. The outer optimizer's status is
  # the closest thing available; absent that, we fall back on a sanity check
  # (finite estimates, rho strictly inside its search bounds).
  conv <- tryCatch({
    info <- fit$optimInfo
    if (!is.null(info$optim.pars$convergence)) {
      isTRUE(info$optim.pars$convergence == 0L)
    } else {
      all(is.finite(c(rho, var_spatial, var_resid))) && rho > 0
    }
  }, error = function(e) {
    all(is.finite(c(rho, var_spatial, var_resid))) && rho > 0
  })

  rows[[length(rows) + 1L]] <- data.frame(
    trait       = y,
    solver      = "spaMM",
    device      = DEVICE,
    n_obs       = nrow(df),
    n_levels    = n_levels,
    conv        = conv,
    rho         = rho,
    var_spatial = var_spatial,
    var_resid   = var_resid,
    intercept   = intercept,
    launch      = format(t0, "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"),
    time        = elapsed,
    stringsAsFactors = FALSE
  )

  message(
    sprintf(
      "%-9s n=%5d  rho=%.5g  var_sp=%.5g  var_res=%.5g  t=%.1fs  conv=%s",
      y, nrow(df), rho, var_spatial, var_resid, elapsed, conv
    )
  )

  # write incrementally: a crash on trait k keeps traits 1..k-1
  write.csv(
    do.call(rbind, rows),
    file.path(OUT, "bench_spatial_spamm.csv"),
    row.names = FALSE,
    quote = FALSE
  )
}