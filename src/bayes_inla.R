suppressMessages(library(INLA))
a <- commandArgs(trailingOnly = TRUE)
d <- read.csv(a[1], check.names = FALSE)

feat <- setdiff(names(d), c("row_id", "y", "E_pop", "province_idx", "is_pred"))
form <- as.formula(paste("y ~ 1 +", paste(sprintf("`%s`", feat), collapse = " + "),
                         "+ f(province_idx, model = 'iid')"))

res <- inla(form, family = "nbinomial", data = d, E = d$E_pop,
            control.fixed = list(prec = 1, prec.intercept = 0.5),
            control.predictor = list(compute = TRUE, link = 1),
            control.inla = list(strategy = "gaussian", int.strategy = "eb"),
            control.compute = list(config = FALSE), num.threads = "2:1")

sz <- res$summary.hyperpar[grep("size", rownames(res$summary.hyperpar)), "mean"][1]
pr <- which(d$is_pred == 1)
eta_m <- res$summary.linear.predictor$mean[pr]
eta_s <- res$summary.linear.predictor$sd[pr]
mu <- d$E_pop[pr] * exp(eta_m + 0.5 * eta_s^2)
qs <- c(0.05, 0.25, 0.50, 0.75, 0.95)
Q <- sapply(qs, function(q) qnbinom(q, size = sz, mu = pmax(mu, 1e-6)))
out <- data.frame(row_id = d$row_id[pr], q05 = Q[, 1], q25 = Q[, 2],
                  q50 = Q[, 3], q75 = Q[, 4], q95 = Q[, 5])
write.csv(out, a[2], row.names = FALSE)

ok <- isTRUE(res$ok)
st <- if (is.null(res$mode$mode.status)) NA_integer_ else as.integer(res$mode$mode.status)
if (!ok || is.na(st) || st != 0L) {
  stop(sprintf(paste0("INLA did not converge: ok=%s mode.status=%s, so no ",
                      "output is written"), ok, st))
}
nres <- length(res$misc$warnings)
cat(sprintf("bayes fit: NB size=%.3f  n_pred=%d  mode.status=%d  inla_warnings=%d\n",
            sz, length(pr), st, nres))
