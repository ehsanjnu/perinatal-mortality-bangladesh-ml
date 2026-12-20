# ============================================================================
# PM_addon_analyses.R
# Four additional analyses for the revision:
#   A. Performance by subgroup (wealth, residence, maternal age)       -> subgroup_performance.csv
#   B. Train vs test distribution of predictors (standardised diff.)   -> train_test_distribution.csv
#   C. Paired bootstrap: weighted vs unweighted PR-AUC (LR, RF, XGB)   -> weighted_vs_unweighted_pr_auc.csv
#   D. Complete-case sensitivity analysis (all five models)            -> complete_case_sensitivity.csv
#
# HOW TO RUN
#   1. Run the main script (PM_analysis) first, in the SAME R session, so that these
#      objects exist: dat, train, test, variants, boots, boot_idx, HP, CFG, out(),
#      fit_predict(), pr_auc(), roc_auc().
#   2. Then run:  source("PM_addon_analyses.R")
#   If you closed R, set the reuse folder and run the main script again (it reloads the saved
#   predictions and skips the slow model fitting):
#        Sys.setenv(PM_REUSE_DIR = "path/to/output_primary")   # folder of the finished main run
#        Sys.setenv(PM_OUT_DIR   = "path/to/output_primary")
#        source("scripts/01_main_analysis_11predictors.R")      # then source this file
#   Analyses A to C take a few minutes. Analysis D refits the five models once (BART and
#   spike-and-slab are the slow ones, roughly 15 to 20 minutes in total). To skip D for a first
#   look, set RUN_COMPLETE_CASE <- FALSE below.
# ============================================================================
RUN_COMPLETE_CASE <- TRUE
B_SUB <- 500            # bootstrap resamples inside each subgroup
MIN_EVENTS <- 20        # do not compute AUCs for subgroups with fewer deaths than this

needed <- c("dat", "train", "test", "variants", "HP", "CFG", "out", "fit_predict", "pr_auc", "roc_auc")
miss_obj <- needed[!vapply(needed, exists, logical(1))]
if (length(miss_obj)) stop("Run the main analysis script first in this session. Missing objects: ",
                           paste(miss_obj, collapse = ", "))
suppressPackageStartupMessages(library(dplyr))

# The main script re-assigns PREDICTORS inside some sections, so fix the primary list explicitly.
PRIM <- c("mo_age_at_birth", "V714", "V106", "WomenDecision",
          "paternalEdu", "PaternalOcup", "Region", "V025", "Wealth_", "Religion_", "media")   # 11 predictors (AgeAtFirstBirth removed)
PREDICTORS <- PRIM
MODELS <- c("LR", "RF", "XGB", "SS", "BART")
UNW <- paste0(MODELS, " (unweighted)")
stopifnot(all(UNW %in% names(variants)))
stopifnot(all(variants[[UNW[1]]]$y == test$PM))     # saved predictions belong to this test set

# ----------------------------------------------------------------------------
# A. PERFORMANCE BY SUBGROUP  (TRIPOD+AI items 14 and 23a)
# ----------------------------------------------------------------------------
sub_defs <- list(
  Wealth_          = c("1" = "Wealth: poorest two quintiles", "2" = "Wealth: middle", "3" = "Wealth: richest two quintiles"),
  V025             = c("1" = "Residence: urban", "2" = "Residence: rural"),
  mo_age_at_birth  = c("1" = "Maternal age <20", "2" = "Maternal age 20-29", "3" = "Maternal age 30-39", "4" = "Maternal age 40-49")
)
auc_boot <- function(y, p, B) {
  i1 <- which(y == 1); i0 <- which(y == 0)
  st <- replicate(B, { ix <- c(sample(i1, length(i1), TRUE), sample(i0, length(i0), TRUE))
                       c(pr_auc(y[ix], p[ix]), roc_auc(y[ix], p[ix])) })
  rbind(pr = quantile(st[1, ], c(0.025, 0.975), na.rm = TRUE), roc = quantile(st[2, ], c(0.025, 0.975), na.rm = TRUE))
}
set.seed(CFG$seed + 10)
sub_rows <- list()
for (v in names(sub_defs)) for (lv in names(sub_defs[[v]])) {
  idx <- which(as.character(test[[v]]) == lv)
  if (!length(idx)) next
  y <- test$PM[idx]; n_ev <- sum(y)
  for (lab in UNW) {
    p <- variants[[lab]]$p[idx]
    ok <- n_ev >= MIN_EVENTS && n_ev < length(y)
    ci_ <- if (ok) auc_boot(y, p, B_SUB) else matrix(NA_real_, 2, 2)
    sub_rows[[length(sub_rows) + 1]] <- data.frame(
      subgroup = sub_defs[[v]][[lv]], n = length(idx), deaths = n_ev, prevalence_pct = 100 * mean(y),
      model = sub("  *\\(unweighted\\)", "", lab),
      PR_AUC  = if (ok) pr_auc(y, p) else NA_real_,  PR_lo  = ci_[1, 1], PR_hi  = ci_[1, 2],
      ROC_AUC = if (ok) roc_auc(y, p) else NA_real_, ROC_lo = ci_[2, 1], ROC_hi = ci_[2, 2],
      mean_predicted_pct = 100 * mean(p), observed_pct = 100 * mean(y),
      obs_over_exp = mean(y) / mean(p))
  }
}
subgroup_tab <- bind_rows(sub_rows)
write.csv(subgroup_tab, out("subgroup_performance.csv"), row.names = FALSE)
cat("\n=== A. Subgroup performance (ROC-AUC) ===\n")
print(subgroup_tab %>% select(subgroup, n, deaths, model, ROC_AUC, ROC_lo, ROC_hi, obs_over_exp) %>%
        mutate(across(where(is.numeric), ~ round(.x, 3))), row.names = FALSE)

# ----------------------------------------------------------------------------
# B. TRAIN VS TEST DISTRIBUTION  (TRIPOD+AI item 20c)
# ----------------------------------------------------------------------------
dist_one <- function(v) {
  a <- as.character(train[[v]]); b <- as.character(test[[v]])
  a[is.na(a)] <- "Missing"; b[is.na(b)] <- "Missing"
  do.call(rbind, lapply(sort(unique(c(a, b))), function(l) {
    n1 <- sum(a == l); n2 <- sum(b == l); p1 <- n1 / length(a); p2 <- n2 / length(b)
    den <- sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2)
    data.frame(variable = v, level = l, train_n = n1, train_pct = 100 * p1,
               test_n = n2, test_pct = 100 * p2, SMD = ifelse(den > 0, (p1 - p2) / den, 0))
  }))
}
dist_tab <- bind_rows(lapply(c("PM", PRIM, "AgeAtFirstBirth", "survey_year"), dist_one))
write.csv(dist_tab, out("train_test_distribution.csv"), row.names = FALSE)
cat("\n=== B. Train vs test distribution ===\n")
cat("Largest absolute standardised mean difference:", round(max(abs(dist_tab$SMD)), 3),
    "(values below 0.10 are usually read as well balanced)\n")
print(dist_tab %>% mutate(across(where(is.numeric), ~ round(.x, 2))) %>% filter(abs(SMD) >= 0.05), row.names = FALSE)

# ----------------------------------------------------------------------------
# C. PAIRED BOOTSTRAP: WEIGHTED VS UNWEIGHTED PR-AUC
#    Uses the same bootstrap resamples (boot_idx) that were used for every model in the main script.
# ----------------------------------------------------------------------------
if (!exists("boot_idx")) stop("boot_idx not found: it is created in the main script (section 6).")
pair_defs <- list(LR = "LR (weighted, recalibrated)", RF = "RF (weighted, recalibrated)", XGB = "XGB (weighted, recalibrated)")
pair_rows <- list()
for (m in names(pair_defs)) {
  vu <- variants[[paste0(m, " (unweighted)")]]; vw <- variants[[pair_defs[[m]]]]
  du <- vapply(boot_idx, function(ix) pr_auc(vu$y[ix], vu$p[ix]) - pr_auc(vw$y[ix], vw$p[ix]), numeric(1))
  dr <- vapply(boot_idx, function(ix) roc_auc(vu$y[ix], vu$p[ix]) - roc_auc(vw$y[ix], vw$p[ix]), numeric(1))
  pair_rows[[m]] <- data.frame(
    model = m,
    PR_AUC_unweighted = pr_auc(vu$y, vu$p), PR_AUC_weighted = pr_auc(vw$y, vw$p),
    diff_PR = pr_auc(vu$y, vu$p) - pr_auc(vw$y, vw$p), diff_PR_lo = unname(quantile(du, 0.025)), diff_PR_hi = unname(quantile(du, 0.975)),
    diff_ROC = roc_auc(vu$y, vu$p) - roc_auc(vw$y, vw$p), diff_ROC_lo = unname(quantile(dr, 0.025)), diff_ROC_hi = unname(quantile(dr, 0.975)))
}
pair_tab <- bind_rows(pair_rows)
write.csv(pair_tab, out("weighted_vs_unweighted_pr_auc.csv"), row.names = FALSE)
cat("\n=== C. Unweighted minus weighted (paired bootstrap, 95% CI) ===\n")
print(pair_tab %>% mutate(across(where(is.numeric), ~ round(.x, 4))), row.names = FALSE)
cat("A positive difference means unweighted is higher. If the CI includes 0, the difference is not statistically clear.\n")

# ----------------------------------------------------------------------------
# D. COMPLETE-CASE SENSITIVITY ANALYSIS
#    Same split; drop any pregnancy with a missing primary predictor (train and test); refit all models.
# ----------------------------------------------------------------------------
if (RUN_COMPLETE_CASE) {
  cc_tr <- train[complete.cases(train[, PRIM]), ]
  cc_te <- test[complete.cases(test[, PRIM]), ]
  cat("\n=== D. Complete-case analysis ===\n")
  cat("Train:", nrow(cc_tr), "of", nrow(train), "kept; test:", nrow(cc_te), "of", nrow(test), "kept; test deaths:", sum(cc_te$PM), "\n")
  yc <- cc_te$PM; j1 <- which(yc == 1); j0 <- which(yc == 0)
  set.seed(CFG$seed + 20)
  bi <- replicate(CFG$n_boot, c(sample(j1, length(j1), TRUE), sample(j0, length(j0), TRUE)), simplify = FALSE)
  cc_rows <- list()
  for (m in MODELS) {
    cat("Fitting", m, "on complete cases ...\n")
    p <- fit_predict(m, cc_tr, cc_te, weighted = FALSE, hp = HP)$pred
    st <- t(vapply(bi, function(ix) c(pr_auc(yc[ix], p[ix]), roc_auc(yc[ix], p[ix])), numeric(2)))
    main <- variants[[paste0(m, " (unweighted)")]]
    cc_rows[[m]] <- data.frame(
      model = m, n_train = nrow(cc_tr), n_test = nrow(cc_te), deaths_test = sum(yc),
      PR_AUC_cc = pr_auc(yc, p), PR_lo = quantile(st[, 1], 0.025), PR_hi = quantile(st[, 1], 0.975),
      ROC_AUC_cc = roc_auc(yc, p), ROC_lo = quantile(st[, 2], 0.025), ROC_hi = quantile(st[, 2], 0.975),
      PR_AUC_main = pr_auc(main$y, main$p), ROC_AUC_main = roc_auc(main$y, main$p))
  }
  cc_tab <- bind_rows(cc_rows); rownames(cc_tab) <- NULL
  write.csv(cc_tab, out("complete_case_sensitivity.csv"), row.names = FALSE)
  print(cc_tab %>% mutate(across(where(is.numeric), ~ round(.x, 4))), row.names = FALSE)
}
cat("\nAdd-on analyses finished. Files written to:", CFG$out_dir, "\n")
