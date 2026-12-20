# ============================================================================
# PM_addon2_drop_AgeAtFirstBirth.R
# Sensitivity analysis: refit the five unweighted models WITHOUT AgeAtFirstBirth (V212) on the same
# train/test split, and compare with the main analysis using the same bootstrap resamples.
#
# Why: all 203 records with a missing V212 are perinatal deaths (women with no live birth), and for
# women whose first pregnancy ended in stillbirth the "first birth" happens after the index pregnancy.
#
# HOW TO RUN
#   1. Run the main script in REFRESH mode (so the split is identical and models are not refitted):
#        Sys.setenv(PM_REUSE_DIR = "path/to/output_12predictors")   # finished run of script 03
#        Sys.setenv(PM_OUT_DIR   = "path/to/output_12predictors")
#        source("scripts/03_main_analysis_12predictors_sensitivity.R")
#   2. Then: source("scripts/04_sensitivity_drop_AgeAtFirstBirth.R")
#   Refits five models once: about 15 to 20 minutes (BART and spike-and-slab are the slow ones).
#   Set MODELS_TO_RUN to c("LR","RF","XGB") for a quick first look.
# ============================================================================
MODELS_TO_RUN <- c("LR", "RF", "XGB", "SS", "BART")

needed <- c("dat", "train", "test", "variants", "HP", "CFG", "out", "fit_predict", "pr_auc", "roc_auc", "boot_idx")
miss_obj <- needed[!vapply(needed, exists, logical(1))]
if (length(miss_obj)) stop("Run the main script first (REFRESH mode). Missing: ", paste(miss_obj, collapse = ", "))
suppressPackageStartupMessages(library(dplyr))

PRIM <- c("mo_age_at_birth", "V714", "V106", "AgeAtFirstBirth", "WomenDecision",
          "paternalEdu", "PaternalOcup", "Region", "V025", "Wealth_", "Religion_", "media")
PRIM11 <- setdiff(PRIM, "AgeAtFirstBirth")
PREDICTORS <- PRIM11                                   # fit_predict() reads this global
stopifnot(all(variants[["BART (unweighted)"]]$y == test$PM))

# Descriptive check: who has a missing age at first birth?
cat("\nMissing AgeAtFirstBirth, train:", sum(is.na(train$AgeAtFirstBirth)), "(deaths:", sum(train$PM[is.na(train$AgeAtFirstBirth)]), ")",
    "| test:", sum(is.na(test$AgeAtFirstBirth)), "(deaths:", sum(test$PM[is.na(test$AgeAtFirstBirth)]), ")\n")

rows <- list()
for (m in MODELS_TO_RUN) {
  cat("Fitting", m, "without AgeAtFirstBirth ...\n")
  p11 <- fit_predict(m, train, test, weighted = FALSE, hp = HP)$pred
  v <- variants[[paste0(m, " (unweighted)")]]; y <- v$y
  pr11 <- vapply(boot_idx, function(ix) pr_auc(y[ix], p11[ix]), numeric(1))
  ro11 <- vapply(boot_idx, function(ix) roc_auc(y[ix], p11[ix]), numeric(1))
  prm  <- vapply(boot_idx, function(ix) pr_auc(y[ix], v$p[ix]), numeric(1))
  rom  <- vapply(boot_idx, function(ix) roc_auc(y[ix], v$p[ix]), numeric(1))
  q <- function(x) unname(quantile(x, c(0.025, 0.975)))
  rows[[m]] <- data.frame(
    model = m,
    PR_AUC_without = pr_auc(y, p11), PR_lo = q(pr11)[1], PR_hi = q(pr11)[2],
    ROC_AUC_without = roc_auc(y, p11), ROC_lo = q(ro11)[1], ROC_hi = q(ro11)[2],
    PR_AUC_main = pr_auc(y, v$p), ROC_AUC_main = roc_auc(y, v$p),
    diff_PR_main_minus_without = pr_auc(y, v$p) - pr_auc(y, p11),
    diff_PR_lo = q(prm - pr11)[1], diff_PR_hi = q(prm - pr11)[2],
    diff_ROC_main_minus_without = roc_auc(y, v$p) - roc_auc(y, p11),
    diff_ROC_lo = q(rom - ro11)[1], diff_ROC_hi = q(rom - ro11)[2])
}
res <- bind_rows(rows); rownames(res) <- NULL
write.csv(res, out("sensitivity_drop_AgeAtFirstBirth.csv"), row.names = FALSE)
print(res %>% mutate(across(where(is.numeric), ~ round(.x, 4))), row.names = FALSE)
cat("\nPositive 'main minus without' means the model with AgeAtFirstBirth did better. If the CI includes 0, dropping the variable made no clear difference.\n")
PREDICTORS <- PRIM
