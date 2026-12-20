# =============================================================================
# Perinatal mortality prediction, Bangladesh DHS 2007-2022
# Single reproducible script: raw DHS files -> every table and figure.
#
# HOW TO RUN
#   1. Put the five RAW per-survey files (PMRdata_20xx.sav) in one folder and set
#      CFG$data_dir and CFG$files below (the only lines you need to edit).
#   2. source("PM_analysis.R")   (or Rscript PM_analysis.R)
#   The script merges the five surveys, derives the predictors with the same
#   recoding rules as the SPSS syntax (section 1), then runs everything else.
#   Outputs go to CFG$out_dir.  Runtime is dominated by BART (about 11 fits).
#
# DESIGN DECISIONS (each one must match the manuscript text)
#   D1. Split: ONE 80/20 split, stratified by outcome, done at MOTHER level
#       (all births of a mother go to the same side). Falls back to cluster or
#       row level only if the ID variables are absent (a warning is printed).
#   D2. Imputation (median / mode), factor levels and class weights are learned
#       on TRAINING data only, then applied to test data. Inside every
#       cross-validation fold they are re-learned on that fold's training part.
#   D3. All 11 predictors are treated as categorical (reference dummy coding)
#       unless listed in NUMERIC_PREDICTORS.
#   D4. Hyperparameters of RF and XGBoost are chosen by 5-fold CV (mother-level
#       folds) inside the training set, maximising out-of-fold PR-AUC.
#   D5. Thresholds are chosen on OUT-OF-FOLD training predictions (maximum F1,
#       and a second threshold giving sensitivity >= 80%). The test set is used
#       once, with thresholds fixed.
#   D6. Primary comparison = all five models UNWEIGHTED (equal footing).
#       Sensitivity analysis = class-weighted LR / RF / XGBoost, reported raw and
#       after logistic recalibration. BART (pbart) and Spike & Slab
#       (logit.spike) have no case-weight argument.
#   D7. Survey weights (V005/1e6) are used ONLY for descriptive prevalence and
#       trend estimation, never for model training.
#   D8. Excluded predictors. (a) Pregnancy termination history (DHS V228): its
#       definition includes stillbirths, which are part of the outcome.
#       (b) Number of ANC visits (M14_1) and place of delivery (M15_1): about 31%
#       structurally missing in every survey from 2014 onward (about 1% before),
#       so single imputation would invent values. Both are analysed in a
#       sensitivity analysis restricted to 2014+ records with complete data
#       (section 8b).
#       (c) Everything taken from the birth history (B0 twin, B4 sex, B5 alive, B6 age at
#       death, B11 preceding interval) exists only for LIVE births. Stillbirths come
#       from the pregnancy calendar (pattern TPPPPPP, 7+ months), so they have none of
#       these. Coding the missing values as a category (the original SPSS 'ELSE') made
#       type of birth a proxy for stillbirth; imputing them is a misclassification.
#       These variables are therefore used only in the live-birth cohort (section 8d).
#       (e) Variables read from the individual recode with suffix $1 (BORD$01, M14$1,
#       M15$1, M17$1, M34$1) describe the mother's MOST RECENT birth and were copied
#       to every pregnancy in her calendar, so they do not describe the index
#       pregnancy. Birth order (BithOrder), ANC visits and place of delivery are
#       therefore not used, and the ANC sensitivity analysis (8b) is off by default.
#       (d) Pregnancy interval (preg_interval) is measured for ALL records, including
#       the ones with B0 missing, and short intervals are an established risk
#       factor. It was added AFTER the primary results were known, so it is
#       reported as a post hoc, literature-motivated sensitivity analysis
#       (section 8e), not as part of the primary model.
#       The live-birth cohort (8d) and the V228 diagnostic (8c) are also post hoc.
#       The extended analyses are collected in tableS3_extended_predictor_sets.csv.
#   D9. Age at first birth is coded <20 vs >=20 years (SPSS syntax used
#       'Lowest thru 20', which put 20-year-olds in the younger group).
# =============================================================================

suppressPackageStartupMessages({
  library(haven); library(dplyr); library(tidyr); library(ggplot2)
  library(ranger); library(xgboost); library(BART); library(BoomSpikeSlab)
  library(PRROC); library(pROC); library(ResourceSelection); library(survey)
})

# ----------------------------------------------------------------------------
# 0. CONFIGURATION
# ----------------------------------------------------------------------------
# PM_FAST=1: quick diagnostic run (LR, RF, XGBoost only; no weighted, leave-one-survey-out or ANC
# analyses). Use with a SEPARATE PM_OUT_DIR. Never use fast-mode outputs for the manuscript tables.
# PM_REUSE_DIR=<folder of a finished full run>: re-use its saved predictions and hyperparameters, skip all model
# fitting, and rebuild the threshold-dependent tables and figures (minutes instead of hours). The final numbers
# for the manuscript should still come from one complete run.
REUSE_DIR <- Sys.getenv("PM_REUSE_DIR", unset = "")
REFRESH <- nzchar(REUSE_DIR)
if (REFRESH) cat("*** REUSE MODE: predictions read from", REUSE_DIR, "***\n")
options(warn = 1)   # print each warning when it occurs, so the source of the warnings can be traced
FAST <- Sys.getenv("PM_FAST", unset = "0") == "1"
if (FAST) cat("*** FAST MODE: partial run, do not use these outputs for the manuscript ***\n")
CFG <- list(
  data_dir = Sys.getenv("PM_DATA_DIR", unset = "data"),   # EDIT: folder holding the five raw .sav files (not redistributed)
  out_dir  = Sys.getenv("PM_OUT_DIR",  unset = "output"),
  files = c(`2007` = "PMRdata_2007.sav",       `2011` = "PMRdata_2011.sav",     # EDIT if names differ
            `2014` = "PMRdata_2014 (1).sav",   `2017` = "PMRdata_2017-18.sav",
            `2022` = "PMRdata_2022 (1).sav"),
  seed = 123, p_train = 0.8, k_folds = 5,
  n_boot = 1000, n_boot_loso = 200,
  models = strsplit(Sys.getenv("PM_MODELS", unset = if (FAST) "LR,RF,XGB" else "LR,RF,XGB,SS,BART"), ",")[[1]],
  run_weighted = !FAST,     # D6 sensitivity analysis
  run_loso     = !FAST && !REFRESH,     # leave-one-survey-out validation
  run_anc_sensitivity = FALSE,  # D8: add ANC + place of delivery, 2014+ complete records
  run_livebirth_analysis = !REFRESH,     # D8c: live-birth cohort with type of birth and birth order
  run_pregint_analysis = !REFRESH,       # D8d: add pregnancy-interval category (post hoc, literature-motivated)
  run_termination_ablation = !REFRESH,   # D8: shows why V228 (termination history) is excluded
  ablation_models = c("LR", "RF", "XGB"),
  bart_in_cv   = TRUE,     # BART out-of-fold refits (slow); needed for D5 thresholds
  sens_target  = 0.80
)
dir.create(CFG$out_dir, showWarnings = FALSE, recursive = TRUE)
out <- function(f) file.path(CFG$out_dir, f)
set.seed(CFG$seed)

PREDICTORS <- c("mo_age_at_birth", "V714", "V106", "WomenDecision",
                "paternalEdu", "PaternalOcup", "Region", "V025", "Wealth_", "Religion_", "media")   # 11 (see D8, D10)
# D10: AgeAtFirstBirth (V212 = age at first LIVE birth) is NOT a primary predictor. It is missing for women with no live birth
# (all 203 such records are perinatal deaths), and for women whose first pregnancy ended in stillbirth the "first birth" happens
# after the index pregnancy. It is kept for description (Table 1, missing-data table) and for the sensitivity analysis only.
AFB_VAR <- "AgeAtFirstBirth"
PI_EXTRA <- "preg_interval"   # pregnancy-interval category (1 = no previous interval, 2-5 = increasing); measured for all records (D8d)
LB_EXTRA <- c("TypeOfBirth", "ChildSex", "PrecInterval")   # per-birth variables from the birth history, live births only (D8c)
NUMERIC_PREDICTORS <- character(0)          # CONFIRM (D3)
# Predictors in the manuscript's adjusted-odds-ratio table (Table S2):
AOR_VARS <- setdiff(PREDICTORS, c("BithOrder", "Region"))

HP_DEFAULT <- list(
  rf   = list(num.trees = 500, mtry = NA, min.node.size = 5),
  xgb  = list(eta = 0.1, max_depth = 6, nrounds = 100, subsample = 0.8, colsample_bytree = 0.8),
  ss   = list(niter = 3000, burn = 500),
  bart = list(ntree = 200, ndpost = 1000, nskip = 200)
)
WEIGHTABLE <- c("LR", "RF", "XGB")           # BART and SS cannot take case weights

# ----------------------------------------------------------------------------
# 1. LOAD, MERGE AND RECODE THE FIVE SURVEYS (replicates the SPSS recode syntax)
# ----------------------------------------------------------------------------
ID_VARS  <- c("V001", "V002", "V003", "V021", "V022")  # cluster / household / line / PSU / strata
RAW_VARS <- c("PM", "V005", "mo_age_at_birth", "V714", "V106", "V025",   # used as they are
              "V024", "V190", "V130", "V701", "V704", "V743A", "V212",   # recoded below
              "V157", "V158", "V159", "B0", "BORD_01")
OPT_VARS <- c("M14_1", "M15_1", "V228", "preg_interval", "B5", "B4", "B11")   # B5 (child alive) is NEVER a predictor: used only for the stillbirth check   # ANC visits, place of delivery, termination history: sensitivity analyses only

read_one <- function(yr) {
  f <- file.path(CFG$data_dir, CFG$files[[as.character(yr)]])
  if (!file.exists(f)) stop("File not found: ", f)
  d <- haven::zap_labels(haven::read_sav(f))             # numeric codes; avoids label clashes across rounds
  names(d) <- gsub("$", "_", names(d), fixed = TRUE)     # SPSS 'BORD$01' -> 'BORD_01', 'M14$1' -> 'M14_1'
  miss <- setdiff(RAW_VARS, names(d))
  if (length(miss)) stop("Survey ", yr, ": missing variables: ", paste(miss, collapse = ", "))
  d <- d %>% select(all_of(RAW_VARS), any_of(c(OPT_VARS, ID_VARS))) %>%
    mutate(across(any_of(c(RAW_VARS, OPT_VARS)), as.numeric), survey_year = as.integer(yr))
  d
}
raw <- bind_rows(lapply(as.integer(names(CFG$files)), read_one))

# Recodes: same rules as the SPSS syntax. Values not listed become NA (as in SPSS
# RECODE ... INTO a new variable: 98 'don't know' / 99 gave system-missing).
derive_predictors <- function(d) {
  d <- d %>% mutate(
    media = { s <- V157 + V158 + V159                                    # media access: 0 = none, 1 = any
              ifelse(is.na(s), NA_real_, ifelse(s == 0, 0, ifelse(s >= 1 & s <= 9, 1, NA_real_))) },
    TypeOfBirth = ifelse(is.na(B0), NA_real_, ifelse(B0 == 0, 1, 2)),     # 1 single, 2 multiple
    BithOrder = ifelse(is.na(BORD_01), NA_real_, ifelse(BORD_01 %in% 1:4, BORD_01, 5)),   # 5 = 5th or higher
    AgeAtFirstBirth = ifelse(is.na(V212), NA_real_, ifelse(V212 < 20, 1, 2)),             # 1 = <20, 2 = >=20 (D9)
    WomenDecision = case_when(V743A %in% 1:3 ~ 1, V743A %in% 4:6 ~ 2, TRUE ~ NA_real_),
    Region = case_when(V024 %in% c(1, 4) ~ 1, V024 %in% c(3, 5) ~ 2,
                       V024 %in% c(2, 8) ~ 3, V024 %in% 6:7 ~ 4, TRUE ~ NA_real_),
    Wealth_ = case_when(V190 %in% 1:2 ~ 1, V190 == 3 ~ 2, V190 %in% 4:5 ~ 3, TRUE ~ NA_real_),
    Religion_ = ifelse(is.na(V130), NA_real_, ifelse(V130 == 1, 0, 1)),   # 0 Islam, 1 other
    paternalEdu = ifelse(V701 %in% 0:3, V701, NA_real_),
    PaternalOcup = case_when(is.na(V704) ~ NA_real_, V704 == 41 ~ 2, V704 %in% c(21, 23, 31) ~ 3,
                             V704 %in% 11:13 ~ 1, V704 %in% 14:15 ~ 3, V704 %in% 51:52 ~ 4,
                             V704 %in% c(22, 16) ~ 4, TRUE ~ 5))
  d$ChildSex <- if ("B4" %in% names(d)) ifelse(d$B4 %in% 1:2, d$B4, NA_real_) else NA_real_        # 1 male, 2 female
  d$PrecInterval <- if ("B11" %in% names(d)) ifelse(is.na(d$B0), NA_real_,                          # live births only
    ifelse(is.na(d$B11), 1, ifelse(d$B11 < 24, 2, 3))) else NA_real_   # 1 = no previous birth, 2 = <24 months, 3 = >=24 months
  d$NoANC <- if ("M14_1" %in% names(d)) case_when(d$M14_1 == 0 ~ 1, d$M14_1 %in% 1:3 ~ 2,
                                                  d$M14_1 %in% 4:20 ~ 3, TRUE ~ NA_real_) else NA_real_
  d$TerminationHistory <- if ("V228" %in% names(d)) case_when(d$V228 == 0 ~ 1, d$V228 == 1 ~ 2, TRUE ~ NA_real_) else NA_real_
  d$PlaceDeli <- if ("M15_1" %in% names(d)) case_when(d$M15_1 %in% 11:12 ~ 1, d$M15_1 %in% 20:49 ~ 2,
                                                      TRUE ~ NA_real_) else NA_real_
  d
}
raw <- derive_predictors(raw)

# Recode audit: every derived variable by survey, including NA. Compare with SPSS frequencies.
recode_checks <- bind_rows(lapply(c(PREDICTORS, AFB_VAR, LB_EXTRA, PI_EXTRA, "NoANC", "PlaceDeli", "TerminationHistory"), function(v)
  cbind(variable = v, as.data.frame(table(value = raw[[v]], survey_year = raw$survey_year, useNA = "ifany"),
                                    stringsAsFactors = FALSE))))
write.csv(recode_checks, out("recode_check_by_survey.csv"), row.names = FALSE)

# Stillbirth identification check: records with B0 missing should be absent from the birth
# history altogether (B5 'child alive' also missing) and be perinatal deaths.
if ("B5" %in% names(raw)) {
  sb_check <- raw %>% group_by(survey_year, PM, B0_missing = is.na(B0), B5_missing = is.na(B5)) %>%
    summarise(n = n(), .groups = "drop")
  write.csv(sb_check, out("stillbirth_identification_check.csv"), row.names = FALSE); print(as.data.frame(sb_check))
  cat("Deaths with B0 recorded but B5 = alive:", sum(raw$PM == 1 & !is.na(raw$B0) & raw$B5 == 1, na.rm = TRUE), "\n")
}

# Participant-flow counts (Reviewer 2, point 1)
flow <- raw %>% group_by(survey_year) %>%
  summarise(n_records = n(), n_PM_missing = sum(is.na(PM)),
            n_analysis = sum(!is.na(PM)), deaths = sum(PM == 1, na.rm = TRUE), .groups = "drop")
dat <- raw %>% filter(!is.na(PM))
stopifnot(all(dat$PM %in% c(0, 1)))
dat$PM <- as.integer(dat$PM)

# Mother-level group ID (D1)
if (all(c("V001", "V002", "V003") %in% names(dat))) {
  dat$.grp <- paste(dat$survey_year, dat$V001, dat$V002, dat$V003, sep = "_")
} else if ("V001" %in% names(dat)) {
  warning("Mother ID not available; splitting at CLUSTER level.")
  dat$.grp <- paste(dat$survey_year, dat$V001, sep = "_")
} else {
  warning("No ID variables; splitting at ROW level (siblings may straddle the split).")
  dat$.grp <- as.character(seq_len(nrow(dat)))
}
# Diagnostic switch ONLY (PM_SPLIT=row): split by pregnancy instead of by mother, to measure how much a
# row-level split (siblings on both sides) inflates test performance. Never use for the manuscript.
if (Sys.getenv("PM_SPLIT", unset = "mother") == "row") {
  cat("*** ROW-LEVEL SPLIT (diagnostic only) ***\n"); dat$.grp <- as.character(seq_len(nrow(dat)))
}
cat("Analytic sample:", nrow(dat), "| deaths:", sum(dat$PM), "| mothers/groups:", n_distinct(dat$.grp), "\n")

# Missing-data table by predictor and survey (Reviewer 2), BEFORE imputation
MISS_VARS <- c(PREDICTORS, AFB_VAR, LB_EXTRA, PI_EXTRA, "NoANC", "PlaceDeli", "TerminationHistory")
miss_tab <- dat %>% group_by(survey_year) %>%
  summarise(across(all_of(MISS_VARS), ~ round(100 * mean(is.na(.x)), 2)), .groups = "drop") %>%
  pivot_longer(-survey_year, names_to = "predictor", values_to = "pct_missing") %>%
  pivot_wider(names_from = survey_year, values_from = pct_missing)
miss_tab$overall <- round(100 * colMeans(is.na(dat[MISS_VARS])), 2)[miss_tab$predictor]
write.csv(miss_tab, out("missing_data_by_predictor_survey.csv"), row.names = FALSE)
cat("Maximum % missing among the model predictors:", max(miss_tab$overall[miss_tab$predictor %in% PREDICTORS]), "\n")

# ----------------------------------------------------------------------------
# 2. HELPERS: split, folds, preprocessing, models
# ----------------------------------------------------------------------------
group_events <- function(grp, y) {
  data.frame(grp = grp, y = y) %>% group_by(grp) %>% summarise(ev = max(y), .groups = "drop")
}
group_strat_split <- function(grp, y, p) {                # stratified by "mother had a death"
  g <- group_events(grp, y)
  tr_groups <- unlist(lapply(split(g$grp, g$ev), function(gs) sample(gs, size = round(p * length(gs)))))
  is_tr <- grp %in% tr_groups
  list(train = which(is_tr), test = which(!is_tr))
}
group_strat_folds <- function(grp, y, k) {
  g <- group_events(grp, y); g$fold <- NA_integer_
  for (e in unique(g$ev)) { i <- which(g$ev == e); g$fold[i] <- sample(rep_len(seq_len(k), length(i))) }
  g$fold[match(grp, g$grp)]
}

learn_prep <- function(train) {                           # D2: everything learned on TRAIN only
  lapply(setNames(PREDICTORS, PREDICTORS), function(v) {
    x <- train[[v]]
    if (v %in% NUMERIC_PREDICTORS) {
      list(type = "num", fill = median(x, na.rm = TRUE), keep = TRUE)
    } else {
      lv <- as.character(sort(unique(x[!is.na(x)])))
      tb <- table(as.character(x))
      list(type = "fac", levels = lv, fill = names(tb)[which.max(tb)], keep = length(lv) >= 2)
    }
  })
}
apply_prep <- function(df, prep) {
  res <- list()
  for (v in names(prep)) {
    pr <- prep[[v]]; if (!pr$keep) next
    x <- df[[v]]
    if (pr$type == "num") { x[is.na(x)] <- pr$fill; res[[v]] <- as.numeric(x) }
    else { x <- as.character(x); x[is.na(x) | !(x %in% pr$levels)] <- pr$fill
           res[[v]] <- factor(x, levels = pr$levels) }
  }
  as.data.frame(res, check.names = FALSE)
}
make_matrix <- function(dfp) {                            # D3: reference dummy coding
  mm <- model.matrix(~ ., data = dfp)
  asg <- attr(mm, "assign")[-1]
  mm <- mm[, -1, drop = FALSE]
  colnames(mm) <- make.names(colnames(mm), unique = TRUE)
  tl <- attr(terms(~ ., data = dfp), "term.labels")
  list(X = mm, var_of_col = setNames(tl[asg], colnames(mm)))
}

fit_predict <- function(model, train_raw, test_raw, weighted = FALSE, hp = HP_DEFAULT,
                        keep = FALSE, seed = CFG$seed) {
  stopifnot(!weighted || model %in% WEIGHTABLE)
  prep <- learn_prep(train_raw)
  tr <- apply_prep(train_raw, prep); te <- apply_prep(test_raw, prep)
  mt <- make_matrix(tr); me <- make_matrix(te)
  stopifnot(identical(colnames(mt$X), colnames(me$X)))
  y <- train_raw$PM; n <- length(y); n1 <- sum(y == 1); n0 <- n - n1
  w <- if (weighted) ifelse(y == 1, n / (2 * n1), n / (2 * n0)) else rep(1, n)   # learned on TRAIN only
  set.seed(seed)
  fit <- NULL
  if (model == "LR") {
    d <- data.frame(PM = y, mt$X, check.names = FALSE)
    fit <- suppressWarnings(glm(PM ~ ., data = d, family = quasibinomial(), weights = w))
    p <- suppressWarnings(as.numeric(predict(fit, newdata = data.frame(me$X, check.names = FALSE), type = "response")))
  } else if (model == "RF") {
    d <- data.frame(PM = factor(y, levels = c(0, 1)), mt$X, check.names = FALSE)
    mtry <- if (is.na(hp$rf$mtry)) NULL else min(hp$rf$mtry, ncol(mt$X))
    fit <- ranger(PM ~ ., data = d, probability = TRUE, num.trees = hp$rf$num.trees, mtry = mtry,
                  min.node.size = hp$rf$min.node.size, case.weights = if (weighted) w else NULL, seed = seed)
    p <- predict(fit, data = data.frame(me$X, check.names = FALSE))$predictions[, "1"]
  } else if (model == "XGB") {
    prm <- list(objective = "binary:logistic", eval_metric = "aucpr", eta = hp$xgb$eta,
                max_depth = hp$xgb$max_depth, subsample = hp$xgb$subsample,
                colsample_bytree = hp$xgb$colsample_bytree,
                scale_pos_weight = if (weighted) n0 / n1 else 1, seed = seed)
    fit <- xgb.train(params = prm, data = xgb.DMatrix(mt$X, label = y), nrounds = hp$xgb$nrounds, verbose = 0)
    p <- predict(fit, xgb.DMatrix(me$X))
  } else if (model == "SS") {
    d <- data.frame(PM_outcome = y, mt$X, check.names = FALSE)
    fit <- logit.spike(PM_outcome ~ ., data = d, niter = hp$ss$niter, ping = -1)
    pm <- predict(fit, newdata = data.frame(me$X, check.names = FALSE), type = "response", burn = hp$ss$burn)
    if (is.null(dim(pm))) stop("Unexpected SS prediction shape")
    p <- if (nrow(pm) == nrow(me$X)) rowMeans(pm) else if (ncol(pm) == nrow(me$X)) colMeans(pm)
         else stop("SS prediction dimensions do not match the test set")
  } else if (model == "BART") {
    fit <- pbart(x.train = mt$X, y.train = y, ntree = hp$bart$ntree, ndpost = hp$bart$ndpost,
                 nskip = hp$bart$nskip, printevery = 100000L)
    p <- predict(fit, newdata = me$X)$prob.test.mean
  } else stop("Unknown model: ", model)
  stopifnot(length(p) == nrow(test_raw), all(is.finite(p)))
  res <- list(pred = as.numeric(p))
  if (keep) res <- c(res, list(fit = fit, var_of_col = mt$var_of_col, colnames = colnames(mt$X)))
  res
}

oof_predict <- function(model, train, folds, weighted, hp) {
  p <- rep(NA_real_, nrow(train))
  for (k in sort(unique(folds))) {
    i <- folds == k
    p[i] <- fit_predict(model, train[!i, ], train[i, ], weighted, hp)$pred
  }
  stopifnot(!anyNA(p)); p
}

# ----------------------------------------------------------------------------
# 3. METRICS
# ----------------------------------------------------------------------------
pr_auc  <- function(y, p) pr.curve(scores.class0 = p[y == 1], scores.class1 = p[y == 0])$auc.integral  # class0 = POSITIVE in PRROC
roc_auc <- function(y, p) as.numeric(auc(y, p, levels = c(0, 1), direction = "<", quiet = TRUE))
brier   <- function(y, p) mean((p - y)^2)
calib_metrics <- function(y, p, hl = TRUE) {
  p <- pmin(pmax(p, 1e-6), 1 - 1e-6); lp <- qlogis(p)
  slope <- unname(coef(glm(y ~ lp, family = binomial))[2])               # calibration slope
  int   <- unname(coef(glm(y ~ offset(lp), family = binomial))[1])      # calibration-in-the-large
  hlp <- if (hl) tryCatch(hoslem.test(y, p, g = 10)$p.value, error = function(e) NA_real_) else NA_real_
  data.frame(cal_intercept = int, cal_slope = slope, brier = brier(y, p), HL_p = hlp)
}
metrics_at <- function(y, p, thr) {
  pred <- as.integer(p >= thr)
  tp <- sum(pred == 1 & y == 1); fp <- sum(pred == 1 & y == 0)
  fn <- sum(pred == 0 & y == 1); tn <- sum(pred == 0 & y == 0); n <- length(y)
  acc <- (tp + tn) / n; pe <- ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n^2
  data.frame(threshold = thr, TP = tp, FP = fp, FN = fn, TN = tn, accuracy = acc,
             sensitivity = tp / (tp + fn), specificity = tn / (tn + fp),
             precision = ifelse(tp + fp > 0, tp / (tp + fp), NA_real_),
             F1 = 2 * tp / (2 * tp + fp + fn), kappa = (acc - pe) / (1 - pe))
}
# Candidate thresholds are quantiles of the predictions themselves: predicted risks of rare outcomes sit in a
# narrow range (about 0.02 to 0.10), so a fixed 0.01-step grid is far too coarse.
cand_thr <- function(p, n = 400) sort(unique(as.numeric(quantile(p, probs = seq(0.001, 0.999, length.out = n)))))
thr_max_f1 <- function(y, p) {
  g <- cand_thr(p)
  f <- vapply(g, function(t) { pr <- p >= t; 2 * sum(pr & y == 1) / (sum(pr) + sum(y == 1)) }, numeric(1))
  g[which.max(f)]
}
thr_for_sens <- function(y, p, target) {              # highest threshold whose sensitivity is >= target
  g <- cand_thr(p)
  s <- vapply(g, function(t) sum(p >= t & y == 1) / sum(y == 1), numeric(1))
  ok <- which(s >= target); if (length(ok)) g[max(ok)] else min(g)
}
net_benefit <- function(y, p, pts) vapply(pts, function(pt) {
  n <- length(y); sum(p >= pt & y == 1) / n - sum(p >= pt & y == 0) / n * pt / (1 - pt) }, numeric(1))

# ----------------------------------------------------------------------------
# 4. TREND ANALYSIS (Reviewer 1 comment 2; Reviewer 2 comment 2)
# ----------------------------------------------------------------------------
options(survey.lonely.psu = "adjust")
dat$wt <- dat$V005 / 1e6
dat$year_c <- dat$survey_year - min(dat$survey_year)
# Components of perinatal death. Stillbirths come from the pregnancy calendar and are absent from the birth
# history (B0 and B5 missing: checked in sb_check), so a death with B0 missing is a stillbirth and a death
# with B0 recorded is an early neonatal death (age at death 0-6 days).
dat$sb <- as.integer(dat$PM == 1 & is.na(dat$B0)); dat$en <- as.integer(dat$PM == 1 & !is.na(dat$B0))
psu <- if ("V021" %in% names(dat)) dat$V021 else if ("V001" %in% names(dat)) dat$V001 else seq_len(nrow(dat))
dat$.psu <- paste(dat$survey_year, psu, sep = "_")
dat$.strata <- if ("V022" %in% names(dat)) paste(dat$survey_year, dat$V022, sep = "_") else as.character(dat$survey_year)
des <- svydesign(ids = ~.psu, strata = ~.strata, weights = ~wt, data = dat, nest = TRUE)

# ----------------------------------------------------------------------------
# 4a. TABLE 1: characteristics and perinatal mortality by category (pooled, survey-weighted).
#     n and deaths are unweighted; column % and mortality % are survey-weighted; the p-value is the
#     design-based Rao-Scott test of association with the outcome. Missing values are counted
#     (n_missing) and left out of the percentages. Level codes are the recoded values (see
#     recode_check_by_survey.csv); attach the SPSS value labels when formatting the table.
#     Wrapped in tryCatch: a failure here prints a message and never stops the long run.
# ----------------------------------------------------------------------------
make_table1 <- function(d, vars) {
  d$PMf <- factor(d$PM)
  do.call(rbind, lapply(vars, function(v) {
    x <- d[[v]]; lv <- sort(unique(x[!is.na(x)]))
    dv <- d[!is.na(x), , drop = FALSE]
    dv$xx_ <- factor(x[!is.na(x)], levels = lv)
    dsg <- svydesign(ids = ~.psu, strata = ~.strata, weights = ~wt, data = dv, nest = TRUE)
    pval <- tryCatch(as.numeric(svychisq(~PMf + xx_, dsg)$p.value), error = function(e) NA_real_)
    colp <- as.numeric(coef(svymean(~xx_, dsg)))
    do.call(rbind, lapply(seq_along(lv), function(i) {
      inlev <- as.character(dv$xx_) == as.character(lv[i])
      mp <- tryCatch(svyciprop(~I(PM == 1), dsg[inlev, ], method = "logit"), error = function(e) NULL)
      mci <- if (is.null(mp)) c(NA_real_, NA_real_) else as.numeric(confint(mp))
      data.frame(variable = v, level = lv[i], n = sum(inlev), deaths = sum(dv$PM[inlev]),
                 col_pct_weighted = 100 * colp[i],
                 mortality_pct_weighted = if (is.null(mp)) NA_real_ else 100 * as.numeric(mp),
                 mort_lo = 100 * mci[1], mort_hi = 100 * mci[2],
                 p_rao_scott = if (i == 1) pval else NA_real_,
                 n_missing = if (i == 1) sum(is.na(x)) else NA_integer_)
    }))
  }))
}
t1 <- tryCatch({
  a1 <- make_table1(dat, c(PREDICTORS, AFB_VAR, PI_EXTRA)); a1$cohort <- "All pregnancies (perinatal death)"
  b1 <- make_table1(dat[!is.na(dat$B0), ], LB_EXTRA); b1$cohort <- "Live births (early neonatal death)"
  rbind(a1, b1)
}, error = function(e) { message("Table 1 failed: ", conditionMessage(e)); NULL })
if (!is.null(t1)) { write.csv(t1, out("table1_characteristics.csv"), row.names = FALSE); cat("Wrote Table 1\n") }

yrs <- sort(unique(dat$survey_year))
trend_tab <- do.call(rbind, lapply(yrs, function(y) {
  d <- dat[dat$survey_year == y, ]
  w <- svyciprop(~I(PM == 1), subset(des, survey_year == y), method = "logit"); ci <- confint(w)
  data.frame(survey = ifelse(y == 2017, "2017-18", as.character(y)), births = nrow(d), deaths = sum(d$PM),
             crude_pct = 100 * mean(d$PM),
             crude_lo = 100 * prop.test(sum(d$PM), nrow(d), correct = FALSE)$conf.int[1],
             crude_hi = 100 * prop.test(sum(d$PM), nrow(d), correct = FALSE)$conf.int[2],
             weighted_pct = 100 * as.numeric(w), weighted_lo = 100 * ci[1], weighted_hi = 100 * ci[2])
}))
write.csv(trend_tab, out("table2_trend_by_survey.csv"), row.names = FALSE)

ca <- function(score) {                                   # Cochran-Armitage, two-sided
  t <- prop.trend.test(trend_tab$deaths, trend_tab$births, score = score)
  slope <- coef(lm(I(trend_tab$deaths / trend_tab$births) ~ score))[2]
  data.frame(Z = sign(slope) * sqrt(unname(t$statistic)), p = t$p.value)
}
ca_res <- rbind(cbind(scores = "1..5", ca(seq_along(yrs))), cbind(scores = "survey year", ca(yrs)))
tr_glm <- svyglm(I(PM == 1) ~ year_c, design = des, family = quasibinomial())
or_year <- exp(cbind(OR_per_year = coef(tr_glm), confint(tr_glm)))["year_c", ]
first <- trend_tab$weighted_pct[1]; last <- trend_tab$weighted_pct[nrow(trend_tab)]
p_trend_design <- summary(tr_glm)$coefficients["year_c", 4]   # design-based test (clustering, strata, weights)
trend_summary <- data.frame(first_pct = first, last_pct = last, abs_change_pp = last - first,
                            rel_change_pct = 100 * (last / first - 1),
                            annual_rel_change_pct = 100 * ((last / first)^(1 / diff(range(yrs))) - 1),
                            OR_per_year = or_year[1], OR_lo = or_year[2], OR_hi = or_year[3],
                            p_trend_design = p_trend_design)
write.csv(ca_res, out("cochran_armitage.csv"), row.names = FALSE)
write.csv(trend_summary, out("trend_summary.csv"), row.names = FALSE)
print(trend_tab); print(ca_res); print(trend_summary)

comp <- list()
for (cname in c("sb", "en")) for (y in yrs) {
  dd <- dat[dat$survey_year == y, ]
  w <- svyciprop(as.formula(paste0("~I(", cname, " == 1)")), subset(des, survey_year == y), method = "logit"); cc <- confint(w)
  comp[[length(comp) + 1]] <- data.frame(component = ifelse(cname == "sb", "stillbirth", "early neonatal death"),
    survey = ifelse(y == 2017, "2017-18", as.character(y)), n = nrow(dd), deaths = sum(dd[[cname]]),
    per1000_weighted = 1000 * as.numeric(w), lo = 1000 * cc[1], hi = 1000 * cc[2])
}
comp_tab <- bind_rows(comp); write.csv(comp_tab, out("table2b_components_by_survey.csv"), row.names = FALSE)
ca_comp <- bind_rows(lapply(unique(comp_tab$component), function(cn) {
  d_ <- comp_tab[comp_tab$component == cn, ]; sc <- seq_len(nrow(d_))
  t <- prop.trend.test(d_$deaths, d_$n, score = sc); sl <- coef(lm(I(d_$deaths / d_$n) ~ sc))[2]
  data.frame(component = cn, Z = sign(sl) * sqrt(unname(t$statistic)), p = t$p.value) }))
write.csv(ca_comp, out("cochran_armitage_components.csv"), row.names = FALSE); print(comp_tab); print(ca_comp)

# ----------------------------------------------------------------------------
# 5. SPLIT, HYPERPARAMETER TUNING (D1, D4)
# ----------------------------------------------------------------------------
sp <- group_strat_split(dat$.grp, dat$PM, CFG$p_train)
train <- dat[sp$train, ]; test <- dat[sp$test, ]
stopifnot(length(intersect(train$.grp, test$.grp)) == 0)
folds <- group_strat_folds(train$.grp, train$PM, CFG$k_folds)
split_tab <- data.frame(set = c("train", "test"), n = c(nrow(train), nrow(test)),
                        deaths = c(sum(train$PM), sum(test$PM)),
                        prevalence_pct = 100 * c(mean(train$PM), mean(test$PM)))
write.csv(flow, out("participant_flow_counts.csv"), row.names = FALSE)
write.csv(split_tab, out("train_test_counts.csv"), row.names = FALSE)
print(flow); print(split_tab)

tune_hp <- function(train, folds) {
  hp <- HP_DEFAULT; y <- train$PM
  p_cols <- ncol(make_matrix(apply_prep(train, learn_prep(train)))$X)
  if ("RF" %in% CFG$models) {
    g <- expand.grid(mtry = unique(c(floor(sqrt(p_cols)), floor(p_cols / 3))), min.node.size = c(5, 25))
    g$score <- apply(g, 1, function(r) {
      h <- hp; h$rf$mtry <- r[["mtry"]]; h$rf$min.node.size <- r[["min.node.size"]]
      pr_auc(y, oof_predict("RF", train, folds, FALSE, h)) })
    b <- g[which.max(g$score), ]; hp$rf$mtry <- b$mtry; hp$rf$min.node.size <- b$min.node.size
    write.csv(g, out("tuning_RF.csv"), row.names = FALSE)
  }
  if ("XGB" %in% CFG$models) {
    g <- expand.grid(max_depth = c(3, 4, 6), nrounds = c(50, 100, 150, 250))
    g$score <- apply(g, 1, function(r) {
      h <- hp; h$xgb$max_depth <- r[["max_depth"]]; h$xgb$nrounds <- r[["nrounds"]]
      pr_auc(y, oof_predict("XGB", train, folds, FALSE, h)) })
    b <- g[which.max(g$score), ]; hp$xgb$max_depth <- b$max_depth; hp$xgb$nrounds <- b$nrounds
    write.csv(g, out("tuning_XGB.csv"), row.names = FALSE)
  }
  hp
}
HP <- if (REFRESH) readRDS(file.path(REUSE_DIR, "hyperparameters.rds")) else tune_hp(train, folds)
saveRDS(HP, out("hyperparameters.rds")); str(HP)

# ----------------------------------------------------------------------------
# 6. FIT ALL VARIANTS, OUT-OF-FOLD THRESHOLDS, TEST EVALUATION (D5, D6)
# ----------------------------------------------------------------------------
variants <- list(); importance <- list()
if (REFRESH) {
  variants <- readRDS(file.path(REUSE_DIR, "variants_predictions.rds"))
  for (lab in names(variants)) { v <- variants[[lab]]
    if (!is.null(v$p_oof)) { v$thr_f1 <- thr_max_f1(train$PM, v$p_oof); v$thr_sens <- thr_for_sens(train$PM, v$p_oof, CFG$sens_target) }
    stopifnot(length(v$y) == nrow(test), all(v$y == test$PM))     # saved predictions must belong to this exact split
    variants[[lab]] <- v }
} else {
specs <- list()
for (m in CFG$models) {
  specs[[length(specs) + 1]] <- list(model = m, weighted = FALSE)
  if (CFG$run_weighted && m %in% WEIGHTABLE) specs[[length(specs) + 1]] <- list(model = m, weighted = TRUE)
}
for (s in specs) {
  tag <- paste0(s$model, if (s$weighted) "|weighted" else "|unweighted"); cat("Fitting", tag, "...\n")
  need_oof <- !(s$model == "BART" && !CFG$bart_in_cv)
  oof <- if (need_oof) oof_predict(s$model, train, folds, s$weighted, HP) else NULL
  keep_fit <- s$model %in% c("BART", "SS") && !s$weighted
  ft <- fit_predict(s$model, train, test, s$weighted, HP, keep = keep_fit)
  if (keep_fit) importance[[s$model]] <- ft[c("fit", "var_of_col", "colnames")]
  add_variant <- function(label, p_oof, p_test) {
    thr <- if (is.null(p_oof)) NA_real_ else thr_max_f1(train$PM, p_oof)
    thr_s <- if (is.null(p_oof)) NA_real_ else thr_for_sens(train$PM, p_oof, CFG$sens_target)
    variants[[label]] <<- list(model = s$model, label = label, y = test$PM, p = p_test, p_oof = p_oof,
                               thr_f1 = thr, thr_sens = thr_s)
  }
  if (!s$weighted) {
    add_variant(paste0(s$model, " (unweighted)"), oof, ft$pred)
  } else {                                                # class-weighted: raw and recalibrated
    add_variant(paste0(s$model, " (weighted, raw)"), oof, ft$pred)
    cal <- glm(train$PM ~ qlogis(pmin(pmax(oof, 1e-6), 1 - 1e-6)), family = binomial)
    recal <- function(p) as.numeric(plogis(coef(cal)[1] + coef(cal)[2] * qlogis(pmin(pmax(p, 1e-6), 1 - 1e-6))))
    add_variant(paste0(s$model, " (weighted, recalibrated)"), recal(oof), recal(ft$pred))
  }
}
if (!REFRESH) saveRDS(variants, out("variants_predictions.rds"))
}

# Bootstrap (stratified by outcome; same resamples for every variant -> paired differences)
yb <- test$PM; i1 <- which(yb == 1); i0 <- which(yb == 0)
set.seed(CFG$seed + 1)
boot_idx <- replicate(CFG$n_boot, c(sample(i1, length(i1), TRUE), sample(i0, length(i0), TRUE)), simplify = FALSE)
boot_stats <- function(v) {
  t(vapply(boot_idx, function(ix) {
    y <- v$y[ix]; p <- v$p[ix]
    c(pr = pr_auc(y, p), roc = roc_auc(y, p), brier = brier(y, p),
      sens = if (is.na(v$thr_f1)) NA_real_ else mean(p[y == 1] >= v$thr_f1)) }, numeric(4)))
}
ci <- function(x) unname(quantile(x, c(0.025, 0.975), na.rm = TRUE))
boots <- lapply(variants, boot_stats)

summ <- do.call(rbind, lapply(variants, function(v) {
  b <- boots[[v$label]]
  cm <- calib_metrics(v$y, v$p)
  th <- if (is.na(v$thr_f1)) NULL else metrics_at(v$y, v$p, v$thr_f1)
  ths <- if (is.na(v$thr_sens)) NULL else metrics_at(v$y, v$p, v$thr_sens)
  stopifnot(is.null(th) || (th$TP + th$FP + th$FN + th$TN) == length(v$y))
  data.frame(variant = v$label, model = v$model,
             PR_AUC = pr_auc(v$y, v$p), PR_lo = ci(b[, "pr"])[1], PR_hi = ci(b[, "pr"])[2],
             ROC_AUC = roc_auc(v$y, v$p), ROC_lo = ci(b[, "roc"])[1], ROC_hi = ci(b[, "roc"])[2],
             cm, prevalence_test = mean(v$y), PR_AUC_null = mean(v$y),
             brier_null = mean(v$y) * (1 - mean(v$y)), brier_skill = 1 - cm$brier / (mean(v$y) * (1 - mean(v$y))),
             thr_F1 = v$thr_f1,
             sens_F1 = if (is.null(th)) NA else th$sensitivity,
             sens_lo = ci(b[, "sens"])[1], sens_hi = ci(b[, "sens"])[2],
             spec_F1 = if (is.null(th)) NA else th$specificity,
             prec_F1 = if (is.null(th)) NA else th$precision,
             F1 = if (is.null(th)) NA else th$F1, kappa = if (is.null(th)) NA else th$kappa,
             thr_sens80 = v$thr_sens,
             sens_at_thr80 = if (is.null(ths)) NA else ths$sensitivity,
             PPV_at_thr80 = if (is.null(ths)) NA else ths$precision,
             spec_at_thr80 = if (is.null(ths)) NA else ths$specificity, row.names = NULL)
}))
write.csv(summ, out("table3_test_performance.csv"), row.names = FALSE)
conf <- do.call(rbind, lapply(variants, function(v) if (is.na(v$thr_f1)) NULL else
  cbind(variant = v$label, metrics_at(v$y, v$p, v$thr_f1))))
write.csv(conf, out("confusion_matrices.csv"), row.names = FALSE)

# Paired bootstrap difference in PR-AUC versus BART (unweighted)
ref <- "BART (unweighted)"
if (ref %in% names(boots)) {
  dif <- do.call(rbind, lapply(setdiff(grep("unweighted", names(boots), value = TRUE), ref), function(l) {
    d <- boots[[ref]][, "pr"] - boots[[l]][, "pr"]
    data.frame(comparison = paste(ref, "minus", l), diff = mean(d), lo = ci(d)[1], hi = ci(d)[2]) }))
  write.csv(dif, out("pr_auc_paired_differences.csv"), row.names = FALSE); print(dif)
}
print(summ[, c("variant", "PR_AUC", "ROC_AUC", "cal_intercept", "cal_slope", "brier", "sens_F1", "prec_F1")])

# ----------------------------------------------------------------------------
# 7. FIGURES
# ----------------------------------------------------------------------------
save_fig <- function(p, name, w = 8, h = 6) {
  ggsave(out(paste0(name, ".png")), p, width = w, height = h, dpi = 300)
  ggsave(out(paste0(name, ".tiff")), p, width = w, height = h, dpi = 300, compression = "lzw")
}
unw <- variants[grep("unweighted", names(variants))]
prc <- do.call(rbind, lapply(unw, function(v) {
  cv <- pr.curve(scores.class0 = v$p[v$y == 1], scores.class1 = v$p[v$y == 0], curve = TRUE)$curve
  data.frame(model = v$model, recall = cv[, 1], precision = cv[, 2]) }))
rocc <- do.call(rbind, lapply(unw, function(v) {
  r <- roc(v$y, v$p, levels = c(0, 1), direction = "<", quiet = TRUE)
  data.frame(model = v$model, fpr = 1 - r$specificities, tpr = r$sensitivities) }))
f2a <- ggplot(prc, aes(recall, precision, colour = model)) + geom_line() + theme_bw() + labs(title = "A")
f2b <- ggplot(rocc, aes(fpr, tpr, colour = model)) + geom_line() + geom_abline(linetype = 2) + theme_bw() + labs(title = "B")
save_fig(f2a, "fig2A_PR_curves"); save_fig(f2b, "fig2B_ROC_curves")

cal_df <- function(vs) do.call(rbind, lapply(vs, function(v)
  data.frame(variant = v$label, p = v$p, y = v$y) %>% mutate(bin = ntile(p, 10)) %>%
    group_by(variant, bin) %>% summarise(pred = mean(p), obs = mean(y), .groups = "drop")))
mx <- function(d) max(d$pred, d$obs)
cd <- cal_df(unw)
save_fig(ggplot(cd, aes(pred, obs, colour = variant)) + geom_abline(linetype = 2) + geom_line() + geom_point() +
           coord_cartesian(xlim = c(0, mx(cd)), ylim = c(0, mx(cd))) + theme_bw() +
           labs(x = "Mean predicted risk (decile)", y = "Observed event rate"), "fig3_calibration_unweighted")
cd_all <- cal_df(variants)
save_fig(ggplot(cd_all, aes(pred, obs, colour = variant)) + geom_abline(linetype = 2) + geom_line() + geom_point() +
           theme_bw() + labs(x = "Mean predicted risk (decile)", y = "Observed event rate"), "figS2_calibration_all_variants")

pts <- seq(0.01, 0.50, by = 0.01); prev <- mean(test$PM)
dca <- rbind(do.call(rbind, lapply(unw, function(v) data.frame(strategy = v$model, pt = pts, nb = net_benefit(v$y, v$p, pts)))),
             data.frame(strategy = "Treat all", pt = pts, nb = prev - (1 - prev) * pts / (1 - pts)),
             data.frame(strategy = "Treat none", pt = pts, nb = 0))
save_fig(ggplot(dca, aes(pt, nb, colour = strategy)) + geom_line() + theme_bw() +
           coord_cartesian(ylim = c(-0.05, max(dca$nb) * 1.1)) +
           labs(x = "Threshold probability", y = "Net benefit"), "fig4_decision_curve")
write.csv(dca, out("dca_net_benefit.csv"), row.names = FALSE)

# Variable importance, aggregated to the ORIGINAL variable (not dummy column)
vi_list <- list()
if (!is.null(importance$BART)) {
  b <- importance$BART; vc <- colMeans(b$fit$varcount); names(vc) <- b$colnames
  agg <- tapply(vc, b$var_of_col[names(vc)], sum)
  nc <- as.integer(table(b$var_of_col)[names(agg)])      # BART counts splits on dummy columns: more categories, more splits
  vi_list$BART <- data.frame(model = "BART", variable = names(agg), value = as.numeric(agg) / sum(agg), n_columns = nc)
  vi_list$BART$value_per_column <- vi_list$BART$value / vi_list$BART$n_columns
}
if (!is.null(importance$SS)) {
  s <- importance$SS; bm <- s$fit$beta[-seq_len(HP$ss$burn), , drop = FALSE]
  bm <- bm[, setdiff(colnames(bm), "(Intercept)"), drop = FALSE]
  vars <- unique(s$var_of_col[colnames(bm)])
  mip <- vapply(vars, function(v) mean(rowSums(bm[, s$var_of_col[colnames(bm)] == v, drop = FALSE] != 0) > 0), numeric(1))
  vi_list$SS <- data.frame(model = "Spike & Slab (MIP)", variable = vars, value = as.numeric(mip), n_columns = as.integer(table(s$var_of_col[colnames(bm)])[vars]))
}
if (length(vi_list)) {
  vi <- bind_rows(vi_list); write.csv(vi, out("variable_importance.csv"), row.names = FALSE)
  save_fig(ggplot(vi, aes(reorder(variable, value), value)) + geom_segment(aes(xend = variable, yend = 0)) +
             geom_point() + coord_flip() + facet_wrap(~model, scales = "free_x") + theme_bw() +
             labs(x = NULL, y = "BART: share of splits; Spike & Slab: inclusion probability"),
           "fig5_variable_importance", w = 11, h = 6)
}
cm_long <- conf %>% filter(grepl("unweighted", variant)) %>%
  pivot_longer(c(TP, FP, FN, TN), names_to = "cell", values_to = "n") %>%
  mutate(actual = ifelse(cell %in% c("TP", "FN"), "Actual positive", "Actual negative"),
         predicted = ifelse(cell %in% c("TP", "FP"), "Predicted positive", "Predicted negative"))
save_fig(ggplot(cm_long, aes(actual, predicted, fill = cell %in% c("TP", "TN"))) + geom_tile(colour = "white") +
           geom_text(aes(label = paste0(cell, "\n", n)), colour = "white") + facet_wrap(~variant) +
           scale_fill_manual(values = c(`TRUE` = "#2166ac", `FALSE` = "#d73027"), guide = "none") +
           theme_minimal() + labs(x = NULL, y = NULL), "figS1_confusion_matrices", 10, 7)

# ----------------------------------------------------------------------------
# 8. LEAVE-ONE-SURVEY-OUT VALIDATION (Reviewer 2 comment 8)
#    Train on four surveys, test on the fifth. The 2022 fold = "train on earlier
#    surveys, validate on BDHS 2022". Threshold-free metrics only. Models use the
#    hyperparameters tuned in section 5; unweighted fits.
# ----------------------------------------------------------------------------
if (CFG$run_loso) {
  loso <- list()
  for (s in yrs) for (m in CFG$models) {
    cat("LOSO: hold out", s, "-", m, "\n")
    trn <- dat[dat$survey_year != s, ]; tst <- dat[dat$survey_year == s, ]
    p <- fit_predict(m, trn, tst, FALSE, HP)$pred
    y <- tst$PM; i1 <- which(y == 1); i0 <- which(y == 0)
    bs <- t(vapply(seq_len(CFG$n_boot_loso), function(b) {
      ix <- c(sample(i1, length(i1), TRUE), sample(i0, length(i0), TRUE)); c(pr_auc(y[ix], p[ix]), roc_auc(y[ix], p[ix])) }, numeric(2)))
    loso[[length(loso) + 1]] <- data.frame(held_out = s, model = m, n = length(y), prevalence_pct = 100 * mean(y),
      PR_AUC = pr_auc(y, p), PR_lo = ci(bs[, 1])[1], PR_hi = ci(bs[, 1])[2],
      ROC_AUC = roc_auc(y, p), ROC_lo = ci(bs[, 2])[1], ROC_hi = ci(bs[, 2])[2],
      calib_metrics(y, p, hl = FALSE), mean_pred_pct = 100 * mean(p))
  }
  loso <- bind_rows(loso); write.csv(loso, out("loso_validation.csv"), row.names = FALSE); print(loso)
}

# ----------------------------------------------------------------------------
# 8b. SENSITIVITY ANALYSIS: add ANC visits and place of delivery (D8)
#     Only 2014+ records with both variables observed. Same model-only comparison:
#     the 14 primary predictors versus the 14 plus NoANC and PlaceDeli.
# ----------------------------------------------------------------------------
if (CFG$run_anc_sensitivity) {
  sub <- dat[dat$survey_year >= 2014 & !is.na(dat$NoANC) & !is.na(dat$PlaceDeli), ]
  cat("ANC sensitivity sample:", nrow(sub), "records,", sum(sub$PM), "deaths\n")
  sp2 <- group_strat_split(sub$.grp, sub$PM, CFG$p_train)
  tr2 <- sub[sp2$train, ]; te2 <- sub[sp2$test, ]
  base_vars <- PREDICTORS; y2 <- te2$PM; j1 <- which(y2 == 1); j0 <- which(y2 == 0)
  sens_res <- list()
  for (set_name in c("primary predictors", "+ ANC and place of delivery")) {
    PREDICTORS <- if (grepl("ANC", set_name)) c(base_vars, "NoANC", "PlaceDeli") else base_vars
    for (m in CFG$models) {
      cat("ANC sensitivity:", set_name, "-", m, "\n")
      p <- fit_predict(m, tr2, te2, FALSE, HP)$pred
      bs <- t(vapply(seq_len(CFG$n_boot_loso), function(b) {
        ix <- c(sample(j1, length(j1), TRUE), sample(j0, length(j0), TRUE))
        c(pr_auc(y2[ix], p[ix]), roc_auc(y2[ix], p[ix])) }, numeric(2)))
      sens_res[[length(sens_res) + 1]] <- data.frame(predictor_set = set_name, model = m,
        n_test = length(y2), deaths_test = sum(y2), PR_AUC = pr_auc(y2, p), PR_lo = ci(bs[, 1])[1], PR_hi = ci(bs[, 1])[2],
        ROC_AUC = roc_auc(y2, p), ROC_lo = ci(bs[, 2])[1], ROC_hi = ci(bs[, 2])[2])
    }
  }
  PREDICTORS <- base_vars
  sens_res <- bind_rows(sens_res); write.csv(sens_res, out("sensitivity_ANC_place_of_delivery.csv"), row.names = FALSE)
  print(sens_res)
}

# ----------------------------------------------------------------------------
# 8c. DIAGNOSTIC: why pregnancy termination history (V228) is excluded (D8a)
#     DHS defines V228 as ever having a pregnancy that ended in miscarriage,
#     abortion OR STILLBIRTH. A stillbirth is part of the outcome, so a woman with
#     a perinatal death by stillbirth can have V228 = yes because of that very
#     event. Same train/test split as the main analysis.
# ----------------------------------------------------------------------------
if (CFG$run_termination_ablation && any(!is.na(dat$TerminationHistory))) {
  xt <- as.data.frame(table(TerminationHistory = dat$TerminationHistory, PM = dat$PM, useNA = "ifany"))
  write.csv(xt, out("termination_history_by_outcome.csv"), row.names = FALSE); print(xt)
  base_vars <- PREDICTORS; y3 <- test$PM; k1 <- which(y3 == 1); k0 <- which(y3 == 0); abl_res <- list()
  for (set_name in c("primary predictors", "+ termination history (V228)")) {
    PREDICTORS <- if (grepl("V228", set_name)) c(base_vars, "TerminationHistory") else base_vars
    for (m in intersect(CFG$ablation_models, CFG$models)) {
      cat("Termination-history diagnostic:", set_name, "-", m, "\n")
      p <- fit_predict(m, train, test, FALSE, HP)$pred
      bs <- t(vapply(seq_len(CFG$n_boot_loso), function(b) {
        ix <- c(sample(k1, length(k1), TRUE), sample(k0, length(k0), TRUE))
        c(pr_auc(y3[ix], p[ix]), roc_auc(y3[ix], p[ix])) }, numeric(2)))
      abl_res[[length(abl_res) + 1]] <- data.frame(predictor_set = set_name, model = m,
        PR_AUC = pr_auc(y3, p), PR_lo = ci(bs[, 1])[1], PR_hi = ci(bs[, 1])[2],
        ROC_AUC = roc_auc(y3, p), ROC_lo = ci(bs[, 2])[1], ROC_hi = ci(bs[, 2])[2])
    }
  }
  PREDICTORS <- base_vars
  abl_res <- bind_rows(abl_res); write.csv(abl_res, out("diagnostic_termination_history.csv"), row.names = FALSE); print(abl_res)
}

# ----------------------------------------------------------------------------
# 8d. LIVE-BIRTH COHORT (D8c): early neonatal death versus survival among live
#     births, where type of birth and birth order are recorded. Records with
#     B0 missing are excluded (all of them are perinatal deaths).
# ----------------------------------------------------------------------------
if (CFG$run_livebirth_analysis) {
  lb <- dat[!is.na(dat$B0), ]
  cat("Live-birth cohort:", nrow(lb), "records,", sum(lb$PM), "deaths; excluded:", nrow(dat) - nrow(lb),
      "records with B0 missing (deaths among them:", sum(dat$PM[is.na(dat$B0)]), ")\n")
  xb <- as.data.frame(table(TypeOfBirth = lb$TypeOfBirth, PM = lb$PM, useNA = "ifany"))
  write.csv(xb, out("livebirth_typeofbirth_by_outcome.csv"), row.names = FALSE); print(xb)
  sp3 <- group_strat_split(lb$.grp, lb$PM, CFG$p_train)
  tr3 <- lb[sp3$train, ]; te3 <- lb[sp3$test, ]
  base_vars <- PREDICTORS; y4 <- te3$PM; m1 <- which(y4 == 1); m0 <- which(y4 == 0); lb_res <- list()
  for (set_name in c("primary predictors", "+ type of birth, child sex and preceding birth interval")) {
    PREDICTORS <- if (grepl("birth", set_name)) c(base_vars, LB_EXTRA) else base_vars
    for (m in CFG$models) {
      cat("Live-birth cohort:", set_name, "-", m, "\n")
      p <- fit_predict(m, tr3, te3, FALSE, HP)$pred
      bs <- t(vapply(seq_len(CFG$n_boot_loso), function(b) {
        ix <- c(sample(m1, length(m1), TRUE), sample(m0, length(m0), TRUE))
        c(pr_auc(y4[ix], p[ix]), roc_auc(y4[ix], p[ix])) }, numeric(2)))
      lb_res[[length(lb_res) + 1]] <- data.frame(predictor_set = set_name, model = m,
        n_test = length(y4), deaths_test = sum(y4), PR_AUC = pr_auc(y4, p), PR_lo = ci(bs[, 1])[1], PR_hi = ci(bs[, 1])[2],
        ROC_AUC = roc_auc(y4, p), ROC_lo = ci(bs[, 2])[1], ROC_hi = ci(bs[, 2])[2])
    }
  }
  PREDICTORS <- base_vars
  lb_res <- bind_rows(lb_res); write.csv(lb_res, out("livebirth_cohort_analysis.csv"), row.names = FALSE); print(lb_res)
}

# ----------------------------------------------------------------------------
# 8e. POST HOC, LITERATURE-MOTIVATED ADDITION: pregnancy interval (D8d)
#     Same train/test split as the main analysis; primary predictors with and
#     without the pregnancy-interval category.
# ----------------------------------------------------------------------------
if (CFG$run_pregint_analysis && any(!is.na(dat[[PI_EXTRA]]))) {
  base_vars <- PREDICTORS; y5 <- test$PM; n1_ <- which(y5 == 1); n0_ <- which(y5 == 0); pi_res <- list()
  for (set_name in c("primary predictors", "+ pregnancy interval")) {
    PREDICTORS <- if (grepl("interval", set_name)) c(base_vars, PI_EXTRA) else base_vars
    for (m in CFG$models) {
      cat("Pregnancy-interval analysis:", set_name, "-", m, "\n")
      p <- fit_predict(m, train, test, FALSE, HP)$pred
      bs <- t(vapply(seq_len(CFG$n_boot_loso), function(b) {
        ix <- c(sample(n1_, length(n1_), TRUE), sample(n0_, length(n0_), TRUE))
        c(pr_auc(y5[ix], p[ix]), roc_auc(y5[ix], p[ix])) }, numeric(2)))
      pi_res[[length(pi_res) + 1]] <- data.frame(predictor_set = set_name, model = m, prevalence_test = mean(y5),
        PR_AUC = pr_auc(y5, p), PR_lo = ci(bs[, 1])[1], PR_hi = ci(bs[, 1])[2],
        ROC_AUC = roc_auc(y5, p), ROC_lo = ci(bs[, 2])[1], ROC_hi = ci(bs[, 2])[2])
    }
  }
  PREDICTORS <- base_vars
  pi_res <- bind_rows(pi_res); write.csv(pi_res, out("pregnancy_interval_analysis.csv"), row.names = FALSE); print(pi_res)
  xp <- as.data.frame(table(preg_interval = dat[[PI_EXTRA]], PM = dat$PM, useNA = "ifany"))
  write.csv(xp, out("pregnancy_interval_by_outcome.csv"), row.names = FALSE); print(xp)
}

# ----------------------------------------------------------------------------
# 8f. SUPPLEMENTARY TABLE S3: extended predictor sets (all post hoc), three separate panels.
#     Panel C (V228) is NOT a valid predictor; it is shown only to explain its exclusion.
# ----------------------------------------------------------------------------
keep_cols <- c("predictor_set", "model", "PR_AUC", "PR_lo", "PR_hi", "ROC_AUC", "ROC_lo", "ROC_hi")
s3 <- list()
if (exists("pi_res")) s3$A <- cbind(panel = "A. All pregnancies: primary predictors + pregnancy interval",
  n_test = nrow(test), deaths_test = sum(test$PM), prevalence_test = mean(test$PM), pi_res[, keep_cols])
if (exists("lb_res")) s3$B <- cbind(panel = "B. Live-birth cohort (early neonatal death): + type of birth, child sex, preceding birth interval",
  n_test = lb_res$n_test, deaths_test = lb_res$deaths_test, prevalence_test = lb_res$deaths_test / lb_res$n_test, lb_res[, keep_cols])
if (exists("abl_res")) s3$C <- cbind(panel = "C. All pregnancies: + termination history (V228). NOT a valid predictor (includes stillbirth); shown to explain its exclusion",
  n_test = nrow(test), deaths_test = sum(test$PM), prevalence_test = mean(test$PM), abl_res[, keep_cols])
if (length(s3)) { s3 <- bind_rows(s3); s3$PR_AUC_null <- s3$prevalence_test
  write.csv(s3, out("tableS3_extended_predictor_sets.csv"), row.names = FALSE); cat("Wrote Supplementary Table S3\n") }

# ----------------------------------------------------------------------------
# 9. ADJUSTED ODDS RATIOS (manuscript Table S2): survey-design logistic models
#    Imputation values learned on the full analytic data (descriptive/inferential
#    use only; NOT used for prediction).
# ----------------------------------------------------------------------------
full_prep <- learn_prep(dat)
xf_all <- apply_prep(dat, full_prep)
xf <- xf_all[, intersect(AOR_VARS, names(xf_all)), drop = FALSE]
aor_dat <- cbind(PM = dat$PM, xf, survey_f = factor(dat$survey_year),
                 .psu = dat$.psu, .strata = dat$.strata, wt = dat$wt)
aor_fit <- function(d, with_year) {
  f <- reformulate(c(names(xf), if (with_year) "survey_f"), response = "PM")
  m <- svyglm(f, design = svydesign(ids = ~.psu, strata = ~.strata, weights = ~wt, data = d, nest = TRUE),
              family = quasibinomial())
  cf <- cbind(OR = coef(m), confint(m)); out_ <- as.data.frame(exp(cf)); out_$term <- rownames(cf); out_
}
aor <- bind_rows(
  cbind(survey = "Pooled", aor_fit(aor_dat, TRUE)),
  do.call(rbind, lapply(yrs, function(y) cbind(survey = as.character(y),
        tryCatch(aor_fit(aor_dat[aor_dat$survey_f == y, ], FALSE), error = function(e) data.frame(OR = NA, `2.5 %` = NA, `97.5 %` = NA, term = NA, check.names = FALSE))))))
write.csv(aor, out("tableS2_adjusted_odds_ratios.csv"), row.names = FALSE)

# Live-birth cohort: type of birth is recorded only for live births (D8c), so its odds ratio
# is estimated here, in live births, instead of in the main table.
lbd <- dat[!is.na(dat$B0), ]
PRED_SAVE <- PREDICTORS; PREDICTORS <- c(AOR_VARS, LB_EXTRA)
xl <- apply_prep(lbd, learn_prep(lbd)); PREDICTORS <- PRED_SAVE
lb_aor_dat <- cbind(PM = lbd$PM, xl, survey_f = factor(lbd$survey_year),
                    .psu = lbd$.psu, .strata = lbd$.strata, wt = lbd$wt)
m_lb <- svyglm(reformulate(c(names(xl), "survey_f"), response = "PM"),
               design = svydesign(ids = ~.psu, strata = ~.strata, weights = ~wt, data = lb_aor_dat, nest = TRUE),
               family = quasibinomial())
cf_lb <- cbind(OR = coef(m_lb), confint(m_lb)); aor_lb <- as.data.frame(exp(cf_lb)); aor_lb$term <- rownames(cf_lb)
write.csv(aor_lb, out("tableS2b_AOR_livebirth_cohort.csv"), row.names = FALSE); print(aor_lb[grepl("TypeOfBirth", aor_lb$term), ])

# ----------------------------------------------------------------------------
# 10. REPRODUCIBILITY RECORD
# ----------------------------------------------------------------------------
writeLines(capture.output(sessionInfo()), out("sessionInfo.txt"))
cat("Done. All outputs written to", normalizePath(CFG$out_dir), "\n")
