# Perinatal mortality in Bangladesh: trend analysis and machine-learning prediction (BDHS 2007-2022)

Analysis code and aggregate results for the manuscript *"Perinatal mortality trends in Bangladesh and the limits of
machine-learning prediction from survey data: a pooled analysis of five Demographic and Health Surveys, 2007-2022"*


## What is and is not in this repository

* **Included:** R and Python code, and all aggregate output tables and figures (no individual-level records).
* **Not included:** the Demographic and Health Survey (DHS) data. The DHS Program does not allow redistribution. Register for
  free at <https://dhsprogram.com>, request the Bangladesh surveys (2007, 2011, 2014, 2017-18, 2022), and place the five files in one folder.
  Record-level model predictions (`*.rds`) are not shared either, because they are derived from the survey records.

## Folder layout

| Path | Content |
|---|---|
| `scripts/01_main_analysis_11predictors.R` | **Primary analysis.** Raw DHS files to every table and figure: trend, five models, calibration, decision curves, leave-one-survey-out validation, post hoc analyses |
| `scripts/02_addon_analyses_11predictors.R` | Subgroup performance, train/test balance, paired weighted-vs-unweighted comparison, complete-case analysis (run after script 01, same R session) |
| `scripts/03_main_analysis_12predictors_sensitivity.R` | Same as 01 but with age at first birth (V212) as a twelfth predictor (sensitivity analysis) |
| `scripts/04_sensitivity_drop_AgeAtFirstBirth.R` | Refits the five models without age at first birth on the split of script 03 and compares with paired bootstrap |
| `scripts/06_check_five_alive_records.R` | Sensitivity check of the five perinatal deaths with a child recorded as alive (all 2022) |
| `scripts/05_make_manuscript_figures.py` | Fig. 1 (flow), Fig. 2 (trend) and the two-panel Fig. 3 from the output files |
| `outputs/primary_11predictors/` | Results of scripts 01 and 02 (manuscript tables and figures) and `sessionInfo.txt` |
| `outputs/sensitivity_12predictors/` | Results of scripts 03 and 04 |

## Requirements

R 4.6.0 (Windows 11) with: survey 4.5, ranger 0.18.0, xgboost 3.2.1.1, BART 2.9.10, BoomSpikeSlab 1.2.7, PRROC 1.4, pROC 1.19.0.1,
ResourceSelection 0.3-6, haven 2.5.5, dplyr 1.2.1, tidyr 1.3.2, ggplot2 4.0.3 (full list in `outputs/primary_11predictors/sessionInfo.txt`).
Python 3 with pandas, matplotlib and pillow for script 05.

## How to reproduce

```r
Sys.setenv(PM_DATA_DIR = "path/to/folder/with/the/five/sav/files")
Sys.setenv(PM_OUT_DIR  = "path/to/output_primary")
source("scripts/01_main_analysis_11predictors.R")     # several hours: BART is fitted about 11 times
source("scripts/02_addon_analyses_11predictors.R")    # same R session; refits five models once (about 20 minutes)
```

* The expected file names are set in `CFG$files` at the top of script 01 (`PMRdata_2007.sav`, `PMRdata_2011.sav`, `PMRdata_2014 (1).sav`,
  `PMRdata_2017-18.sav`, `PMRdata_2022 (1).sav`). Edit them if yours differ.
* Seed 123 is used throughout. Bootstrap: 1,000 resamples (200 in leave-one-survey-out validation).
* Setting `PM_REUSE_DIR` to the folder of a finished run reloads saved predictions and skips model fitting (minutes instead of hours).
* Sensitivity analysis: run script 03 (set a different `PM_OUT_DIR`), then script 04.

## Which file feeds which manuscript table or figure

| Manuscript | File (in `outputs/primary_11predictors/` unless stated) |
|---|---|
| Table 1 | `table1_characteristics.csv` |
| Table 2, Fig. 2 | `table2_trend_by_survey.csv`, `table2b_components_by_survey.csv`; trend test in `trend_summary.csv`, `cochran_armitage*.csv` |
| Tables 3 and 4 | `table3_test_performance.csv` (paired differences in `pr_auc_paired_differences.csv`) |
| Table 5 | `tableS2_adjusted_odds_ratios.csv` (survey = Pooled) |
| Fig. 1 | `participant_flow_counts.csv`, `train_test_counts.csv`, `stillbirth_identification_check.csv` |
| Fig. 3 to 6, Fig. S1, S2 | `fig2A_PR_curves.png`, `fig2B_ROC_curves.png`, `fig3_calibration_unweighted.png`, `fig4_decision_curve.png`, `fig5_variable_importance.png`, `figS1_confusion_matrices.png`, `figS2_calibration_all_variants.png` |
| Table S1 | `missing_data_by_predictor_survey.csv` |
| Table S2, S9 | `tableS2_adjusted_odds_ratios.csv`, `tableS2b_AOR_livebirth_cohort.csv` |
| Table S3 | `dca_net_benefit.csv` |
| Table S4 | rows of `table3_test_performance.csv` (weighted variants) |
| Table S5 | `tuning_RF.csv`, `tuning_XGB.csv` |
| Table S6 | `loso_validation.csv` |
| Table S7 | `variable_importance.csv` |
| Table S8 | `tableS3_extended_predictor_sets.csv` |
| Table S10 | `subgroup_performance.csv` |
| Table S11 | `train_test_distribution.csv` |
| Table S12 | `weighted_vs_unweighted_pr_auc.csv` |
| Table S13 | `complete_case_sensitivity.csv` |
| Table S14 | `outputs/sensitivity_12predictors/sensitivity_drop_AgeAtFirstBirth.csv` |

## Design decisions worth knowing

* The split is at mother level (survey, cluster, household and line number), stratified by outcome; tuning and thresholds use
  out-of-fold predictions inside the training set; the test set is used once.
* Imputation values, factor levels and class weights are learned on training data only.
* Primary models are **unweighted**. Class-weighted LR, RF and XGBoost are sensitivity analyses (BART and spike-and-slab have no case-weight argument).
* Age at first birth (V212) is not a primary predictor: it is undefined for women with no live birth (all 203 such records are perinatal deaths).
* Type of birth, termination history (V228), antenatal care and place of delivery are not primary predictors (see the manuscript Methods).

## Use of AI tools

During the preparation of this repository and the associated manuscript, the authors used Google Gemini and Claude AI for R code review/assistance, documentation drafting, and language editing. All scripts, outputs, and text were reviewed and verified by the authors, who take full responsibility for the final content and results.

## Licence

MIT, see `LICENSE`. The survey data remain subject to the DHS Program terms of use.
