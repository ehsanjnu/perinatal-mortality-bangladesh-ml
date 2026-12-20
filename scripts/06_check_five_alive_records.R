# 06_check_five_alive_records.R
# Sensitivity check for the five perinatal deaths that have a birth-history entry with the child recorded as alive
# (all in the 2022 survey). Compares the design-based trend and the 2022 estimate as classified, with the five
# excluded, and with the five reclassified as survivors.
# Run AFTER setting PM_DATA_DIR (folder with the DHS .sav files); this loads only the data-preparation part of script 01.
suppressPackageStartupMessages(library(survey))
src <- readLines("scripts/01_main_analysis_11predictors.R")
eval(parse(text = src[1:grep("^MISS_VARS <-", src)[1]]))   # data loading and recoding only
eval(parse(text = src[374:384]))                            # weights, year_c, psu, strata, design (lines of script 01)
bad <- with(dat, PM == 1 & !is.na(B0) & !is.na(B5) & B5 == 1)
cat("records:", sum(bad), "| all in 2022:", all(dat$survey_year[bad] == 2022), "\n")
print(dat[bad, intersect(c("survey_year", "V001", "V002", "V003", "B0", "B5", "B11"), names(dat))])
trend <- function(d) {
  des_ <- svydesign(ids = ~.psu, strata = ~.strata, weights = ~wt, data = d, nest = TRUE)
  m <- svyglm(I(PM == 1) ~ year_c, design = des_, family = quasibinomial())
  p22 <- svyciprop(~I(PM == 1), subset(des_, survey_year == 2022), method = "logit")
  ci <- exp(confint(m))["year_c", ]
  c(OR_per_year = unname(exp(coef(m)["year_c"])), lo = unname(ci[1]), hi = unname(ci[2]),
    p = summary(m)$coefficients["year_c", 4], pct_2022 = 100 * as.numeric(p22))
}
res <- rbind(as_classified = trend(dat), excluded = trend(dat[!bad, ]),
             reclassified_as_survivors = trend(transform(dat, PM = ifelse(bad, 0L, PM))))
print(round(res, 4))
# Result reported in the manuscript: OR per year 0.9788 / 0.9781 / 0.9781; 2022 estimate 3.91% / 3.87% / 3.86%.
