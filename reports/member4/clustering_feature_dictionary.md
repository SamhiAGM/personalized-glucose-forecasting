# Clustering feature dictionary

Units follow the metadata reconciliation addendum. The original candidate order is listed below. Shanghai retains four primary features; CGMacros omits the strongly SD-correlated 15-minute change candidate, retaining mean, SD and day/night difference. Exact active columns are recorded per dataset in participant_summary_evidence.json. Participant ID is a row key only. Clinical fields, coverage metrics, prediction target and model outputs are excluded from the predictor matrix. No scaling, imputation or clustering is performed in this step.

| Feature | Role | Definition | Unit | Rationale |
|---|---|---|---|---|
| mean_glucose_mg_dl | primary_level | Arithmetic mean of finite positive observed current glucose | mg/dL | Overall observed glucose level |
| sd_glucose_mg_dl | primary_variability | Sample SD (ddof=1) of finite positive observed current glucose | mg/dL | One primary overall variability measure |
| mean_absolute_change_15min_mg_dl | Shanghai_primary_CGMacros_diagnostic_sensitivity | Mean absolute current minus 15-minute-prior observed glucose; exact 15-minute horizon and same uninterrupted nominal-cadence valid segment | mg/dL per 15-minute difference | Short-horizon change; no cross-gap differences; omitted from CGMacros primary after redundancy inspection |
| day_minus_night_glucose_mg_dl | primary_clock_pattern | Mean across paired dates of (mean glucose 06:00-17:59 minus mean glucose 00:00-05:59 and 18:00-23:59); >=4 observed-slot hours in each period/date | mg/dL | Recorded-clock pattern with paired-date coverage |
| cv_glucose_percent | diagnostic_or_SD_replacement | 100 * sample SD / mean when mean > 0 | percent | Derived from mean/SD; excluded from primary predictors |
| iqr_glucose_mg_dl | diagnostic_or_SD_replacement | 75th minus 25th percentile, pandas default linear interpolation | mg/dL | Alternative robust variability; excluded from primary predictors |
| meal_mean_increment_0_120_mg_dl | conditional_secondary_only | Mean across >=5 isolated complete meal windows of trapezoidal integral 0..120 min of (observed glucose - baseline mean[-15,0]) divided by 120 | mg/dL | Measured average post-event increment, not a meal indicator |
| meal_peak_increment_0_120_mg_dl | conditional_secondary_only | Mean across >=5 qualifying windows of max(glucose[0,120] - baseline mean[-15,0]) | mg/dL | Measured peak increment; check redundancy with average increment before secondary clustering |

Means and SD weight retained observed samples equally within each participant. The input cadence is nominally constant within each dataset; gaps are never filled and do not receive duration weight. These statistics describe observed forecasting-eligible windows, not full continuous physiology. Paired-date day/night differences give qualifying dates equal weight. The same-date night combines its morning and evening hours; circadian biology and timestamp timezone are not inferred.

The four dimensions represent level, overall variability, short-horizon dynamics and clock-time pattern. SD, IQR and CV are intentionally not all included. Mean and SD can still correlate empirically, as can dynamics and variability; inspect the saved correlation matrix before the next modeling step. No feature has been removed or selected using cluster separation.

Downstream code must select exactly the active primary feature columns recorded for the dataset in participant_summary_evidence.json (four Shanghai / three CGMacros). Never pass the participant_id column, coverage audit, clinical descriptions or all-participant diagnostic table directly into a clustering estimator.
