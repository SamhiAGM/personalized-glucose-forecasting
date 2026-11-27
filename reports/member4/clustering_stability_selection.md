# Participant clustering stability and descriptive selection

Protocol frozen before stability fitting in clustering_stability_plan.json and clustering_stability_freeze.json. Candidates: K-Means and Euclidean Ward at k=2 (preliminary shortlist) plus k=3 alternatives. k=4–6 retain their earlier scores but were not advanced: poorer separation/fragmentation in Shanghai and/or small CGMacros clusters. No clinical outcome, prediction error or final-test result enters this choice.

## Perturbations and weighting

K-Means: 50 single-start seeds (n_init=1) and 20 production-setting seeds (n_init=50), separately per k/dataset. Ward has no randomized initialization. Participant subsampling: 100 80% samples without replacement per candidate; the same ID draws are used across algorithms and k within a dataset. Each subset gets a freshly fitted StandardScaler and freshly fitted clustering model. No scaler sees omitted participants. No Agglomerative predict call is used.

Each subsample is compared with the original reference restricted to sampled IDs. Consecutive subsample fits are also compared on their ID intersection only. Five saved development-fold groups are omitted in turn using the original assignments, with preprocessing refitted on the remaining eligible participants. These are descriptive perturbations, not held-out predictive validation.

Feature sensitivity: replace SD with CV/IQR, omit day/night, RobustScaler instead of StandardScaler, omit Shanghai dynamics, add/replace CGMacros dynamics, and add mean or peak measured meal response separately. Clinical inputs remain excluded. These perturbations intentionally change feature weighting or the question; disagreement is documented rather than optimized away.

Coverage sensitivity: >=96 observed-slot hours and >=3 paired dates; and >=2 dates with >=20 valid observed-slot hours each. The complete-day variant gives dates equal weights and observations equal weights within date. Mean and SD use weighted moments including between-day variation (weighted sample-SD correction 1−sum w²); 15-minute changes and day/night contrasts are averaged across retained dates. No gaps are interpolated. Membership losses and changed estimates are recorded. Every comparison uses shared participants only.

ARI is label-invariant and can be negative. Perturbation medians, 10th percentiles and ranges describe sensitivity, not confidence intervals. Overlapping subsamples/omission sets are dependent and are not independent participants. Cluster sizes and small-cluster frequency accompany ARI. Low shared-reference diversity is recorded per run, not hidden.

## Candidate evidence

### shanghai

| Candidate | Silhouette | DBI | Subsample ARI median / p10 | Feature ARI median / minimum | Coverage ARI median / minimum | Passes heuristic screen |
|---|---:|---:|---:|---:|---:|:---:|
| kmeans, k=2 | 0.368 | 1.056 | 1.000 / 0.937 | 0.676 / 0.635 | 0.975 / 0.950 | Yes |
| kmeans, k=3 | 0.287 | 1.101 | 0.948 / 0.674 | 0.613 / 0.605 | 0.962 / 0.924 | Yes |
| agglomerative_ward, k=2 | 0.367 | 0.965 | 0.670 / 0.269 | 0.414 / 0.129 | 0.844 / 0.688 | No |
| agglomerative_ward, k=3 | 0.253 | 1.064 | 0.532 / 0.293 | 0.331 / 0.231 | 0.683 / 0.592 | No |

Selection status: **selected_descriptive**. Descriptive reference: **kmeans, k=2**, sizes {'0': 33, '1': 47}. Active features: mean_glucose_mg_dl, sd_glucose_mg_dl, mean_absolute_change_15min_mg_dl, day_minus_night_glucose_mg_dl.

Heuristic eligibility combines separation, subsampling distribution, small-cluster frequency, feature/coverage stability, multi-start sensitivity and a standardized mean-profile contrast. Thresholds were frozen before perturbation results and are explicitly exploratory, not statistical tests. Eligible solutions are compared by equal-weight mean ranks of silhouette, DBI and three stability summaries; simpler k and then K-Means break exact ties. Alternative candidates and failed criteria are retained in configuration_decision_table.csv.

Selected/reference initialization: multi-start median ARI 1.000, single-start minimum 1.000

Reference fold-omission ARI median/minimum: 1.000/0.877. Subsample small-cluster fraction: 0.000. Coverage comparisons retain at least 76 shared participants.

| Pattern/cluster | Participants | Feature | Mean in original units | Standardized mean |
|---|---:|---|---:|---:|
| 0 | 33 | mean_glucose_mg_dl | 163.057 | 0.821 |
| 0 | 33 | sd_glucose_mg_dl | 51.318 | 0.945 |
| 0 | 33 | mean_absolute_change_15min_mg_dl | 7.808 | 0.756 |
| 0 | 33 | day_minus_night_glucose_mg_dl | 28.475 | 0.605 |
| 1 | 47 | mean_glucose_mg_dl | 122.351 | -0.576 |
| 1 | 47 | sd_glucose_mg_dl | 30.722 | -0.664 |
| 1 | 47 | mean_absolute_change_15min_mg_dl | 5.722 | -0.531 |
| 1 | 47 | day_minus_night_glucose_mg_dl | 12.703 | -0.425 |

These profiles distinguish recorded glucose level, variability/dynamics and clock-time patterns. Their means are descriptive in mg/dL (15-minute absolute differences also in mg/dL); cluster labels are arbitrary and are not diagnoses. The ordered pattern labels use mean glucose only to make local assignments readable; they do not reorder or refit clusters.

Most sensitive reference perturbations: omit_dynamics: ARI=0.635, shared n=80; replace_sd_with_cv: ARI=0.676, shared n=80; add_mean_meal_response: ARI=0.676, shared n=80; add_peak_meal_response: ARI=0.676, shared n=80; robust_scaling: ARI=0.854, shared n=80.

This is the final descriptive configuration for the current development feature definition. It is not proof of discrete participant types; inspect the low-tail and individual sensitivity results and retain competing plausible solutions. No single score determines this choice.

### cgmacros

| Candidate | Silhouette | DBI | Subsample ARI median / p10 | Feature ARI median / minimum | Coverage ARI median / minimum | Passes heuristic screen |
|---|---:|---:|---:|---:|---:|:---:|
| kmeans, k=2 | 0.530 | 0.764 | 1.000 / 0.852 | 0.776 / 0.772 | 0.941 / 0.882 | Yes |
| kmeans, k=3 | 0.514 | 0.873 | 0.878 / 0.538 | 0.609 / 0.402 | 0.950 / 0.899 | Yes |
| agglomerative_ward, k=2 | 0.530 | 0.764 | 0.855 / 0.394 | 0.662 / 0.161 | 0.941 / 0.882 | No |
| agglomerative_ward, k=3 | 0.517 | 0.679 | 0.864 / 0.432 | 0.580 / 0.277 | 0.932 / 0.863 | No |

Selection status: **selected_descriptive**. Descriptive reference: **kmeans, k=2**, sizes {'0': 25, '1': 10}. Active features: mean_glucose_mg_dl, sd_glucose_mg_dl, day_minus_night_glucose_mg_dl.

Heuristic eligibility combines separation, subsampling distribution, small-cluster frequency, feature/coverage stability, multi-start sensitivity and a standardized mean-profile contrast. Thresholds were frozen before perturbation results and are explicitly exploratory, not statistical tests. Eligible solutions are compared by equal-weight mean ranks of silhouette, DBI and three stability summaries; simpler k and then K-Means break exact ties. Alternative candidates and failed criteria are retained in configuration_decision_table.csv.

Selected/reference initialization: multi-start median ARI 1.000, single-start minimum 0.882

Reference fold-omission ARI median/minimum: 1.000/0.852. Subsample small-cluster fraction: 0.000. Coverage comparisons retain at least 35 shared participants.

| Pattern/cluster | Participants | Feature | Mean in original units | Standardized mean |
|---|---:|---|---:|---:|
| 0 | 25 | mean_glucose_mg_dl | 93.178 | -0.466 |
| 0 | 25 | sd_glucose_mg_dl | 19.295 | -0.549 |
| 0 | 25 | day_minus_night_glucose_mg_dl | 3.614 | -0.403 |
| 1 | 10 | mean_glucose_mg_dl | 142.014 | 1.165 |
| 1 | 10 | sd_glucose_mg_dl | 42.705 | 1.373 |
| 1 | 10 | day_minus_night_glucose_mg_dl | 17.203 | 1.008 |

These profiles distinguish recorded glucose level, variability/dynamics and clock-time patterns. Their means are descriptive in mg/dL (15-minute absolute differences also in mg/dL); cluster labels are arbitrary and are not diagnoses. The ordered pattern labels use mean glucose only to make local assignments readable; they do not reorder or refit clusters.

Most sensitive reference perturbations: omit_day_night: ARI=0.772, shared n=35; add_dynamics: ARI=0.772, shared n=35; replace_sd_with_dynamics: ARI=0.772, shared n=35; add_mean_meal_response: ARI=0.776, shared n=35; add_peak_meal_response: ARI=0.776, shared n=35.

This is the final descriptive configuration for the current development feature definition. It is not proof of discrete participant types; inspect the low-tail and individual sensitivity results and retain competing plausible solutions. No single score determines this choice.

## Outputs, verification and limitations

Valid perturbations: 1196/1196. Reconstructed 1196 reference shared-ID ARIs and 792 consecutive-subsample shared-ID ARIs from saved assignments and checked scaler fitting counts. Four focused synthetic tests passed for shared-ID/label invariance, rejection of absent overlap, subset-fitted preprocessing and complete-day coverage. All 252 original source files and 40 earlier model/cache files are unchanged. Original candidate tables, freezes and assignments remain intact. No final-test predictions or cluster assignments were generated.

stability_runs.csv saves every configuration, seed, score, shared count, subset scaler statistics and status. stability_summaries.csv and configuration_decision_table.csv summarize the evidence. subsample_pairwise_shared_ari.csv and algorithm_agreement.csv retain shared-label comparisons. Participant-linked perturbation and final/reference assignments are local-only *.local.csv files. Original-unit/standardized aggregate profiles are separate public candidates.

The reference to original labels uses scaling fitted on full development participants, while each perturbed fit uses subset-fitted scaling. ARI therefore measures joint membership/preprocessing sensitivity; it is not an unbiased predictive validation estimate. Feature/coverage scenarios use altered estimands/subsets. Stability cannot rule out continuous gradients, recording selection effects or uncertainty from only 80 and 35 eligible participants. The prior notebook-provenance discrepancy remains unresolved.

CGMacros K-Means and Ward share the same full-development k=2 partition, but their perturbed solutions differ: a common reference partition does not imply identical stability when participants are removed and the scaler/hierarchy or centroids are refitted. Shanghai feature sensitivity is also material despite strong subsampling stability; the selected definition should not be treated as universal across reasonable representations.

```powershell
python -B notebooks/member4/test_cluster_stability.py
python -B notebooks/member4/cluster_stability.py --source-root C:\Users\mssmo\Documents\glucose\Smart_Glucose_Work --freeze
python -B notebooks/member4/cluster_stability.py --source-root C:\Users\mssmo\Documents\glucose\Smart_Glucose_Work
python -B notebooks/member4/select_stable_clusters.py
```

References: [Adjusted Rand index](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html), [RobustScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.RobustScaler.html).

**Final-test evaluation: NOT STARTED.**
