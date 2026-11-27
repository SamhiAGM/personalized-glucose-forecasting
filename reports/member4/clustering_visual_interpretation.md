# Participant-clustering visual interpretation

Both datasets use the already selected descriptive K-Means k=2 configurations (seed 42, n_init=50). Existing fitted scalers, estimators and assignments are reused without refitting clusters or predictive models. PCA is newly fitted only to display the standardized selected feature space in two dimensions; its coordinates never enter cluster fitting or selection. Shanghai uses four features and 80 participants; CGMacros uses three features and 35 participants after the previously documented coverage exclusion.

Names below are relative within each dataset. “Higher average glucose pattern” and “Lower average glucose pattern” order the existing labels by mean glucose; they are not clinical categories or evidence of medical causation. Feature profiles help describe the chosen partition but are not independent validation because the same features formed the clusters.

## shanghai

Cluster sizes: {'1': 47, '0': 33}. Two-dimensional PCA retains **83.1%** of standardized feature variance (PC1 66.2%, PC2 17.0%). Remaining dimensions can change apparent overlap; plotted separation alone does not validate clusters. X markers show projected original-space K-Means centers, not centers fitted in PCA space.

The fixed solution has silhouette 0.368, DBI 1.056, subsampling median/p10 ARI 1.000/0.937, and feature-sensitivity median ARI 0.676. These perturbation summaries are descriptive, not confidence intervals. K-Means k=3 remains a documented alternative, and Ward was less stable under participant subsampling.

| Pattern | n | Mean glucose | Glucose SD | Daytime minus nighttime |
|---|---:|---:|---:|---:|
| Lower average glucose pattern | 47 | 122.35 | 30.72 | 12.70 |
| Higher average glucose pattern | 33 | 163.06 | 51.32 | 28.48 |

Entries are cluster means of participant-level summaries, in mg/dL. The higher-average group also has greater average observed variability and a larger daytime-minus-nighttime difference. This is a relative description of observed recording windows. It does not establish a diagnosis, treatment need or physiological cause.

Mean participant absolute 15-minute changes are 5.72 versus 7.81 mg/dL in the lower- and higher-change groups respectively.

![Silhouette and Davies–Bouldin across k](../../results/member4/figures/clustering_final/shanghai_candidate_metrics.png)

![Cluster sizes](../../results/member4/figures/clustering_final/shanghai_cluster_sizes.png)

![PCA display](../../results/member4/figures/clustering_final/shanghai_pca_scatter.png)

![Standardized profiles](../../results/member4/figures/clustering_final/shanghai_profile_heatmap.png)

![Original-unit distributions](../../results/member4/figures/clustering_final/shanghai_feature_distributions.png)

### Post-selection demographic/clinical descriptions

These summaries were computed only after the configuration and assignment hashes were fixed. They cannot change the chosen clusters. Only one consistent, nonmissing value per participant/feature is used; inconsistent Shanghai clinical records are excluded feature by feature. No tests, p-values or adjusted clinical comparisons are performed. Different valid denominators, small cohorts and potential confounding limit interpretation. Values below are observational descriptions, not external validation.

| Pattern | Clinical variable | Unit | Valid n | Statistic | Summary |
|---|---|---|---:|---|---|
| Higher average glucose pattern | participant_age | years | 33 | median [Q1,Q3] | 63.00 [57.00, 71.00] |
| Lower average glucose pattern | participant_age | years | 47 | median [Q1,Q3] | 63.00 [49.50, 67.00] |
| Higher average glucose pattern | participant_sex | categorical | 33 | Female | 14 (42.4%) |
| Higher average glucose pattern | participant_sex | categorical | 33 | Male | 19 (57.6%) |
| Lower average glucose pattern | participant_sex | categorical | 47 | Female | 25 (53.2%) |
| Lower average glucose pattern | participant_sex | categorical | 47 | Male | 22 (46.8%) |
| Higher average glucose pattern | participant_bmi | kg/m^2 | 32 | median [Q1,Q3] | 23.13 [21.99, 24.60] |
| Lower average glucose pattern | participant_bmi | kg/m^2 | 45 | median [Q1,Q3] | 24.31 [22.27, 26.37] |
| Higher average glucose pattern | diabetes_duration_years | years | 33 | median [Q1,Q3] | 10.00 [2.00, 16.00] |
| Lower average glucose pattern | diabetes_duration_years | years | 45 | median [Q1,Q3] | 4.00 [0.58, 10.00] |
| Higher average glucose pattern | hba1c_mmol_mol | mmol/mol | 30 | median [Q1,Q3] | 92.90 [71.04, 105.20] |
| Lower average glucose pattern | hba1c_mmol_mol | mmol/mol | 39 | median [Q1,Q3] | 55.20 [45.91, 78.15] |

Numeric summaries are median [Q1,Q3] when at least five consistent values exist. Small nonzero categorical cells suppress the entire variable across both patterns. CGMacros laboratory units remain those declared as “dataset laboratory unit”; no HbA1c unit conversion is inferred. These are post hoc descriptions only.

Post-selection participant_age summaries (lower-average versus higher-average pattern): 63.00 [49.50, 67.00] (valid n=47) versus 63.00 [57.00, 71.00] (valid n=33). These differences or similarities are unadjusted descriptions; no causal or significance claim follows, and neither variable influenced selection.

Post-selection participant_bmi summaries (lower-average versus higher-average pattern): 24.31 [22.27, 26.37] (valid n=45) versus 23.13 [21.99, 24.60] (valid n=32). These differences or similarities are unadjusted descriptions; no causal or significance claim follows, and neither variable influenced selection.

## cgmacros

Cluster sizes: {'0': 25, '1': 10}. Two-dimensional PCA retains **94.8%** of standardized feature variance (PC1 72.5%, PC2 22.3%). Remaining dimensions can change apparent overlap; plotted separation alone does not validate clusters. X markers show projected original-space K-Means centers, not centers fitted in PCA space.

The fixed solution has silhouette 0.530, DBI 0.764, subsampling median/p10 ARI 1.000/0.852, and feature-sensitivity median ARI 0.776. These perturbation summaries are descriptive, not confidence intervals. K-Means k=3 remains a documented alternative, and Ward was less stable under participant subsampling.

| Pattern | n | Mean glucose | Glucose SD | Daytime minus nighttime |
|---|---:|---:|---:|---:|
| Lower average glucose pattern | 25 | 93.18 | 19.30 | 3.61 |
| Higher average glucose pattern | 10 | 142.01 | 42.70 | 17.20 |

Entries are cluster means of participant-level summaries, in mg/dL. The higher-average group also has greater average observed variability and a larger daytime-minus-nighttime difference. This is a relative description of observed recording windows. It does not establish a diagnosis, treatment need or physiological cause.

![Silhouette and Davies–Bouldin across k](../../results/member4/figures/clustering_final/cgmacros_candidate_metrics.png)

![Cluster sizes](../../results/member4/figures/clustering_final/cgmacros_cluster_sizes.png)

![PCA display](../../results/member4/figures/clustering_final/cgmacros_pca_scatter.png)

![Standardized profiles](../../results/member4/figures/clustering_final/cgmacros_profile_heatmap.png)

![Original-unit distributions](../../results/member4/figures/clustering_final/cgmacros_feature_distributions.png)

### Post-selection demographic/clinical descriptions

These summaries were computed only after the configuration and assignment hashes were fixed. They cannot change the chosen clusters. Only one consistent, nonmissing value per participant/feature is used; inconsistent Shanghai clinical records are excluded feature by feature. No tests, p-values or adjusted clinical comparisons are performed. Different valid denominators, small cohorts and potential confounding limit interpretation. Values below are observational descriptions, not external validation.

| Pattern | Clinical variable | Unit | Valid n | Statistic | Summary |
|---|---|---|---:|---|---|
| Lower average glucose pattern | participant_age | years | 25 | median [Q1,Q3] | 48.00 [34.00, 54.00] |
| Higher average glucose pattern | participant_age | years | 10 | median [Q1,Q3] | 55.00 [47.50, 59.50] |
| Lower average glucose pattern | participant_sex_code | categorical | 25 | Female | 16 (64.0%) |
| Lower average glucose pattern | participant_sex_code | categorical | 25 | Male | 9 (36.0%) |
| Higher average glucose pattern | participant_sex_code | categorical | 10 | Female | 5 (50.0%) |
| Higher average glucose pattern | participant_sex_code | categorical | 10 | Male | 5 (50.0%) |
| Lower average glucose pattern | participant_bmi | kg/m^2 | 25 | median [Q1,Q3] | 29.16 [24.34, 36.43] |
| Higher average glucose pattern | participant_bmi | kg/m^2 | 10 | median [Q1,Q3] | 30.83 [29.06, 33.73] |
| Lower average glucose pattern | hba1c_lab | dataset laboratory unit | 25 | median [Q1,Q3] | 5.60 [5.30, 5.90] |
| Higher average glucose pattern | hba1c_lab | dataset laboratory unit | 10 | median [Q1,Q3] | 7.00 [6.45, 7.20] |
| Lower average glucose pattern | fasting_glucose_lab | dataset laboratory unit | 25 | median [Q1,Q3] | 102.00 [96.00, 109.00] |
| Higher average glucose pattern | fasting_glucose_lab | dataset laboratory unit | 10 | median [Q1,Q3] | 149.00 [140.50, 172.00] |

Numeric summaries are median [Q1,Q3] when at least five consistent values exist. Small nonzero categorical cells suppress the entire variable across both patterns. CGMacros laboratory units remain those declared as “dataset laboratory unit”; no HbA1c unit conversion is inferred. These are post hoc descriptions only.

Post-selection participant_age summaries (lower-average versus higher-average pattern): 48.00 [34.00, 54.00] (valid n=25) versus 55.00 [47.50, 59.50] (valid n=10). These differences or similarities are unadjusted descriptions; no causal or significance claim follows, and neither variable influenced selection.

Post-selection participant_bmi summaries (lower-average versus higher-average pattern): 29.16 [24.34, 36.43] (valid n=25) versus 30.83 [29.06, 33.73] (valid n=10). These differences or similarities are unadjusted descriptions; no causal or significance claim follows, and neither variable influenced selection.

## Coverage, privacy and reproduction

The clustering feature construction excludes one CGMacros participant for inadequate recording coverage; all 80 Shanghai participants were retained. Irregular sampling, gaps, selection of forecasting-eligible records and the Shanghai session metadata limitation remain. The PCA projection, sample distributions and heatmaps describe these particular feature definitions; they cannot establish discrete biological participant types. Shanghai feature-representation sensitivity remains material even though subsampling agreement is high.

Identifier-free PCA scatters show one point per eligible participant and no hover data or ID labels. Exact coordinate/identity associations and clinical joins are local-only *.local.csv files. Distribution figures show aggregate boxes without individual or outlier markers. No new participant-linked outputs are intended for publication. PNG and SVG files are saved for each of five figure types per dataset, alongside aggregate profile, loading, variance and clinical-description tables.

All 252 original source files and 40 cached files retain their hashes. Both selected configurations and local assignments are unchanged. No clinical variable was used to refit/reselect clusters. No predictive model or clustering estimator was rerun. Only two PCA display fits were performed. No final-test predictions or assignments were generated.

```powershell
python -B notebooks/member4/test_clustering_visualizations.py
python -B notebooks/member4/visualize_final_clusters.py --source-root C:\Users\mssmo\Documents\glucose\Smart_Glucose_Work
```

PCA reference: [scikit-learn PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html).

**Final-test evaluation: NOT STARTED.**
