# Participant clustering: preliminary candidate comparison

Scope: **exploratory full-development descriptive clustering**, separately for Shanghai and CGMacros. Participants, not time-series rows, are the clustering units. There is no new predictive split or predictive validation score. Existing forecasting participant folds are unchanged. No final-test participants or prediction errors enter selection.

## Frozen methods and preprocessing

The plan and exact input/code hashes were frozen before fitting in `clustering_candidate_plan.json` and `clustering_candidate_freeze.json`. Shanghai has 80 eligible participants and four features: mean glucose, glucose SD, mean absolute gap-free 15-minute change, and paired-date day-minus-night glucose. CGMacros has 35 eligible participants and three features: mean, SD and day/night difference; one participant remains excluded by the prior coverage rules.

No imputation: previously eligible complete-case tables are used, with failure on new missing/nonfinite inputs. StandardScaler is fitted separately on each eligible development table (center each feature and scale by population SD, ddof=0); participants receive equal weights. Both algorithms use the same standardized space and full feature set. No PCA is used for fitting. Scaling does not remove remaining feature correlations and can be sensitive to extreme participant profiles.

Previously documented redundancy choices are fixed: CV and IQR are diagnostic/alternative SD measures, and the SD-correlated change feature is omitted from CGMacros primary clustering. Clinical, demographic, meal-secondary and coverage variables are excluded from this comparison. No additional feature selection was performed after seeing candidate scores.

Candidates: k=2,3,4,5,6 for both algorithms. K-Means uses k-means++, random_state=42, n_init=50, max_iter=300, tol=1e-4 and Lloyd updates. Ward Agglomerative uses Euclidean distance, no connectivity constraint and a complete hierarchy. Ward/Euclidean is a compatible pairing. Agglomerative has no randomized initialization or native predict method; it is not treated as an out-of-sample predictor.

Small-cluster warnings use size < max(3, ceil(5% of eligible participants)): Shanghai <4, CGMacros <3. Sizes at the threshold are not flagged. A separate imbalance warning marks largest-cluster share >90%. Warnings do not erase candidates or scores. A silhouette below 0.25 is flagged as a weak-separation heuristic, not a universal cutoff or significance test.

Higher Euclidean silhouette and lower Davies–Bouldin are favorable in the same standardized space. K-Means inertia is supplementary and normally falls as k grows; it is not compared across datasets or used alone to choose k. Agglomerative inertia is left blank, not represented as zero.

## Results and preliminary reasoning

### shanghai

| Algorithm | k | Silhouette ↑ | Davies–Bouldin ↓ | Cluster sizes | Inertia (K-Means) | Small / weak warning | Frontier |
|---|---:|---:|---:|---|---:|---|:---:|
| kmeans | 2 | 0.3679 | 1.0559 | 33,47 | 179.273 | No / No | Yes |
| kmeans | 3 | 0.2874 | 1.1010 | 39,19,22 | 136.491 | No / No | No |
| kmeans | 4 | 0.3068 | 1.0513 | 21,6,34,19 | 112.272 | No / No | No |
| kmeans | 5 | 0.2631 | 1.1278 | 17,28,18,11,6 | 96.128 | No / No | No |
| kmeans | 6 | 0.2633 | 1.2028 | 12,22,6,16,16,8 | 82.857 | No / No | No |
| agglomerative_ward | 2 | 0.3674 | 0.9647 | 60,20 | — | No / No | Yes |
| agglomerative_ward | 3 | 0.2529 | 1.0643 | 45,20,15 | — | No / No | No |
| agglomerative_ward | 4 | 0.2835 | 1.0509 | 39,20,15,6 | — | No / No | No |
| agglomerative_ward | 5 | 0.2238 | 1.1512 | 20,27,15,6,12 | — | No / Yes | No |
| agglomerative_ward | 6 | 0.2213 | 1.1942 | 27,6,10,10,12,15 | — | No / Yes | No |

Valid candidates: 10/10; small-cluster warnings: 0; weak-separation flags: 2; imbalance warnings: 0.

Non-dominated silhouette/DBI alternatives among candidates without size/imbalance warnings: kmeans, k=2, agglomerative_ward, k=2.

Preliminary review anchor(s), using the simplest k on that frontier: kmeans, k=2, agglomerative_ward, k=2. These are candidates to examine for stability and profile interpretability, not final selected clusterings.

Highest silhouette: kmeans k=2 (0.3679); lowest DBI: agglomerative_ward k=2 (0.9647). Those extrema alone do not establish a final solution. The frontier reflects tradeoffs between the two metrics, warning flags constrain interpretation, and simpler k reduces fragmentation in these modest cohorts.

![Candidate metrics](../../results/member4/figures/shanghai_clustering_candidate_scores.png)

### cgmacros

| Algorithm | k | Silhouette ↑ | Davies–Bouldin ↓ | Cluster sizes | Inertia (K-Means) | Small / weak warning | Frontier |
|---|---:|---:|---:|---|---:|---|:---:|
| kmeans | 2 | 0.5304 | 0.7641 | 25,10 | 45.380 | No / No | Yes |
| kmeans | 3 | 0.5139 | 0.8729 | 4,24,7 | 33.923 | No / No | No |
| kmeans | 4 | 0.3834 | 0.8544 | 18,8,4,5 | 25.105 | No / No | No |
| kmeans | 5 | 0.4060 | 0.6618 | 5,1,18,9,2 | 20.406 | Yes / No | No |
| kmeans | 6 | 0.3735 | 0.6341 | 3,18,1,7,5,1 | 15.801 | Yes / No | No |
| agglomerative_ward | 2 | 0.5304 | 0.7641 | 10,25 | — | No / No | Yes |
| agglomerative_ward | 3 | 0.5172 | 0.6793 | 25,8,2 | — | Yes / No | No |
| agglomerative_ward | 4 | 0.3598 | 0.9420 | 8,6,2,19 | — | Yes / No | No |
| agglomerative_ward | 5 | 0.3630 | 0.8134 | 6,19,2,7,1 | — | Yes / No | No |
| agglomerative_ward | 6 | 0.3370 | 0.6158 | 19,7,2,5,1,1 | — | Yes / No | No |

Valid candidates: 10/10; small-cluster warnings: 6; weak-separation flags: 0; imbalance warnings: 0.

Non-dominated silhouette/DBI alternatives among candidates without size/imbalance warnings: kmeans, k=2, agglomerative_ward, k=2.

Preliminary review anchor(s), using the simplest k on that frontier: kmeans, k=2, agglomerative_ward, k=2. These are candidates to examine for stability and profile interpretability, not final selected clusterings.

Highest silhouette: kmeans k=2 (0.5304); lowest DBI: agglomerative_ward k=6 (0.6158). Those extrema alone do not establish a final solution. The frontier reflects tradeoffs between the two metrics, warning flags constrain interpretation, and simpler k reduces fragmentation in these modest cohorts.

The two k=2 algorithms produce the same participant partition up to label permutation (adjusted Rand agreement=1.000). This is agreement on one fitted full-development table, not subsampling/initialization stability or external validation.

![Candidate metrics](../../results/member4/figures/cgmacros_clustering_candidate_scores.png)

## Limits and next step

No final configuration is selected. Silhouette and DBI describe geometric separation in a chosen, scaled feature space and favor certain compact structures; they are not clinical validation or evidence of discrete biological types. A good score can still arise from a continuous gradient or an isolated high-value profile. Cluster numbers are arbitrary and cannot be compared across algorithms/datasets as diagnoses.

Next, assess initialization sensitivity, participant-subsampling stability and coverage/feature sensitivity, then inspect profiles and small clusters. Preserve the frozen primary comparison and every result; do not tune definitions using final-test data or prediction errors. Existing participant folds can support a separate omission sensitivity analysis later, but the present full-development scores are not fold validation. No new random row split was created.

## Outputs and checks

Per-dataset candidate-score CSVs and candidate_configurations.json retain all 20 configurations and outcomes. scaling_parameters.csv records fitted means/scales. Participant-linked assignments and standardized matrices are `.local.csv` files ignored by Git. Fitted scaler/estimator caches reside in ignored models/member4/clustering_candidates/. No existing predictive model was refitted.

Verified all 20 saved partitions against cached estimator labels; reconstructed silhouette, DBI, cluster sizes, K-Means inertia and scaled-space statistics. Four focused synthetic tests passed for label-invariant metrics, rejection of degenerate partitions, Pareto tradeoff preservation and explicit deterministic K-Means/Ward settings. 252 protected source hashes and 20 earlier cache hashes remain unchanged. Predictive folds and the prior one-participant CGMacros coverage exclusion are preserved.

```powershell
python -B notebooks/member4/test_compare_clustering.py
# Freeze once before fitting; refuses to replace changed frozen inputs.
python -B notebooks/member4/compare_clustering.py --source-root C:\Users\mssmo\Documents\glucose\Smart_Glucose_Work --freeze
python -B notebooks/member4/compare_clustering.py --source-root C:\Users\mssmo\Documents\glucose\Smart_Glucose_Work
python -B notebooks/member4/report_clustering_candidates.py
```

Full reruns deterministically refit candidates; the report/verification command uses saved matrices/labels and does not fit anything. No predictive test data or target measurements are read: input measurements are solely the existing participant tables. Source files may be read as bytes to check integrity.

Method references: [K-Means](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html), [Ward Agglomerative Clustering](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html), and [clustering evaluation](https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation).

**Candidate comparison: COMPLETE. Stability assessment and final cluster selection: NOT STARTED. Final-test evaluation: NOT STARTED.**
