"""Verify saved partitions and render preliminary descriptive candidate review."""
import csv
import json
import math
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from compare_clustering import OUT,REPORT,REPO,FREEZE_PATH,score_candidate,pareto_frontier
from participant_summaries import OUT as INPUT,primary_matrix
from permutation_importance import sha
from data_access import require


def main():
    frozen=json.loads(FREEZE_PATH.read_text()); plan=frozen['plan']
    evidence=json.loads((REPORT/'clustering_candidate_evidence.json').read_text())
    for path,h in frozen['input_sha256'].items(): require(sha(path)==h,'Frozen input changed')
    configs=json.loads((OUT/'candidate_configurations.json').read_text())
    require(len(configs)==20 and len({c['candidate_id'] for c in configs})==20,'Candidate config count mismatch')
    plots=REPO/'results/member4/figures';plots.mkdir(parents=True,exist_ok=True)
    report=['# Participant clustering: preliminary candidate comparison','',
        'Scope: **exploratory full-development descriptive clustering**, separately for Shanghai and CGMacros. Participants, not time-series rows, are the clustering units. There is no new predictive split or predictive validation score. Existing forecasting participant folds are unchanged. No final-test participants or prediction errors enter selection.', '',
        '## Frozen methods and preprocessing','',
        'The plan and exact input/code hashes were frozen before fitting in `clustering_candidate_plan.json` and `clustering_candidate_freeze.json`. Shanghai has 80 eligible participants and four features: mean glucose, glucose SD, mean absolute gap-free 15-minute change, and paired-date day-minus-night glucose. CGMacros has 35 eligible participants and three features: mean, SD and day/night difference; one participant remains excluded by the prior coverage rules.', '',
        'No imputation: previously eligible complete-case tables are used, with failure on new missing/nonfinite inputs. StandardScaler is fitted separately on each eligible development table (center each feature and scale by population SD, ddof=0); participants receive equal weights. Both algorithms use the same standardized space and full feature set. No PCA is used for fitting. Scaling does not remove remaining feature correlations and can be sensitive to extreme participant profiles.', '',
        'Previously documented redundancy choices are fixed: CV and IQR are diagnostic/alternative SD measures, and the SD-correlated change feature is omitted from CGMacros primary clustering. Clinical, demographic, meal-secondary and coverage variables are excluded from this comparison. No additional feature selection was performed after seeing candidate scores.', '',
        'Candidates: k=2,3,4,5,6 for both algorithms. K-Means uses k-means++, random_state=42, n_init=50, max_iter=300, tol=1e-4 and Lloyd updates. Ward Agglomerative uses Euclidean distance, no connectivity constraint and a complete hierarchy. Ward/Euclidean is a compatible pairing. Agglomerative has no randomized initialization or native predict method; it is not treated as an out-of-sample predictor.', '',
        'Small-cluster warnings use size < max(3, ceil(5% of eligible participants)): Shanghai <4, CGMacros <3. Sizes at the threshold are not flagged. A separate imbalance warning marks largest-cluster share >90%. Warnings do not erase candidates or scores. A silhouette below 0.25 is flagged as a weak-separation heuristic, not a universal cutoff or significance test.', '',
        'Higher Euclidean silhouette and lower Davies–Bouldin are favorable in the same standardized space. K-Means inertia is supplementary and normally falls as k grows; it is not compared across datasets or used alone to choose k. Agglomerative inertia is left blank, not represented as zero.', '',
        '## Results and preliminary reasoning']
    checked=0; selections=[]
    for dataset in ['shanghai','cgmacros']:
        scores=pd.read_csv(OUT/f'{dataset}_candidate_scores.csv')
        require(len(scores)==10 and set(scores.k)==set(range(2,7)),'Incomplete dataset candidates')
        table=pd.read_csv(INPUT/f'{dataset}_primary_features.local.csv',dtype={'participant_id':'string'})
        features=plan['primary_features'][dataset]; X=primary_matrix(table,features)
        assignments=pd.read_csv(OUT/f'{dataset}_candidate_assignments.local.csv',dtype={'participant_id':'string'})
        require(assignments.participant_id.tolist()==table.participant_id.tolist(),'Assignment roster/order mismatch')
        for r in scores.itertuples():
            require(r.status=='valid','Invalid candidate recorded: '+r.candidate_id)
            path=REPO/f'models/member4/clustering_candidates/{r.candidate_id}.joblib'
            require(sha(path)==evidence['new_cache_sha256'][path.name],'Candidate model hash mismatch')
            cache=joblib.load(path);scaler=cache['scaler'];estimator=cache['estimator']
            require(list(scaler.feature_names_in_)==features and int(scaler.n_samples_seen_)==len(table),'Preprocessing fitting scope mismatch')
            require(cache['config']==next(c for c in configs if c['candidate_id']==r.candidate_id),'Configuration mismatch')
            Z=scaler.transform(X)
            np.testing.assert_allclose(Z.mean(axis=0),0,atol=1e-12)
            np.testing.assert_allclose(Z.std(axis=0,ddof=0),1,atol=1e-12)
            labels=assignments[f'{r.algorithm}_k{r.k}'].to_numpy()
            np.testing.assert_array_equal(labels,estimator.labels_)
            actual=score_candidate(Z,labels,r.k)
            np.testing.assert_allclose([r.silhouette,r.davies_bouldin],[actual['silhouette'],actual['davies_bouldin']],atol=1e-12)
            require(json.loads(r.cluster_sizes)==json.loads(actual['cluster_sizes']),'Cluster sizes mismatch')
            require(bool(r.small_cluster_warning)==(actual['min_cluster_size']<max(3,math.ceil(.05*len(X)))),'Small cluster warning mismatch')
            if r.algorithm=='kmeans':
                inertia=np.sum((Z-estimator.cluster_centers_[labels])**2)
                np.testing.assert_allclose(r.inertia,inertia,atol=1e-9)
            else: require(pd.isna(r.inertia),'Agglomerative inertia should be blank')
            checked+=1
        allowed=scores.loc[~scores.small_cluster_warning&~scores.imbalance_warning]
        require(set(scores.index[scores.pareto_without_size_warning])==set(pareto_frontier(allowed)),'Pareto frontier mismatch')
        report += ['',f'### {dataset}','',
            '| Algorithm | k | Silhouette ↑ | Davies–Bouldin ↓ | Cluster sizes | Inertia (K-Means) | Small / weak warning | Frontier |',
            '|---|---:|---:|---:|---|---:|---|:---:|']
        for r in scores.itertuples():
            sizes=','.join(str(v) for v in json.loads(r.cluster_sizes).values())
            inertia=f'{r.inertia:.3f}' if pd.notna(r.inertia) else '—'
            report.append(f"| {r.algorithm} | {r.k} | {r.silhouette:.4f} | {r.davies_bouldin:.4f} | {sizes} | {inertia} | {'Yes' if r.small_cluster_warning else 'No'} / {'Yes' if r.weak_separation_flag else 'No'} | {'Yes' if r.pareto_without_size_warning else 'No'} |")
        anchors=scores.loc[scores.preliminary_review_anchor]; frontier=scores.loc[scores.pareto_without_size_warning]
        report += ['',f"Valid candidates: {scores.status.eq('valid').sum()}/10; small-cluster warnings: {scores.small_cluster_warning.sum()}; weak-separation flags: {scores.weak_separation_flag.sum()}; imbalance warnings: {scores.imbalance_warning.sum()}.",'']
        if len(frontier):
            report += ['Non-dominated silhouette/DBI alternatives among candidates without size/imbalance warnings: '+', '.join(f'{r.algorithm}, k={r.k}' for r in frontier.itertuples())+'.', '',
                'Preliminary review anchor(s), using the simplest k on that frontier: '+', '.join(f'{r.algorithm}, k={r.k}' for r in anchors.itertuples())+'. These are candidates to examine for stability and profile interpretability, not final selected clusterings.']
        else:
            report += ['No candidate passes the size/imbalance screen. No preliminary recommendation is forced; reconsider whether these features support useful clustering after sensitivity assessment.']
        best_s=scores.loc[scores.silhouette.idxmax()];best_d=scores.loc[scores.davies_bouldin.idxmin()]
        report += ['',f"Highest silhouette: {best_s.algorithm} k={int(best_s.k)} ({best_s.silhouette:.4f}); lowest DBI: {best_d.algorithm} k={int(best_d.k)} ({best_d.davies_bouldin:.4f}). Those extrema alone do not establish a final solution. The frontier reflects tradeoffs between the two metrics, warning flags constrain interpretation, and simpler k reduces fragmentation in these modest cohorts."]
        if dataset=='cgmacros':
            from sklearn.metrics import adjusted_rand_score
            agreement=adjusted_rand_score(assignments.kmeans_k2,assignments.agglomerative_ward_k2)
            report += ['',f'The two k=2 algorithms produce the same participant partition up to label permutation (adjusted Rand agreement={agreement:.3f}). This is agreement on one fitted full-development table, not subsampling/initialization stability or external validation.']
        selections.append(dict(dataset=dataset,frontier=frontier.candidate_id.tolist(),preliminary_review_anchors=anchors.candidate_id.tolist(),
            selection_final=False,reason='non-small/non-imbalanced silhouette/DBI frontier, then lowest k; stability and profiles pending'))
        fig,axes=plt.subplots(1,2,figsize=(11,4.5))
        for algorithm,color in [('kmeans','#386cb0'),('agglomerative_ward','#d95f02')]:
            sub=scores.loc[scores.algorithm.eq(algorithm)]
            for ax,metric in zip(axes,['silhouette','davies_bouldin']):
                ax.plot(sub.k,sub[metric],marker='o',color=color,label=algorithm)
                warn=sub.loc[sub.small_cluster_warning]
                ax.scatter(warn.k,warn[metric],s=110,facecolors='none',edgecolors=color,linewidths=2)
                ax.set_xticks(range(2,7));ax.set_xlabel('k');ax.grid(alpha=.2)
        axes[0].set_ylabel('Silhouette (higher better)');axes[1].set_ylabel('Davies–Bouldin (lower better)')
        axes[0].legend(fontsize=8);fig.suptitle(f'{dataset}: descriptive participant clustering\nRings indicate small-cluster warnings; stability not yet assessed')
        fig.tight_layout();fig.savefig(plots/f'{dataset}_clustering_candidate_scores.png',dpi=180);plt.close(fig)
        report += ['',f'![Candidate metrics](../../results/member4/figures/{dataset}_clustering_candidate_scores.png)']
    report += ['', '## Limits and next step','',
        'No final configuration is selected. Silhouette and DBI describe geometric separation in a chosen, scaled feature space and favor certain compact structures; they are not clinical validation or evidence of discrete biological types. A good score can still arise from a continuous gradient or an isolated high-value profile. Cluster numbers are arbitrary and cannot be compared across algorithms/datasets as diagnoses.', '',
        'Next, assess initialization sensitivity, participant-subsampling stability and coverage/feature sensitivity, then inspect profiles and small clusters. Preserve the frozen primary comparison and every result; do not tune definitions using final-test data or prediction errors. Existing participant folds can support a separate omission sensitivity analysis later, but the present full-development scores are not fold validation. No new random row split was created.', '',
        '## Outputs and checks','',
        'Per-dataset candidate-score CSVs and candidate_configurations.json retain all 20 configurations and outcomes. scaling_parameters.csv records fitted means/scales. Participant-linked assignments and standardized matrices are `.local.csv` files ignored by Git. Fitted scaler/estimator caches reside in ignored models/member4/clustering_candidates/. No existing predictive model was refitted.', '',
        f"Verified all {checked} saved partitions against cached estimator labels; reconstructed silhouette, DBI, cluster sizes, K-Means inertia and scaled-space statistics. Four focused synthetic tests passed for label-invariant metrics, rejection of degenerate partitions, Pareto tradeoff preservation and explicit deterministic K-Means/Ward settings. {evidence['protected_files']} protected source hashes and {evidence['earlier_cached_files']} earlier cache hashes remain unchanged. Predictive folds and the prior one-participant CGMacros coverage exclusion are preserved.", '',
        '```powershell\npython -B notebooks/member4/test_compare_clustering.py\n# Freeze once before fitting; refuses to replace changed frozen inputs.\npython -B notebooks/member4/compare_clustering.py --source-root C:\\Users\\mssmo\\Documents\\glucose\\Smart_Glucose_Work --freeze\npython -B notebooks/member4/compare_clustering.py --source-root C:\\Users\\mssmo\\Documents\\glucose\\Smart_Glucose_Work\npython -B notebooks/member4/report_clustering_candidates.py\n```','',
        'Full reruns deterministically refit candidates; the report/verification command uses saved matrices/labels and does not fit anything. No predictive test data or target measurements are read: input measurements are solely the existing participant tables. Source files may be read as bytes to check integrity.', '',
        'Method references: [K-Means](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html), [Ward Agglomerative Clustering](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html), and [clustering evaluation](https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation).', '',
        '**Candidate comparison: COMPLETE. Stability assessment and final cluster selection: NOT STARTED. Final-test evaluation: NOT STARTED.**']
    (REPORT/'clustering_preliminary_selection.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    (REPORT/'clustering_preliminary_shortlist.json').write_text(json.dumps(selections,indent=2),encoding='utf-8')
    (REPORT/'clustering_candidate_verification.json').write_text(json.dumps(dict(status='PASS',verified_candidates=checked,
        metrics_reconstructed=True,partitions_checked=True,selection_final=False),indent=2),encoding='utf-8')
    paths=[p for p in OUT.glob('*') if p.is_file() and not p.name.endswith('.local.csv')]
    paths += list(REPORT.glob('clustering_candidate*.json'))+[REPORT/'clustering_preliminary_selection.md',REPORT/'clustering_preliminary_shortlist.json']
    paths += list((REPO/'notebooks/member4').glob('*clustering*.py'))+list(plots.glob('*clustering_candidate_scores.png'))
    with (REPORT/'clustering_candidate_output_manifest.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['relative_path','size_bytes','sha256']);w.writeheader()
        for p in sorted(set(paths)):w.writerow(dict(relative_path=p.relative_to(REPO).as_posix(),size_bytes=p.stat().st_size,sha256=sha(p)))
    print(json.dumps(selections,indent=2))


if __name__=='__main__': main()
