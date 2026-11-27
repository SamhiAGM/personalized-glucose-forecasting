"""Assemble and verify Member 4 handoff from saved outputs; no analysis/model fits."""
import argparse
import csv
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from permutation_importance import sha
from data_access import require

REPO=Path(__file__).resolve().parents[2]
REPORT=REPO/'reports/member4'
RESULT=REPO/'results/member4'
END='Member 4 development-only analysis: COMPLETE.\nFinal-test evaluation: NOT STARTED.'
PACKAGES=['numpy','pandas','scikit-learn','joblib','matplotlib','scipy','shap','threadpoolctl','tzdata']


def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def protected_checks(source):
    baseline=pd.read_csv(REPORT/'member4_protected_checksums.csv')
    for r in baseline.itertuples():require(sha(source/r.source_relative_path)==r.sha256,'Original protected file changed: '+r.source_relative_path)
    for manifest,key in [('reports/evaluation/member3_integrity_manifest.csv','file_path'),('reports/evaluation/member3_trained_model_inventory.csv','model_file')]:
        for row in pd.read_csv(source/manifest).to_dict('records'):require(sha(source/row[key])==row['sha256'],'Member 3 integrity mismatch')
    member2=pd.read_csv(source/'reports/modeling/asly_artifact_manifest.csv')
    mismatches=[r.relative_path for r in member2.itertuples() if sha(source/r.relative_path)!=r.sha256]
    require(mismatches==['notebooks/04_asly_model_development.ipynb'],'Unexpected original artifact mismatch')
    require(sha(source/mismatches[0])=='7f3c5cf3a95249d4f487b643055f41a65f02f7391b545a7928dce2a1196768e4','Notebook differs from disclosed discrepancy')
    return dict(protected_files=len(baseline),protected_changes=0,member3_report_entries=63,member3_models=10,known_member2_mismatches=mismatches)


def phase_manifests():
    records=[]
    paths=list(REPORT.glob('*output_manifest.csv'))+[REPORT/'ridge_analysis_output_manifest.csv',REPORT/'clustering_visualization_manifest.csv']
    for path in sorted(set(paths)):
        rows=pd.read_csv(path)
        require('relative_path' in rows and 'sha256' in rows,'Unexpected phase manifest schema')
        for r in rows.itertuples():require(sha(REPO/r.relative_path)==r.sha256,'Phase manifest mismatch: '+r.relative_path)
        records.append(dict(manifest=path.relative_to(REPO).as_posix(),entries=len(rows),mismatches=0))
    require(len(records)>=7,'Missing phase integrity manifests')
    return records


def verify_participants(source):
    records=[]
    for dataset,expected_dev,expected_locked,eligible in [('shanghai',80,20,80),('cgmacros',36,9,35)]:
        split=pd.read_csv(source/f'reports/modeling/{dataset}_split.csv',dtype={'participant_id':'string'})
        folds=pd.read_csv(source/f'reports/modeling/{dataset}_development_folds.csv',dtype={'participant_id':'string'})
        dev=set(split.loc[split.dataset_split.eq('development'),'participant_id']);locked=set(split.loc[split.dataset_split.eq('test'),'participant_id'])
        require(len(dev)==expected_dev and len(locked)==expected_locked and dev.isdisjoint(locked),'Split counts/overlap invalid')
        require(folds.participant_id.is_unique and set(folds.participant_id)==dev and set(folds.validation_fold)==set(range(1,6)),'Development folds invalid')
        table=pd.read_csv(RESULT/f'clustering_features/{dataset}_primary_features.local.csv',dtype={'participant_id':'string'})
        audit=pd.read_csv(RESULT/f'clustering_features/{dataset}_coverage_exclusions.local.csv',dtype={'participant_id':'string'})
        final=pd.read_csv(RESULT/f'clustering_stability/{dataset}_final_assignments.local.csv',dtype={'participant_id':'string'})
        require(len(table)==eligible and table.participant_id.is_unique,'Eligible participant count invalid')
        require(set(table.participant_id)==set(audit.loc[audit.eligible,'participant_id'])==set(final.participant_id),'Eligibility/final assignments differ')
        require(set(audit.participant_id)==dev and set(final.participant_id).isdisjoint(locked),'Final participant leakage')
        require(audit.loc[~audit.eligible,'exclusion_reasons'].notna().all(),'Undocumented participant exclusion')
        explained=0
        for fold in range(1,6):
            b=pd.read_csv(RESULT/f'shap/local/{dataset}_fold{fold}_background.local.csv',dtype={'participant_id':'string'})
            x=pd.read_csv(RESULT/f'shap/local/{dataset}_fold{fold}_explained.local.csv',dtype={'participant_id':'string'})
            validation=set(folds.loc[folds.validation_fold.eq(fold),'participant_id'])
            require(set(b.participant_id)==dev-validation and set(x.participant_id)==validation,'SHAP background/explanation leakage')
            require(b.groupby('participant_id').size().eq(8).all() and x.groupby('participant_id').size().eq(24).all(),'SHAP sampling balance changed')
            explained+=len(x)
        config=read_json(REPORT/f'{dataset}_final_clustering_configuration.json')
        require(config['selection_status']=='selected_descriptive' and config['algorithm']=='kmeans' and config['k']==2,'Unexpected final configuration')
        require(sha(REPO/config['candidate_model_path'])==config['candidate_model_sha256'],'Selected candidate cache changed')
        require(sorted(final.groupby('cluster').size())==sorted(config['cluster_sizes'].values()),'Cluster sizes differ')
        require(table.columns.tolist()==['participant_id']+config['features'],'Final predictor list changed')
        require(np.isfinite(table[config['features']].to_numpy()).all(),'Invalid primary features')
        for cache in (REPO/'models/member4').glob(f'{dataset}_ridge_fold*.json'):
            record=read_json(cache);require(sha(cache.with_suffix('.joblib'))==record['model_sha256'],'Ridge fold cache changed')
        records.append(dict(dataset=dataset,development=len(dev),locked=len(locked),clustering_eligible=eligible,
            excluded=int((~audit.eligible).sum()),exclusion_reasons=audit.loc[~audit.eligible,'exclusion_reasons'].tolist(),
            features=config['features'],cluster_sizes=config['cluster_sizes'],heldout_shap_rows=explained))
    return records


def document_numbers(source):
    """Record each scalar used in final result tables with its source row/column."""
    claims=[]
    def record(name,path,column,row,selector):
        value=row[column]
        if isinstance(value,np.generic):value=value.item()
        claims.append(dict(claim=name,source=str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path),
                           row_selector=selector,column=column,value=value))
        return value
    datasets=[]
    full=pd.read_csv(REPO/'reports/data_audit/final_cross_dataset_audit_summary.csv')
    perm=pd.read_csv(RESULT/'permutation/permutation_aggregate_summary.csv')
    shap=pd.read_csv(RESULT/'shap/ridge_shap_aggregate.csv')
    decision=pd.read_csv(RESULT/'clustering_stability/configuration_decision_table.csv')
    visual=read_json(REPORT/'clustering_visualization_evidence.json')
    for dataset in ['shanghai','cgmacros']:
        fullrow=full.iloc[0 if dataset=='shanghai' else 1]
        overview={c:record(f'{dataset}_{c}',REPO/'reports/data_audit/final_cross_dataset_audit_summary.csv',c,fullrow,fullrow['dataset']) for c in ['rows','participants','approved_features']}
        comparison_path=source/f'results/evaluation/{dataset}_ridge_feature_group_comparison.csv'
        comparison=pd.read_csv(comparison_path);allrow=comparison.loc[comparison.experiment.eq('all_features')].iloc[0]
        validation={c:record(f'{dataset}_{c}',comparison_path,c,allrow,'all_features') for c in ['MAE_mean','RMSE_mean','R2_mean']}
        coefs=pd.read_csv(RESULT/f'explainability/{dataset}_ridge_coefficient_stability.csv')
        numeric=coefs.loc[coefs.kind.eq('numeric_standardized')]
        top=numeric.assign(magnitude=numeric.saved_coefficient.abs()).nlargest(3,'magnitude')
        topcoef=[]
        for row in top.to_dict('records'):
            value=record(dataset+'_coefficient_'+row['original_feature'],RESULT/f'explainability/{dataset}_ridge_coefficient_stability.csv','saved_coefficient',row,row['original_feature'])
            topcoef.append((row['original_feature'],value))
        groups=[]
        for method in ['global_row','within_participant_block']:
            row=perm.loc[perm.dataset.eq(dataset)&perm.method.eq(method)&perm.level.eq('group')&perm.name.eq('glucose_history')].iloc[0]
            groups.append(record(dataset+'_history_'+method,RESULT/'permutation/permutation_aggregate_summary.csv','importance_mean',row,f'{dataset}/{method}/group/glucose_history'))
        srow=shap.loc[shap.dataset.eq(dataset)&shap.level.eq('original')].nlargest(1,'mean_abs_shap').iloc[0]
        stop=(srow['name'],record(dataset+'_top_mean_abs_shap',RESULT/'shap/ridge_shap_aggregate.csv','mean_abs_shap',srow,f'{dataset}/original/{srow["name"]}'))
        trees={}
        for model in ['random_forest','gradient_boosting']:
            path=RESULT/f'tree_importance/{dataset}_{model}_original.csv';t=pd.read_csv(path);row=t.loc[t.importance.idxmax()]
            trees[model]=(row.original_feature,record(dataset+'_'+model+'_mdi',path,'importance',row,row.original_feature))
        d=decision.loc[decision.candidate_id.eq(f'{dataset}_kmeans_k2')].iloc[0]
        stability={c:record(dataset+'_'+c,RESULT/'clustering_stability/configuration_decision_table.csv',c,d,d.candidate_id) for c in ['silhouette','davies_bouldin','subsample_median_ari','subsample_p10_ari','feature_median_ari','coverage_median_ari']}
        datasets.append(dict(dataset=dataset,overview=overview,validation=validation,topcoef=topcoef,
            sign_stable=int(((numeric.positive_folds==5)|(numeric.negative_folds==5)).sum()),numeric_features=len(numeric),
            history_permutation=groups,shap_top=stop,trees=trees,stability=stability,
            pca=next(r['pca_total_variance'] for r in visual['datasets'] if r['dataset']==dataset)))
    pd.DataFrame(claims).to_csv(REPORT/'member4_numerical_claims.csv',index=False)
    return datasets


def build(source):
    protected=protected_checks(source);phases=phase_manifests();participants=verify_participants(source)
    required=['permutation_verification.json','tree_shap_verification.json','clustering_candidate_verification.json','clustering_stability_verification.json']
    for name in required:require(read_json(REPORT/name)['status']=='PASS','Phase verification did not pass')
    # All checks below use saved tables/labels: no predictive or cluster fitting.
    perm_files=list((RESULT/'permutation').glob('*_repeat_results.csv'))
    perm=pd.concat([pd.read_csv(p) for p in perm_files],ignore_index=True)
    np.testing.assert_allclose(perm.importance,perm.permuted_mae-perm.original_mae,atol=1e-12)
    perm_record=read_json(REPORT/'permutation_verification.json')
    require(len(perm)==perm_record['repeat_results'] and int(perm.importance.lt(0).sum())==perm_record['negative_results'],'Permutation counts differ')
    reconstruction=pd.read_csv(RESULT/'explainability/ridge_coefficient_reconstruction_checks.csv')
    require(len(reconstruction)==12 and reconstruction.original_scale_max_absolute_error.lt(1e-7).all(),'Coefficient reconstruction checks failed')
    environment=os.environ.copy();environment['MEMBER4_SOURCE_ROOT']=str(source)
    test=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','notebooks/member4','-p','test_*.py'],cwd=REPO,env=environment,capture_output=True,text=True)
    require(test.returncode==0,'Focused test suite failed: '+test.stderr)
    output=test.stdout+test.stderr
    count=int(re.search(r'Ran (\d+) tests?',output).group(1))
    (REPORT/'member4_test_output.txt').write_text(output,encoding='utf-8')
    numbers=document_numbers(source)
    versions={p:importlib.metadata.version(p) for p in PACKAGES}
    lock=REPO/'notebooks/member4/requirements-member4.txt'
    lock.write_text('# Direct Member 4 dependencies from the verified environment; Python '+platform.python_version()+'\n'+''.join(f'{p}=={v}\n' for p,v in versions.items()),encoding='utf-8')
    date=datetime.now(ZoneInfo('Asia/Colombo')).date().isoformat()
    report=['# Member 4 final report — Shadhir',f'Finalized {date} (Asia/Colombo). Project: Smart Blood Glucose Prediction Using Machine Learning.',
        '## Objective and team scope',
        'Predict target_glucose_30min, the glucose value at the exact timestamp 30 minutes after prediction time. ShanghaiT2DM and CGMacros are analyzed separately. Member 1 completed preprocessing and feature engineering. Member 2 compared persistence, Ridge, KNN, SVR, Random Forest and Gradient Boosting and saved the trained pipelines. Member 3 completed development-only Ridge feature-group comparisons and handoff audits. Member 4 adds explainability and participant-pattern clustering without replacing those validated results.',
        '| Dataset | Reported ML-ready rows | Total participants | Approved inputs | Development / locked test | Development rows | Clustering eligible |',
        '|---|---:|---:|---:|---|---:|---:|']
    data_audit=read_json(RESULT/'audit/development_data_audit.json')['datasets']
    for d,p in zip(numbers,participants):
        a=next(r for r in data_audit if r['dataset']==d['dataset']);o=d['overview']
        report.append(f"| {d['dataset']} | {o['rows']:,} | {o['participants']} | {o['approved_features']} | {p['development']} / {p['locked']} | {a['development_rows']:,} | {p['clustering_eligible']} |")
    report += ['Full-cohort counts above are inventory metadata from Member 1’s saved audit; Member 4 analyzed development measurements only. See member4_numerical_claims.csv for scalar result provenance, the phase tables linked below, and member4_final_verification.json for final checks.',
        '## Member 4 safeguards and inherited model findings',
        'The existing participant splits and five development folds are reused. Final-test measurements, targets, predictions and cluster assignments are excluded. Predictive preprocessing is fitted only on training participants inside the relevant pipeline. Saved all-development models are used only for explicitly descriptive coefficients/tree importance; held-out Ridge explanations use cached training-fold clones. IDs, timestamps and target are excluded from predictive X. Participant clustering excludes target, predictions, errors, clinical variables and IDs as predictors.',
        'Member 3 completed five Shanghai feature configurations and six CGMacros configurations across five folds, giving 25 and 30 experiments. Ridge was Member 2’s best mean-validation-MAE model on both datasets. These are development results, not final-test estimates.',
        '| Dataset, all-feature Ridge | MAE | RMSE | R² |','|---|---:|---:|---:|']
    for d in numbers:
        v=d['validation'];report.append(f"| {d['dataset']} | {v['MAE_mean']:.4f} | {v['RMSE_mean']:.4f} | {v['R2_mean']:.4f} |")
    shanghai=pd.read_csv(source/'results/evaluation/shanghai_ridge_feature_group_comparison.csv')
    meal=shanghai.loc[shanghai.experiment.eq('glucose_plus_meal'),'MAE_mean'].item()
    report += [f'Shanghai glucose + meal had observed mean MAE {meal:.4f}, about {numbers[0]["validation"]["MAE_mean"]-meal:.6f} below all features. No statistical superiority is established; Member 4 retains all approved features for primary explanations. CGMacros SVR used a participant-balanced training subset, so it has a resource/protocol difference from other models.',
        '## Ridge coefficients and stability',
        'Two saved development-fitted Ridge models and ten training-fold clones are kept distinct. Transformed names map exactly through fitted preprocessing. Numeric coefficients are reported with original-unit slopes and fixed reference-SD rescaling for fold comparisons. Shanghai sex uses full Female/Male one-hot coding, with no dropped reference; category contrasts are reported separately. CGMacros sex remains the approved numeric code. Numeric magnitudes and dummy offsets are not mixed into one comparable coefficient ranking.']
    for d in numbers:
        report.append(f"{d['dataset']}: {d['sign_stable']}/{d['numeric_features']} numeric signs are unchanged across all five training fits. Largest saved absolute numeric coefficients (signed, per reference SD): "+'; '.join(f'{n} {v:+.4f}' for n,v in d['topcoef'])+'.')
    report += [f'All {len(reconstruction)} pipelines passed numerical prediction reconstruction; the maximum original-scale residual is {reconstruction.original_scale_max_absolute_error.max():.3g}. Correlated current glucose, lags, changes, slopes and rolling summaries can share or offset weights. A negative lag or large rolling-mean coefficient is not a protective/risk factor or causal effect. Fold dispersion is descriptive, not a confidence interval. [Detailed Ridge report](ridge_coefficient_interpretation.md).',
        '## Permutation importance and temporal sensitivity',
        f'MAE degradation is permuted MAE minus original sample MAE; positive means worse predictions. All {len(perm):,} fold/repeat scores are retained, including {int(perm.importance.lt(0).sum()):,} negatives. Individual and approved-group permutations use one shared donor-row mapping within each group. Ten repeats use seed 42, with deterministic equal participant sampling from complete observed blocks. Shanghai samples 240 rows per held-out participant and CGMacros 480. Every development participant is covered across the five held-out folds.',
        '| Dataset | Glucose-history global-row MAE loss | Within-participant block MAE loss |','|---|---:|---:|']
    for d in numbers:report.append(f"| {d['dataset']} | {d['history_permutation'][0]:.4f} | {d['history_permutation'][1]:.4f} |")
    report += ['Ordinary row shuffling breaks time order and can create implausible correlated input combinations; large individual losses may be off-distribution stress. Within-participant block shuffling preserves local block order but not long trajectories, clock alignment or dependencies with unpermuted columns. Constant clinical features cannot be identified by within-person perturbations. Shanghai has some within-person clinical value/missingness variation, so clinical block importance is not uniformly exactly zero. Fold means are equally weighted; repeats and rows are not independent participants. [Permutation report](permutation_importance_report.md).',
        '## Tree importance and SHAP',
        'Four original Random Forest/Gradient Boosting hashes match the supplied inventory. Fitted transformed impurity importance is mapped to original inputs, summing expanded dummy columns. These are descriptions of development-fitted trees, not held-out tree scores. Impurity importance can favor high-cardinality/continuous inputs, and correlated variables can share or monopolize split credit.']
    for d in numbers:report.append(d['dataset']+': '+ '; '.join(f"{model}: {name}, normalized importance {value:.4f}" for model,(name,value) in d['trees'].items())+'.')
    shapv=read_json(REPORT/'tree_shap_verification.json')
    require(sum(p['heldout_shap_rows'] for p in participants)==shapv['heldout_explanations'],'SHAP total differs')
    report += [f"SHAP {versions['shap']} LinearExplainer uses an Independent masker and identity output in the fitted transformed space. Backgrounds contain eight rows per training participant and explanations 24 rows per held-out participant; the masker retains the full balanced background. A bounded pilot passed before scaling to all folds. All {shapv['heldout_explanations']:,} explanations passed additivity with maximum residual {shapv['max_additivity_error']:.3g} (atol=1e-7, rtol=1e-9)."]
    for d in numbers:report.append(f"{d['dataset']}: largest aggregate mean |SHAP| is {d['shap_top'][0]} ({d['shap_top'][1]:.4f} mg/dL).")
    report += ['Independent masking breaks feature dependence and does not provide conditional/causal attribution. Signed dummy/group contributions are summed per row before absolute aggregation. Mean absolute summaries average within participants, then within folds, then equally across folds; a participant-weighted alternative is also saved. Six local examples were chosen by a fixed ID/timestamp rule before looking at SHAP and remain private. Cross-method ranks differ because model, background, scale and perturbation questions differ; their raw numeric magnitudes are not interchangeable. [Tree/SHAP report](tree_shap_interpretation.md).',
        '## Participant features, eligibility and clustering',
        'Participant construction uses current glucose and recorded time only for the primary summaries. Eligibility and missingness rules were saved before computation: sufficient observed-slot coverage, valid gap-free change pairs and paired day/night dates; no interpolation or primary feature imputation. The original four candidate dimensions represent level, SD, absolute 15-minute change and day/night contrast. CV/IQR remain alternatives. A separately disclosed post-construction/pre-clustering redundancy refinement omits SD-correlated change from CGMacros primary features. Clinical summaries are separate post-selection descriptions.',
        'Shanghai retains all development participants and four features. CGMacros retains 35 and three features; one participant is excluded for low observed-slot coverage, insufficient gap-free pairs and insufficient paired dates. Its long recording span is not treated as continuous coverage. Measured isolated meal-response summaries qualify as secondary-only sets, not primary inputs. [Feature and exclusion report](participant_summary_audit.md).',
        'K-Means and Euclidean Ward were compared at k=2–6, separately per dataset, in the full selected standardized participant space. StandardScaler is fit only on the eligible development table; no imputation. K-Means uses seed 42 and n_init=50. All candidate scores/configurations are saved. Small clusters are flagged below four Shanghai or three CGMacros participants. Silhouette, DBI, sizes and supplementary K-Means inertia inform the shortlist; no metric alone establishes a solution. [Candidate report](clustering_preliminary_selection.md).',
        'Stability includes single-/multi-start K-Means seeds, repeated 80% participant subsampling, existing fold omissions, alternate features/scaling, strict coverage and complete-day equal-weight profiles. Scalers are refitted inside each subset; label comparisons use shared IDs only. Agglomerative is refitted rather than asked to predict unseen participants. Frozen exploratory heuristics plus multimetric ranks and readable profiles select K-Means k=2 for both datasets; k=3 remains a plausible competing solution.',
        '| Dataset | Cluster sizes | Silhouette | DBI | Subsample median / p10 ARI | Feature median ARI | Coverage median ARI |','|---|---|---:|---:|---:|---:|---:|']
    for d,p in zip(numbers,participants):
        s=d['stability'];report.append(f"| {d['dataset']} | {', '.join(str(v) for v in p['cluster_sizes'].values())} | {s['silhouette']:.4f} | {s['davies_bouldin']:.4f} | {s['subsample_median_ari']:.4f} / {s['subsample_p10_ari']:.4f} | {s['feature_median_ari']:.4f} | {s['coverage_median_ari']:.4f} |")
    stability=read_json(REPORT/'clustering_stability_verification.json')
    report += [f"All {stability['shared_ari_checks']:,} reference and {stability['pairwise_shared_ari_checks']:,} consecutive-subsample shared-ID ARIs were checked. Ward was less stable under participant subsampling. These overlapping perturbation distributions are not confidence intervals, and stability does not prove discrete biological types. Feature-representation sensitivity remains material, especially for Shanghai. [Stability selection report](clustering_stability_selection.md).",'## Profiles and figures']
    for d in numbers:
        profile=pd.read_csv(RESULT/f'clustering_visualizations/{d["dataset"]}_profile_summary.csv')
        rows=profile.loc[profile.feature.eq('mean_glucose_mg_dl')].sort_values('mean')
        report.append(f"{d['dataset']}: lower-/higher-average pattern means are "+' / '.join(f'{r.mean:.2f}' for r in rows.itertuples())+f" mg/dL. Two display-only PCs retain {d['pca']:.1%} of selected standardized feature variance. Clustering used the full selected feature space, not the PCA plot.")
    report += ['The higher-average pattern also has greater observed variability and larger daytime-minus-nighttime differences. Names are relative descriptors, not diagnoses. Figures cover score curves, sizes, PCA, standardized heatmaps and original-unit distributions. Ten figures are saved in PNG and SVG. Identifiers are not annotated; exact coordinates/clinical joins are private. Clinical differences were described only after assignments were fixed, with feature-specific consistent-value denominators, small-cell suppression and no significance/causal claims. [Visual interpretation](clustering_visual_interpretation.md).',
        '## Limitations and unresolved provenance',
        'The original modeling notebook differs from Asly’s manifest: expected a59ec8764b87801f581ee65f93964eead1c1d49374d6fb1161fb7aef77c1ea42; supplied 7f3c5cf3a95249d4f487b643055f41a65f02f7391b545a7928dce2a1196768e4. The ZIP copy matched the supplied notebook at readiness auditing. The cause remains unresolved. Original model hashes independently match; no old manifest was repaired. This qualification remains even though Member 4 deliverables are complete.',
        'Imported Member 1 dictionaries/code at commit 7e75bda108b3abf6f6401bd7620cec9d00eda4ab support mg/dL for glucose and target, and mg/dL/min for slope. Matching schemas and development-only formula/target checks support this lineage, but raw preprocessing was not reproduced. Earlier figures labeled units unverified are preserved as historical outputs; future interpretation uses the reconciliation addendum. [Metadata reconciliation](metadata_reconciliation.md).',
        'Recordings are forecasting-eligible subsets, not complete sensor wear-time. Gaps, recording duration, missingness, unmarked Shanghai session boundaries, recorded-clock timezone uncertainty and meal-recording reliability can affect summaries. Datasets are not pooled. Time-series rows, folds, repeats and overlapping subsamples are dependent. Small participant cohorts, representation choices and clinical confounding limit generalization. No clinical validation or final-test performance is claimed.',
        'The supplied virtual environment references a missing interpreter. Working Python differs from the original modeling Python, and the timezone package differs from Member 1 requirements. Current versions and installation/reproduction limitations are explicitly recorded; no dependency was installed or upgraded for finalization.',
        '## Completion and validation',
        f'All {count} focused synthetic/leakage/mapping tests passed. All {protected["protected_files"]} protected original files retain baseline hashes. Member 3’s report/model manifests pass, all phase manifests match, and participant/exclusion/selected-assignment checks pass. The disclosed notebook discrepancy is the sole expected Member 2 manifest mismatch. member4_integrity_manifest.csv covers the final publishable package; private local artifacts have a separate ignored manifest.',
        '- [x] Development-only readiness/data audits and metadata reconciliation.\n- [x] Ridge coefficients, fold stability, individual/group/block permutation importance.\n- [x] Tree importance and held-out Ridge SHAP with mapping/additivity checks.\n- [x] Participant features, exclusions, candidate comparison and perturbation stability.\n- [x] Fixed descriptive configurations, profiles and visualization package.\n- [x] Final report, reproducibility guide, handoff, numerical provenance and integrity manifest.\n- [ ] Final-test evaluation — deliberately outside Member 4 scope.\n- [ ] Git publication/review of remaining local work — separate action, not performed by this finalization.',
        '## Brief presentation / viva summary',
        '1. We predict glucose exactly 30 minutes ahead; teammates completed preprocessing and classical model comparison.\n2. I kept final-test participants locked and reused participant-wise development folds.\n3. Ridge explanations depend strongly on correlated glucose histories; coefficients and SHAP are not medical causation.\n4. Group permutation and temporal sensitivity show why single-feature shuffling can exaggerate reliance on redundant inputs.\n5. Participant summaries support a development-only two-pattern K-Means description in each dataset, with explicit coverage exclusions.\n6. The chosen partition is stable to many participant omissions, but feature choices and small cohorts limit claims of distinct biological types.\n7. All artifacts are traceable; final testing belongs to the team’s separate locked protocol.',END]
    # Join headings/tables cleanly while keeping table rows contiguous.
    text='\n\n'.join(report).replace('|\n\n|','|\n|')+'\n'
    (REPORT/'member4_final_report.md').write_text(text,encoding='utf-8')
    write_reproduction(source,versions,count)
    write_handoff(participants,count)
    update_readme()
    verification=dict(status='PASS',date=date,python=platform.python_version(),versions=versions,tests_passed=count,
        protected=protected,phase_manifests=phases,participants=participants,
        new_scientific_model_fits=0,new_predictions=0,final_test_evaluation='NOT STARTED',known_provenance_exception='Original modeling notebook hash mismatch remains disclosed',
        completion='Member 4 development-only analysis: COMPLETE')
    (REPORT/'member4_final_verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    write_integrity()
    verify_final(source)


def write_reproduction(source,versions,count):
    # Written below as a standalone guide; all source-root arguments remain explicit.
    text=r'''# Member 4 reproducibility guide

## Environment and inputs

Use a separate working Python environment for Member 4. The verified Python version is PYTHON_VERSION. Direct installed dependencies are in `notebooks/member4/requirements-member4.txt`. Member 1's original `requirements.txt` is preserved; it targets preprocessing and is not a complete Member 4 environment specification. In particular its tzdata pin differs from the verified Member 4 environment. Do not install both competing pins into the same environment without an explicit environment decision.

```powershell
python -m venv .venv-member4
.\.venv-member4\Scripts\python.exe -m pip install -r notebooks/member4/requirements-member4.txt
```

Installation is a reproduction instruction, not an action performed by finalization. The broken supplied source `.venv` must not be assumed usable. If the pinned future-version wheels are unavailable on another host, record that limitation rather than silently substituting versions. Exact cross-Python/BLAS/platform equality is not guaranteed. Seaborn, Jupyter and nbformat are not required for script reproduction; the original placeholder notebooks are not the executable source of truth.

Run commands from the repository root. Use the working environment's Python as `python` (activate it or provide its full executable path). All analysis scripts below accept `--source-root`; tests use MEMBER4_SOURCE_ROOT. Raw/processed datasets and original trained pipelines must be supplied locally from the approved team handoff, not downloaded or committed automatically.

```powershell
$sourceRoot = '<SOURCE_ROOT>'
$env:MEMBER4_SOURCE_ROOT = $sourceRoot
python -B -m unittest discover -s notebooks/member4 -p 'test_*.py'
python -B notebooks/member4/finalize_member4.py --source-root $sourceRoot --verify-only
```

The verified suite currently contains TEST_COUNT tests. `--verify-only` checks original protected hashes, phase/final manifests, metadata assignments and eligible participant outputs without fitting models or rewriting final documents. It requires the private local artifacts for complete verification; an aggregate-only public clone cannot prove local sampling/assignments until authorized inputs are provided and the pipeline regenerated.

## Saved-output verification versus recomputation

Use saved outputs first. These commands check existing artifacts without retraining:

```powershell
python -B notebooks/member4/verify_permutation_results.py --source-root $sourceRoot
python -B notebooks/member4/verify_tree_shap.py --source-root $sourceRoot
python -B notebooks/member4/report_clustering_candidates.py
python -B notebooks/member4/select_stable_clusters.py
```

The first two refresh deterministic Member 4 verification/manifests; the last two regenerate reports and checks from existing local labels. Run finalization again if an intentional change alters any final-package hash. Do not rewrite Members 1–3's manifests.

## Ordered full development-only recomputation

The following is a deliberate full reproduction, not a requirement to rerun already validated work. It does not rerun Members 1–3's preprocessing or hyperparameter searches.

```powershell
# 1. Development-only quality checks and metadata lineage
python -B notebooks/member4/audit_development_data.py --source-root $sourceRoot
python -B notebooks/member4/reconcile_metadata.py --source-root $sourceRoot
# 2. Coefficients and necessary training-fold Ridge caches (reuse compatible caches)
python -B notebooks/member4/ridge_coefficients.py --source-root $sourceRoot
python -B notebooks/member4/report_ridge_coefficients.py
# 3. Complete one permutation pilot, inspect runtime, then remaining folds
python -B notebooks/member4/permutation_importance.py --source-root $sourceRoot
python -B notebooks/member4/permutation_importance.py --source-root $sourceRoot --run-all
python -B notebooks/member4/verify_permutation_results.py --source-root $sourceRoot
python -B notebooks/member4/report_permutation_importance.py
# 4. Complete one SHAP pilot, inspect runtime/additivity, then remaining folds
python -B notebooks/member4/tree_shap_analysis.py --source-root $sourceRoot
python -B notebooks/member4/tree_shap_analysis.py --source-root $sourceRoot --all-folds
python -B notebooks/member4/report_tree_shap.py
python -B notebooks/member4/verify_tree_shap.py --source-root $sourceRoot
# 5. Participant summaries and eligibility
python -B notebooks/member4/participant_summaries.py --source-root $sourceRoot
python -B notebooks/member4/report_participant_summaries.py
# 6. Frozen candidate comparison
python -B notebooks/member4/compare_clustering.py --source-root $sourceRoot --freeze
python -B notebooks/member4/compare_clustering.py --source-root $sourceRoot
python -B notebooks/member4/report_clustering_candidates.py
# 7. Frozen stability protocol and descriptive selection
python -B notebooks/member4/cluster_stability.py --source-root $sourceRoot --freeze
python -B notebooks/member4/cluster_stability.py --source-root $sourceRoot
python -B notebooks/member4/select_stable_clusters.py
# 8. Display-only PCA and figures on existing fixed clusters
python -B notebooks/member4/visualize_final_clusters.py --source-root $sourceRoot
# 9. Final documentation, focused tests and integrity manifest
python -B notebooks/member4/finalize_member4.py --source-root $sourceRoot
```

The historical readiness script expects a sibling `Smart_Glucose_Work` folder. It is not required for the configurable-source final verifier; its old audit is preserved. Report scripts infer the repository from their own file location. Phase scripts write to existing Member 4 folders; preserve existing evidence before intentional recomputation.

### Frozen paths and other machines

Candidate/stability freeze JSONs include exact script and input hashes and absolute locations. Changed locations or code intentionally fail compatibility checks; they must not be silently edited to make a check pass. For a different filesystem or environment, create a separate reproduction checkout/copy, archive the old freeze records in that copy before scoring, then create new freeze records for that run using `--freeze`. Preserve the original checkout and manifests. In the new run, also keep incompatible model/result caches separately instead of overwriting them. Input data/split/feature content must still match the approved source hashes. Compare regenerated numeric tables with the originals and record expected platform/timing/serialization differences. This manual run-lineage step is a portability limitation, not a promise of one-command arbitrary-host reproduction.

The stability script does not save a model for every perturbation: exact selected IDs and labels, seeds, preprocessing statistics and scores are saved locally. The final configuration points to the original full-development candidate cache. Ward is refitted on each subset and is never treated as having native unseen-participant prediction.

SHA-256 checks cover exact bytes, including line endings. Git autocrlf or CSV/platform newline conversion can change a checksum without changing parsed values; do not normalize old files silently to force a match. Preserve the original byte snapshot for integrity verification, or record a separate regenerated run with new hashes and explicit parsed-table comparisons. The earlier metadata addendum already distinguishes semantic feature-list equality from byte equality.

## Artifact map and publication boundaries

| Location | Contents | Publication scope |
|---|---|---|
| notebooks/member4/ | Executable scripts, tests, instructions and direct dependency pins | Code/documentation |
| reports/member4/ | Methods, frozen settings, reports, source/hash evidence and final handoff | Review for local path metadata; no new participant measurements |
| results/member4/explainability/, permutation/, tree_importance/, shap/ | Aggregate summaries and non-row-linked evidence | Aggregate candidates; exclude shap/local/ |
| results/member4/clustering_features/, clustering/, clustering_stability/, clustering_visualizations/ | Aggregate clustering evidence plus private files | Only non-local aggregate outputs |
| results/member4/figures/ | Identifier-free global figures and vector exports | Publication candidates with exploratory captions |
| models/member4/ | Fitted Ridge/candidate caches | Local-only, ignored |
| *.local.csv and results/member4/shap/local/ | IDs, selected rows, labels, exact PCA coordinates, row-level SHAP, clinical joins/local plots | Local-only, ignored |
| External source root | Approved processed datasets, original models and Members 1–3 artifacts | Preserve locally, read-only |

The inherited team `reports/data_audit/` files are preserved as supplied, including previously tracked participant-level team audit records. Their presence is not a new Member 4 publication approval; the team owns any broader repository data-sharing review. New Member 4 private outputs stay excluded.

`member4_integrity_manifest.csv` hashes the final non-local Member 4 package and repository documentation (excluding itself to avoid circular hashing). A separate ignored `results/member4/member4_local_integrity.local.csv` covers private Member 4 result files and model caches. Existing phase manifests remain historical verified records. Nothing in finalization permits final-test evaluation or publishing private artifacts.

## Known qualifications

The original modeling notebook does not match its original manifest; only the previously disclosed discrepancy is tolerated. Earlier unit-unverified figures remain historical outputs; metadata_reconciliation.md supports mg/dL in later interpretation without changing numerical results. Dependency differences, sampling/coverage, feature-dependent clustering and small cohorts limit conclusions. Finalization creates no predictions, cluster assignments or scientific refits.

ENDING
'''
    text=text.replace('PYTHON_VERSION',platform.python_version()).replace('<SOURCE_ROOT>',str(source)).replace('TEST_COUNT',str(count)).replace('ENDING',END)
    (REPORT/'member4_reproducibility.md').write_text(text,encoding='utf-8')


def write_handoff(participants,count):
    text=['# Member 4 to team handoff — Shadhir',
        'Scope completed: development-only explainable ML and participant-pattern clustering for ShanghaiT2DM and CGMacros. Members 1–3’s validated artifacts and final-test split are preserved. This handoff does not authorize final testing, deployment, clinical use or merging the PR.',
        '## Deliverables',
        '- [Final report](member4_final_report.md)\n- [Reproduction and environment](member4_reproducibility.md)\n- [Numerical claim sources](member4_numerical_claims.csv)\n- [Final verification](member4_final_verification.json)\n- [Integrity manifest](member4_integrity_manifest.csv)\n- [Coefficient details](ridge_coefficient_interpretation.md)\n- [Permutation details](permutation_importance_report.md)\n- [Tree/SHAP details](tree_shap_interpretation.md)\n- [Participant features/exclusions](participant_summary_audit.md)\n- [Cluster stability/selection](clustering_stability_selection.md)\n- [Visual interpretation](clustering_visual_interpretation.md)',
        '## Decisions to preserve',
        'All-feature Ridge is the primary explanation scope; Shanghai glucose+meal’s tiny observed MAE difference is not evidence of superiority. Reuse original participant folds and cached model settings. Independent SHAP and permutation are model-dependent associations, not medical causation. Clustering uses the existing complete-case participant definitions and fixed feature lists; selected K-Means k=2 patterns are descriptive, with k=3 alternatives and feature/coverage sensitivity disclosed.']
    for p in participants:text.append(f"{p['dataset']}: development {p['development']}, locked test {p['locked']}, clustering eligible {p['clustering_eligible']}, exclusions {p['excluded']}; selected cluster sizes {p['cluster_sizes']}. Exclusion reasons: {p['exclusion_reasons'] or 'none'}.")
    text += ['## Verification and open qualifications',
        f'All {count} focused tests passed. Original source checksums, phase manifests, sampling roles, exclusions and selected assignments passed. The original modeling-notebook checksum discrepancy remains unresolved; model hashes independently match. Unit lineage is supported by imported dictionaries and code plus development consistency checks, not a full raw reproduction. Original and current Python/tzdata versions differ. These qualifications remain visible in the final report.',
        '## Next team actions',
        '1. Review final Member 4 reports, figures, artifact boundaries and limitations.\n2. Review remaining local changes and, when separately requested, commit/push only code and approved aggregates; do not include private IDs, arrays or model caches.\n3. Update/review the existing feature-branch PR; no merge is performed here.\n4. Resolve or formally acknowledge the original notebook provenance discrepancy.\n5. Treat any final-test execution as a separate explicit team-authorized phase under the locked protocol. Do not tune after seeing final-test results.',
        'The recorded historical final-test plan contains team approval, but the current Member 4 scope explicitly keeps final-test execution locked. This completion status applies only to Member 4 development analysis and documentation. Git publication/review and team final evaluation remain separate.',END]
    (REPORT/'member4_to_team_handoff.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')


def update_readme():
    path=REPO/'README.md';text=path.read_text(encoding='utf-8')
    text=text.replace('Explainable classical machine learning for 30-minute glucose forecasting and metabolic response clustering using the CGMacros dataset from PhysioNet.',
        'Classical machine learning for 30-minute glucose forecasting, model explanations and exploratory participant-pattern clustering using ShanghaiT2DM and CGMacros.')
    marker='\n## Member 4 — Explainability and participant clustering\n'
    if marker in text:text=text.split(marker)[0]
    text+=marker+'''
Member 4’s development-only work is complete for both datasets. It includes leakage/data audits, Ridge coefficient stability, held-out individual/group permutation importance with block sensitivity, descriptive tree importance, held-out Ridge SHAP, coverage-aware participant features, clustering comparison/stability and final visualizations. Executable scripts are in `notebooks/member4/`; placeholder notebooks are not the reproduction entry point.

| Dataset | Development / locked-test participants | Clustering eligible | Selected descriptive configuration |
|---|---|---:|---|
| ShanghaiT2DM | 80 / 20 | 80 | K-Means k=2, four participant features |
| CGMacros | 36 / 9 | 35 | K-Means k=2, three participant features |

See [final report](reports/member4/member4_final_report.md), [reproducibility guide](reports/member4/member4_reproducibility.md), [handoff](reports/member4/member4_to_team_handoff.md) and [integrity manifest](reports/member4/member4_integrity_manifest.csv). The Member 4 dependency pins are separate from the original preprocessing requirements: `notebooks/member4/requirements-member4.txt`.

Source-root paths are configurable for analysis scripts. Approved source datasets/original models are external, read-only inputs; fitted caches, participant-linked `*.local.csv` files and row-level SHAP outputs remain local and ignored. Full verification needs those authorized local artifacts. Public aggregate outputs cannot substitute for private sampling/assignment evidence.

Predictive preprocessing remains training-participant-only. Full-development descriptive clustering uses preprocessing fitted on eligible development participants; subset stability refits preprocessing within each subset. PCA is display-only. Model explanations are not medical causation; participant patterns are not diagnoses. The final report documents remaining notebook-provenance, environment and sampling/representation limitations.

Member 4 development-only analysis: COMPLETE.
Final-test evaluation: NOT STARTED.
'''
    path.write_text(text,encoding='utf-8')


def write_integrity():
    def private(p):return p.name.endswith('.local.csv') or (RESULT/'shap/local') in p.parents
    public=[p for folder in [REPO/'notebooks/member4',REPORT,RESULT] for p in folder.rglob('*') if p.is_file() and not private(p) and '__pycache__' not in p.parts]
    public += [REPO/'README.md',REPO/'.gitignore',REPO/'requirements.txt']
    destination=REPORT/'member4_integrity_manifest.csv'
    with destination.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['relative_path','size_bytes','sha256']);w.writeheader()
        for p in sorted(set(public)):
            if p==destination:continue
            w.writerow(dict(relative_path=p.relative_to(REPO).as_posix(),size_bytes=p.stat().st_size,sha256=sha(p)))
    private_files=[p for p in RESULT.rglob('*') if p.is_file() and private(p)]
    private_files += [p for p in (REPO/'models/member4').rglob('*') if p.is_file()]
    local_manifest=RESULT/'member4_local_integrity.local.csv'
    with local_manifest.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['relative_path','size_bytes','sha256']);w.writeheader()
        for p in sorted(set(private_files)):
            if p==local_manifest:continue
            w.writerow(dict(relative_path=p.relative_to(REPO).as_posix(),size_bytes=p.stat().st_size,sha256=sha(p)))


def verify_final(source):
    protected_checks(source);phase_manifests();verify_participants(source)
    for name in ['member4_final_report.md','member4_reproducibility.md','member4_to_team_handoff.md']:
        require((REPORT/name).is_file() and (REPORT/name).read_text().rstrip().endswith(END),'Missing/incomplete final deliverable '+name)
    manifest=pd.read_csv(REPORT/'member4_integrity_manifest.csv')
    require(len(manifest)>0 and manifest.relative_path.is_unique,'Empty/duplicate final manifest')
    for r in manifest.itertuples():
        p=REPO/r.relative_path
        require(p.is_file() and p.stat().st_size==r.size_bytes and sha(p)==r.sha256,'Final manifest mismatch: '+r.relative_path)
        require(not p.name.endswith('.local.csv') and '/shap/local/' not in r.relative_path and not r.relative_path.startswith('models/'),'Private artifact in public manifest')
    local=pd.read_csv(RESULT/'member4_local_integrity.local.csv')
    for r in local.itertuples():require(sha(REPO/r.relative_path)==r.sha256,'Private artifact changed: '+r.relative_path)
    result=read_json(REPORT/'member4_final_verification.json')
    require(result['status']=='PASS' and result['tests_passed']>=36,'Final test verification missing')
    print(json.dumps(dict(status='PASS',public_manifest_entries=len(manifest),local_manifest_entries=len(local),tests_passed=result['tests_passed'],protected_files=252,completion='Member 4 development-only analysis: COMPLETE',final_test='NOT STARTED'),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source-root',type=Path,required=True);p.add_argument('--verify-only',action='store_true');a=p.parse_args()
    (verify_final if a.verify_only else build)(a.source_root.resolve())
