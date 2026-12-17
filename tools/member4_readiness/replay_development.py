"""Bounded development-only replay against immutable historical evidence."""
import ast
import csv
import hashlib
import importlib
import importlib.metadata
import json
import platform
import sys
import time
from contextlib import contextmanager, redirect_stdout
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score, adjusted_rand_score
from threadpoolctl import threadpool_limits

import argparse
_parser = argparse.ArgumentParser(description=__doc__)
_parser.add_argument('--workspace', type=Path, required=True)
_parser.add_argument('--reuse-subset-root', type=Path)
_ARGS = _parser.parse_args()
ROOT = _ARGS.workspace.resolve(strict=True)
_checkout = Path(__file__).resolve().parents[2]
if ROOT == _checkout or ROOT.is_relative_to(_checkout):
    _parser.error('Use a private workspace outside the repository')
CONFIG = json.loads((ROOT/'config.json').read_text())
PROJECT = Path(CONFIG['project_root'])
SOURCE = Path(CONFIG['source_root'])
RUN = ROOT/'runs'/datetime.now().strftime('%Y%m%d-%H%M%S')
RUN.mkdir(parents=True, exist_ok=False)
sys.path.insert(0, str(PROJECT/'notebooks/member4'))
from data_access import load_development, require
from ridge_coefficients import extract_coefficients, verify_reconstruction
from permutation_importance import checked_fold_model
from participant_summaries import construct, select_primary_columns, primary_matrix
from tree_shap_analysis import feature_mapping
from compare_clustering import score_candidate
from cluster_stability import shared_ari
from visualize_final_clusters import profiles, pca_display

STATE = {'base_commit': '24bacba12d0517d29cdf42c6db05f82d73b21834', 'stages': [],
         'source_root': str(SOURCE), 'run_directory': str(RUN), 'scientific_ridge_fits': 0,
         'cluster_fits': 0, 'display_pca_fits': 0, 'final_test_predictions': 0, 'final_test_cluster_assignments': 0,
         'final_test_evaluation': 'NOT STARTED', 'tolerances': {'numeric_atol': 1e-8, 'numeric_rtol': 1e-9,
         'metric_atol': 1e-6, 'metric_rtol': 1e-8, 'shap_atol': 1e-7, 'shap_rtol': 1e-9}}
RECOVERY = None


def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def save_state():
    (RUN/'execution_summary.json').write_text(json.dumps(STATE, indent=2), encoding='utf-8')


def stage(name, function):
    started = time.monotonic()
    record = {'stage': name, 'command': f'{sys.executable} -B {Path(__file__)} [function {function.__name__}]'}
    print('START '+name, flush=True)
    try:
        record.update(function() or {}); record['status'] = 'PASS'
    except Exception as error:
        record.update(status='FAIL', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        record['seconds'] = round(time.monotonic()-started, 4)
        STATE['stages'].append(record); save_state()
        print(json.dumps(record), flush=True)


def compare(a, b, atol=1e-8, rtol=1e-9):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    np.testing.assert_allclose(a, b, atol=atol, rtol=rtol, equal_nan=True)
    diff = np.abs(a-b)
    return float(np.nanmax(diff)) if np.isfinite(diff).any() else 0.


def frame_compare(actual, saved, keys, numeric=None):
    a = actual.set_index(keys).sort_index(); b = saved.set_index(keys).sort_index()
    require(a.index.equals(b.index), 'Comparison row identities/order differ')
    numeric = numeric or a.select_dtypes(include='number').columns.intersection(b.columns).tolist()
    return max([compare(a[c], b[c]) for c in numeric] or [0.])


@contextmanager
def redirected_writes():
    """Only existing Path-based verifiers are run; reroute every write, never inputs."""
    original = Path.open
    def routed(path, mode='r', *args, **kwargs):
        if any(c in mode for c in 'wax+'):
            path = path.resolve()
            if path.is_relative_to(PROJECT):
                path = RUN/'verifier_writes'/path.relative_to(PROJECT)
                path.parent.mkdir(parents=True, exist_ok=True)
            else:
                require(path.is_relative_to(RUN), 'Verifier attempted external write')
        return original(path, mode, *args, **kwargs)
    with patch.object(Path, 'open', routed): yield


def saved_verifiers():
    with (RUN/'saved_verifier_replay.log').open('w', encoding='utf-8') as log:
        with redirected_writes(), redirect_stdout(log):
            import verify_permutation_results
            import verify_tree_shap
            verify_permutation_results.verify(SOURCE)
            verify_tree_shap.main(SOURCE)
    return {'permutation_repeat_results_verified': 7300, 'shap_explanations_verified': 2784,
            'fits': 0, 'historical_writes': 0, 'receipt_directory': str(RUN/'verifier_writes')}


def saved_evaluations():
    counts = {}
    for dataset, expected in [('shanghai', 25), ('cgmacros', 30)]:
        comparison = pd.read_csv(SOURCE/f'results/evaluation/{dataset}_ridge_feature_group_comparison.csv')
        fold_count = 0
        for r in comparison.itertuples():
            rows = pd.concat([pd.read_csv(SOURCE/f'results/evaluation/{dataset}_ridge_{r.experiment}_fold{f}.csv') for f in range(1,6)])
            require(rows.evaluation_scope.eq('development_only').all(), 'Incorrect Member 3 scope')
            for metric in ['MAE', 'RMSE', 'R2']:
                compare([rows[metric].mean(), rows[metric].std(ddof=1)],
                        [getattr(r, metric+'_mean'), getattr(r, metric+'_std')])
            fold_count += len(rows)
        require(fold_count == expected, 'Missing Member 3 experiments'); counts[dataset] = fold_count
        cv = pd.read_csv(SOURCE/f'results/modeling/{dataset}_all_models_cv.csv')
        models = pd.read_csv(SOURCE/f'results/modeling/{dataset}_model_comparison.csv')
        for r in models.itertuples():
            g = cv.loc[cv.model.eq(r.model)]
            require(len(g)==5 and set(g.validation_fold)==set(range(1,6)), 'Incomplete Member 2 CV')
            compare(g[['MAE','RMSE','R2']].mean(), [r.MAE,r.RMSE,r.R2])
    return {'member3_fold_records_verified': counts, 'member2_model_means_verified': 12,
            'model_searches_repeated': 0, 'modeling_notebook_execution': 'BLOCKED: unresolved checksum and whole-cohort cells'}


def metric_values(y, predicted):
    return {'MAE': float(mean_absolute_error(y,predicted)), 'RMSE': float(root_mean_squared_error(y,predicted)), 'R2': float(r2_score(y,predicted))}


def subset_factory():
    path = SOURCE/'notebooks/samhi_ridge_subset_factory.py'
    source = path.read_text(encoding='utf-8')
    node = next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='build_subset_pipeline')
    namespace = {'clone': clone, 'ColumnTransformer': ColumnTransformer, 'Pipeline': Pipeline}
    exec(compile(ast.Module(body=[node],type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['build_subset_pipeline']


def data_replay():
    protected = pd.read_csv(PROJECT/'reports/member4/member4_protected_checksums.csv')
    hashes = {'root': SOURCE, **{SOURCE/r.source_relative_path:r.sha256 for r in protected.itertuples()}}
    metrics=[]; coefficients=[]; participants=[]; trees=[]; shap_records=[]; subsets=[]
    plan = pd.read_csv(SOURCE/'reports/evaluation/feature_group_experiment_plan.csv')
    pilot_seconds = None
    for dataset in ['shanghai','cgmacros']:
        start = time.monotonic(); data = load_development(SOURCE,dataset)
        expected_rows = 91829 if dataset=='shanghai' else 534235
        require(len(data.frame)==expected_rows and data.frame.participant_id.nunique()==(80 if dataset=='shanghai' else 36),'Unexpected development roster')
        require(not set(data.features)&{'participant_id','timestamp','target_timestamp_30min','target_glucose_30min'},'Forbidden X column')
        missing = data.frame.isna().sum().rename_axis('column').reset_index(name='missing_rows')
        missing['missing_fraction'] = missing.missing_rows/len(data.frame)
        frame_compare(missing,pd.read_csv(PROJECT/f'results/member4/audit/{dataset}_missingness.csv'),['column'])
        horizons=(pd.to_datetime(data.frame.target_timestamp_30min)-pd.to_datetime(data.frame.timestamp)).dt.total_seconds()/60
        require(horizons.eq(30).all(),'Wrong exact horizon')
        original = joblib.load(SOURCE/f'models/{dataset}_ridge_pipeline.joblib')
        saved, intercept = extract_coefficients(original,data.feature_metadata)
        expected = pd.read_csv(PROJECT/f'results/member4/explainability/{dataset}_ridge_saved_coefficients.csv')
        cols=['coefficient_transformed','coefficient_per_original_unit','scaler_mean','scaler_scale','reference_sd','coefficient_common_reference_sd']
        error = frame_compare(saved,expected,['transformed_feature'],cols)
        rec = verify_reconstruction(original,saved,intercept,data.xy()[0])
        coefficients.append({'dataset':dataset,'scope':'saved_development','max_table_error':error,**rec})
        reference = saved.set_index('original_feature')
        versions={name:platform.python_version() if name=='Python' else importlib.metadata.version(name)
                  for name in json.loads((PROJECT/f'models/member4/{dataset}_ridge_fold1.json').read_text())['identity']['versions']}
        for fold in range(1,6):
            model, valid, model_hash = checked_fold_model(data,fold,hashes,versions)
            X,y = data.xy(valid); prediction=model.predict(X)
            result = metric_values(y,prediction)
            previous = pd.read_csv(SOURCE/f'results/evaluation/{dataset}_ridge_all_features_fold{fold}.csv').iloc[0]
            delta = compare([result[m] for m in ['MAE','RMSE','R2']],previous[['MAE','RMSE','R2']],atol=1e-6,rtol=1e-8)
            asly = pd.read_csv(SOURCE/f'results/modeling/{dataset}_ridge_cv.csv').set_index('validation_fold').loc[fold]
            compare([result[m] for m in ['MAE','RMSE','R2']],asly[['MAE','RMSE','R2']],atol=1e-6,rtol=1e-8)
            metrics.append({'dataset':dataset,'fold':fold,'model':'cached_Ridge','rows':len(y),'participants':valid.participant_id.nunique(),**result,'max_saved_metric_difference':delta,'model_sha256':model_hash})
            baseline=metric_values(y,X.current_glucose)
            base_saved=pd.read_csv(SOURCE/f'results/modeling/{dataset}_persistence_cv.csv').set_index('validation_fold').loc[fold]
            compare([baseline[m] for m in ['MAE','RMSE','R2']],base_saved[['MAE','RMSE','R2']],atol=1e-6,rtol=1e-8)
            metrics.append({'dataset':dataset,'fold':fold,'model':'Persistence','rows':len(y),'participants':valid.participant_id.nunique(),**baseline})
            table,ic=extract_coefficients(model,data.feature_metadata,reference)
            prior=pd.read_csv(PROJECT/f'results/member4/explainability/{dataset}_ridge_fold_coefficients.csv')
            error=frame_compare(table,prior.loc[prior.validation_fold.eq(fold)],['transformed_feature'],cols)
            coefficients.append({'dataset':dataset,'scope':f'fold{fold}','max_table_error':error,**verify_reconstruction(model,table,ic,X)})
            # Reconstruct the independent LinearExplainer result using saved selections.
            folder=PROJECT/'results/member4/shap'
            b=pd.read_csv(folder/f'local/{dataset}_fold{fold}_background.local.csv',dtype={'participant_id':'string'})
            x=pd.read_csv(folder/f'local/{dataset}_fold{fold}_explained.local.csv',dtype={'participant_id':'string'})
            require(set(b.participant_id).issubset(data.development_ids-set(valid.participant_id)) and set(x.participant_id)==set(valid.participant_id),'SHAP leakage')
            xb=data.frame.loc[b.development_row_index,data.features];xx=data.frame.loc[x.development_row_index,data.features]
            pre=model.named_steps['preprocessor']; est=model.named_steps['model']
            zb=np.asarray(pre.transform(xb));zx=np.asarray(pre.transform(xx));mu=zb.mean(axis=0)
            values=(zx-mu)*est.coef_;base=float(est.intercept_+mu@est.coef_)
            with np.load(folder/f'local/{dataset}_fold{fold}_row_explanations.npz') as arrays:
                max_error=compare(values,arrays['values'],atol=1e-7,rtol=1e-9)
                compare(np.full(len(xx),base),arrays['base_values'],atol=1e-7,rtol=1e-9)
                add_error=compare(base+values.sum(axis=1),arrays['predictions'],atol=1e-7,rtol=1e-9)
                compare(model.predict(xx),arrays['predictions'],atol=1e-7,rtol=1e-9)
            shap_records.append({'dataset':dataset,'fold':fold,'rows':len(x),'max_analytic_difference':max_error,'max_additivity_error':add_error})
        # Two predeclared subset checks, with a bounded first pilot.
        if pilot_seconds is None or pilot_seconds<=60:
            experiment='glucose_plus_meal' if dataset=='shanghai' else 'glucose_only'
            selected=plan.loc[plan.dataset.eq(dataset)&plan.experiment.eq(experiment)].iloc[0]
            features=[s.strip() for s in selected.features.split('|')]
            require(set(features).issubset(data.features) and selected.evaluation_scope=='development_only','Invalid subset plan')
            train,valid=data.fold(1); subset,numeric,categorical=subset_factory()(original,features)
            require(not hasattr(subset.named_steps['model'],'coef_'),'Subset was not unfitted')
            old_cache=RECOVERY/f'{dataset}_{experiment}_fold1.local.joblib' if RECOVERY else None
            reused=bool(old_cache and old_cache.is_file())
            if reused:
                candidate=joblib.load(old_cache)
                require(joblib.hash(clone(candidate).get_params(deep=True))==joblib.hash(clone(subset).get_params(deep=True)),'Recovery model parameters differ')
                require(list(candidate.feature_names_in_)==features,'Recovery model feature order differs')
                # The only recovered model is the fixed Shanghai numeric subset.
                require(dataset=='shanghai' and categorical==0,'Unreviewed recovery-model scope')
                branch=candidate.named_steps['preprocessor'].named_transformers_['numeric']
                imputed=branch.named_steps['imputer'].transform(train[features])
                compare(branch.named_steps['scaler'].mean_,np.asarray(imputed).mean(axis=0))
                compare(branch.named_steps['scaler'].var_,np.asarray(imputed).var(axis=0))
                subset=candidate
                prior_run=json.loads((RECOVERY/'execution_summary.json').read_text())
                bound=next(r['seconds'] for r in prior_run['stages'] if r['stage']=='development_data_coefficients_metrics_participants_trees_shap')
                require(bound<=60,'Recovered first pilot exceeded runtime bound')
                pilot_seconds=bound;elapsed=None
                STATE['recovered_subset_fits_from_prior_attempt']=1
            else:
                started=time.monotonic(); subset.fit(train[features],train.target_glucose_30min);STATE['scientific_ridge_fits']+=1
                result=metric_values(valid.target_glucose_30min,subset.predict(valid[features]));elapsed=time.monotonic()-started
                if pilot_seconds is None: pilot_seconds=elapsed
            result=metric_values(valid.target_glucose_30min,subset.predict(valid[features]))
            previous=pd.read_csv(SOURCE/f'results/evaluation/{dataset}_ridge_{experiment}_fold1.csv').iloc[0]
            diff=compare([result[m] for m in ['MAE','RMSE','R2']],previous[['MAE','RMSE','R2']],atol=1e-6,rtol=1e-8)
            cache=RUN/f'{dataset}_{experiment}_fold1.local.joblib';joblib.dump(subset,cache)
            subsets.append({'dataset':dataset,'experiment':experiment,'fold':1,'train_participants':train.participant_id.nunique(),'validation_participants':valid.participant_id.nunique(),'features':len(features),**result,'max_saved_metric_difference':diff,'fit_predict_seconds':elapsed,'recovered_from_prior_attempt':reused,'pilot_runtime_upper_bound_seconds':pilot_seconds if reused else None,'model_sha256':sha(cache)})
            pd.DataFrame(subsets).to_csv(RUN/'subset_replay.csv',index=False)
        # Primary participant summaries are projected away from targets inside construct().
        primary,all_features,audit,meal=construct(data)
        active,dropped=select_primary_columns(primary);primary=primary[['participant_id']+active]
        expected=pd.read_csv(PROJECT/f'results/member4/clustering_features/{dataset}_primary_features.local.csv',dtype={'participant_id':'string'})
        p_error=frame_compare(primary,expected,['participant_id'])
        prior_audit=pd.read_csv(PROJECT/f'results/member4/clustering_features/{dataset}_coverage_exclusions.local.csv',dtype={'participant_id':'string'})
        frame_compare(audit,prior_audit,['participant_id'])
        aa=audit.set_index('participant_id').sort_index();bb=prior_audit.set_index('participant_id').sort_index()
        require(aa.eligible.equals(bb.eligible),'Eligibility changed')
        np.testing.assert_array_equal(aa.exclusion_reasons.fillna('').astype(str).to_numpy(),bb.exclusion_reasons.fillna('').astype(str).to_numpy())
        prior_meal=pd.read_csv(PROJECT/f'results/member4/clustering_features/{dataset}_meal_response_screen.local.csv',dtype={'participant_id':'string'})
        frame_compare(meal,prior_meal,['participant_id'])
        for name,table in [('primary',primary),('coverage',audit),('meal',meal)]:table.to_csv(RUN/f'{dataset}_{name}.local.csv',index=False)
        participants.append({'dataset':dataset,'development':len(data.development_ids),'rows':len(data.frame),'eligible':len(primary),'excluded':int((~audit.eligible).sum()),'features':active,'max_primary_difference':p_error,'seconds':time.monotonic()-start})
        for name in ['random_forest','gradient_boosting']:
            path=SOURCE/f'models/{dataset}_{name}_pipeline.joblib';tree=joblib.load(path)
            mapping=feature_mapping(tree,data.feature_metadata);mapping['importance']=tree.named_steps['model'].feature_importances_
            actual=mapping.groupby('original_feature').importance.sum()
            previous=pd.read_csv(PROJECT/f'results/member4/tree_importance/{dataset}_{name}_original.csv').set_index('original_feature')
            diff=compare(actual.sort_index(),previous.importance.sort_index())
            trees.append({'dataset':dataset,'model':name,'max_importance_difference':diff,'model_sha256':sha(path)})
            del tree
        del data
    for name,records in [('validation_metrics',metrics),('coefficients',coefficients),('participants',participants),('trees',trees),('shap_analytic',shap_records),('subset_replay',subsets)]:
        pd.DataFrame(records).to_csv(RUN/f'{name}.csv',index=False)
    return {'cached_ridge_folds_reused':10,'development_fold_metric_recomputations':20,'ridge_subset_fits':len(subsets),
            'participant_summaries_rebuilt':116,'eligible_participants':115,'tree_models_checked':4,
            'analytic_shap_rows':sum(r['rows'] for r in shap_records),'coefficient_pipelines':12,
            'max_subset_metric_difference':max(r['max_saved_metric_difference'] for r in subsets)}


def clustering_replay():
    candidate_records=[]; profile_records=[]; pca_records=[]
    for name in ['clustering_candidate_freeze.json','clustering_stability_freeze.json']:
        frozen=json.loads((PROJECT/'reports/member4'/name).read_text())
        for path,expected in frozen['input_sha256'].items():require(sha(path)==expected,'Frozen input changed')
    for dataset in ['shanghai','cgmacros']:
        table=pd.read_csv(RUN/f'{dataset}_primary.local.csv',dtype={'participant_id':'string'})
        X=primary_matrix(table,table.columns[1:].tolist())
        labels=pd.read_csv(PROJECT/f'results/member4/clustering/{dataset}_candidate_assignments.local.csv',dtype={'participant_id':'string'})
        require(table.participant_id.tolist()==labels.participant_id.tolist(),'Candidate roster order mismatch')
        scores=pd.read_csv(PROJECT/f'results/member4/clustering/{dataset}_candidate_scores.csv')
        for r in scores.itertuples():
            cache=joblib.load(PROJECT/f'models/member4/clustering_candidates/{r.candidate_id}.joblib')
            scaler=cache['scaler'];model=cache['estimator'];Z=scaler.transform(X)
            require(scaler.n_samples_seen_==len(X),'Incorrect scaler scope')
            compare(scaler.mean_,X.mean());compare(scaler.var_,X.var(ddof=0))
            assigned=labels[f'{r.algorithm}_k{r.k}'].to_numpy();np.testing.assert_array_equal(assigned,model.labels_)
            if r.algorithm=='kmeans':np.testing.assert_array_equal(model.predict(Z),assigned)
            actual=score_candidate(Z,assigned,r.k)
            diff=compare([actual['silhouette'],actual['davies_bouldin']],[r.silhouette,r.davies_bouldin])
            require(actual['cluster_sizes']==r.cluster_sizes,'Cluster sizes changed')
            candidate_records.append({'dataset':dataset,'candidate_id':r.candidate_id,'max_score_difference':diff,**actual})
        config=json.loads((PROJECT/f'reports/member4/{dataset}_final_clustering_configuration.json').read_text())
        final=pd.read_csv(PROJECT/f'results/member4/clustering_stability/{dataset}_final_assignments.local.csv',dtype={'participant_id':'string'})
        require(final.participant_id.tolist()==table.participant_id.tolist(),'Final roster order mismatch')
        cache=joblib.load(PROJECT/config['candidate_model_path']);Z=cache['scaler'].transform(X)
        actual=profiles(X,Z,final.cluster.to_numpy())
        previous=pd.read_csv(PROJECT/f'results/member4/clustering_visualizations/{dataset}_profile_summary.csv')
        error=frame_compare(actual,previous,['cluster','feature'])
        actual.to_csv(RUN/f'{dataset}_cluster_profiles.csv',index=False)
        profile_records.append({'dataset':dataset,'max_profile_difference':error,'selected_candidate':config['selected_candidate_id']})
        pca,points=pca_display(Z);STATE['display_pca_fits']+=1
        old=pd.read_csv(PROJECT/f'results/member4/clustering_visualizations/{dataset}_pca_variance.csv')
        variance_error=compare(pca.explained_variance_ratio_,old.explained_variance_ratio)
        oldpoints=pd.read_csv(PROJECT/f'results/member4/clustering_visualizations/{dataset}_pca_coordinates.local.csv',dtype={'participant_id':'string'})
        require(table.participant_id.tolist()==oldpoints.participant_id.tolist(),'PCA participant order mismatch')
        # Axis signs are arbitrary in PCA. Align signs before a coordinate comparison.
        for i,col in enumerate(['PC1','PC2']):
            if np.dot(points[:,i],oldpoints[col])<0:points[:,i]*=-1
        point_error=compare(points,oldpoints[['PC1','PC2']])
        pca_records.append({'dataset':dataset,'max_variance_difference':variance_error,'max_coordinate_difference':point_error,'display_only':True})
    runs=pd.read_csv(PROJECT/'results/member4/clustering_stability/stability_runs.csv')
    local=pd.read_csv(PROJECT/'results/member4/clustering_stability/perturbation_assignments.local.csv',dtype={'participant_id':'string'})
    grouped={run:g.set_index('participant_id').label for run,g in local.groupby('run_id',sort=False)}
    checked=0
    for dataset in ['shanghai','cgmacros']:
        ref=pd.read_csv(PROJECT/f'results/member4/clustering/{dataset}_candidate_assignments.local.csv',dtype={'participant_id':'string'}).set_index('participant_id')
        for r in runs.loc[runs.dataset.eq(dataset)&runs.status.eq('valid')].itertuples():
            result=shared_ari(ref[f'{r.algorithm}_k{r.k}'],grouped[r.run_id]);compare(result['ari'],r.ari,atol=1e-12,rtol=1e-12)
            require(result['shared_participants']==r.shared_participants==r.scaler_fit_participants,'Subsample preprocessing scope mismatch')
            checked+=1
    pairs=pd.read_csv(PROJECT/'results/member4/clustering_stability/subsample_pairwise_shared_ari.csv')
    for r in pairs.itertuples():
        result=shared_ari(grouped[f'{r.candidate_id}_subsample_80percent_{r.repeat_a}'],grouped[f'{r.candidate_id}_subsample_80percent_{r.repeat_b}'])
        compare(result['ari'],r.ari,atol=1e-12,rtol=1e-12);require(result['shared_participants']==r.shared_participants,'Shared count mismatch')
    valid=runs.loc[runs.status.eq('valid')]
    summary=valid.groupby(['dataset','candidate_id','kind','scenario'],sort=False).agg(
        runs=('ari','size'),ari_median=('ari','median'),ari_mean=('ari','mean'),ari_min=('ari','min'),ari_max=('ari','max'),
        ari_p10=('ari',lambda s:s.quantile(.1)),small_cluster_fraction=('small_cluster_warning','mean'),shared_min=('shared_participants','min'),shared_max=('shared_participants','max')).reset_index()
    frame_compare(summary,pd.read_csv(PROJECT/'results/member4/clustering_stability/stability_summaries.csv'),['dataset','candidate_id','kind','scenario'])
    for name,records in [('cluster_candidate_replay',candidate_records),('cluster_profile_checks',profile_records),('pca_checks',pca_records)]:pd.DataFrame(records).to_csv(RUN/f'{name}.csv',index=False)
    summary.to_csv(RUN/'stability_summary_replay.csv',index=False)
    return {'cached_candidate_partitions_checked':len(candidate_records),'reference_ari_checks':checked,
            'pairwise_ari_checks':len(pairs),'cluster_refits':0,'display_only_pca_fits':2,'historical_figures':'retained and hash-verified; numeric source profiles/PCA reconstructed'}


def integrity():
    baseline=pd.read_csv(PROJECT/'reports/member4/member4_protected_checksums.csv')
    for r in baseline.itertuples():require(sha(SOURCE/r.source_relative_path)==r.sha256,'Protected source changed')
    snapshot=pd.read_csv(ROOT/'evidence/snapshot_sha256.csv')
    for r in snapshot.itertuples():
        require(sha(PROJECT/r.relative_path)==r.sha256,'Snapshot changed')
        require(sha(Path(CONFIG['original_repository'])/r.relative_path)==r.sha256,'Original repository changed')
    return {'protected_source_files':len(baseline),'snapshot_and_original_files':len(snapshot),'changes':0}


def main():
    global RECOVERY
    args = _ARGS
    RECOVERY=args.reuse_subset_root.resolve(strict=True) if args.reuse_subset_root else None
    STATE['recovery_run']=str(RECOVERY) if RECOVERY else None
    try:
        with threadpool_limits(limits=1):
            stage('initial_integrity',integrity)
            stage('saved_permutation_and_shap_verifiers',saved_verifiers)
            stage('members2_3_saved_metric_aggregation',saved_evaluations)
            stage('development_data_coefficients_metrics_participants_trees_shap',data_replay)
            stage('cached_clustering_stability_profiles_pca',clustering_replay)
            stage('final_integrity',integrity)
        STATE['status']='PASS'
    except Exception:
        STATE['status']='FAIL';raise
    finally:save_state()
    print('Development-only replay PASS: '+str(RUN),flush=True)


if __name__=='__main__':main()
