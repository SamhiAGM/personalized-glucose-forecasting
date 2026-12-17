"""Shared-ID ARI and subset-preprocessing invariants on synthetic participants."""
import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd
from cluster_stability import shared_ari,fitted_partition,complete_day_profiles


class StabilityChecks(unittest.TestCase):
    def test_shared_ids_and_label_permutation(self):
        a=pd.Series([0,0,1,1],index=['A','B','C','D'])
        b=pd.Series([7,5,5,9],index=['D','B','A','OTHER'])
        result=shared_ari(a,b)
        self.assertEqual(result['shared_participants'],3)
        self.assertEqual(result['ari'],1.)

    def test_no_common_ids_rejected(self):
        with self.assertRaisesRegex(ValueError,'shared'):
            shared_ari(pd.Series([0,1],index=['A','B']),pd.Series([0,1],index=['C','D']))

    def test_scaler_fit_uses_current_subset_only(self):
        X=pd.DataFrame({'x':[-4.,-3.,-2.,2.,3.,4.],'y':[-1.,-2.,0.,2.,3.,1.]},index=list('ABCDEF'))
        labels,stats,scaler,model=fitted_partition(X,'agglomerative_ward',2)
        self.assertEqual(int(scaler.n_samples_seen_),6)
        np.testing.assert_allclose(scaler.mean_,X.mean())
        self.assertFalse(hasattr(model,'predict'))
        self.assertEqual(stats['scaler_fit_participants'],len(X))
        self.assertEqual(set(labels.index),set(X.index))

    def test_complete_day_coverage_not_recording_span(self):
        time=pd.date_range('2026-01-01',periods=3*96,freq='15min')
        frame=pd.DataFrame({'participant_id':'A','timestamp':time,'current_glucose':100+np.arange(len(time))*.1,'meal_event_at_t':0})
        sparse=frame.iloc[::20].copy();sparse['participant_id']='B'
        data=SimpleNamespace(dataset='shanghai',frame=pd.concat([frame,sparse],ignore_index=True))
        result=complete_day_profiles(data,{'A','B'})
        self.assertEqual(result.index.tolist(),['A'])
        self.assertEqual(result.loc['A','complete_dates'],3)
        self.assertAlmostEqual(result.loc['A','mean_glucose_mg_dl'],frame.current_glucose.mean())
        self.assertAlmostEqual(result.loc['A','sd_glucose_mg_dl'],frame.current_glucose.std(),places=8)


if __name__=='__main__':unittest.main()
