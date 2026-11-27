"""Synthetic checks for gaps, forbidden inputs, membership and response coverage."""
import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd
from participant_summaries import construct,glucose_profile,meal_responses,PRIMARY,primary_matrix,select_primary_columns


def synthetic_frame(pid='A'):
    timestamps=pd.date_range('2026-01-01',periods=4*96,freq='15min')
    return pd.DataFrame({'participant_id':pid,'timestamp':timestamps,
        'current_glucose':100+np.arange(len(timestamps))*.02,
        'meal_event_at_t':0,'target_glucose_30min':-9999.,'prediction':np.nan})


def data(frame,ids=('A',)):
    return SimpleNamespace(dataset='shanghai',frame=frame,development_ids=frozenset(ids),locked_ids=frozenset({'TEST'}),
        assignments=pd.DataFrame({'participant_id':list(ids),'validation_fold':list(range(1,len(ids)+1))}))


class ParticipantSummaryChecks(unittest.TestCase):
    def test_no_change_crosses_gap_or_invalid_measurement(self):
        frame=pd.DataFrame({'timestamp':pd.to_datetime(['2026-01-01 00:00','2026-01-01 00:15','2026-01-01 02:00','2026-01-01 02:15']),
            'current_glucose':[100.,102.,300.,304.]})
        features,audit,_,_=glucose_profile(frame,15)
        self.assertEqual(audit['valid_15min_pairs'],2)
        self.assertEqual(features['mean_absolute_change_15min_mg_dl'],3.)
        frame.loc[2,'current_glucose']=np.nan
        _,audit,_,_=glucose_profile(frame,15)
        self.assertEqual(audit['valid_15min_pairs'],1)

    def test_one_minute_change_requires_all_intervening_observations(self):
        times=pd.date_range('2026-01-01',periods=31,freq='min')
        frame=pd.DataFrame({'timestamp':times,'current_glucose':np.arange(31.)+100})
        _,audit,_,_=glucose_profile(frame,1)
        self.assertEqual(audit['valid_15min_pairs'],16)
        frame=frame.drop(index=10)
        _,audit,_,_=glucose_profile(frame,1)
        self.assertEqual(audit['valid_15min_pairs'],5)

    def test_sorting_and_forbidden_columns_do_not_affect_profiles(self):
        frame=synthetic_frame()
        result,_,audit,_=construct(data(frame))
        changed=frame.sample(frac=1,random_state=42).copy()
        changed['target_glucose_30min']=np.inf; changed['prediction']=1e12
        again,_,_,_=construct(data(changed))
        pd.testing.assert_frame_equal(result,again)
        self.assertEqual(result.columns.tolist(),['participant_id']+PRIMARY)
        self.assertTrue(audit.eligible.all())

    def test_locked_participant_rejected(self):
        frame=pd.concat([synthetic_frame(),synthetic_frame('TEST')],ignore_index=True)
        with self.assertRaisesRegex(ValueError,'Non-development'):
            construct(data(frame))

    def test_duplicate_and_short_coverage_explicitly_excluded(self):
        frame=synthetic_frame()
        _,_,reasons,_=glucose_profile(pd.concat([frame,frame.iloc[[0]]]),15)
        self.assertIn('duplicate_timestamp',reasons)
        short=frame.iloc[:10]
        _,audit,reasons,_=glucose_profile(short,15)
        self.assertIn('insufficient_observed_slot_hours',reasons)
        self.assertIn('insufficient_paired_day_night_dates',reasons)
        self.assertEqual(audit['observed_slot_hours'],2.5)

    def test_meal_response_requires_real_complete_window(self):
        frame=synthetic_frame()
        frame.loc[range(8,350,48),'meal_event_at_t']=1
        _,_,_,work=glucose_profile(frame,15)
        meals=meal_responses(frame,15,work)
        self.assertGreaterEqual(meals['valid_events'],5)
        self.assertTrue(np.isfinite(meals['meal_mean_increment_0_120_mg_dl']))
        broken=frame.loc[~frame.index.isin(range(10,352,48))]
        _,_,_,work=glucose_profile(broken,15)
        meals=meal_responses(broken,15,work)
        self.assertEqual(meals['valid_events'],0)
        self.assertTrue(np.isnan(meals['meal_mean_increment_0_120_mg_dl']))

    def test_primary_matrix_rejects_extra_target_or_identifier_predictors(self):
        primary,_,_,_=construct(data(synthetic_frame()))
        matrix=primary_matrix(primary,PRIMARY)
        self.assertNotIn('participant_id',matrix.columns)
        primary['target_glucose_30min']=100
        with self.assertRaisesRegex(ValueError,'Unexpected columns'):
            primary_matrix(primary,PRIMARY)

    def test_redundant_dynamics_removed_before_clustering(self):
        rng=np.random.default_rng(42); table=pd.DataFrame(rng.normal(size=(100,4)),columns=PRIMARY)
        table[PRIMARY[2]]=table[PRIMARY[1]]*2
        active,dropped=select_primary_columns(table)
        self.assertNotIn(PRIMARY[2],active)
        self.assertIn(PRIMARY[1],active)
        self.assertEqual(dropped[0]['correlated_with'],[PRIMARY[1]])


if __name__=='__main__': unittest.main()
