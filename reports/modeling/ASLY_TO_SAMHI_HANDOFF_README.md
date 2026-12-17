# Asly to Samhi Modeling Handover

## Project objective

Predict a participant's blood glucose level 30 minutes into the future.

Target:
- target_glucose_30min

Metadata excluded from model inputs:
- participant_id
- timestamp
- target_timestamp_30min
- target_glucose_30min

## Datasets

### ShanghaiT2DM
- 111,753 rows
- 100 participants
- 25 approved input features
- 80 development participants
- 20 untouched final-test participants

### CGMacros
- 678,070 rows
- 45 participants
- 39 approved input features
- 36 development participants
- 9 untouched final-test participants

The large ML-ready datasets are not duplicated in this ZIP.

## Validation protocol

- Participant-aware development/test splitting
- random_state = 42
- Five participant-aware development folds
- The same folds were used across models within each dataset
- Imputation, encoding and scaling were fitted inside training pipelines
- Final-test participants were not used during model selection
- Final-test evaluation has not been performed

## Shanghai mean validation results

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Ridge | 9.5422 | 13.4743 | 0.9218 |
| Gradient Boosting | 9.5799 | 13.6378 | 0.9202 |
| Random Forest | 9.5858 | 13.6332 | 0.9203 |
| SVR | 9.9238 | 14.0318 | 0.9159 |
| Persistence | 11.8885 | 17.5331 | 0.8658 |
| KNN | 12.3690 | 16.4831 | 0.8844 |

Best Shanghai validation model:
- Ridge
- alpha = 10.0

## CGMacros mean validation results

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Ridge | 8.2331 | 11.8964 | 0.9009 |
| Gradient Boosting | 8.7506 | 12.5795 | 0.8899 |
| Random Forest | 9.1893 | 13.5140 | 0.8728 |
| SVR | 9.3464 | 13.8579 | 0.8739 |
| Persistence | 10.5904 | 16.2744 | 0.8174 |
| KNN | 14.3868 | 19.4213 | 0.7374 |

Best CGMacros validation model:
- Ridge
- alpha = 0.1
- 22.26% lower MAE than persistence

## Important CGMacros SVR note

CGMacros RBF-SVR could not practically use all 534,235 development
rows on the available computer.

A deterministic participant-balanced protocol was used:
- Maximum 2,000 training rows per participant
- Full participant-separated validation folds
- C values tested: 1.0 and 10.0
- Selected C: 10.0
- epsilon: 5.0
- Final saved model used 71,841 balanced development rows

Therefore, interpret the CGMacros SVR comparison with this training-resource
difference clearly stated.

## Saved outputs

- Notebook containing the complete modeling workflow
- Approved feature lists
- Participant split files
- Development-fold assignment files
- Hyperparameter-search results
- Fold-level validation metrics
- Model-comparison tables
- Saved preprocessing/model pipelines
- Runtime pilot results
- SVR sampling protocol
- Environment versions
- Artifact checksums
- Modeling configuration

## Instructions for Samhi

1. Preserve the saved participant assignments.
2. Do not create a new random row split.
3. Do not include metadata or target columns in X.
4. Use the saved model pipelines.
5. Keep the final-test participants outside any additional tuning.
6. Perform the formal final-test evaluation only after the team confirms
   the final model-selection protocol.
7. Report MAE, RMSE and R2 separately for Shanghai and CGMacros.
8. Clearly label the CGMacros SVR balanced-sampling protocol.
9. Do not concatenate Shanghai and CGMacros without harmonizing feature
   definitions and units.
