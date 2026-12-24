# Experiments and interpretation

[Original records E01–E20](evidence/README.md) · [Implementation matrix](ARCHITECTURE_TRACEABILITY.md)

## Historical fire presence · 1 km · 24 hours

The [V3 preprocessing configuration](../backend/historical_ml_v8/config/preprocessing_config.json) records train-only fitting and screening bounds. The [exported architectures](../backend/historical_ml_v8/fireline/architectures.py) contain V5 U-Net and V7 residual U-Net. V8 averages their predictions with weights 0.65 and 0.35 on 19-channel, 64 × 64 inputs. The [selection report](../backend/historical_ml_v8/config/optimization_summary.json) records validation AP as the ensemble selection criterion. Independent V3–V7 scores, V4 and V6 implementations and original Kaggle or Jupyter notebooks could not be established from the submission. No claim about why those versions were replaced is supported.

E01 records 1,689 test patches, 6,727,699 valid pixels and 84,331 positives. At the balanced raw threshold 0.40262, accuracy was 98.03%, precision 32.96%, recall 55.01%, F1 0.4122 and IoU 0.2596. Predicting all negatives would score about 98.75% accuracy while missing every positive. Use precision and recall to assess that trade-off.

E02 used five patch-grouped folds on 1,870 valid validation patches. Isotonic mapping reduced cross-validation Brier loss from 0.01491 to 0.01091. E03 subsequently verified the fitted calibrator on test data.

| Test score | Raw | Calibrated |
|---|---:|---:|
| Brier loss | 0.01462 | 0.00951 |
| Expected calibration error | 0.01305 | 0.00223 |
| ROC AUC | 0.94529 | 0.94527 |
| Average precision | 0.37289 | 0.36782 |

Probability error improved while AP fell slightly. E04 reports 1.344 seconds for 64 patches on four CPU threads with zero classification mismatches against GPU results. This timing excludes the dashboard.

## Organizer transitions · 100 m grid · 10 minutes

E05 records 12,120 input rows and 12,000 distinct transitions. Seed 42 separates scenarios into 84/18/18 groups with 8,458/1,742/1,800 train/validation/test rows. The target is ignition in the next step conditional on a source. Inputs are fuel density, moisture, slope, wind toward the target and distance.

E06 validation AP ranked median-imputed, standardized logistic regression (500 iteration cap, 0.5619) above random forest (150 trees, depth 8, 0.5468), histogram boosting (150 iterations, depth 5, 0.5222) and constant scores (0.1935). Logistic fitting took 0.018 s and validation inference 2.78 ms. The always-negative baseline achieved 80.65% validation accuracy and zero recall.

| Held-out transition metric | Logistic E06–07 | Adaptive E08 |
|---|---:|---:|
| Accuracy | 0.8167 | Unreported |
| Precision | 0.5358 | Unreported |
| Recall | 0.6427 | Unreported |
| F1 at 0.30 | 0.5844 | 0.5818 |
| ROC AUC | 0.8455 | 0.8319 |
| AP | 0.6155 | 0.5751 |
| Brier | 0.11349 | 0.11842 |

Adaptive training retains each complete training row and adds two independently masked copies with 35% masking per feature, keeping at least one feature. Histogram boosting uses 150 iterations and depth 6. Training took 0.51 s. E09 evaluates 31 nonempty validation subsets. Complete-input validation AP was 0.5142. The adaptive model accommodates missing inputs at a cost in full-input AP. Random masking may poorly represent station outages.

## Synthetic labels and forecast rollouts

E10 reports 19,936 ignition and 97,910 spread rows. E11 records ignition validation accuracy 0.9294, F1 0.0537, ROC AUC 0.779 and Brier 0.0606. Synthetic propagation validation accuracy was 0.9389 with F1 0.0049, AUC 0.6788 and Brier 0.0557. These weak F1 results preclude treating either score as a reliable alarm. The exact training lineage connecting the exported estimators to E10 is unverified.

The separate operational rollout study E12–13 selected physics-only noisy-OR with mean AP 0.0512 at 30 minutes and 0.0962 at 60 minutes, F1 0.0896 and 0.1555, and mean latency 195.6 ms. A cell forecast after multiple steps differs from a single transition. Keep oracle rows separate from operational estimates.

## Suppression evidence

E14 reports 30 runs per policy. Mean final affected hectares were 2,158.73 for nearest, 2,267.83 without dispatch, 2,271 for priority and 2,284.30 for optimized. Joint optimization did not win that comparison.

E15–18 cover a different CAL01 protocol at checkpoint 30. At 60 minutes across seeds 42–44, nearest averaged 1,479.67 ha against 1,569 without dispatch, a 5.69% reduction. E16 is a single 360-minute run per strategy. At 720 minutes for seed 42, Frontline affected 3,252 ha against 3,488 without dispatch and 3,406 for nearest. Frontline travelled 36.03 km versus 40.22 for nearest. Both used 46 capacity units. Active fire ended at 470, 450 and 480 minutes for Frontline, no dispatch and nearest respectively. Natural burnout can shorten time to zero. One long seed cannot establish superiority. E19–20 demonstrate interface behaviour only.
