# Comparing the gait baseline with Lockhart et al. (2021)

**Date:** 2025-11-10
**Paper:** "Prediction of fall risk among community-dwelling older adults using a wearable system"
**Reference:** Scientific Reports 11, 20976 (2021). https://doi.org/10.1038/s41598-021-00458-5

---

## Executive Summary

The [saved baseline run](../baseline_comparison_output.log) predicted non-faller for all 43 test participants. This reproduces the majority baseline of 34/43 correct with no detections. The published study used a different holdout. The discrepancy cannot identify an error in the original study.


---

## Historical baseline design

Based on their paper's methodology section, we implemented:

### Local configuration

**PCA Feature Engineering:**
- Unsupervised feature selection (1000-iteration stability testing)
- Separate PCA for linear and nonlinear features
- 99% variance threshold
- The saved run used four linear and 24 nonlinear components. Its 23/38 feature grouping placed the three harmonic ratios in the linear group. The revised code uses the documented 20/41 grouping. Results below predate that change.

**Random Forest Configuration:**
- n_estimators: 365 trees
- max_features: 1 (only 1 feature per split)
- oob_score: True
- 10 runs with different random seeds

**Evaluation:**
- Training set: 127 participants (our split: 128)
- Test set: 44 participants (our split: 43)
- The published test group had nine fallers among 44 participants. The script randomly repartitioned the pooled cohort. The exploratory notebook instead used the last 44 rows, only five of whom were fallers.
- The 365-tree baseline displays the standard deviation over ten seeds on one split. Other rows display bootstrap standard errors conditional on predictions. Neither measures uncertainty across new cohorts.
- The raw and PCA models differ in tuning and inputs. Comparing their AUCs does not isolate the effect of PCA. OOB is accuracy and cannot be subtracted from AUC.

## Appendix: Full Results Table

### Baseline vs. Extensions

| Model | Features | Accuracy | Sensitivity | Specificity | AUC-ROC | OOB |
|-------|----------|----------|-------------|-------------|---------|-----|
| **Local baseline** | 4L + 24NL PCs | 79.1 ± 0.0% | 0.0 ± 0.0% | 100.0 ± 0.0% | 0.378 ± 0.028 | 0.805 |
| **PCA RF Tuned** | Same PCA | 79.3 ± 6.2% | 0.0 ± 0.0% | 100.0 ± 0.0% | 0.404 ± 0.114 | 0.805 |
| **RF Raw Tuned** | 61 raw | 70.0 ± 7.3% | 22.1 ± 14.5% | 82.4 ± 6.5% | **0.607 ± 0.104** | 0.773 |
| **GradientBoosting Raw** | 61 raw | 69.8 ± 7.4% | **33.2 ± 16.4%** | 79.4 ± 7.1% | 0.589 ± 0.116 | N/A |
| **XGBoost Raw** | 61 raw | 65.2 ± 7.3% | 0.0 ± 0.0% | 82.2 ± 6.5% | 0.559 ± 0.091 | N/A |
| **PCA RF SMOTE** | PCA + balanced | 62.7 ± 7.4% | 0.0 ± 0.0% | 79.0 ± 6.9% | 0.393 ± 0.093 | 0.942 |
