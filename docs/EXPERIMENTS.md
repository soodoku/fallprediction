# Machine Learning Models for Fall Prediction

This repository contains comprehensive implementations of multiple machine learning models for fall risk prediction using gait analysis data, including Random Forest experiments based on research methodology and comparative analysis of various ML algorithms.

## Overview

The experiments compare the following configurations:
1. **Experiment I**: Base Random Forest models with separate linear and nonlinear gait variables
2. **Experiment II**: Feature engineering using variance selection and Principal Component Analysis (PCA)
3. **Experiment III**: Combined model with optimal feature selection via elbow point analysis

## Dataset

- **Total participants**: 171 (127 training, 44 testing)
- **Features**: 58 gait parameters + anthropometry
  - **Linear variables (20)**: Mean timing values, velocity measures, RMS accelerations, anthropometry
  - **Nonlinear variables (41)**: Variability measures (CV, SD), Multiscale Entropy, Recurrence Quantification Analysis, Harmony/Regularity indices
- **Target**: Binary classification (Faller vs Non-Faller)
- **Class distribution**:
  - Training: 29 Fallers, 98 Non-Fallers
  - Testing: 5 Fallers, 39 Non-Fallers

## Implementation Details

### Experiment I: Base Random Forest Model

**Configuration:**
- 365 trees
- 1 feature at each split
- 10 runs with different random seeds to measure variation across seeds

**Results:**

| Variable Type | Accuracy | Sensitivity | Specificity |
|--------------|----------|-------------|-------------|
| Linear (20 vars) | 88.6 ± 0.0% | 0.0 ± 0.0% | 100.0 ± 0.0% |
| Nonlinear (41 vars) | 84.5 ± 1.0% | 2.0 ± 6.3% | 95.1 ± 0.8% |

### Experiment II: Feature Engineering with PCA

**Steps:**
1. Unsupervised feature selection via variance threshold
2. PCA transformation (99% variance explained)
3. RF training on principal components

**PCA Results:**
- Linear variables: 20 → 10 PCs (99.42% variance explained)
- Nonlinear variables: 41 → 26 PCs (99.03% variance explained)

**Results:**

| Feature Set | Accuracy | Sensitivity | Specificity |
|-------------|----------|-------------|-------------|
| 10 Linear PCs | 89.3 ± 1.1% | 6.0 ± 9.7% | 100.0 ± 0.0% |
| 26 Nonlinear PCs | 87.0 ± 1.1% | 0.0 ± 0.0% | 98.2 ± 1.2% |

### Experiment III: Combined Model with Elbow Point Analysis

**Methodology:**
- Start with 26 nonlinear PCs (base)
- Gradually add linear PCs (0 to 10)
- Evaluate using Out-of-Bag (OOB) score and AUC
- Identify elbow point for optimal feature combination

**Elbow Point Results:**
- **Optimal configuration**: 26 nonlinear PCs + 4 linear PCs = 30 total PCs
- **Performance**:
  - Accuracy: 87.7 ± 1.2%
  - Sensitivity: 0.0 ± 0.0%
  - Specificity: 99.0 ± 1.3%
  - OOB Score: 76.4%
  - AUC: 0.656

## Comprehensive ML Models Comparison

In addition to the Random Forest experiments, we've implemented a comprehensive comparison of multiple machine learning algorithms:

### Models Implemented (`ml_models_comparison.ipynb`)

1. **Neural Network (Multi-layer Perceptron)**
   - Hyperparameter search: hidden layers, activation functions, learning rates, L2 regularization
   - GridSearchCV with 5-fold cross-validation

2. **Support Vector Machine (SVM)**
   - Kernel types: RBF, linear, polynomial
   - Hyperparameter search: C, gamma parameters
   - GridSearchCV with 5-fold cross-validation

3. **Random Forest**
   - Hyperparameter search: n_estimators, max_features, max_depth, min_samples_split
   - **Out-of-Bag (OOB) error estimation**
   - RandomizedSearchCV (50 iterations)

4. **Gradient Boosting**
   - Hyperparameter search: n_estimators, learning_rate, max_depth, subsample
   - OOB improvement tracking
   - RandomizedSearchCV (40 iterations)

5. **XGBoost**
   - Hyperparameter search: max_depth, learning_rate, n_estimators, subsample, colsample_bytree, gamma
   - RandomizedSearchCV (50 iterations)

6. **Logistic Regression**
   - Hyperparameter search: C, penalty (L1/L2), solver
   - GridSearchCV with 5-fold cross-validation

### Key Features

- **Stratified 75/25 Train-Test Split**: Maintains class balance across splits
- **Hyperparameter Optimization**:
  - GridSearchCV for exhaustive search (smaller grids)
  - RandomizedSearchCV for efficient search (larger grids)
  - 5-fold cross-validation for all models
- **OOB Error Estimation**: Used for Random Forest and Gradient Boosting where applicable
- **Comprehensive Metrics**: Accuracy, Sensitivity, Specificity, Precision, F1 Score, AUC-ROC
- **Visualization**: ROC curves, performance comparisons, metric breakdowns

### Generated Outputs

From `ml_models_comparison.ipynb`:
- `ml_models_comparison.csv` - Comprehensive comparison table
- `hyperparameter_summary.csv` - Best parameters for each model
- `ml_models_comprehensive_comparison.png` - Multi-panel performance visualization
- `roc_curves_all_models.png` - ROC curves for all models

## Files and Outputs

### Main Files
- `random_forest_experiments.ipynb` - Three Random Forest experiments (original methodology)
- `ml_models_comparison.ipynb` - **Comprehensive ML models comparison with hyperparameter tuning**
- `data/processed/combined_output.csv` - Input dataset (171 participants, 63 columns)

### Generated Outputs

From `random_forest_experiments.ipynb`:
- `experiments_summary.csv` - Summary table of all RF experiment results
- `experiment_III_elbow_plot.png` - Elbow curves (OOB score and AUC vs. number of linear PCs)
- `experiments_comparison.png` - Bar chart comparing all RF experiments
- `roc_curve_best_model.png` - ROC curve for the best RF model (Experiment III)

From `ml_models_comparison.ipynb`:
- `ml_models_comparison.csv` - Comprehensive comparison of all 6 models
- `hyperparameter_summary.csv` - Best hyperparameters and CV scores for each model
- `ml_models_comprehensive_comparison.png` - 4-panel visualization (accuracy, sens/spec, AUC, overall)
- `roc_curves_all_models.png` - ROC curves overlay for all models

## How to Run

### Prerequisites
```bash
# For Random Forest experiments
pip install pandas numpy matplotlib seaborn scikit-learn jupyter

# For comprehensive ML models comparison (additional requirements)
pip install xgboost
```

### Execute the Notebooks

**Random Forest Experiments:**
```bash
cd notebooks
jupyter notebook random_forest_experiments.ipynb
```

**Comprehensive ML Models Comparison:**
```bash
cd notebooks
jupyter notebook ml_models_comparison.ipynb
```

Or convert to Python script and run:
```bash
jupyter nbconvert --to script ml_models_comparison.ipynb
python ml_models_comparison.py
```

## Key Implementation Features

1. **Data Preprocessing**
   - Missing value imputation using median strategy (1 missing age value)
   - Standardization of all features before modeling
   - Train-test split: First 127 rows for training, last 44 for testing. All 44 IDs in the supplied test file occur among the first 127. The positional split has five test fallers, the supplied file has nine. Always predicting non-faller gives 39/44 (88.64%) and 35/44 (79.55%), respectively. The main script uses a separate 128/43 random partition. The saved notebook results predate training-only imputation (training age median 77 instead of 76).

2. **Model Configuration**
   - Random Forest with 365 trees
   - Max features per split: 1 (sqrt-based feature sampling)
   - 10-run cross-validation for robust standard error estimation
   - OOB scoring enabled for internal validation

3. **Evaluation Metrics**
   - Accuracy: Overall correct predictions
   - Sensitivity (Recall): True Positive Rate
   - Specificity: True Negative Rate
   - AUC-ROC: Area Under the Receiver Operating Characteristic curve

## Notes on Results

### Class Imbalance Challenge
The test set has **severe class imbalance** (5 fallers vs 39 non-fallers, ~11% positive class), which explains:
- Very low sensitivity scores (model rarely predicts "Faller")
- Very high specificity scores (model frequently predicts "Non-Faller")
- High overall accuracy (driven by correct non-faller predictions)

This is a common challenge in fall prediction research where fall events are rare.

### Comparison to Paper Results
The paper reported:
- Experiment I Linear: 71.8 ± 7.0% accuracy, 53.3 ± 11.5% sensitivity
- Experiment I Nonlinear: 61.4 ± 3.2% accuracy, 86.7 ± 4.7% sensitivity
- Experiment III Best: 81.6 ± 0.7% accuracy, 86.7 ± 0.5% sensitivity

Our lower sensitivity may be due to:
1. Different train-test split strategy
2. Different data preprocessing approaches
3. More severe class imbalance in our test split
4. Different random seeds or model initialization

### Recommendations for Improvement
To achieve better sensitivity-specificity balance:
1. **Use class weights** in RandomForestClassifier (e.g., `class_weight='balanced'`)
2. **Apply SMOTE** or other oversampling techniques to training data
3. **Adjust decision threshold** from default 0.5 to favor recall
4. **Use stratified sampling** to ensure balanced class distribution in train-test split
5. **Employ ensemble methods** that combine multiple threshold-adjusted models

## Variable Definitions

### Linear Variables (20)
- **Timing means**: GCTime_mean, RSST_mean, LSST_mean, RSwT_mean, LSwT_mean, DST_mean, StepTime_mean
- **RMS accelerations**: RMS_AP, RMS_V, RMS_ML, RMSR_AP, RMSR_ML, RMSR_V
- **Velocity measures**: Velocity, Time2FirstQuartile_Velocity, Time2Median_Velocity, Time2ThirdQuartile_Velocity
- **Anthropometry**: Age, Height, Weight

### Nonlinear Variables (41)
- **Variability**: sdTotal and CV for timing parameters (14 variables)
- **Harmony/Regularity**: HR_AP, HR_ML, HR_V (3 variables)
- **Multiscale Entropy**: MSE area and slope for AP, ML, V, Residual (8 variables)
- **Recurrence Quantification**: RQA metrics (Rec, Det, Ent, MaxLine) for AP, ML, V, Residual (16 variables)

## Directory Structure
```
fallprediction/
├── data/
│   └── processed/combined_output.csv                    # Input dataset (171 participants)
├── scripts/
│   ├── random_forest_experiments.ipynb        # RF experiments I-III
│   ├── ml_models_comparison.ipynb             # Comprehensive ML comparison ⭐ NEW
│   ├── experiments_summary.csv                # RF experiment results
│   ├── ml_models_comparison.csv               # ML models comparison ⭐ NEW
│   ├── hyperparameter_summary.csv             # Best hyperparameters ⭐ NEW
│   ├── experiment_III_elbow_plot.png          # Elbow analysis (RF)
│   ├── experiments_comparison.png             # RF performance comparison
│   ├── roc_curve_best_model.png               # ROC curve (RF Exp III)
│   ├── ml_models_comprehensive_comparison.png # 4-panel comparison ⭐ NEW
│   └── roc_curves_all_models.png              # ROC curves (all models) ⭐ NEW
└── docs/EXPERIMENTS.md                      # This file
```

## Future Work

### Completed ✓
- ✓ Explore hyperparameter tuning (n_estimators, max_depth, min_samples_split)
- ✓ Compare with other algorithms (XGBoost, SVM, Neural Networks, Gradient Boosting, Logistic Regression)
- ✓ Cross-validation with stratified k-fold for more robust evaluation
- ✓ Stratified train-test split (75/25)
- ✓ OOB error estimation for ensemble methods

### Still To Do
1. **Implement class-balanced modeling approaches**
   - Class weights in classifiers
   - SMOTE or other oversampling techniques
   - Threshold adjustment for better sensitivity-specificity balance

2. **Feature importance analysis**
   - Identify most predictive gait parameters across all models
   - SHAP values for model interpretability
   - Permutation importance analysis

3. **Ensemble methods**
   - Stacking different models
   - Voting classifiers combining top performers
   - Model blending strategies

4. **Advanced validation**
   - Temporal validation if longitudinal data becomes available
   - External validation on independent cohorts
   - Nested cross-validation for unbiased performance estimates

5. **Clinical deployment**
   - Model calibration for reliable probability estimates
   - Decision threshold optimization based on clinical costs
   - Integration with clinical decision support systems

## Citation

If you use this code or methodology, please cite the original research paper that inspired these experiments.

## License

This implementation is provided for research and educational purposes.
