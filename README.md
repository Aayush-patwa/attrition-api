# Employee Attrition Prediction

## Problem
Predict which employees are likely to leave the organisation 
before they actually do — using the IBM HR Analytics dataset 
(1,470 employees, 35 features).

## Why it matters
Missing an at-risk employee costs 6–9 months of their salary 
in hiring and onboarding. Early identification allows HR to intervene.

## Dataset
IBM HR Analytics — Employee Attrition (Kaggle)
1,470 rows · 35 original features · Binary target (Attrition: Yes/No)
Class distribution: 84% stayed / 16% left

## Pipeline
1. Data understanding — null checks, class balance, unique value analysis
2. Feature engineering — dropped 8 uninformative columns using 
   zero-variance detection and group-mean signal testing
3. Encoding — ordinal, binary, and one-hot based on feature type logic
4. Train/test split — stratified 80/20 to preserve class ratio
5. Scaling — StandardScaler fitted on train only
6. SMOTE — applied to training set only to handle class imbalance
7. Model comparison — Logistic Regression, Random Forest, SVM
8. Evaluation — confusion matrix, F1, ROC-AUC, PR curve

## Results

| Model                     | Class 1 Recall | Class 1 F1 | ROC-AUC | False Negatives |
|---------------------------|---------------|------------|---------|-----------------|
| Baseline LR               | 0.32          | 0.43       | 0.815   | 32              |
| LR + SMOTE                | 0.38          | 0.43       | 0.792   | 29              |
| RF + SMOTE                | 0.15          | 0.23       | 0.731   | 40              |
| RF + SMOTE + Threshold 0.3| 0.53          | 0.42       | 0.731   | 22              |
| **SVM RBF (Final)**       | **0.55**      | **0.50**   | **0.797**| **21**         |

## Tech Stack
Python · pandas · scikit-learn · imbalanced-learn · matplotlib

## Key Learnings
- Accuracy is misleading on imbalanced data — confusion matrix is the honest truth
- SMOTE helps linear models but causes overfitting in powerful tree ensembles
- Threshold selection is a business decision, not a mathematical one
- Feature quality beats model complexity — signal testing prevented dropping important features