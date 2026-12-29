# Employee_Attrition_Prediction_Using_Ensemble_Techniques_TMP
Employee attrition prediction on 1,470 HR records using Gradient Boosting, Random Forest, XGBoost and AdaBoost. Covers EDA, class imbalance handling, tuning, SHAP and feature importance, probability calibration and risk scoring. Tuned AdaBoost gives the best ROC-AUC (0.850), with overtime a key driver of attrition. Built with Python.
# Employee Attrition Analysis and Prediction

A binary classification project that predicts which employees are likely to leave an organization. It is implemented with four ensemble methods: Gradient Boosting, Random Forest, XGBoost and AdaBoost.

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Dataset](#dataset)
3. [Tech Stack](#tech-stack)
4. [Repository Contents](#repository-contents)
5. [Exploratory Data Analysis](#exploratory-data-analysis)
6. [Data Preprocessing](#data-preprocessing)
7. [Modeling](#modeling)
8. [Model Comparison](#model-comparison)
9. [AdaBoost In-depth Analysis](#adaboost-in-depth-analysis)
10. [Drivers of Attrition](#drivers-of-attrition)
11. [Key Insights and Outcome](#key-insights-and-outcome)
12. [Recommendations for HR](#recommendations-for-hr)
13. [Limitations and Future Work](#limitations-and-future-work)

## Problem Statement

The goal is to identify at-risk employees before they resign, so that management can take proactive retention measures. The target variable is `Attrition`: Yes means the employee left and No means the employee stayed.

## Dataset

The data is in `HR_Employee_Attrition.csv`, the IBM HR dataset, which is synthetic. It has 1,470 records, 35 columns and no missing values.

| Group | Examples |
| --- | --- |
| Personal | Age, Gender, MaritalStatus, DistanceFromHome, Education |
| Job | Department, JobRole, JobLevel, BusinessTravel, OverTime |
| Pay | MonthlyIncome, PercentSalaryHike, StockOptionLevel |
| Satisfaction | JobSatisfaction, EnvironmentSatisfaction, WorkLifeBalance |
| Tenure | TotalWorkingYears, YearsAtCompany, YearsWithCurrManager |

The classes are imbalanced: 1,233 employees stayed and 237 left (16%).

## Tech Stack

- Language: Python
- Data analysis: pandas, NumPy
- Visualization: Matplotlib, Seaborn, Plotly
- Modeling and evaluation: scikit-learn, XGBoost
- Class imbalance: imbalanced-learn (SMOTE)
- Explainability: SHAP, permutation importance

## Repository Contents

| Notebook | Contents |
| --- | --- |
| Gradient Boosting | Baseline model, randomized search, feature importance and SHAP |
| Random Forest | SMOTE, baseline model, randomized search, feature importance and SHAP |
| XGBoost | SMOTE, baseline model, randomized search and SHAP |
| AdaBoost | SMOTE, tuning, calibration, threshold selection, business analysis and risk scoring |

## Exploratory Data Analysis

Employees who left tend to be younger, live further from work, earn less and have spent less time with their current manager. Hourly rate and percentage salary hike show little difference. Job level and monthly income are very strongly correlated (0.95).

Attrition rate by group:

| Group | Higher attrition | Lower attrition |
| --- | --- | --- |
| Overtime | Yes: 30.5% | No: 10.4% |
| Business travel | Frequent: 24.9% | None: 8.0% |
| Marital status | Single: 25.5% | Divorced: 10.1% |
| Job role | Sales Representative: 39.8% | Research Director: 2.5% |
| Stock option level | Level 0: 24.4% | Level 2: 7.6% |

## Data Preprocessing

1. The target is mapped to 1 (Yes) and 0 (No).
2. The data is split 75:25 into training (1,102) and test (368) sets, stratified on the target with `random_state=0`.
3. Categorical features are one-hot encoded, fitted on the training data only. Numerical features are passed through unchanged.
4. SMOTE balances the training data in the Random Forest, XGBoost and AdaBoost notebooks. Gradient Boosting uses the original training data.

## Modeling

| Method | How it works | Tuning |
| --- | --- | --- |
| Gradient Boosting | Builds trees in sequence, each correcting earlier errors | Randomized search |
| Random Forest | Averages many independent trees | Randomized search (20 combinations) |
| XGBoost | Regularized gradient boosting | Randomized search (50 combinations) |
| AdaBoost | Gives more weight to wrongly classified cases in each round | Rounds, learning rate and tree depth |

All searches use ROC-AUC with cross-validation.

Best settings found:

| Model | Settings |
| --- | --- |
| Gradient Boosting | 100 trees, depth 3, learning rate 0.1, subsample 0.8, minimum leaf samples 2 |
| Random Forest | 300 trees, entropy, no depth limit, log2 features, minimum split samples 5, balanced class weight |
| XGBoost | 500 trees, depth 5, learning rate 0.05, column sample 0.6, gamma 0.1, minimum child weight 7 |
| AdaBoost | 401 stumps, learning rate 0.5 |

## Model Comparison

Results on the test set at the default threshold of 0.5. Precision, recall and F1 refer to employees who left.

| Model | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- |
| Gradient Boosting (baseline) | 0.73 | 0.27 | 0.40 | 0.813 |
| Gradient Boosting (tuned) | 0.81 | 0.29 | 0.42 | 0.808 |
| Random Forest (baseline) | 0.81 | 0.22 | 0.35 | 0.790 |
| Random Forest (tuned) | 0.76 | 0.22 | 0.34 | 0.797 |
| XGBoost (baseline) | 0.74 | 0.34 | 0.47 | 0.777 |
| AdaBoost (baseline) | 0.62 | 0.42 | 0.51 | 0.836 |
| AdaBoost (tuned) | 0.74 | 0.47 | 0.58 | 0.850 |
| Logistic Regression (reference) | 0.39 | 0.70 | 0.50 | 0.814 |

The tuned XGBoost model has no saved evaluation output and is therefore not listed.

AdaBoost gives the highest ROC-AUC, recall on the default threshold among the ensemble models, and F1.

## AdaBoost In-depth Analysis

### Why boosting

| Model | ROC-AUC |
| --- | --- |
| Single decision stump | 0.638 |
| Single tree of depth 3 | 0.661 |
| Tuned AdaBoost | 0.850 |

The gain from tuning is small. Across six different train-test splits, the baseline and tuned settings averaged almost the same ROC-AUC (about 0.82).

### Probability calibration

AdaBoost's raw scores lie between 0.32 and 0.58. Platt calibration spreads them from 0.00 to 0.86 and lowers the Brier score from 0.203 to 0.096.

### Decision threshold

A threshold of 0.24 is chosen by cross-validation on the training data.

| Setting | Precision | Recall | F1 | Leavers caught | False alarms |
| --- | --- | --- | --- | --- | --- |
| Baseline (0.50) | 0.62 | 0.42 | 0.51 | 25 of 59 | 15 |
| Final calibrated model (0.24) | 0.49 | 0.59 | 0.54 | 35 of 59 | 36 |

### Business value

| Share of employees, highest risk first | Share of leavers captured |
| --- | --- |
| Top 10% | 47.5% |
| Top 30% | 72.9% |
| Top 40% | 83.1% |

### Risk scoring and what-if analysis

A scoring function returns each employee's probability of leaving and a risk level. For a single 31-year-old Sales Executive who works overtime and travels frequently, the risk is 70.1%.

| Change | Approximate risk |
| --- | --- |
| No overtime | 41% |
| Less business travel | 56% |
| Stock options | 59% |
| All three combined | 19% |

All 10 highest-risk employees in the test set actually left.

## Drivers of Attrition

| Model | Main drivers |
| --- | --- |
| Gradient Boosting | Stock option level, overtime, monthly income |
| Random Forest | Overtime, being single, stock option level |
| XGBoost | Overtime, stock option level, monthly income, business travel |
| AdaBoost (permutation importance) | Overtime, environment satisfaction, business travel, job role, monthly income |

## Key Insights and Outcome

Outcome: a calibrated model that ranks employees by risk, flags those above a chosen threshold and tests possible retention actions.

Insights:

- Overtime is a consistent driver of attrition across all four methods.
- Accuracy is misleading here, because predicting that everyone stays is already about 84% accurate.
- Balancing the data alone does not solve low recall; the choice of decision threshold also matters.
- Built-in importance can mislead. For AdaBoost it ranks overtime 10th, while permutation importance ranks it first.

## Recommendations for HR

1. Review overtime and workload policies first, especially in Sales and laboratory roles.
2. Reduce unnecessary business travel and offer stock options to junior employees.
3. Use the calibrated risk list to prioritize stay interviews.

## Limitations and Future Work

Limitations:

- The test set has only 59 leavers, so results can change with a different split.
- The dataset is synthetic, so real results may differ.
- Importance and what-if results show association, not cause.
- Age, gender and marital status are sensitive. The model should support retention only, never punishment or hiring decisions.

Future work:

- Compare all four methods with repeated cross-validation.
- Apply calibration and threshold selection to the other models.
- Build a small web application for risk scoring.
