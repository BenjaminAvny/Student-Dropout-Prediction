# Student Dropout Risk Prediction

A graduate data science project comparing classification models for academic outcomes and investigating factors associated with student dropout. The analysis emphasizes dropout recall, reproducible preprocessing, and model interpretation rather than accuracy alone.

## Project overview

The notebook first compares three-class models (Dropout, Enrolled, Graduate), then focuses on binary classification of Dropout versus Graduate. The binary analysis excludes currently enrolled students; its results do not automatically generalize to them.

## Dataset

The repository's semicolon-delimited `data.csv` has a schema consistent with the UCI **Predict Students' Dropout and Academic Success** dataset (4,424 records and 36 predictors in the published source). Confirm the local file's provenance against the source before redistribution.

- Source: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
- Citation: Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict Students' Dropout and Academic Success* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89
- Published dataset license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This applies to the source dataset, not automatically to project code. Confirm any modifications and attribution before publishing.

## Methodology

1. Separate categorical and numerical features. Use median imputation and standard scaling for numerical variables; most-frequent imputation and one-hot encoding for categorical variables.
2. Compare logistic regression, decision tree, random forest and linear SVM using scikit-learn pipelines.
3. Establish a multiclass baseline with stratified five-fold cross-validation on the training partition.
4. Create a binary dropout-versus-graduate dataset and use a stratified 80/20 split (random seed 42).
5. Tune hyperparameters with five-fold GridSearchCV, optimizing dropout recall.
6. Assess accuracy, dropout recall and precision, macro F1, weighted F1 and ROC-AUC where applicable; inspect confusion matrices and ROC curves.
7. Interpret predictions using permutation importance and logistic regression coefficients/odds ratios, and profile false positives and false negatives.
8. Compare model-development procedures with nested cross-validation (five outer folds, three inner folds).

## Results (original reproduced run)

The local CSV contained 4,424 records, 36 predictors, and no pandas-detected missing values. Outcomes: 2,209 graduates, 1,421 dropouts, 794 enrolled. Binary analysis used 3,630 records.

| Model | Nested CV accuracy | Dropout recall | Precision | ROC-AUC |
|---|---:|---:|---:|---:|
| Linear SVM | 90.47% | 86.21% | 89.13% | 0.9516 |
| Random Forest | 90.22% | 85.29% | 89.38% | 0.9501 |
| Decision Tree | 84.85% | 84.80% | 78.30% | 0.9078 |
| Logistic Regression | 91.16% | 84.52% | 92.27% | 0.9525 |

![Nested CV recall](results/nested_cv_recall.png)

Linear SVM had the highest observed mean recall; logistic regression had the highest accuracy, precision and ROC-AUC. These are per-family nested CV estimates, not an independently validated estimate of a winner selected from the table. On the original exploratory holdout, SVM identified 266 of 284 dropouts (93.66% recall), with 42 false positives and 18 false negatives. Training-only CV also favored SVM (85.40% recall). Second-semester units approved was the most influential feature in the original permutation analysis (17.78 percentage-point decrease in recall when permuted).

See [historical aggregate results](results/README.md). The original notebook is preserved. The separate `student_dropout_portfolio.ipynb` uses training CV for baseline comparisons and selects the tuned family using training CV recall before evaluating that model on the historical holdout. This revision has been syntax-checked but not rerun; the table above comes from the original run.

## Reproduce the analysis

From the repository root, using Python 3.11 or 3.12:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m jupyter notebook student_dropout_portfolio.ipynb
```

Run all cells in order, keeping `data.csv` next to the notebook. Grid searches and nested validation are computationally intensive. For a noninteractive run that preserves the original notebook:

```bash
python -m jupyter nbconvert --to notebook --execute student_dropout_portfolio.ipynb --output executed_student_dropout.ipynb --ExecutePreprocessor.timeout=-1
```

The notebook creates `student_model_outputs/` in the repository root. Generated outputs and the executed copy are ignored by default; review them before sharing. Dependency ranges are proposed compatibility ranges, not an environment lock from the original experiment.

## Limitations and responsible use

- The original notebook selected its displayed tuned model by test-set recall. The revision selects by training CV, but the historical holdout has already been examined and is not a new independent test. External validation or a new untouched test set is needed.
- First- and second-semester academic features are present. This is not an enrollment-time risk model; define a prediction cutoff and restrict features accordingly before claiming early detection.
- Recall is important for identifying students who may need support, but precision and false-positive costs also matter. No operational threshold or intervention policy has been validated.
- Feature associations and odds ratios are not causal effects. One-hot encoding and regularization affect coefficient interpretation.
- Demographic and socioeconomic variables raise fairness concerns; subgroup evaluation, privacy review and external validation would be required before practical use. This is an educational research prototype, not a system for making decisions about individual students.

## Repository structure

```text
.
├── Final_Draft_Project.ipynb   # Original analysis
├── student_dropout_portfolio.ipynb # Revised analysis
├── results/                    # Historical aggregate results
├── data.csv                    # Dataset used by notebook
├── README.md
├── requirements.txt
├── .gitignore
└── student_model_outputs/     # Generated locally
```

## Author

Benjamin Avny — graduate coursework, UC Irvine. Credit any collaborators according to their actual contributions and course publication policies.
