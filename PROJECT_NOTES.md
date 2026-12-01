# Implementation notes and viva guidance

## End-to-end flow
CSV input -> duplicate removal -> target conversion -> stratified split -> preprocessing pipeline -> model training -> held-out evaluation -> model comparison -> patient prediction -> SQLite history/PDF report.

## Why these algorithms?
- Logistic Regression: interpretable linear baseline.
- KNN: predicts from nearby training examples.
- Decision Tree: rule-based non-linear model.
- Random Forest / Extra Trees: ensembles of decision trees.
- SVM: separates classes using a decision boundary.
- Naive Bayes: probabilistic baseline.
- Gradient Boosting, XGBoost, LightGBM: boosted tree ensembles.
- 1D CNN: learns local patterns over the ordered transformed feature vector; for tabular data, it is an experimental comparison and is not automatically superior.

## Evaluation
Accuracy alone can hide poor minority-class performance. Report accuracy, precision, recall, F1-score, specificity (true-negative rate) and ROC-AUC, and discuss class balance. Keep the test set separate from model selection; for a formal study, use nested or separate validation and external validation.

## Required dataset confirmation
The supplied mini-project document names a "Heart detection Quantum Dataset" and lists a `QuantumPatternFeature`, but gives no actual file, schema, feature formula or label definition. Obtain the exact dataset and data dictionary from the team/guide before finalizing experimental results.


## Professional UI update
- Midnight Navy + Teal visual theme.
- Dataset quality summary (row count, columns, missing cells, duplicate rows).
- Native Streamlit model charts, ROC curves and confusion matrix.
- Model comparison CSV and prediction history CSV exports.
- Refined PDF report layout and clearer educational-use disclaimer.
