# Employee Attrition Prediction & Power BI Dashboard

An end-to-end HR analytics mini-capstone covering data acquisition and exploration, missing-value imputation and categorical encoding, Seaborn EDA visualizations, hyperparameter-tuned **Gradient Boosting** classification evaluated with **ROC-AUC**, and CSV exports for **Power BI** reporting.

## Project Structure

- `hr_attrition_pipeline.py` — Generates/loads HR attrition CSV data, cleans and encodes features, produces Seaborn EDA & ROC charts, tunes a `GradientBoostingClassifier`, evaluates ROC-AUC, and exports Power BI ready CSVs into `output/`.
- `requirements.txt` — Python dependencies.
- `.gitignore` — Git ignore rules for cache files and generated outputs.
- `README.md` — Project overview and workflow steps.

## Workflow Steps
1. Acquire and explore HR attrition CSV dataset.
2. Handle missing values and encode categorical features.
3. Run Seaborn EDA and save visualizations + summary notes.
4. Tune a `GradientBoostingClassifier` using `GridSearchCV` and evaluate via **ROC-AUC**.
5. Export predictions, feature importances, and model metrics to `output/` for Power BI.