"""End-to-end HR Attrition Prediction and Power BI Export Pipeline.

Performs data loading/generation, exploratory visualizations, missing-value
imputation, categorical encoding, hyperparameter-tuned Gradient Boosting
classification evaluated via ROC-AUC, and CSV exports for Power BI.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments or environment variables for input and output paths."""
    parser = argparse.ArgumentParser(
        description="Run HR attrition cleaning, EDA, Gradient Boosting modeling, and Power BI export."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=os.getenv("HR_INPUT_CSV", "hr_attrition_sample.csv"),
        help="Path to input HR attrition CSV file (default: hr_attrition_sample.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.getenv("HR_OUTPUT_DIR", "output"),
        help="Directory to write plots and Power BI CSV reports (default: output).",
    )
    return parser.parse_args()


def create_sample_hr_data(csv_path: Path) -> None:
    """Create a realistic HR attrition CSV dataset if the input file does not exist."""
    if csv_path.exists():
        logger.info("Using existing dataset at %s", csv_path)
        return

    logger.info("Generating synthetic HR attrition dataset at %s", csv_path)
    rng = np.random.default_rng(42)
    n = 600

    departments = rng.choice(
        ["Sales", "R&D", "HR", "Operations"],
        size=n,
        p=[0.30, 0.35, 0.15, 0.20],
    )
    job_roles = rng.choice(
        ["Executive", "Manager", "Analyst", "Specialist"],
        size=n,
    )
    overtime = rng.choice(["Yes", "No"], size=n, p=[0.35, 0.65])
    age = rng.integers(22, 58, size=n)
    monthly_income = rng.integers(28000, 145000, size=n).astype(float)
    years_at_company = rng.integers(1, 20, size=n)
    job_satisfaction = rng.integers(1, 5, size=n).astype(float)
    work_life_balance = rng.integers(1, 5, size=n).astype(float)

    logits = (
        -1.15
        + 1.10 * (overtime == "Yes").astype(float)
        - 0.000015 * (monthly_income - 65000)
        - 0.08 * years_at_company
        - 0.35 * (job_satisfaction - 2.5)
        - 0.25 * (work_life_balance - 2.5)
    )
    probs = 1 / (1 + np.exp(-logits))
    attrition = np.where(rng.random(n) < probs, "Yes", "No")

    df = pd.DataFrame({
        "EmployeeID": np.arange(1001, 1001 + n),
        "Age": age,
        "Department": departments,
        "JobRole": job_roles,
        "OverTime": overtime,
        "MonthlyIncome": monthly_income,
        "YearsAtCompany": years_at_company,
        "JobSatisfaction": job_satisfaction,
        "WorkLifeBalance": work_life_balance,
        "Attrition": attrition,
    })

    # Inject missing values to demonstrate numeric imputation
    df.loc[rng.choice(n, size=12, replace=False), "MonthlyIncome"] = np.nan
    df.loc[rng.choice(n, size=8, replace=False), "JobSatisfaction"] = np.nan
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)


def generate_eda_charts(df: pd.DataFrame, output_dir: Path) -> None:
    """Save Seaborn exploratory data analysis plots."""
    sns.set_style("whitegrid")

    plt.figure(figsize=(8, 4.5))
    sns.countplot(data=df, x="Department", hue="Attrition")
    plt.title("Employee Count by Department and Attrition")
    plt.xlabel("Department")
    plt.ylabel("Employee Count")
    plt.tight_layout()
    plt.savefig(output_dir / "attrition_by_dept.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 4.5))
    sns.boxplot(data=df, x="Attrition", y="MonthlyIncome", hue="OverTime")
    plt.title("Monthly Income by Attrition and Overtime")
    plt.xlabel("Attrition")
    plt.ylabel("Monthly Income")
    plt.tight_layout()
    plt.savefig(output_dir / "income_vs_attrition.png", dpi=150)
    plt.close()
    logger.info("Saved EDA visualizations to %s", output_dir)


def run_pipeline(input_path: Path, output_dir: Path) -> None:
    """Execute data cleaning, modeling, evaluation, and Power BI report export."""
    output_dir.mkdir(parents=True, exist_ok=True)
    create_sample_hr_data(input_path)

    df = pd.read_csv(input_path)
    if df.empty:
        raise ValueError(f"Input dataset at {input_path} is empty.")
    if "Attrition" not in df.columns:
        raise KeyError("Target column 'Attrition' is missing from the dataset.")

    logger.info("Loaded dataset with shape %s", df.shape)
    missing_summary = df.isna().sum()
    logger.info("Missing values before cleaning:\n%s", missing_summary[missing_summary > 0])

    generate_eda_charts(df, output_dir)

    target_col = "Attrition"
    id_col = "EmployeeID"
    y = (df[target_col].astype(str).str.strip() == "Yes").astype(int)
    X = df.drop(columns=[c for c in [target_col, id_col] if c in df.columns])

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    gb_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", GradientBoostingClassifier(random_state=42)),
    ])

    param_grid = {
        "classifier__n_estimators": [100, 150],
        "classifier__learning_rate": [0.05, 0.1],
        "classifier__max_depth": [3, 4],
    }

    logger.info("Tuning GradientBoostingClassifier via GridSearchCV (scoring=roc_auc)...")
    grid_search = GridSearchCV(
        estimator=gb_pipeline,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=3,
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    test_probs = best_model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= 0.5).astype(int)

    roc_auc = roc_auc_score(y_test, test_probs)
    acc = accuracy_score(y_test, test_preds)
    prec = precision_score(y_test, test_preds, zero_division=0)
    rec = recall_score(y_test, test_preds, zero_division=0)

    logger.info("Best Hyperparameters: %s", grid_search.best_params_)
    logger.info(
        "Test Metrics -> ROC-AUC: %.4f | Accuracy: %.4f | Precision: %.4f | Recall: %.4f",
        roc_auc,
        acc,
        prec,
        rec,
    )
    logger.info(
        "Classification Report:\n%s",
        classification_report(y_test, test_preds, target_names=["No Attrition", "Attrition"]),
    )

    # Save ROC Curve plot
    fpr, tpr, _ = roc_curve(y_test, test_probs)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, linewidth=2.2, label=f"Gradient Boosting (ROC-AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline")
    plt.title("ROC Curve — Employee Attrition Classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=150)
    plt.close()

    # Export cleaned dataset and predictions for Power BI
    cleaned_full = df.copy()
    if numeric_cols:
        cleaned_full[numeric_cols] = SimpleImputer(strategy="median").fit_transform(
            cleaned_full[numeric_cols]
        )
    for col in categorical_cols:
        cleaned_full[col] = (
            SimpleImputer(strategy="most_frequent")
            .fit_transform(cleaned_full[[col]])
            .ravel()
        )

    all_probs = best_model.predict_proba(X)[:, 1]
    cleaned_full["Attrition_Risk_Score"] = np.round(all_probs, 4)
    cleaned_full["Predicted_Attrition"] = np.where(all_probs >= 0.5, "Yes", "No")
    cleaned_full.to_csv(output_dir / "hr_cleaned_for_powerbi.csv", index=False)

    preds_df = X_test