"""End-to-end HR Attrition Prediction, Evaluation, and Power BI Export Pipeline.

Provides modular functions for configuration, synthetic data generation,
Seaborn exploratory visualizations, preprocessing with ColumnTransformer,
hyperparameter-tuned Gradient Boosting training via GridSearchCV, ROC-AUC
evaluation, model serialization, and CSV exports for Power BI.
"""

from dataclasses import dataclass
import argparse
import logging
import os
from pathlib import Path
import sys

import joblib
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


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration parameters for HR attrition data generation and modeling."""

    random_seed: int = 42
    sample_size: int = 600
    test_size: float = 0.25
    risk_threshold: float = 0.50
    intercept: float = -1.15
    overtime_weight: float = 1.10
    income_weight: float = -0.000015
    income_center: float = 65000.0
    tenure_weight: float = -0.08
    satisfaction_weight: float = -0.35
    balance_weight: float = -0.25


def parse_args(config: PipelineConfig) -> argparse.Namespace:
    """Parse CLI arguments or environment variables for paths and runtime config."""
    parser = argparse.ArgumentParser(
        description="Run HR attrition cleaning, EDA, Gradient Boosting modeling, and Power BI export."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=os.getenv("HR_INPUT_CSV", "hr_attrition_sample.csv"),
        help="Path to input HR attrition CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.getenv("HR_OUTPUT_DIR", "output"),
        help="Directory for plots, saved model artifact, and Power BI CSV reports.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=int(os.getenv("HR_RANDOM_SEED", str(config.random_seed))),
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=float(os.getenv("HR_RISK_THRESHOLD", str(config.risk_threshold))),
        help="Probability threshold for classifying high attrition risk.",
    )
    return parser.parse_args()


def create_sample_hr_data(csv_path: Path, config: PipelineConfig) -> None:
    """Create a synthetic HR attrition CSV dataset if the input file is absent."""
    if csv_path.exists():
        logger.info("Using existing HR dataset at %s", csv_path)
        return

    logger.info("Generating synthetic HR dataset at %s", csv_path)
    rng = np.random.default_rng(config.random_seed)
    n = config.sample_size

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
        config.intercept
        + config.overtime_weight * (overtime == "Yes").astype(float)
        + config.income_weight * (monthly_income - config.income_center)
        + config.tenure_weight * years_at_company
        + config.satisfaction_weight * (job_satisfaction - 2.5)
        + config.balance_weight * (work_life_balance - 2.5)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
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

    df.loc[rng.choice(n, size=12, replace=False), "MonthlyIncome"] = np.nan
    df.loc[rng.choice(n, size=8, replace=False), "JobSatisfaction"] = np.nan

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)


def generate_eda_charts(df: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Generate and save Seaborn exploratory data analysis visualizations."""
    sns.set_style("whitegrid")
    saved_paths: list[Path] = []

    dept_plot = output_dir / "attrition_by_dept.png"
    plt.figure(figsize=(8, 4.5))
    sns.countplot(data=df, x="Department", hue="Attrition")
    plt.title("Employee Count by Department and Attrition")
    plt.xlabel("Department")
    plt.ylabel("Employee Count")
    plt.tight_layout()
    plt.savefig(dept_plot, dpi=150)
    plt.close()
    saved_paths.append(dept_plot)

    income_plot = output_dir / "income_vs_attrition.png"
    plt.figure(figsize=(8, 4.5))
    sns.boxplot(data=df, x="Attrition", y="MonthlyIncome", hue="OverTime")
    plt.title("Monthly Income by Attrition and Overtime")
    plt.xlabel("Attrition")
    plt.ylabel("Monthly Income")
    plt.tight_layout()
    plt.savefig(income_plot, dpi=150)
    plt.close()
    saved_paths.append(income_plot)

    logger.info("Saved EDA charts: %s, %s", dept_plot.name, income_plot.name)
    return saved_paths


def preprocess_data(
    df: pd.DataFrame,
    config: PipelineConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, ColumnTransformer, list[str], list[str]]:
    """Prepare features/target, build ColumnTransformer, and return stratified train/test splits."""
    target_col = "Attrition"
    id_col = "EmployeeID"

    y = (df[target_col].astype(str).str.strip() == "Yes").astype(int)
    drop_cols = [col for col in [target_col, id_col] if col in df.columns]
    X = df.drop(columns=drop_cols)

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
        X,
        y,
        test_size=config.test_size,
        random_state=config.random_seed,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test, preprocessor, numeric_cols, categorical_cols


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    preprocessor: ColumnTransformer,
    config: PipelineConfig,
) -> tuple[Pipeline, dict[str, object]]:
    """Train and tune a GradientBoostingClassifier pipeline using GridSearchCV."""
    gb_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", GradientBoostingClassifier(random_state=config.random_seed)),
    ])

    param_grid = {
        "classifier__n_estimators": [100, 150],
        "classifier__learning_rate": [0.05, 0.1],
        "classifier__max_depth": [3, 4],
    }

    logger.info("Running GridSearchCV for GradientBoostingClassifier (scoring=roc_auc)...")
    grid_search = GridSearchCV(
        estimator=gb_pipeline,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=3,
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)
    logger.info("Best hyperparameters: %s", grid_search.best_params_)
    return grid_search.best_estimator_, grid_search.best_params_


def evaluate_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path,
    config: PipelineConfig,
) -> dict[str, float]:
    """Evaluate trained model on test data, save ROC curve, and return metrics."""
    test_probs = model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= config.risk_threshold).astype(int)

    roc_auc = float(roc_auc_score(y_test, test_probs))
    acc = float(accuracy_score(y_test, test_preds))
    prec = float(precision_score(y_test, test_preds, zero_division=0))
    rec = float(recall_score(y_test, test_preds, zero_division=0))

    logger.info(
        "Evaluation -> ROC-AUC: %.4f | Accuracy: %.4f | Precision: %.4f | Recall: %.4f",
        roc_auc,
        acc,
        prec,
        rec,
    )
    logger.info(
        "Classification Report:\n%s",
        classification_report(y_test, test_preds, target_names=["No Attrition", "Attrition"]),
    )

    fpr, tpr, _ = roc_curve(y_test, test_probs)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, linewidth=2.2, label=f"Gradient Boosting (ROC-AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline")
    plt.title("ROC Curve - Employee Attrition Classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=150)
    plt.close()

    return {
        "ROC_AUC": round(roc_auc, 4),
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
    }


def export_results(
    df: pd.DataFrame,
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    numeric_cols: list[str],
    categorical_cols: list[str],
    metrics: dict[str, float],
    best_params: dict[str, object],
    output_dir: Path,
    config: PipelineConfig,
) -> None:
    """Save serialized model artifact and export Power BI CSV datasets."""
    model_path = output_dir / "hr_attrition_gb_model.joblib"
    joblib.dump(model, model_path)

    id_col = "EmployeeID"
    feature_input = df.drop(columns=[c for c in ["Attrition", id_col] if c in df.columns])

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

    all_probs = model.predict_proba(feature_input)[:, 1]
    cleaned_full["Attrition_Risk_Score"] = np.round(all_probs, 4)
    cleaned_full["Predicted_Attrition"] = np.where(
        all_probs >= config.risk_threshold, "Yes", "No"
    )
    cleaned_full.to_csv(output_dir / "hr_cleaned_for_powerbi.csv", index=False)

    test_probs = model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= config.risk_threshold).astype(int)

    preds_df = X_test.copy()
    if id_col in df.columns:
        preds_df.insert(0, id_col, df.loc[X_test.index, id_col].values)
    preds_df["Actual_Attrition"] = np.where(y_test.values == 1, "Yes", "No")
    preds_df["Predicted_Attrition"] = np.where(test_preds == 1, "Yes", "No")
    preds_df["Attrition_Probability"] = np.round(test_probs, 4)
    preds_df.to_csv(output_dir / "attrition_predictions.csv", index=False)

    encoded_features = model.named_steps["preprocessor"].get_feature_names_out()
    importances = model.named_steps["classifier"].feature_importances_
    fi_df = pd.DataFrame({
        "Feature": encoded_features,
        "Importance": np.round(importances, 4),
    }).sort_values("Importance", ascending=False)
    fi_df.to_csv(output_dir / "feature_importance.csv", index=False)

    metrics_df = pd.DataFrame([{
        "Model": "GradientBoostingClassifier",
        "ROC_AUC": metrics["ROC_AUC"],
        "Accuracy": metrics["Accuracy"],
        "Precision": metrics["Precision"],
        "Recall": metrics["Recall"],
        "Best_Params": str(best_params),
    }])
    metrics_df.to_csv(output_dir / "model_metrics.csv", index=False)
    logger.info("Exported model artifact and Power BI CSVs to %s", output_dir)


def run_pipeline(input_path: Path, output_dir: Path, config: PipelineConfig) -> None:
    """Orchestrate data loading, EDA, preprocessing, tuning, evaluation, and export."""
    output_dir.mkdir(parents=True, exist_ok=True)
    create_sample_hr_data(input_path, config)

    df = pd.read_csv(input_path)
    if df.empty:
        raise ValueError(f"Input dataset at {input_path} is empty.")
    if "Attrition" not in df.columns:
        raise KeyError("Required target column 'Attrition' is missing.")

    logger.info("Loaded HR dataset with shape %s", df.shape)
    missing = df.isna().sum()
    logger.info("Missing values before cleaning:\n%s", missing[missing > 0])

    generate_eda_charts(df, output_dir)
    X_train, X_test, y_train, y_test, preprocessor, num_cols, cat_cols = preprocess_data(
        df, config
    )
    model, best_params = train_model(X_train, y_train, preprocessor, config)
    metrics = evaluate_model(model, X_test, y_test, output_dir, config)
    export_results(
        df=df,
        model=model,
        X_test=X_test,
        y_test=y_test,
        numeric_cols=num_cols,
        categorical_cols=cat_cols,
        metrics=metrics,
        best_params=best_params,
        output_dir=output_dir,
        config=config,
    )


def main() -> None:
    """CLI entry point with error handling."""
    base_config = PipelineConfig()
    args = parse_args(base_config)
    config = PipelineConfig(
        random_seed=args.seed,
        sample_size=base_config.sample_size,
        test_size=base_config.test_size,
        risk_threshold=args.threshold,
    )

    try:
        run_pipeline(
            input_path=Path(args.input),
            output_dir=Path(args.output_dir),
            config=config,
        )
    except Exception as exc:
        logger.exception("Pipeline execution failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
