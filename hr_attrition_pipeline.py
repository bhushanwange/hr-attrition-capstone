import os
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


def create_sample_hr_data(csv_path: str) -> None:
    """Create a realistic HR attrition CSV if none is provided."""
    if os.path.exists(csv_path):
        return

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

    # Inject realistic missing values for Step 2 cleaning
    df.loc[rng.choice(n, size=12, replace=False), "MonthlyIncome"] = np.nan
    df.loc[rng.choice(n, size=8, replace=False), "JobSatisfaction"] = np.nan
    df.to_csv(csv_path, index=False)


def main() -> None:
    os.makedirs("output", exist_ok=True)
    csv_path = "hr_attrition_sample.csv"
    create_sample_hr_data(csv_path)

    # Step 1: Acquire and explore dataset
    df = pd.read_csv(csv_path)
    print("=== Dataset Shape ===", df.shape)
    print("\n=== Missing Values Before Cleaning ===")
    print(df.isna().sum()[df.isna().sum() > 0])
    print("\n=== Attrition Distribution ===")
    print(df["Attrition"].value_counts(normalize=True).round(3))

    # Step 3 (EDA before encoding): Seaborn visualizations
    sns.set_style("whitegrid")

    plt.figure(figsize=(8, 4.5))
    sns.countplot(data=df, x="Department", hue="Attrition")
    plt.title("Employee Count by Department and Attrition")
    plt.xlabel("Department")
    plt.ylabel("Employee Count")
    plt.tight_layout()
    plt.savefig("output/attrition_by_dept.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 4.5))
    sns.boxplot(data=df, x="Attrition", y="MonthlyIncome", hue="OverTime")
    plt.title("Monthly Income by Attrition and Overtime")
    plt.xlabel("Attrition")
    plt.ylabel("Monthly Income")
    plt.tight_layout()
    plt.savefig("output/income_vs_attrition.png", dpi=150)
    plt.close()

    # Step 2: Cleaning & Categorical Encoding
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

    # Step 4: Build and tune Gradient Boosting classifier, evaluate with ROC-AUC
    gb_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", GradientBoostingClassifier(random_state=42)),
    ])

    param_grid = {
        "classifier__n_estimators": [100, 150],
        "classifier__learning_rate": [0.05, 0.1],
        "classifier__max_depth": [3, 4],
    }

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

    print("\n=== Best Hyperparameters ===")
    print(grid_search.best_params_)
    print(f"\nTest ROC-AUC:  {roc_auc:.4f}")
    print(f"Test Accuracy: {acc:.4f}")
    print(f"Test Precision:{prec:.4f}")
    print(f"Test Recall:   {rec:.4f}")
    print("\n=== Classification Report ===")
    print(classification_report(y_test, test_preds, target_names=["No Attrition", "Attrition"]))

    # Plot ROC Curve
    fpr, tpr, _ = roc_curve(y_test, test_probs)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, linewidth=2.2, label=f"Gradient Boosting (ROC-AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline")
    plt.title("ROC Curve — Employee Attrition Classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("output/roc_curve.png", dpi=150)
    plt.close()

    # Step 5: Export predictions, feature importance, and metrics for Power BI
    cleaned_full = df.copy()
    cleaned_full[numeric_cols] = SimpleImputer(strategy="median").fit_transform(cleaned_full[numeric_cols])
    for col in categorical_cols:
        cleaned_full[col] = SimpleImputer(strategy="most_frequent").fit_transform(cleaned_full[[col]]).ravel()

    all_probs = best_model.predict_proba(X)[:, 1]
    cleaned_full["Attrition_Risk_Score"] = np.round(all_probs, 4)
    cleaned_full["Predicted_Attrition"] = np.where(all_probs >= 0.5, "Yes", "No")
    cleaned_full.to_csv("output/hr_cleaned_for_powerbi.csv", index=False)

    preds_df = X_test.copy()
    if id_col in df.columns:
        preds_df.insert(0, id_col, df.loc[X_test.index, id_col].values)
    preds_df["Actual_Attrition"] = np.where(y_test.values == 1, "Yes", "No")
    preds_df["Predicted_Attrition"] = np.where(test_preds == 1, "Yes", "No")
    preds_df["Attrition_Probability"] = np.round(test_probs, 4)
    preds_df.to_csv("output/attrition_predictions.csv", index=False)

    encoded_feature_names = best_model.named_steps["preprocessor"].get_feature_names_out()
    importances = best_model.named_steps["classifier"].feature_importances_
    fi_df = pd.DataFrame({
        "Feature": encoded_feature_names,
        "Importance": np.round(importances, 4),
    }).sort_values("Importance", ascending=False)
    fi_df.to_csv("output/feature_importance.csv", index=False)

    metrics_df = pd.DataFrame([{
        "Model": "GradientBoostingClassifier",
        "ROC_AUC": round(roc_auc, 4),
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "Best_Params": str(grid_search.best_params_),
    }])
    metrics_df.to_csv("output/model_metrics.csv", index=False)

    print("\nExported Power BI files to output/:")
    print("- output/hr_cleaned_for_powerbi.csv")
    print("- output/attrition_predictions.csv")
    print("- output/feature_importance.csv")
    print("- output/model_metrics.csv")


if __name__ == "__main__":
    main()