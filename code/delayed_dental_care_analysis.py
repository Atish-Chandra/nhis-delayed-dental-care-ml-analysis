"""
Predicting Delayed Dental Care Using Machine Learning

This script provides a cleaned, reproducible Python workflow for analyzing
2023 NHIS Sample Adult data and predicting delayed dental care.

Expected input:
    data/adult23.csv

Example:
    python code/delayed_dental_care_analysis.py --data data/adult23.csv --output outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from xgboost import XGBClassifier


TARGET_COL = "DENNG12M_A"
TARGET_NAME = "DENTAL_DELAY"

FEATURES = [
    "SEX_A",
    "AGEP_A",
    "EDUCP_A",
    "RATCAT_A",
    "PRDNCOV1_A",
    "DIBEV_A",
    "PHSTAT_A",
    "LSATIS4_A",
    "HYPEV_A",
    "CHLEV_A",
    "CANEV_A",
    "COVER_A",
    "RACEALLP_A",
    "HISPALLP_A",
    "URBRRL",
    "EMPWRKFT1_A",
    "POVRATTC_A",
    "SMKNOW_A",
]

LABEL_MAPS = {
    "SEX_A": {1: "Male", 2: "Female", 7: "Refused", 9: "Unknown"},
    "COVER_A": {1: "Covered", 2: "Not Covered", 7: "Refused", 9: "Unknown"},
    TARGET_NAME: {1: "Delayed", 0: "Not Delayed"},
}


def load_and_prepare(path: str | Path) -> pd.DataFrame:
    """Load NHIS data, filter valid outcome responses, and create binary target."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    if TARGET_COL not in df.columns:
        raise ValueError(f"Required outcome column '{TARGET_COL}' not found in dataset.")

    missing_features = [col for col in FEATURES if col not in df.columns]
    if missing_features:
        raise ValueError(f"Missing required feature columns: {missing_features}")

    # NHIS coding used in this project: 1 = delayed dental care, 2 = not delayed.
    df = df[df[TARGET_COL].isin([1, 2])].copy()
    df[TARGET_NAME] = df[TARGET_COL].map({1: 1, 2: 0})

    # Keep complete rows for selected predictors.
    df = df.dropna(subset=FEATURES + [TARGET_NAME]).copy()

    # Ensure numeric feature values for modeling.
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=FEATURES).copy()

    return df


def generate_crosstabs(df: pd.DataFrame, output_dir: Path) -> None:
    """Generate labeled crosstab summaries for selected variables."""
    output_dir.mkdir(parents=True, exist_ok=True)

    crosstab_vars = ["SEX_A", "RACEALLP_A", "EDUCP_A", "DIBEV_A", "COVER_A"]
    rows = []

    for var in crosstab_vars:
        if var not in df.columns:
            continue
        table = pd.crosstab(df[TARGET_NAME], df[var], margins=True)
        table.to_csv(output_dir / f"crosstab_{var}.csv")
        rows.append({"variable": var, "output_file": f"crosstab_{var}.csv"})

    pd.DataFrame(rows).to_csv(output_dir / "crosstab_index.csv", index=False)


def fit_logistic_odds_ratios(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Fit statsmodels logistic regression and export odds ratios and p-values."""
    model_features = ["SEX_A", "AGEP_A", "EDUCP_A", "RATCAT_A", "PRDNCOV1_A", "DIBEV_A"]
    model_df = df[[TARGET_NAME] + model_features].dropna().copy()

    X = sm.add_constant(model_df[model_features])
    y = model_df[TARGET_NAME]

    result = sm.Logit(y, X).fit(disp=False)
    summary = pd.DataFrame(
        {
            "odds_ratio": np.exp(result.params),
            "p_value": result.pvalues,
        }
    ).round(4)

    summary.to_csv(output_dir / "logistic_odds_ratios.csv")
    return summary


def evaluate_models(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Compare supervised models with class imbalance handling."""
    X = df[FEATURES]
    y = df[TARGET_NAME]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42),
        "LightGBM": LGBMClassifier(random_state=42),
    }

    results = []
    best_model_name = None
    best_f1 = -1.0
    best_pipeline = None

    for name, model in models.items():
        pipeline = ImbPipeline(
            steps=[
                ("smote", SMOTE(random_state=42)),
                ("model", model),
            ]
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, labels=[1], zero_division=0
        )
        accuracy = accuracy_score(y_test, y_pred)

        results.append(
            {
                "model": name,
                "accuracy": accuracy,
                "precision_delayed": precision[0],
                "recall_delayed": recall[0],
                "f1_delayed": f1[0],
            }
        )

        if f1[0] > best_f1:
            best_f1 = f1[0]
            best_model_name = name
            best_pipeline = pipeline

    results_df = pd.DataFrame(results).sort_values("f1_delayed", ascending=False)
    results_df.to_csv(output_dir / "model_comparison.csv", index=False)

    if best_pipeline is not None:
        y_pred = best_pipeline.predict(X_test)
        pd.DataFrame(confusion_matrix(y_test, y_pred)).to_csv(
            output_dir / "best_model_confusion_matrix.csv", index=False
        )
        with open(output_dir / "best_model_report.txt", "w", encoding="utf-8") as f:
            f.write(f"Best model: {best_model_name}\n\n")
            f.write(classification_report(y_test, y_pred, zero_division=0))

        # Feature importance for tree-based best models if available.
        fitted_model = best_pipeline.named_steps["model"]
        if hasattr(fitted_model, "feature_importances_"):
            importances = pd.Series(fitted_model.feature_importances_, index=FEATURES)
            importances.sort_values().to_csv(output_dir / "feature_importance.csv")
            plot_feature_importance(importances, output_dir)

    return results_df


def cross_validate_lightgbm(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Run stratified cross-validation for LightGBM with SMOTE inside the pipeline."""
    X = df[FEATURES]
    y = df[TARGET_NAME]

    pipeline = ImbPipeline(
        steps=[
            ("smote", SMOTE(random_state=42)),
            ("model", LGBMClassifier(random_state=42)),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=["accuracy", "precision", "recall", "f1"],
        return_train_score=False,
    )

    cv_df = pd.DataFrame(scores)
    cv_df.to_csv(output_dir / "lightgbm_cross_validation.csv", index=False)
    return cv_df


def make_visualizations(df: pd.DataFrame, output_dir: Path) -> None:
    """Generate exploratory figures for delayed dental care analysis."""
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    sns.set(style="whitegrid")

    # Dental delay by sex.
    plot_df = df.copy()
    plot_df["SEX_LABEL"] = plot_df["SEX_A"].map(LABEL_MAPS["SEX_A"])
    plt.figure(figsize=(7, 5))
    sns.countplot(data=plot_df, x="SEX_LABEL", hue=TARGET_NAME)
    plt.title("Dental Delay by Sex")
    plt.xlabel("Sex")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(figures_dir / "dental_delay_by_sex.png", dpi=150)
    plt.close()

    # Correlation matrix.
    corr_features = ["AGEP_A", "EDUCP_A", "RATCAT_A", "PHSTAT_A", "LSATIS4_A", "HYPEV_A", "CHLEV_A", "CANEV_A"]
    plt.figure(figsize=(10, 6))
    sns.heatmap(df[corr_features].corr(), annot=True, cmap="coolwarm")
    plt.title("Correlation Matrix of Selected Features")
    plt.tight_layout()
    plt.savefig(figures_dir / "correlation_matrix.png", dpi=150)
    plt.close()

    # Outcome distribution.
    plt.figure(figsize=(6, 6))
    df[TARGET_NAME].value_counts().sort_index().plot.pie(
        autopct="%1.1f%%",
        startangle=90,
        labels=["Not Delayed", "Delayed"],
    )
    plt.ylabel("")
    plt.title("Distribution of Dental Delay Responses")
    plt.tight_layout()
    plt.savefig(figures_dir / "dental_delay_distribution.png", dpi=150)
    plt.close()


def plot_feature_importance(importances: pd.Series, output_dir: Path) -> None:
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 7))
    importances.sort_values().plot(kind="barh")
    plt.title("Feature Importance")
    plt.xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig(figures_dir / "feature_importance.png", dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Delayed dental care ML analysis pipeline")
    parser.add_argument("--data", required=True, help="Path to adult23.csv")
    parser.add_argument("--output", default="outputs", help="Directory for analysis outputs")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_prepare(args.data)
    df.to_csv(output_dir / "analysis_dataset_preview.csv", index=False)

    generate_crosstabs(df, output_dir)
    fit_logistic_odds_ratios(df, output_dir)
    evaluate_models(df, output_dir)
    cross_validate_lightgbm(df, output_dir)
    make_visualizations(df, output_dir)

    print(f"Analysis complete. Outputs saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
