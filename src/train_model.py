"""Train, compare, evaluate, and save customer churn prediction models."""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_cleaning import load_or_clean_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODEL_PATH = MODELS_DIR / "churn_model.joblib"

NUMERIC_FEATURES: List[str] = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES: List[str] = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
FEATURE_COLUMNS: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

sns.set_theme(style="whitegrid", font_scale=1.0)


def _build_preprocessor() -> ColumnTransformer:
    """Create preprocessing transformer for numeric and categorical features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def _build_candidates() -> Dict[str, Pipeline]:
    """Define baseline and candidate scikit-learn pipelines."""
    return {
        "Dummy Baseline (Majority Class)": Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                ("classifier", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "Logistic Regression (Balanced)": Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000, class_weight="balanced", random_state=42
                    ),
                ),
            ]
        ),
        "Random Forest (Balanced)": Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=10,
                        min_samples_leaf=5,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def _evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray, y_proba: np.ndarray) -> Dict:
    """Compute honest binary classification metrics for the positive (Churn=Yes) class."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def _plot_model_comparison(results: List[Dict], output_path: Path) -> None:
    """Plot Precision, Recall, F1 Score, Accuracy, and ROC-AUC side by side."""
    metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]

    rows = []
    for item in results:
        for m, label in zip(metrics, metric_labels):
            rows.append(
                {
                    "Model": item["model_name"],
                    "Metric": label,
                    "Score": item["test_metrics"][m],
                }
            )
    plot_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(11, 5.6))
    sns.barplot(
        data=plot_df,
        x="Metric",
        y="Score",
        hue="Model",
        palette=["#9AA5B1", "#2E86AB", "#D1495B", "#3A7D44"],
        ax=ax,
    )
    ax.set_ylim(0, 1.08)
    ax.set_title("Model Performance Comparison (Held-Out Test Set)", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Score (0 to 1)", fontsize=11)
    ax.set_xlabel("")
    ax.legend(title="Model", bbox_to_anchor=(1.01, 1), loc="upper left")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=7.5, padding=2)

    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_confusion_matrices(results: List[Dict], output_path: Path) -> None:
    """Plot confusion matrices for the trained real ML models (excluding dummy)."""
    real_models = [r for r in results if "Dummy" not in r["model_name"]]
    fig, axes = plt.subplots(1, len(real_models), figsize=(15, 4.4))

    for ax, item in zip(axes, real_models):
        cm_dict = item["test_metrics"]["confusion_matrix"]
        matrix = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred: No", "Pred: Yes"],
            yticklabels=["Actual: No", "Actual: Yes"],
            annot_kws={"size": 12, "fontweight": "bold"},
            ax=ax,
        )
        ax.set_title(
            f"{item['model_name']}\nF1: {item['test_metrics']['f1_score']:.3f} | "
            f"Recall: {item['test_metrics']['recall']:.3f}",
            fontsize=10.5,
            fontweight="bold",
        )
    plt.suptitle("Confusion Matrices (Held-Out Test Set)", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_roc_curves(roc_data: Dict[str, Tuple[np.ndarray, np.ndarray, float]], output_path: Path) -> None:
    """Plot ROC curves comparing all models."""
    fig, ax = plt.subplots(figsize=(7.6, 5.8))
    colors = ["#9AA5B1", "#2E86AB", "#D1495B", "#3A7D44"]

    for (name, (fpr, tpr, auc)), color in zip(roc_data.items(), colors):
        style = "--" if "Dummy" in name else "-"
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", linestyle=style, linewidth=2, color=color)

    ax.set_title("ROC Curves — Churn Prediction Models (Test Set)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=11)
    ax.legend(loc="lower right", fontsize=9.5)
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _extract_feature_drivers(pipeline: Pipeline, top_n: int = 15) -> List[Dict]:
    """Extract top interpretable feature coefficients or importances from the selected model."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    clean_names = [
        name.replace("num__", "").replace("cat__", "").replace("_", " = ", 1)
        if name.startswith("cat__")
        else name.replace("num__", "")
        for name in feature_names
    ]

    if hasattr(classifier, "coef_"):
        values = classifier.coef_[0]
        metric_type = "coefficient"
    elif hasattr(classifier, "feature_importances_"):
        values = classifier.feature_importances_
        metric_type = "importance"
    else:
        return []

    df_drivers = pd.DataFrame({"feature": clean_names, "value": values})
    df_drivers["abs_value"] = df_drivers["value"].abs()
    top = df_drivers.sort_values("abs_value", ascending=False).head(top_n).copy()

    return [
        {
            "feature": row["feature"],
            "value": round(float(row["value"]), 4),
            "metric_type": metric_type,
        }
        for _, row in top.iterrows()
    ]


def _plot_feature_drivers(drivers: List[Dict], model_name: str, output_path: Path) -> None:
    """Plot the top model drivers (positive = higher churn risk for logistic coefficients)."""
    if not drivers:
        return
    plot_df = pd.DataFrame(drivers).iloc[::-1]  # largest at top
    metric_type = drivers[0]["metric_type"]

    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    if metric_type == "coefficient":
        colors = ["#D1495B" if v > 0 else "#2E86AB" for v in plot_df["value"]]
        xlabel = "Logistic Regression Coefficient (Red = Higher Churn Risk, Blue = Lower Risk)"
        title = f"Top 15 Feature Drivers — {model_name}"
    else:
        colors = ["#3D5A80"] * len(plot_df)
        xlabel = "Feature Importance (Gini)"
        title = f"Top 15 Feature Importances — {model_name}"

    ax.barh(plot_df["feature"], plot_df["value"], color=colors, height=0.68)
    if metric_type == "coefficient":
        ax.axvline(0, color="#333333", linewidth=0.9)
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, fontsize=10)
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train_and_evaluate(df: pd.DataFrame) -> Dict:
    """Train candidate models, select best by CV F1, evaluate on held-out test set."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    X = df[FEATURE_COLUMNS].copy()
    y = df["ChurnFlag"].copy()

    # 80/20 stratified split to preserve class imbalance identically.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = _build_candidates()

    results: List[Dict] = []
    fitted_models: Dict[str, Pipeline] = {}
    roc_data: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}

    for name, pipeline in candidates.items():
        # Cross-validate on training data only (never peek at test set for model selection).
        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "f1": make_scorer(f1_score, zero_division=0),
                "roc_auc": "roc_auc",
                "precision": make_scorer(precision_score, zero_division=0),
                "recall": make_scorer(recall_score, zero_division=0),
            },
            n_jobs=-1,
        )

        # Fit on full training set and evaluate on untouched held-out test set.
        pipeline.fit(X_train, y_train)
        fitted_models[name] = pipeline

        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        test_metrics = _evaluate_predictions(y_test, y_pred, y_proba)

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_data[name] = (fpr, tpr, test_metrics["roc_auc"])

        results.append(
            {
                "model_name": name,
                "cv_5fold_mean": {
                    "f1_score": round(float(np.mean(cv_scores["test_f1"])), 4),
                    "f1_std": round(float(np.std(cv_scores["test_f1"])), 4),
                    "roc_auc": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
                    "precision": round(float(np.mean(cv_scores["test_precision"])), 4),
                    "recall": round(float(np.mean(cv_scores["test_recall"])), 4),
                },
                "test_metrics": test_metrics,
            }
        )

    # Select best non-dummy model strictly by 5-fold training CV F1 score.
    real_results = [r for r in results if "Dummy" not in r["model_name"]]
    best_entry = max(real_results, key=lambda r: r["cv_5fold_mean"]["f1_score"])
    selected_model_name = best_entry["model_name"]
    selected_pipeline = fitted_models[selected_model_name]

    # Save the selected pipeline artifact.
    artifact = {
        "model_name": selected_model_name,
        "pipeline": selected_pipeline,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "feature_columns": FEATURE_COLUMNS,
    }
    joblib.dump(artifact, MODEL_PATH)

    # Also compute feature drivers from the selected model.
    drivers = _extract_feature_drivers(selected_pipeline, top_n=15)

    # Generate diagnostic charts.
    _plot_model_comparison(results, OUTPUTS_DIR / "model_comparison.png")
    _plot_confusion_matrices(results, OUTPUTS_DIR / "confusion_matrices.png")
    _plot_roc_curves(roc_data, OUTPUTS_DIR / "roc_curves.png")
    _plot_feature_drivers(drivers, selected_model_name, OUTPUTS_DIR / "feature_importance.png")

    report = {
        "dataset_split": {
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_size_ratio": 0.20,
            "stratified": True,
            "random_state": 42,
            "train_churn_rate_pct": round(float(y_train.mean() * 100), 2),
            "test_churn_rate_pct": round(float(y_test.mean() * 100), 2),
            "test_actual_churned": int(y_test.sum()),
            "test_actual_retained": int((y_test == 0).sum()),
        },
        "selection_criterion": "Highest 5-fold stratified cross-validation F1 score on training data (test set held out untouched).",
        "selected_model": selected_model_name,
        "selected_model_test_metrics": best_entry["test_metrics"],
        "models": results,
        "top_feature_drivers": drivers,
    }

    report_path = OUTPUTS_DIR / "model_results.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    cleaned_df, _ = load_or_clean_data()
    model_report = train_and_evaluate(cleaned_df)
    print(f"Selected model (by 5-fold CV F1): {model_report['selected_model']}")
    print("Held-out test set metrics:")
    for k, v in model_report["selected_model_test_metrics"].items():
        print(f"  {k}: {v}")
