"""
evaluation.py — Model evaluation, metrics, and visualization.

Supports both classification and regression evaluation:
  - Classification: accuracy, F1, confusion matrix, ROC curves, misclassification
  - Regression: MAE, RMSE per output
"""

import logging
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    mean_absolute_error,
    mean_squared_error,
)
from sklearn.preprocessing import label_binarize

from config import RISK_CATEGORIES, PLOTS_DIR, FEATURE_NAMES

logger = logging.getLogger("health_monitor")


# =============================================================================
# Classification Evaluation
# =============================================================================

def evaluate_model(model, X_test, y_test) -> dict:
    """Evaluate a single classifier and return comprehensive metrics."""
    y_pred = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_weighted": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "classification_report": classification_report(y_test, y_pred, zero_division=0),
        "y_pred": y_pred,
    }


def print_classification_report(model, X_test, y_test, model_name: str = "Model"):
    """Print a formatted classification report."""
    metrics = evaluate_model(model, X_test, y_test)
    print(f"\n{'=' * 60}")
    print(f"  Classification Report -- {model_name}")
    print(f"{'=' * 60}")
    print(f"  Accuracy:   {metrics['accuracy']:.4f}")
    print(f"  Macro F1:   {metrics['f1_macro']:.4f}")
    print(f"  Precision:  {metrics['precision_weighted']:.4f} (weighted)")
    print(f"  Recall:     {metrics['recall_weighted']:.4f} (weighted)")
    print(f"  F1 Score:   {metrics['f1_weighted']:.4f} (weighted)")
    print(f"{'=' * 60}")
    print(metrics["classification_report"])
    return metrics


def print_class_distribution(y, label: str = "Dataset"):
    """Print class distribution."""
    counts = pd.Series(y).value_counts()
    total = len(y)
    print(f"\n  Class Distribution ({label}):")
    print("  " + "-" * 45)
    for cat, count in counts.items():
        pct = count / total * 100
        print(f"  {cat:<25s}: {count:>5d} ({pct:>5.1f}%)")
    print(f"  Total: {total}, Classes: {len(counts)}")


def plot_confusion_matrix(model, X_test, y_test, model_name: str = "Model",
                          save_path: str = None):
    """Generate and save confusion matrix heatmap."""
    y_pred = model.predict(X_test)
    labels = sorted(set(y_test) | set(y_pred))
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax, linewidths=0.5)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(f"Confusion Matrix -- {model_name}", fontsize=14, fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_path is None:
        save_path = os.path.join(PLOTS_DIR, f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Confusion matrix saved to {save_path}")
    return save_path


def plot_model_comparison(scores: dict, save_path: str = None):
    """Generate bar chart comparing model scores (accuracy or F1)."""
    # Extract the primary metric (macro_f1 if available, else treat value as accuracy)
    names = []
    values = []
    for name, s in scores.items():
        names.append(name)
        if isinstance(s, dict):
            values.append(s.get("macro_f1", s.get("accuracy", 0)))
        else:
            values.append(float(s))

    sorted_pairs = sorted(zip(names, values), key=lambda x: x[1], reverse=True)
    names = [p[0] for p in sorted_pairs]
    values = [p[1] for p in sorted_pairs]

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = sns.color_palette("viridis", len(names))
    bars = ax.barh(names, values, color=colors, edgecolor="white", linewidth=0.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=10, fontweight="bold")
    ax.set_xlabel("Macro F1 Score", fontsize=12)
    ax.set_title("Classifier Comparison", fontsize=14, fontweight="bold")
    ax.set_xlim(0, max(values) * 1.15 if values else 1)
    ax.invert_yaxis()
    plt.tight_layout()

    if save_path is None:
        save_path = os.path.join(PLOTS_DIR, "model_comparison.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Model comparison chart saved to {save_path}")
    return save_path


def plot_roc_curves(model, X_test, y_test, model_name: str = "Model",
                    save_path: str = None):
    """
    Plot multi-class One-vs-Rest ROC curves with AUC.
    """
    if not hasattr(model, "predict_proba"):
        print(f"  {model_name} does not support predict_proba. Skipping ROC.")
        return None

    classes = sorted(list(set(y_test)))
    y_test_bin = label_binarize(y_test, classes=classes)
    y_score = model.predict_proba(X_test)

    # Match columns to classes
    model_classes = list(model.classes_)

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = sns.color_palette("husl", len(classes))

    for i, cls in enumerate(classes):
        if cls in model_classes:
            cls_idx = model_classes.index(cls)
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, cls_idx])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=colors[i], lw=2,
                    label=f"{cls} (AUC={roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(f"ROC Curves -- {model_name}", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()

    if save_path is None:
        save_path = os.path.join(PLOTS_DIR, f"roc_curves_{model_name.lower().replace(' ', '_')}.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ROC curves saved to {save_path}")
    return save_path


def plot_precision_recall_per_class(model, X_test, y_test, model_name: str = "Model",
                                    save_path: str = None):
    """Plot per-class precision and recall as grouped bar chart."""
    y_pred = model.predict(X_test)
    classes = sorted(set(y_test) | set(y_pred))

    precisions = precision_score(y_test, y_pred, labels=classes, average=None, zero_division=0)
    recalls = recall_score(y_test, y_pred, labels=classes, average=None, zero_division=0)

    x = np.arange(len(classes))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width/2, precisions, width, label="Precision", color="#3498db")
    ax.bar(x + width/2, recalls, width, label="Recall", color="#e74c3c")
    ax.set_xlabel("Risk Category", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(f"Precision & Recall per Class -- {model_name}", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.legend()
    ax.set_ylim(0, 1.1)
    plt.tight_layout()

    if save_path is None:
        safe_name = model_name.lower().replace(" ", "_")
        save_path = os.path.join(PLOTS_DIR, f"precision_recall_{safe_name}.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Precision/Recall chart saved to {save_path}")
    return save_path


def print_misclassification_report(model, X_test, y_test, n_examples: int = 10):
    """Show examples where prediction != actual."""
    y_pred = model.predict(X_test)
    mask = y_pred != y_test

    misclassified_indices = np.where(mask)[0]
    n_wrong = len(misclassified_indices)

    print(f"\n  Misclassification Report:")
    print("  " + "-" * 60)
    print(f"  Total misclassified: {n_wrong}/{len(y_test)} ({n_wrong/len(y_test)*100:.1f}%)")

    if n_wrong == 0:
        print("  No misclassifications!")
        return

    # Show first N examples
    show = min(n_examples, n_wrong)
    print(f"\n  First {show} misclassified examples:")
    print("  " + "-" * 60)

    X_test_df = X_test if isinstance(X_test, pd.DataFrame) else pd.DataFrame(X_test, columns=FEATURE_NAMES)

    for i, idx in enumerate(misclassified_indices[:show]):
        actual = y_test.iloc[idx] if hasattr(y_test, "iloc") else y_test[idx]
        predicted = y_pred[idx]
        row = X_test_df.iloc[idx]
        features_str = ", ".join(f"{k}={v:.1f}" for k, v in row.items())
        print(f"  [{i+1}] Actual: {actual:<25s} Predicted: {predicted}")
        print(f"       Features: {features_str}")


# =============================================================================
# Regression Evaluation
# =============================================================================

def print_regression_report(scores: dict):
    """Print regression evaluation results as formatted table."""
    print("\n  Regression Evaluation:")
    print("  " + "-" * 70)
    print(f"  {'Model':<30s} {'SBP MAE':>8s} {'SBP RMSE':>9s} {'DBP MAE':>8s} {'DBP RMSE':>9s} {'Avg RMSE':>9s}")
    print("  " + "-" * 70)
    for name, s in sorted(scores.items(), key=lambda x: x[1]["combined_rmse"]):
        print(
            f"  {name:<30s} {s['sbp_mae']:>8.2f} {s['sbp_rmse']:>9.2f} "
            f"{s['dbp_mae']:>8.2f} {s['dbp_rmse']:>9.2f} {s['combined_rmse']:>9.2f}"
        )
    print("  " + "-" * 70)


# =============================================================================
# Feature Analysis
# =============================================================================

def plot_bp_distribution(df: pd.DataFrame, save_path: str = None):
    """Plot distribution of scaled systolic and diastolic BP values."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sbp_col = "systolic_bp" if "systolic_bp" in df.columns else "raw_systolic_bp"
    dbp_col = "diastolic_bp" if "diastolic_bp" in df.columns else "raw_diastolic_bp"

    sns.histplot(df[sbp_col], kde=True, ax=axes[0], color="coral", bins=40)
    axes[0].set_title("Systolic BP Distribution", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Systolic BP (mmHg)")
    if sbp_col == "systolic_bp":
        axes[0].axvline(x=120, color="green", linestyle="--", alpha=0.7, label="Normal/Elevated")
        axes[0].axvline(x=130, color="orange", linestyle="--", alpha=0.7, label="Stage 1")
        axes[0].axvline(x=140, color="red", linestyle="--", alpha=0.7, label="Stage 2")
        axes[0].legend()

    sns.histplot(df[dbp_col], kde=True, ax=axes[1], color="steelblue", bins=40)
    axes[1].set_title("Diastolic BP Distribution", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Diastolic BP (mmHg)")
    if dbp_col == "diastolic_bp":
        axes[1].axvline(x=80, color="orange", linestyle="--", alpha=0.7, label="Stage 1")
        axes[1].axvline(x=90, color="red", linestyle="--", alpha=0.7, label="Stage 2")
        axes[1].legend()

    plt.tight_layout()

    if save_path is None:
        save_path = os.path.join(PLOTS_DIR, "bp_distribution.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  BP distribution plot saved to {save_path}")
    return save_path


def plot_feature_importance(model, model_name: str = "Model", save_path: str = None):
    """Plot feature importance for tree-based models."""
    classifier = model.named_steps.get("classifier", None)
    if classifier is None or not hasattr(classifier, "feature_importances_"):
        print(f"  {model_name} does not support feature importance. Skipping.")
        return None

    importances = classifier.feature_importances_
    indices = np.argsort(importances)[::-1]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = sns.color_palette("viridis", len(FEATURE_NAMES))
    sorted_names = [FEATURE_NAMES[i] for i in indices]
    sorted_importances = importances[indices]

    bars = ax.barh(sorted_names, sorted_importances, color=colors)
    for bar, imp in zip(bars, sorted_importances):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{imp:.4f}", va="center", fontsize=9)
    ax.set_xlabel("Importance", fontsize=12)
    ax.set_title(f"Feature Importance -- {model_name}", fontsize=14, fontweight="bold")
    ax.invert_yaxis()
    plt.tight_layout()

    if save_path is None:
        safe_name = model_name.lower().replace(" ", "_")
        save_path = os.path.join(PLOTS_DIR, f"feature_importance_{safe_name}.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Feature importance plot saved to {save_path}")
    return save_path


def plot_correlation_matrix(df: pd.DataFrame, save_path: str = None):
    """Plot feature-to-BP correlation matrix."""
    bp_cols = []
    if "systolic_bp" in df.columns:
        bp_cols = ["systolic_bp", "diastolic_bp"]
    elif "raw_systolic_bp" in df.columns:
        bp_cols = ["raw_systolic_bp", "raw_diastolic_bp"]

    cols = FEATURE_NAMES + bp_cols
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                square=True, linewidths=0.5, ax=ax, vmin=-1, vmax=1)
    ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    if save_path is None:
        save_path = os.path.join(PLOTS_DIR, "correlation_matrix.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Correlation matrix saved to {save_path}")
    return save_path


# =============================================================================
# Regression Feature Importance / Coefficients
# =============================================================================

def print_regression_feature_importance(regressor, regressor_name: str = "Regressor",
                                        save_path: str = None):
    """
    Print and plot feature importance or coefficients for the regression model.

    Supports:
      - Tree-based models (feature_importances_ via MultiOutputRegressor)
      - Linear models (coef_ via MultiOutputRegressor)

    For MultiOutputRegressor, each estimator has its own importances/coefficients:
      estimators_[0] = SBP model, estimators_[1] = DBP model.
    """
    # Get the inner regressor (after StandardScaler in pipeline)
    inner = regressor.named_steps.get("regressor", None)
    if inner is None:
        print(f"  {regressor_name}: no 'regressor' step found in pipeline. Skipping.")
        return None

    # MultiOutputRegressor wraps individual estimators
    if not hasattr(inner, "estimators_"):
        print(f"  {regressor_name}: not a MultiOutputRegressor. Skipping.")
        return None

    sbp_estimator = inner.estimators_[0]  # SBP model
    dbp_estimator = inner.estimators_[1]  # DBP model

    has_importances = hasattr(sbp_estimator, "feature_importances_")
    has_coefficients = hasattr(sbp_estimator, "coef_")

    if not has_importances and not has_coefficients:
        print(f"  {regressor_name}: no feature_importances_ or coef_ available. Skipping.")
        return None

    print(f"\n  Regression Feature Analysis -- {regressor_name}")
    print("  " + "-" * 65)

    if has_coefficients:
        _print_linear_coefficients(sbp_estimator, dbp_estimator, regressor_name)
    if has_importances:
        path = _plot_regression_importances(sbp_estimator, dbp_estimator,
                                            regressor_name, save_path)
        return path

    return None


def _print_linear_coefficients(sbp_est, dbp_est, model_name: str):
    """Print regression coefficients for linear models."""
    sbp_coefs = sbp_est.coef_
    dbp_coefs = dbp_est.coef_

    print(f"\n  {'Feature':<20s} {'SBP Coef':>10s} {'DBP Coef':>10s} {'Interpretation'}")
    print("  " + "-" * 65)
    for i, fname in enumerate(FEATURE_NAMES):
        sbp_c = sbp_coefs[i]
        dbp_c = dbp_coefs[i]
        # Interpretation: positive = increases BP
        direction = "++ BP" if (sbp_c > 0 and dbp_c > 0) else (
            "-- BP" if (sbp_c < 0 and dbp_c < 0) else "mixed"
        )
        print(f"  {fname:<20s} {sbp_c:>10.4f} {dbp_c:>10.4f} {direction}")
    print("  " + "-" * 65)

    if hasattr(sbp_est, "intercept_"):
        print(f"  {'Intercept':<20s} {sbp_est.intercept_:>10.4f} {dbp_est.intercept_:>10.4f}")


def _plot_regression_importances(sbp_est, dbp_est, model_name: str,
                                 save_path: str = None):
    """Plot feature importances for tree-based regression models."""
    sbp_imp = sbp_est.feature_importances_
    dbp_imp = dbp_est.feature_importances_

    print(f"\n  {'Feature':<20s} {'SBP Imp':>10s} {'DBP Imp':>10s} {'Avg Imp':>10s}")
    print("  " + "-" * 55)
    avg_imp = (sbp_imp + dbp_imp) / 2
    for i in np.argsort(avg_imp)[::-1]:
        print(f"  {FEATURE_NAMES[i]:<20s} {sbp_imp[i]:>10.4f} {dbp_imp[i]:>10.4f} {avg_imp[i]:>10.4f}")
    print("  " + "-" * 55)

    # Plot grouped bar chart
    x = np.arange(len(FEATURE_NAMES))
    width = 0.35
    order = np.argsort(avg_imp)[::-1]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.barh(x - width/2, sbp_imp[order], width, label="SBP", color="#e74c3c")
    ax.barh(x + width/2, dbp_imp[order], width, label="DBP", color="#3498db")
    ax.set_yticks(x)
    ax.set_yticklabels([FEATURE_NAMES[i] for i in order])
    ax.set_xlabel("Feature Importance", fontsize=12)
    ax.set_title(f"Regression Feature Importance -- {model_name}", fontsize=14, fontweight="bold")
    ax.legend()
    ax.invert_yaxis()
    plt.tight_layout()

    if save_path is None:
        safe_name = model_name.lower().replace(" ", "_")
        save_path = os.path.join(PLOTS_DIR, f"regression_importance_{safe_name}.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Regression importance plot saved to {save_path}")
    return save_path


# =============================================================================
# Regression Diagnostic Plots
# =============================================================================

def plot_predicted_vs_actual(regressor, X_test, raw_sbp_test, raw_dbp_test,
                             regressor_name: str = "Regressor",
                             save_path: str = None):
    """
    Plot predicted vs actual BP scatter plots for SBP and DBP.

    Includes perfect prediction line (y=x) and R-squared annotation.
    """
    preds = regressor.predict(X_test)
    pred_sbp = preds[:, 0]
    pred_dbp = preds[:, 1]

    actual_sbp = np.asarray(raw_sbp_test).flatten()
    actual_dbp = np.asarray(raw_dbp_test).flatten()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, actual, pred, label, color in [
        (axes[0], actual_sbp, pred_sbp, "Systolic BP", "#e74c3c"),
        (axes[1], actual_dbp, pred_dbp, "Diastolic BP", "#3498db"),
    ]:
        ax.scatter(actual, pred, alpha=0.3, s=15, color=color, edgecolors="none")
        lo = min(actual.min(), pred.min())
        hi = max(actual.max(), pred.max())
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.5, label="Perfect prediction")

        ss_res = np.sum((actual - pred) ** 2)
        ss_tot = np.sum((actual - np.mean(actual)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        ax.text(0.05, 0.92, f"R2 = {r2:.4f}", transform=ax.transAxes,
                fontsize=11, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.8))

        ax.set_xlabel(f"Actual {label} (raw)", fontsize=11)
        ax.set_ylabel(f"Predicted {label} (raw)", fontsize=11)
        ax.set_title(f"Predicted vs Actual -- {label}", fontsize=13, fontweight="bold")
        ax.legend(loc="lower right")
        ax.set_aspect("equal", adjustable="box")

    plt.suptitle(f"Regression Scatter -- {regressor_name}", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path is None:
        safe_name = regressor_name.lower().replace(" ", "_")
        save_path = os.path.join(PLOTS_DIR, f"predicted_vs_actual_{safe_name}.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Predicted vs actual plot saved to {save_path}")
    return save_path


def plot_residuals(regressor, X_test, raw_sbp_test, raw_dbp_test,
                   regressor_name: str = "Regressor",
                   save_path: str = None):
    """
    Plot regression residual distributions for SBP and DBP.

    Includes histogram, zero line, mean/std annotations.
    """
    preds = regressor.predict(X_test)
    pred_sbp = preds[:, 0]
    pred_dbp = preds[:, 1]

    actual_sbp = np.asarray(raw_sbp_test).flatten()
    actual_dbp = np.asarray(raw_dbp_test).flatten()

    residuals_sbp = actual_sbp - pred_sbp
    residuals_dbp = actual_dbp - pred_dbp

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, residuals, label, color in [
        (axes[0], residuals_sbp, "Systolic BP", "#e74c3c"),
        (axes[1], residuals_dbp, "Diastolic BP", "#3498db"),
    ]:
        ax.hist(residuals, bins=40, color=color, alpha=0.7, edgecolor="black", linewidth=0.5)
        ax.axvline(0, color="black", linestyle="--", linewidth=1.5)
        ax.axvline(residuals.mean(), color="orange", linestyle="-", linewidth=1.5, label="Mean")

        mean_r = residuals.mean()
        std_r = residuals.std()
        ax.text(0.65, 0.92, f"Mean: {mean_r:.2f}\nStd:  {std_r:.2f}",
                transform=ax.transAxes, fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))

        ax.set_xlabel("Residual (Actual - Predicted)", fontsize=11)
        ax.set_ylabel("Count", fontsize=11)
        ax.set_title(f"Residual Distribution -- {label}", fontsize=13, fontweight="bold")
        ax.legend()

    plt.suptitle(f"Residual Analysis -- {regressor_name}", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path is None:
        safe_name = regressor_name.lower().replace(" ", "_")
        save_path = os.path.join(PLOTS_DIR, f"residuals_{safe_name}.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Residual plot saved to {save_path}")
    return save_path


def plot_error_vs_feature(regressor, X_test, raw_sbp_test, raw_dbp_test,
                          regressor_name: str = "Regressor",
                          save_path: str = None):
    """
    Plot absolute error vs each feature to identify weak regions.

    Each subplot shows the SBP absolute error against one feature,
    revealing where the model struggles most.
    """
    preds = regressor.predict(X_test)
    pred_sbp = preds[:, 0]
    actual_sbp = np.asarray(raw_sbp_test).flatten()
    abs_error = np.abs(actual_sbp - pred_sbp)

    X_arr = np.asarray(X_test)
    n_features = min(len(FEATURE_NAMES), X_arr.shape[1])

    n_cols = 4
    n_rows = (n_features + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    axes = axes.flatten()

    for i in range(n_features):
        ax = axes[i]
        ax.scatter(X_arr[:, i], abs_error, alpha=0.25, s=10, color="#9b59b6",
                   edgecolors="none")
        ax.set_xlabel(FEATURE_NAMES[i], fontsize=10)
        ax.set_ylabel("|SBP Error|", fontsize=10)
        ax.set_title(FEATURE_NAMES[i], fontsize=11, fontweight="bold")

        # Trend line
        z = np.polyfit(X_arr[:, i], abs_error, 1)
        p = np.poly1d(z)
        x_line = np.linspace(X_arr[:, i].min(), X_arr[:, i].max(), 50)
        ax.plot(x_line, p(x_line), "r-", linewidth=1.5, alpha=0.8)

    # Hide unused axes
    for j in range(n_features, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle(f"Error vs Feature Analysis -- {regressor_name}",
                 fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path is None:
        safe_name = regressor_name.lower().replace(" ", "_")
        save_path = os.path.join(PLOTS_DIR, f"error_vs_feature_{safe_name}.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Error vs feature plot saved to {save_path}")
    return save_path
