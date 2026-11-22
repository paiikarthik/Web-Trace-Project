# -*- coding: utf-8 -*-
"""
Created on Sat Nov 21 13:27:31 2026

@author: Karthik Pai
"""


"""
WEBTRUST: 13-MODEL GRAPH GENERATION AND AUTOMATIC ANALYSIS

Reads existing training outputs and generates:
1. Accuracy comparison
2. Multiple-metric comparison
3. ROC curves
4. Precision-Recall curves
5. Confusion matrices for all models
6. Calibration curves
7. Brier score and Expected Calibration Error comparison
8. False-positive and false-negative comparison
9. ML vs DL vs Hybrid family comparison
10. Validation vs test accuracy comparison (if validation file exists)
11. Deep-learning training and validation loss curves
12. Automatic written graph analysis

This script DOES NOT train models.
"""

import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    roc_auc_score,
    average_precision_score,
)
from sklearn.calibration import calibration_curve

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

# Change this path if your output folder is somewhere else.
BASE_DIR = Path(
    r"C:\Users\Karthik Pai\Documents\WebTrust"
)

RESULTS_DIR = BASE_DIR / "WebTrust_13_Model_Results"

TEST_RESULTS_FILE = (
    RESULTS_DIR / "results_domain_disjoint_13_models.csv"
)

VALIDATION_RESULTS_FILE = (
    RESULTS_DIR / "results_validation_13_models.csv"
)

PREDICTIONS_FILE = (
    RESULTS_DIR / "test_predictions_all_13_models.csv"
)

HISTORY_FILE = (
    RESULTS_DIR / "deep_model_histories.json"
)

SELECTED_MODEL_FILE = (
    RESULTS_DIR / "selected_model_by_validation.json"
)

OUTPUT_DIR = RESULTS_DIR / "Graphs_Analysis"

# This must match the convention in your project:
# 1 = phishing
# 0 = legitimate
PHISHING_LABEL = 1

# Use 10 bins for Expected Calibration Error.
ECE_BINS = 10

# If the prediction CSV has no pred_<model> columns,
# predictions are derived from probability >= this threshold.
DEFAULT_THRESHOLD = 0.50


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def normalize_name(name):
    """Convert column/model names to a comparable format."""
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def find_column(dataframe, possible_names):
    """Find a column using several possible column-name formats."""

    lookup = {
        normalize_name(column): column
        for column in dataframe.columns
    }

    for name in possible_names:
        key = normalize_name(name)

        if key in lookup:
            return lookup[key]

    return None


def safe_filename(name):
    """Create a filename-safe model name."""
    return re.sub(
        r"[^A-Za-z0-9]+",
        "_",
        str(name)
    ).strip("_")


def get_model_family(model_name):
    """Classify a model as ML, DL, or Hybrid."""

    name = str(model_name).lower()

    if any(term in name for term in [
        "soft voting",
        "hybrid",
        "ensemble",
        "rf +",
        "xgboost +",
        "svm +"
    ]):
        return "Hybrid"

    if any(term in name for term in [
        "cnn",
        "lstm",
        "attention",
        "dnn",
        "deep",
        "mlp",
        "neural"
    ]):
        return "DL"

    return "ML"


def calculate_ece(y_true, probabilities, bins=10):
    """
    Calculate Expected Calibration Error.

    Lower ECE generally indicates better probability calibration.
    """

    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    bin_edges = np.linspace(0, 1, bins + 1)

    ece = 0.0
    total = len(y_true)

    for i in range(bins):

        lower = bin_edges[i]
        upper = bin_edges[i + 1]

        if i == bins - 1:
            mask = (
                (probabilities >= lower) &
                (probabilities <= upper)
            )
        else:
            mask = (
                (probabilities >= lower) &
                (probabilities < upper)
            )

        if np.sum(mask) == 0:
            continue

        average_confidence = np.mean(probabilities[mask])
        actual_frequency = np.mean(y_true[mask])

        ece += (
            np.sum(mask) / total
        ) * abs(
            average_confidence - actual_frequency
        )

    return float(ece)


def read_json(path):
    """Read a JSON file safely."""

    if not path.exists():
        return {}

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    except Exception as error:
        print(f"Could not read {path.name}: {error}")
        return {}


def save_figure(filename):
    """Save the current Matplotlib figure."""

    path = OUTPUT_DIR / filename

    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {path.name}")


# ============================================================
# 3. LOAD EXISTING OUTPUT FILES
# ============================================================

def load_data():

    print("\n" + "=" * 75)
    print("WEBTRUST GRAPH GENERATION AND AUTOMATIC ANALYSIS")
    print("=" * 75)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    required_files = [
        TEST_RESULTS_FILE,
        PREDICTIONS_FILE
    ]

    for file_path in required_files:

        if not file_path.exists():
            raise FileNotFoundError(
                f"\nRequired file not found:\n{file_path}\n"
                "Check BASE_DIR and RESULTS_DIR in the configuration."
            )

    results = pd.read_csv(TEST_RESULTS_FILE)
    prediction_data = pd.read_csv(PREDICTIONS_FILE)

    validation_results = None

    if VALIDATION_RESULTS_FILE.exists():
        validation_results = pd.read_csv(
            VALIDATION_RESULTS_FILE
        )

    histories = read_json(HISTORY_FILE)
    selected_model_data = read_json(SELECTED_MODEL_FILE)

    model_column = find_column(
        results,
        ["Model", "model", "Model_Name", "Algorithm"]
    )

    if model_column is None:
        raise ValueError(
            "Could not find the model-name column in "
            "results_domain_disjoint_13_models.csv"
        )

    results = results.copy()
    results["Model"] = results[model_column].astype(str)

    y_column = find_column(
        prediction_data,
        [
            "y_true_phishing_1",
            "y_true",
            "target",
            "label",
            "actual"
        ]
    )

    if y_column is None:
        raise ValueError(
            "Could not find the true-label column in "
            "test_predictions_all_13_models.csv"
        )

    y_test = prediction_data[y_column].to_numpy().astype(int)

    if not set(np.unique(y_test)).issubset({0, 1}):
        raise ValueError(
            "The true labels must use binary encoding: "
            "0 = legitimate, 1 = phishing."
        )

    print(f"\nTest samples: {len(y_test):,}")
    print(f"Models found: {len(results)}")
    print(f"Phishing samples: {np.sum(y_test == 1):,}")
    print(f"Legitimate samples: {np.sum(y_test == 0):,}")

    return (
        results,
        validation_results,
        prediction_data,
        y_test,
        histories,
        selected_model_data
    )


# ============================================================
# 4. LOAD MODEL PROBABILITIES AND PREDICTIONS
# ============================================================

def load_model_predictions(results, prediction_data, y_test):

    probabilities = {}
    predictions = {}

    for model_name in results["Model"]:

        safe_name = safe_filename(model_name)

        probability_column = "p_" + safe_name
        prediction_column = "pred_" + safe_name

        if probability_column not in prediction_data.columns:

            raise ValueError(
                f"\nMissing probability column: {probability_column}\n"
                f"Model: {model_name}\n"
                "Check that the prediction CSV contains probabilities "
                "for every model."
            )

        model_probabilities = (
            prediction_data[probability_column]
            .to_numpy(dtype=float)
        )

        if not np.all(np.isfinite(model_probabilities)):
            raise ValueError(
                f"Non-finite probabilities found for {model_name}"
            )

        if np.any(model_probabilities < 0) or np.any(
            model_probabilities > 1
        ):
            raise ValueError(
                f"Probabilities outside [0, 1] for {model_name}"
            )

        probabilities[model_name] = model_probabilities

        # Prefer the saved predictions from the training pipeline.
        # This preserves the original decision threshold.
        if prediction_column in prediction_data.columns:

            model_predictions = (
                prediction_data[prediction_column]
                .to_numpy(dtype=int)
            )

        else:
            # Fallback only if saved class predictions are unavailable.
            model_predictions = (
                model_probabilities >= DEFAULT_THRESHOLD
            ).astype(int)

        predictions[model_name] = model_predictions

    return probabilities, predictions


# ============================================================
# 5. NORMALIZE METRIC COLUMN NAMES
# ============================================================

def prepare_metrics(results, y_test, probabilities, predictions):

    metric_aliases = {
        "Accuracy": [
            "accuracy", "acc"
        ],
        "Precision": [
            "precision", "prec"
        ],
        "Recall": [
            "recall", "sensitivity", "tpr"
        ],
        "Specificity": [
            "specificity", "tnr"
        ],
        "F1": [
            "f1", "f1_score"
        ],
        "ROC_AUC": [
            "roc_auc", "auc", "rocauc"
        ],
        "PR_AUC": [
            "pr_auc", "average_precision", "ap",
            "prauc", "auc_pr"
        ],
        "Brier": [
            "brier", "brier_score", "brier_loss"
        ]
    }

    metrics = pd.DataFrame()
    metrics["Model"] = results["Model"].values

    for standard_name, aliases in metric_aliases.items():

        column = find_column(results, aliases)

        if column is not None:
            metrics[standard_name] = pd.to_numeric(
                results[column],
                errors="coerce"
            )

    # Recalculate essential metrics from saved predictions.
    # This also provides values if a metric column is missing.
    for model_name in results["Model"]:

        y_pred = predictions[model_name]
        y_prob = probabilities[model_name]

        if "Accuracy" not in metrics.columns:
            metrics["Accuracy"] = np.nan

        if "Precision" not in metrics.columns:
            metrics["Precision"] = np.nan

        if "Recall" not in metrics.columns:
            metrics["Recall"] = np.nan

        if "F1" not in metrics.columns:
            metrics["F1"] = np.nan

        if "ROC_AUC" not in metrics.columns:
            metrics["ROC_AUC"] = np.nan

        if "PR_AUC" not in metrics.columns:
            metrics["PR_AUC"] = np.nan

        if "Brier" not in metrics.columns:
            metrics["Brier"] = np.nan

        if "Specificity" not in metrics.columns:
            metrics["Specificity"] = np.nan

        index = metrics.index[
            metrics["Model"] == model_name
        ][0]

        cm = confusion_matrix(
            y_test,
            y_pred,
            labels=[0, 1]
        )

        tn, fp, fn, tp = cm.ravel()

        calculated = {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(
                y_test, y_pred, zero_division=0
            ),
            "Recall": recall_score(
                y_test, y_pred, zero_division=0
            ),
            "F1": f1_score(
                y_test, y_pred, zero_division=0
            ),
            "Specificity": (
                tn / (tn + fp)
                if (tn + fp) > 0 else 0
            ),
            "ROC_AUC": roc_auc_score(y_test, y_prob),
            "PR_AUC": average_precision_score(y_test, y_prob),
            "Brier": np.mean((y_prob - y_test) ** 2)
        }

        for metric_name, value in calculated.items():

            if pd.isna(metrics.loc[index, metric_name]):
                metrics.loc[index, metric_name] = value

    metrics["ECE"] = [
        calculate_ece(
            y_test,
            probabilities[model_name],
            ECE_BINS
        )
        for model_name in metrics["Model"]
    ]

    metrics["Family"] = metrics["Model"].apply(
        get_model_family
    )

    return metrics


# ============================================================
# 6. GRAPH 1: ACCURACY COMPARISON
# ============================================================

def graph_accuracy(metrics):

    data = metrics.sort_values(
        "Accuracy",
        ascending=False
    )

    plt.figure(figsize=(15, 7))

    bars = plt.bar(
        data["Model"],
        data["Accuracy"]
    )

    plt.title(
        "Accuracy Comparison - All 13 WebTrust Models",
        fontsize=15
    )

    plt.ylabel("Accuracy")
    plt.xlabel("Model")

    plt.xticks(rotation=55, ha="right")
    plt.ylim(0, 1.05)
    plt.grid(axis="y", alpha=0.3)

    for bar, value in zip(bars, data["Accuracy"]):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{value:.3f}",
            ha="center",
            fontsize=8
        )

    save_figure("01_accuracy_all_13_models.png")


# ============================================================
# 7. GRAPH 2: ALL IMPORTANT METRICS
# ============================================================

def graph_all_metrics(metrics):

    selected_metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "Specificity",
        "F1",
        "ROC_AUC",
        "PR_AUC"
    ]

    available_metrics = [
        metric
        for metric in selected_metrics
        if metric in metrics.columns
    ]

    data = metrics.set_index("Model")

    plt.figure(figsize=(17, 9))

    data[available_metrics].plot(
        kind="bar",
        ax=plt.gca(),
        width=0.85
    )

    plt.title(
        "Comprehensive Performance Comparison - 13 Models",
        fontsize=15
    )

    plt.ylabel("Metric Score")
    plt.xlabel("Model")
    plt.ylim(0, 1.05)

    plt.xticks(rotation=55, ha="right")
    plt.legend(
        loc="lower left",
        bbox_to_anchor=(1.01, 0)
    )

    plt.grid(axis="y", alpha=0.3)

    save_figure("02_all_metrics_comparison.png")


# ============================================================
# 8. GRAPH 3: ROC CURVES
# ============================================================

def graph_roc_curves(y_test, probabilities):

    plt.figure(figsize=(11, 8))

    for model_name, y_prob in probabilities.items():

        fpr, tpr, _ = roc_curve(
            y_test,
            y_prob
        )

        auc_value = roc_auc_score(
            y_test,
            y_prob
        )

        plt.plot(
            fpr,
            tpr,
            linewidth=1.5,
            label=f"{model_name} (AUC={auc_value:.3f})"
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.title("ROC Curves - All 13 Models")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.legend(
        loc="lower right",
        fontsize=7
    )

    plt.grid(alpha=0.3)

    save_figure("03_roc_all_13_models.png")


# ============================================================
# 9. GRAPH 4: PRECISION-RECALL CURVES
# ============================================================

def graph_pr_curves(y_test, probabilities):

    plt.figure(figsize=(11, 8))

    for model_name, y_prob in probabilities.items():

        precision, recall, _ = precision_recall_curve(
            y_test,
            y_prob
        )

        ap = average_precision_score(
            y_test,
            y_prob
        )

        plt.plot(
            recall,
            precision,
            linewidth=1.5,
            label=f"{model_name} (AP={ap:.3f})"
        )

    baseline = np.mean(y_test)

    plt.axhline(
        baseline,
        linestyle="--",
        label=f"Positive-class baseline={baseline:.3f}"
    )

    plt.title("Precision-Recall Curves - All 13 Models")
    plt.xlabel("Recall")
    plt.ylabel("Precision")

    plt.legend(
        loc="lower left",
        fontsize=7
    )

    plt.grid(alpha=0.3)

    save_figure("04_precision_recall_all_13_models.png")


# ============================================================
# 10. GRAPH 5: CONFUSION MATRICES FOR ALL MODELS
# ============================================================

def graph_confusion_matrices(
    y_test,
    predictions,
    metrics
):

    model_names = list(predictions.keys())

    columns = 4
    rows = int(np.ceil(len(model_names) / columns))

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(17, rows * 4)
    )

    axes = np.array(axes).reshape(-1)

    individual_dir = OUTPUT_DIR / "individual_confusion_matrices"
    individual_dir.mkdir(exist_ok=True)

    for index, model_name in enumerate(model_names):

        y_pred = predictions[model_name]

        cm = confusion_matrix(
            y_test,
            y_pred,
            labels=[0, 1]
        )

        tn, fp, fn, tp = cm.ravel()

        row_sums = cm.sum(axis=1, keepdims=True)

        normalized = np.divide(
            cm,
            row_sums,
            out=np.zeros_like(cm, dtype=float),
            where=row_sums != 0
        )

        ax = axes[index]

        image = ax.imshow(
            normalized,
            vmin=0,
            vmax=1
        )

        ax.set_title(model_name, fontsize=9)

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels([
            "Legitimate",
            "Phishing"
        ])

        ax.set_yticklabels([
            "Legitimate",
            "Phishing"
        ])

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        for i in range(2):
            for j in range(2):

                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:,}\n({normalized[i, j]:.1%})",
                    ha="center",
                    va="center",
                    fontsize=8
                )

        # Save each model's confusion matrix separately.
        fig_single, ax_single = plt.subplots(figsize=(6, 5))

        ax_single.imshow(
            normalized,
            vmin=0,
            vmax=1
        )

        ax_single.set_title(
            f"Confusion Matrix - {model_name}"
        )

        ax_single.set_xticks([0, 1])
        ax_single.set_yticks([0, 1])

        ax_single.set_xticklabels([
            "Legitimate",
            "Phishing"
        ])

        ax_single.set_yticklabels([
            "Legitimate",
            "Phishing"
        ])

        ax_single.set_xlabel("Predicted")
        ax_single.set_ylabel("Actual")

        for i in range(2):
            for j in range(2):

                ax_single.text(
                    j,
                    i,
                    f"{cm[i, j]:,}\n({normalized[i, j]:.1%})",
                    ha="center",
                    va="center"
                )

        fig_single.tight_layout()

        fig_single.savefig(
            individual_dir /
            f"{safe_filename(model_name)}_confusion_matrix.png",
            dpi=300
        )

        plt.close(fig_single)

    # Hide unused subplot positions.
    for index in range(len(model_names), len(axes)):
        axes[index].axis("off")

    fig.suptitle(
        "Normalized Confusion Matrices - All 13 Models",
        fontsize=16
    )

    fig.tight_layout(rect=[0, 0, 1, 0.97])

    fig.savefig(
        OUTPUT_DIR / "05_confusion_matrices_all_13_models.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved: 05_confusion_matrices_all_13_models.png")
    print("Saved: individual confusion matrices")


# ============================================================
# 11. GRAPH 6: CALIBRATION CURVES
# ============================================================

def graph_calibration(y_test, probabilities):

    plt.figure(figsize=(11, 8))

    for model_name, y_prob in probabilities.items():

        fraction_positive, mean_predicted = calibration_curve(
            y_test,
            y_prob,
            n_bins=10,
            strategy="uniform"
        )

        plt.plot(
            mean_predicted,
            fraction_positive,
            marker="o",
            markersize=3,
            linewidth=1.5,
            label=model_name
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect Calibration"
    )

    plt.title("Calibration Curves - All 13 Models")
    plt.xlabel("Mean Predicted Phishing Probability")
    plt.ylabel("Observed Phishing Frequency")

    plt.legend(
        loc="best",
        fontsize=7
    )

    plt.grid(alpha=0.3)

    save_figure("06_calibration_curves_all_13_models.png")


# ============================================================
# 12. GRAPH 7: BRIER SCORE AND ECE
# ============================================================

def graph_calibration_errors(metrics):

    data = metrics.sort_values(
        "Brier",
        ascending=True
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(16, 7)
    )

    axes[0].bar(
        data["Model"],
        data["Brier"]
    )

    axes[0].set_title("Brier Score Comparison")
    axes[0].set_ylabel("Brier Score")
    axes[0].tick_params(
        axis="x",
        rotation=60,
        labelsize=8
    )
    axes[0].grid(axis="y", alpha=0.3)

    ece_data = metrics.sort_values(
        "ECE",
        ascending=True
    )

    axes[1].bar(
        ece_data["Model"],
        ece_data["ECE"]
    )

    axes[1].set_title("Expected Calibration Error Comparison")
    axes[1].set_ylabel("ECE")
    axes[1].tick_params(
        axis="x",
        rotation=60,
        labelsize=8
    )
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Probability Calibration Error Comparison",
        fontsize=15
    )

    save_figure("07_brier_and_ece_comparison.png")


# ============================================================
# 13. GRAPH 8: FALSE POSITIVES AND FALSE NEGATIVES
# ============================================================

def graph_detection_errors(
    y_test,
    predictions
):

    rows = []

    for model_name, y_pred in predictions.items():

        cm = confusion_matrix(
            y_test,
            y_pred,
            labels=[0, 1]
        )

        tn, fp, fn, tp = cm.ravel()

        rows.append({
            "Model": model_name,
            "False Positives": fp,
            "False Negatives": fn
        })

    error_data = pd.DataFrame(rows)

    error_data = error_data.sort_values(
        "False Negatives",
        ascending=True
    )

    error_data.to_csv(
        OUTPUT_DIR / "false_positive_false_negative_analysis.csv",
        index=False
    )

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(15, 11)
    )

    axes[0].bar(
        error_data["Model"],
        error_data["False Negatives"]
    )

    axes[0].set_title(
        "False Negatives - Phishing URLs Incorrectly Classified as Legitimate"
    )

    axes[0].set_ylabel("Number of False Negatives")
    axes[0].tick_params(
        axis="x",
        rotation=55
    )
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(
        error_data["Model"],
        error_data["False Positives"]
    )

    axes[1].set_title(
        "False Positives - Legitimate URLs Incorrectly Classified as Phishing"
    )

    axes[1].set_ylabel("Number of False Positives")
    axes[1].tick_params(
        axis="x",
        rotation=55
    )
    axes[1].grid(axis="y", alpha=0.3)

    save_figure("08_false_positive_false_negative_comparison.png")


# ============================================================
# 14. GRAPH 9: ML VS DL VS HYBRID
# ============================================================

def graph_model_families(metrics):

    family_metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "Specificity",
        "F1",
        "ROC_AUC",
        "PR_AUC"
    ]

    available = [
        metric
        for metric in family_metrics
        if metric in metrics.columns
    ]

    family_summary = (
        metrics.groupby("Family")[available]
        .mean()
        .reset_index()
    )

    family_summary.to_csv(
        OUTPUT_DIR / "model_family_comparison.csv",
        index=False
    )

    plot_data = family_summary.set_index("Family")

    plt.figure(figsize=(12, 7))

    plot_data.plot(
        kind="bar",
        ax=plt.gca()
    )

    plt.title(
        "Average Performance: ML vs DL vs Hybrid"
    )

    plt.ylabel("Mean Metric Score")
    plt.xlabel("Model Family")
    plt.ylim(0, 1.05)

    plt.xticks(rotation=0)
    plt.legend(
        loc="lower left",
        bbox_to_anchor=(1.01, 0)
    )

    plt.grid(axis="y", alpha=0.3)

    save_figure("09_ml_dl_hybrid_family_comparison.png")

    return family_summary


# ============================================================
# 15. GRAPH 10: VALIDATION VS TEST ACCURACY
# ============================================================

def graph_validation_vs_test(
    results,
    validation_results
):

    if validation_results is None:
        print(
            "Validation CSV not found. "
            "Skipping validation-vs-test graph."
        )
        return

    test_accuracy_column = find_column(
        results,
        ["accuracy", "acc"]
    )

    validation_accuracy_column = find_column(
        validation_results,
        ["accuracy", "acc"]
    )

    test_model_column = find_column(
        results,
        ["Model", "model", "Model_Name", "Algorithm"]
    )

    validation_model_column = find_column(
        validation_results,
        ["Model", "model", "Model_Name", "Algorithm"]
    )

    if any(value is None for value in [
        test_accuracy_column,
        validation_accuracy_column,
        test_model_column,
        validation_model_column
    ]):
        print(
            "Could not match model/accuracy columns. "
            "Skipping validation-vs-test graph."
        )
        return

    test_data = results[
        [test_model_column, test_accuracy_column]
    ].copy()

    validation_data = validation_results[
        [validation_model_column, validation_accuracy_column]
    ].copy()

    test_data.columns = ["Model", "Test Accuracy"]
    validation_data.columns = ["Model", "Validation Accuracy"]

    comparison = pd.merge(
        validation_data,
        test_data,
        on="Model",
        how="inner"
    )

    if comparison.empty:
        print(
            "No matching models found in validation and test CSVs."
        )
        return

    comparison.to_csv(
        OUTPUT_DIR / "validation_vs_test_accuracy.csv",
        index=False
    )

    comparison = comparison.set_index("Model")

    plt.figure(figsize=(15, 7))

    comparison.plot(
        kind="bar",
        ax=plt.gca()
    )

    plt.title(
        "Validation vs Domain-Disjoint Test Accuracy"
    )

    plt.ylabel("Accuracy")
    plt.xlabel("Model")
    plt.ylim(0, 1.05)

    plt.xticks(rotation=55, ha="right")
    plt.legend(loc="lower left")
    plt.grid(axis="y", alpha=0.3)

    save_figure("10_validation_vs_test_accuracy.png")


# ============================================================
# 16. GRAPH 11: DEEP LEARNING TRAINING CURVES
# ============================================================

def extract_history_values(history, possible_names):

    if not isinstance(history, dict):
        return None

    normalized = {
        normalize_name(key): value
        for key, value in history.items()
    }

    for name in possible_names:

        key = normalize_name(name)

        if key in normalized:
            value = normalized[key]

            if isinstance(value, (list, tuple)):
                return list(value)

    return None


def graph_training_histories(histories):

    if not isinstance(histories, dict) or not histories:
        print("No deep-learning history data found. Skipping loss curves.")
        return

    plot_items = []

    for model_name, history in histories.items():

        if not isinstance(history, dict):
            continue

        train_loss = extract_history_values(
            history,
            [
                "train_loss",
                "training_loss",
                "loss"
            ]
        )

        val_loss = extract_history_values(
            history,
            [
                "val_loss",
                "validation_loss",
                "valid_loss"
            ]
        )

        if train_loss is None and val_loss is None:
            continue

        plot_items.append(
            (model_name, train_loss, val_loss)
        )

    if not plot_items:
        print(
            "Could not identify train/validation loss arrays "
            "in the history JSON."
        )
        return

    columns = 2
    rows = int(np.ceil(len(plot_items) / columns))

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(15, rows * 4)
    )

    axes = np.array(axes).reshape(-1)

    for index, (model_name, train_loss, val_loss) in enumerate(
        plot_items
    ):

        ax = axes[index]

        if train_loss is not None:
            ax.plot(
                range(1, len(train_loss) + 1),
                train_loss,
                label="Training Loss"
            )

        if val_loss is not None:
            ax.plot(
                range(1, len(val_loss) + 1),
                val_loss,
                label="Validation Loss"
            )

        ax.set_title(model_name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(alpha=0.3)

    for index in range(len(plot_items), len(axes)):
        axes[index].axis("off")

    fig.suptitle(
        "Deep Learning Training and Validation Loss",
        fontsize=15
    )

    fig.tight_layout(rect=[0, 0, 1, 0.97])

    fig.savefig(
        OUTPUT_DIR / "11_deep_learning_training_curves.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved: 11_deep_learning_training_curves.png")


# ============================================================
# 17. AUTOMATIC GRAPH ANALYSIS
# ============================================================

def generate_automatic_analysis(
    metrics,
    y_test,
    probabilities,
    predictions,
    family_summary,
    selected_model_data
):

    report = []

    report.append("=" * 80)
    report.append("WEBTRUST - AUTOMATIC GRAPH AND MODEL ANALYSIS")
    report.append("=" * 80)

    report.append("")
    report.append("1. DATASET AND EVALUATION INFORMATION")
    report.append("-" * 80)

    report.append(f"Total test samples: {len(y_test):,}")
    report.append(
        f"Legitimate samples: {np.sum(y_test == 0):,}"
    )
    report.append(
        f"Phishing samples: {np.sum(y_test == 1):,}"
    )
    report.append(
        f"Number of evaluated models: {len(metrics)}"
    )

    report.append("")
    report.append("2. MODEL SELECTED USING VALIDATION")
    report.append("-" * 80)

    selected_model = None

    if isinstance(selected_model_data, dict):

        for key in [
            "selected_model",
            "model",
            "best_model",
            "Model"
        ]:

            if key in selected_model_data:
                selected_model = selected_model_data[key]
                break

        if selected_model is None and len(selected_model_data) == 1:
            selected_model = next(
                iter(selected_model_data.values())
            )

    if selected_model is not None:
        report.append(
            f"Validation-selected model: {selected_model}"
        )
    else:
        report.append(
            "Selected model could not be extracted from JSON. "
            "Check selected_model_by_validation.json."
        )

    report.append(
        "Important: Test results are descriptive. "
        "Do not select or tune a model using the final test set."
    )

    report.append("")
    report.append("3. BEST TEST METRICS (DESCRIPTIVE)")
    report.append("-" * 80)

    for metric_name, direction in [
        ("Accuracy", "max"),
        ("Precision", "max"),
        ("Recall", "max"),
        ("Specificity", "max"),
        ("F1", "max"),
        ("ROC_AUC", "max"),
        ("PR_AUC", "max"),
        ("Brier", "min"),
        ("ECE", "min")
    ]:

        if metric_name not in metrics.columns:
            continue

        valid = metrics.dropna(
            subset=[metric_name]
        )

        if valid.empty:
            continue

        if direction == "max":
            best = valid.loc[
                valid[metric_name].idxmax()
            ]
        else:
            best = valid.loc[
                valid[metric_name].idxmin()
            ]

        report.append(
            f"{metric_name}: {best['Model']} "
            f"({best[metric_name]:.4f})"
        )

    report.append("")
    report.append("4. FALSE NEGATIVE ANALYSIS")
    report.append("-" * 80)

    error_rows = []

    for model_name, y_pred in predictions.items():

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            y_pred,
            labels=[0, 1]
        ).ravel()

        error_rows.append({
            "Model": model_name,
            "FN": fn,
            "FP": fp,
            "TP": tp,
            "TN": tn
        })

    error_data = pd.DataFrame(error_rows)

    lowest_fn = error_data.loc[
        error_data["FN"].idxmin()
    ]

    highest_fn = error_data.loc[
        error_data["FN"].idxmax()
    ]

    report.append(
        f"Fewest missed phishing URLs: {lowest_fn['Model']} "
        f"({int(lowest_fn['FN']):,} false negatives)"
    )

    report.append(
        f"Most missed phishing URLs: {highest_fn['Model']} "
        f"({int(highest_fn['FN']):,} false negatives)"
    )

    report.append(
        "False negatives are phishing URLs classified as legitimate. "
        "They are especially important in a phishing-detection system."
    )

    report.append("")
    report.append("5. FALSE POSITIVE ANALYSIS")
    report.append("-" * 80)

    lowest_fp = error_data.loc[
        error_data["FP"].idxmin()
    ]

    highest_fp = error_data.loc[
        error_data["FP"].idxmax()
    ]

    report.append(
        f"Fewest false alarms: {lowest_fp['Model']} "
        f"({int(lowest_fp['FP']):,} false positives)"
    )

    report.append(
        f"Most false alarms: {highest_fp['Model']} "
        f"({int(highest_fp['FP']):,} false positives)"
    )

    report.append(
        "False positives are legitimate URLs incorrectly flagged as phishing. "
        "They can reduce user trust in the system."
    )

    report.append("")
    report.append("6. PRECISION AND RECALL INTERPRETATION")
    report.append("-" * 80)

    best_recall = metrics.loc[
        metrics["Recall"].idxmax()
    ]

    best_precision = metrics.loc[
        metrics["Precision"].idxmax()
    ]

    report.append(
        f"Highest recall: {best_recall['Model']} "
        f"({best_recall['Recall']:.4f})"
    )

    report.append(
        f"Highest precision: {best_precision['Model']} "
        f"({best_precision['Precision']:.4f})"
    )

    report.append(
        "High precision means fewer legitimate URLs are incorrectly "
        "flagged among predicted phishing URLs. High recall means "
        "more actual phishing URLs are detected."
    )

    report.append(
        "For WebTrust, do not evaluate models using accuracy alone. "
        "Pay particular attention to phishing recall and false negatives."
    )

    report.append("")
    report.append("7. PROBABILITY CALIBRATION")
    report.append("-" * 80)

    best_brier = metrics.loc[
        metrics["Brier"].idxmin()
    ]

    best_ece = metrics.loc[
        metrics["ECE"].idxmin()
    ]

    report.append(
        f"Lowest Brier score: {best_brier['Model']} "
        f"({best_brier['Brier']:.4f})"
    )

    report.append(
        f"Lowest ECE: {best_ece['Model']} "
        f"({best_ece['ECE']:.4f})"
    )

    report.append(
        "Lower Brier and ECE values generally indicate better "
        "probability calibration. Neither metric alone proves that "
        "the trust score is reliable."
    )

    report.append(
        "Inspect the calibration curves and evaluate calibration "
        "on genuinely independent external data before presenting "
        "the probability as a dependable 0-100 trust score."
    )

    report.append("")
    report.append("8. ML VS DL VS HYBRID COMPARISON")
    report.append("-" * 80)

    for _, row in family_summary.iterrows():

        report.append(
            f"{row['Family']} family:"
        )

        for metric_name in [
            "Accuracy",
            "Precision",
            "Recall",
            "F1",
            "ROC_AUC",
            "PR_AUC"
        ]:

            if metric_name in family_summary.columns:
                report.append(
                    f"  {metric_name}: {row[metric_name]:.4f}"
                )

    report.append(
        "Family averages are descriptive. They do not prove that "
        "one model family is statistically superior."
    )

    report.append("")
    report.append("9. TOP FIVE MODELS BY TEST ROC-AUC")
    report.append("-" * 80)

    top_five = metrics.sort_values(
        "ROC_AUC",
        ascending=False
    ).head(5)

    for rank, (_, row) in enumerate(
        top_five.iterrows(),
        start=1
    ):

        report.append(
            f"{rank}. {row['Model']} - "
            f"ROC-AUC: {row['ROC_AUC']:.4f}, "
            f"Accuracy: {row['Accuracy']:.4f}, "
            f"Recall: {row['Recall']:.4f}, "
            f"F1: {row['F1']:.4f}"
        )

    report.append("")
    report.append("10. RESEARCH LIMITATIONS AND NEXT STEPS")
    report.append("-" * 80)

    report.append(
        "1. Use the validation set for model selection, not the final test set."
    )

    report.append(
        "2. Conduct independent external validation using a separate "
        "dataset with different sources and collection periods."
    )

    report.append(
        "3. Investigate false-negative phishing URLs to identify "
        "patterns the models fail to detect."
    )

    report.append(
        "4. Evaluate probability calibration using calibration curves, "
        "Brier score, ECE and log loss."
    )

    report.append(
        "5. Repeat experiments with multiple random seeds and report "
        "confidence intervals before claiming model superiority."
    )

    report.append(
        "6. Evaluate inference latency and memory usage if the system "
        "is intended for real-time URL checking."
    )

    report.append(
        "7. Do not claim external generalization unless independent "
        "external testing has actually been completed."
    )

    report.append("")
    report.append("=" * 80)
    report.append("END OF AUTOMATIC ANALYSIS")
    report.append("=" * 80)

    report_text = "\n".join(report)

    report_path = (
        OUTPUT_DIR / "automatic_graph_analysis.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report_text)

    print("\n" + report_text)

    print(
        f"\nAutomatic report saved to:\n{report_path}"
    )


# ============================================================
# 18. SAVE COMBINED ANALYSIS TABLE
# ============================================================

def save_analysis_tables(metrics):

    metrics = metrics.sort_values(
        "ROC_AUC",
        ascending=False
    )

    metrics.to_csv(
        OUTPUT_DIR / "complete_13_model_analysis.csv",
        index=False
    )

    print(
        "\nSaved: complete_13_model_analysis.csv"
    )


# ============================================================
# 19. MAIN EXECUTION
# ============================================================

def main():

    (
        results,
        validation_results,
        prediction_data,
        y_test,
        histories,
        selected_model_data
    ) = load_data()

    probabilities, predictions = load_model_predictions(
        results,
        prediction_data,
        y_test
    )

    metrics = prepare_metrics(
        results,
        y_test,
        probabilities,
        predictions
    )

    print("\nGenerating graphs...\n")

    graph_accuracy(metrics)

    graph_all_metrics(metrics)

    graph_roc_curves(
        y_test,
        probabilities
    )

    graph_pr_curves(
        y_test,
        probabilities
    )

    graph_confusion_matrices(
        y_test,
        predictions,
        metrics
    )

    graph_calibration(
        y_test,
        probabilities
    )

    graph_calibration_errors(metrics)

    graph_detection_errors(
        y_test,
        predictions
    )

    family_summary = graph_model_families(
        metrics
    )

    graph_validation_vs_test(
        results,
        validation_results
    )

    graph_training_histories(
        histories
    )

    save_analysis_tables(metrics)

    generate_automatic_analysis(
        metrics,
        y_test,
        probabilities,
        predictions,
        family_summary,
        selected_model_data
    )

    print("\n" + "=" * 75)
    print("WEBTRUST GRAPH GENERATION COMPLETED")
    print("=" * 75)

    print(f"\nAll outputs are saved in:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
