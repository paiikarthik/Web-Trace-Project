# -*- coding: utf-8 -*-
"""
Created on Tue Nov 24 13:51:39 2026

@author: Karthik Pai
"""


# -*- coding: utf-8 -*-
"""
WebTrust - Experiment 3
5-Fold Domain-Disjoint Cross-Validation + External Validation

Model:
    WebTrust v4 Character CNN-LSTM

Internal dataset:
    PhiUSIIL

External dataset:
    Independent labeled URL dataset

Labels:
    1 = Phishing
    0 = Legitimate

Important:
    - Cross-validation is performed only on internal data.
    - Domains are kept separate between training and testing.
    - Scaler is fitted only on the training partition.
    - Calibration is fitted only on the calibration partition.
    - External data is evaluated only once.
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import json
import time
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import torch

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    balanced_accuracy_score,
    brier_score_loss,
)

import webtrust_v4_repeated_domain_splits as base


# =====================================================================
# USER SETTINGS
# =====================================================================

EXTERNAL_CSV = (
    r"C:\Users\Karthik Pai\Documents\WebTrust\Dataset.csv"
)

EXTERNAL_URL_COLUMN = "url"
EXTERNAL_LABEL_COLUMN = "label"

# Numeric external label representing phishing.
EXTERNAL_PHISHING_VALUE = 1

# True for text labels such as phishing/legitimate.
EXTERNAL_LABELS_ARE_TEXT = False

TEXT_PHISHING_LABELS = {
    "phishing",
    "malicious",
    "malware",
    "bad",
    "1",
}

TEXT_LEGITIMATE_LABELS = {
    "legitimate",
    "benign",
    "safe",
    "good",
    "0",
}

RANDOM_SEED = 42

N_SPLITS = 5

OUTPUT_DIR = (
    Path(base.OUTPUT_DIR)
    / "External_Validation_CNNLSTM"
)


# =====================================================================
# REPRODUCIBILITY
# =====================================================================

def set_random_seed(seed=42):

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    base.RANDOM_SEED = seed
    base.set_seed(seed)


# =====================================================================
# METRICS
# =====================================================================

def compute_metrics(y_true, probabilities, threshold=0.5):

    y_true = np.asarray(y_true, dtype=int)

    probabilities = np.clip(
        np.asarray(probabilities, dtype=float),
        1e-7,
        1 - 1e-7,
    )

    predicted = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predicted,
        labels=[0, 1],
    ).ravel()

    return {
        "Threshold": float(threshold),

        "Accuracy": float(
            accuracy_score(y_true, predicted)
        ),

        "Precision": float(
            precision_score(
                y_true,
                predicted,
                zero_division=0,
            )
        ),

        "Recall_TPR": float(
            recall_score(
                y_true,
                predicted,
                zero_division=0,
            )
        ),

        "Specificity_TNR": float(
            tn / max(tn + fp, 1)
        ),

        "F1": float(
            f1_score(
                y_true,
                predicted,
                zero_division=0,
            )
        ),

        "Balanced_Accuracy": float(
            balanced_accuracy_score(
                y_true,
                predicted,
            )
        ),

        "ROC_AUC": float(
            roc_auc_score(
                y_true,
                probabilities,
            )
        ),

        "PR_AUC_AveragePrecision": float(
            average_precision_score(
                y_true,
                probabilities,
            )
        ),

        "Brier_Score": float(
            brier_score_loss(
                y_true,
                probabilities,
            )
        ),

        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),

        "FPR": float(
            fp / max(fp + tn, 1)
        ),

        "FNR": float(
            fn / max(fn + tp, 1)
        ),
    }


# =====================================================================
# EXTERNAL DATA LOADING
# =====================================================================

def load_external_csv(path):

    path = Path(path)

    if not path.exists():

        raise FileNotFoundError(
            f"External CSV not found:\n{path}"
        )

    df = pd.read_csv(
        path,
        low_memory=False,
    )

    actual_columns = {
        str(column).strip().casefold(): column
        for column in df.columns
    }

    url_key = EXTERNAL_URL_COLUMN.casefold()
    label_key = EXTERNAL_LABEL_COLUMN.casefold()

    if url_key not in actual_columns:

        raise ValueError(
            f"URL column not found: "
            f"{EXTERNAL_URL_COLUMN}\n"
            f"Available columns: {list(df.columns)}"
        )

    if label_key not in actual_columns:

        raise ValueError(
            f"Label column not found: "
            f"{EXTERNAL_LABEL_COLUMN}\n"
            f"Available columns: {list(df.columns)}"
        )

    actual_url_column = actual_columns[url_key]
    actual_label_column = actual_columns[label_key]

    df = df.rename(
        columns={
            actual_url_column: EXTERNAL_URL_COLUMN,
            actual_label_column: EXTERNAL_LABEL_COLUMN,
        }
    )

    df = df.dropna(
        subset=[
            EXTERNAL_URL_COLUMN,
            EXTERNAL_LABEL_COLUMN,
        ]
    ).copy()

    df[EXTERNAL_URL_COLUMN] = (
        df[EXTERNAL_URL_COLUMN]
        .astype(str)
        .str.strip()
    )

    df = df[
        df[EXTERNAL_URL_COLUMN].str.len() > 0
    ].copy()

    raw_labels = df[EXTERNAL_LABEL_COLUMN]

    # -------------------------------------------------------------
    # Convert external labels to phishing=1, legitimate=0.
    # -------------------------------------------------------------

    if EXTERNAL_LABELS_ARE_TEXT:

        normalized = (
            raw_labels.astype(str)
            .str.strip()
            .str.lower()
        )

        phishing_set = {
            str(value).lower()
            for value in TEXT_PHISHING_LABELS
        }

        legitimate_set = {
            str(value).lower()
            for value in TEXT_LEGITIMATE_LABELS
        }

        unknown = (
            set(normalized.unique())
            - phishing_set
            - legitimate_set
        )

        if unknown:

            raise ValueError(
                f"Unknown labels found: {unknown}"
            )

        y = normalized.isin(
            phishing_set
        ).astype(np.int64).to_numpy()

    else:

        numeric = pd.to_numeric(
            raw_labels,
            errors="raise",
        )

        unique_values = set(
            numeric.unique()
        )

        if len(unique_values) != 2:

            raise ValueError(
                "Expected exactly two label values. "
                f"Found: {unique_values}"
            )

        y = (
            numeric.to_numpy()
            == float(EXTERNAL_PHISHING_VALUE)
        ).astype(np.int64)

        if y.sum() == 0 or y.sum() == len(y):

            raise ValueError(
                "Configured phishing label does not "
                "identify one class."
            )

    urls = df[
        EXTERNAL_URL_COLUMN
    ].tolist()

    print("\nExternal dataset information")

    print(f"Rows: {len(urls):,}")

    print(
        f"Phishing: {(y == 1).sum():,}"
    )

    print(
        f"Legitimate: {(y == 0).sum():,}"
    )

    return urls, y, df.reset_index(drop=True)


# =====================================================================
# DOMAIN-DISJOINT PARTITIONING
# =====================================================================

def create_fold_partitions(
    outer_train_idx,
    y,
    domains,
    fold_number,
):

    """
    Divide outer training data into:

        Fit
        Validation
        Calibration

    The outer fold test data is never used here.
    """

    outer_train_idx = np.asarray(
        outer_train_idx,
        dtype=int,
    )

    train_y = y[outer_train_idx]

    train_domains = domains[
        outer_train_idx
    ]

    # First split:
    # 80% development data, 20% temporary data.
    inner_cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=(
            RANDOM_SEED + fold_number
        ),
    )

    fit_relative, temporary_relative = next(
        inner_cv.split(
            np.zeros(len(outer_train_idx)),
            train_y,
            groups=train_domains,
        )
    )

    fit_idx = outer_train_idx[
        fit_relative
    ]

    temporary_idx = outer_train_idx[
        temporary_relative
    ]

    # Second split:
    # Temporary data is divided into validation
    # and calibration partitions.
    temporary_cv = StratifiedGroupKFold(
        n_splits=2,
        shuffle=True,
        random_state=(
            RANDOM_SEED + 100 + fold_number
        ),
    )

    temporary_y = y[temporary_idx]

    temporary_domains = domains[
        temporary_idx
    ]

    val_relative, cal_relative = next(
        temporary_cv.split(
            np.zeros(len(temporary_idx)),
            temporary_y,
            groups=temporary_domains,
        )
    )

    val_idx = temporary_idx[
        val_relative
    ]

    cal_idx = temporary_idx[
        cal_relative
    ]

    # Check domain separation.
    fit_domains = set(domains[fit_idx])
    val_domains = set(domains[val_idx])
    cal_domains = set(domains[cal_idx])

    if fit_domains & val_domains:
        raise AssertionError(
            "Fit/validation domain overlap"
        )

    if fit_domains & cal_domains:
        raise AssertionError(
            "Fit/calibration domain overlap"
        )

    if val_domains & cal_domains:
        raise AssertionError(
            "Validation/calibration domain overlap"
        )

    return fit_idx, val_idx, cal_idx


# =====================================================================
# 5-FOLD DOMAIN-DISJOINT CROSS-VALIDATION
# =====================================================================

def run_domain_kfold(
    internal_urls,
    internal_y,
    internal_features,
    internal_domains,
    internal_sequences,
    internal_lengths,
):

    print("\n")
    print("=" * 78)
    print("EXPERIMENT 3A: 5-FOLD DOMAIN-DISJOINT CV")
    print("=" * 78)

    X = internal_features.to_numpy(
        dtype=np.float32
    )

    y = np.asarray(
        internal_y,
        dtype=np.int64,
    )

    domains = np.asarray(
        internal_domains
    )

    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_SEED,
    )

    fold_results = []

    for fold_number, (
        outer_train_idx,
        outer_test_idx,
    ) in enumerate(
        cv.split(
            X,
            y,
            groups=domains,
        ),
        start=1,
    ):

        print("\n")
        print("-" * 78)

        print(
            f"FOLD {fold_number}/{N_SPLITS}"
        )

        print("-" * 78)

        # ---------------------------------------------------------
        # Check outer fold domain separation.
        # ---------------------------------------------------------

        outer_train_domains = set(
            domains[outer_train_idx]
        )

        outer_test_domains = set(
            domains[outer_test_idx]
        )

        overlap = (
            outer_train_domains
            & outer_test_domains
        )

        if overlap:

            raise AssertionError(
                f"Domain leakage in fold "
                f"{fold_number}: {len(overlap)}"
            )

        print(
            "Outer domain separation: PASSED"
        )

        # ---------------------------------------------------------
        # Create fit, validation, calibration partitions.
        # ---------------------------------------------------------

        fit_idx, val_idx, cal_idx = (
            create_fold_partitions(
                outer_train_idx,
                y,
                domains,
                fold_number,
            )
        )

        print(
            f"Fit rows: {len(fit_idx):,}"
        )

        print(
            f"Validation rows: {len(val_idx):,}"
        )

        print(
            f"Calibration rows: {len(cal_idx):,}"
        )

        print(
            f"Fold test rows: {len(outer_test_idx):,}"
        )

        # ---------------------------------------------------------
        # Fit scaler on fit partition only.
        # ---------------------------------------------------------

        print(
            "\nFitting fold-specific scaler..."
        )

        scaler = StandardScaler()

        scaler.fit(
            X[fit_idx]
        )

        X_scaled = scaler.transform(
            X
        ).astype(np.float32)

        # ---------------------------------------------------------
        # Train CNN-LSTM.
        # ---------------------------------------------------------

        print(
            "\nTraining CNN-LSTM..."
        )

        model, history = base.train_dl_model(
            f"CNN-LSTM Fold {fold_number}",
            base.DL_BUILDERS[
                "09 Character CNN-LSTM"
            ],
            internal_sequences,
            internal_lengths,
            X_scaled,
            y,
            fit_idx,
            val_idx,
        )

        # ---------------------------------------------------------
        # Calibration on calibration partition only.
        # ---------------------------------------------------------

        print(
            "\nFitting fold calibrator..."
        )

        raw_cal_prob = base.predict_dl(
            model,
            internal_sequences[cal_idx],
            internal_lengths[cal_idx],
            X_scaled[cal_idx],
        )

        calibrator = base.PlattCalibrator(
            True
        ).fit(
            raw_cal_prob,
            y[cal_idx],
        )

        # ---------------------------------------------------------
        # Evaluate the untouched outer test fold.
        # ---------------------------------------------------------

        print(
            "\nEvaluating held-out fold..."
        )

        raw_test_prob = base.predict_dl(
            model,
            internal_sequences[outer_test_idx],
            internal_lengths[outer_test_idx],
            X_scaled[outer_test_idx],
        )

        calibrated_test_prob = (
            calibrator.predict(
                raw_test_prob
            )
        )

        metrics = compute_metrics(
            y[outer_test_idx],
            calibrated_test_prob,
            threshold=0.5,
        )

        metrics["Fold"] = fold_number

        metrics["Fit_Rows"] = len(fit_idx)
        metrics["Validation_Rows"] = len(val_idx)
        metrics["Calibration_Rows"] = len(cal_idx)
        metrics["Test_Rows"] = len(outer_test_idx)

        metrics["Fit_Domains"] = len(
            set(domains[fit_idx])
        )

        metrics["Test_Domains"] = len(
            outer_test_domains
        )

        fold_results.append(metrics)

        print("\nFold metrics:")

        for metric, value in metrics.items():

            print(
                f"{metric:30s}: {value}"
            )

        # ---------------------------------------------------------
        # Save fold predictions.
        # ---------------------------------------------------------

        fold_predictions = pd.DataFrame({
            "URL": np.asarray(
                internal_urls,
                dtype=object,
            )[outer_test_idx],

            "True_Label": y[outer_test_idx],

            "Raw_Phishing_Probability": (
                raw_test_prob
            ),

            "Calibrated_Phishing_Probability": (
                calibrated_test_prob
            ),

            "Trust_Score_0_100": np.round(
                100.0
                * (1.0 - calibrated_test_prob),
                2,
            ),

            "Predicted_Label": (
                calibrated_test_prob >= 0.5
            ).astype(int),

            "Fold": fold_number,
        })

        fold_predictions.to_csv(
            OUTPUT_DIR
            / f"kfold_fold_{fold_number}_predictions.csv",
            index=False,
        )

        # Release memory.
        del model
        del scaler
        del calibrator

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # =================================================================
    # CROSS-VALIDATION SUMMARY
    # =================================================================

    results_df = pd.DataFrame(
        fold_results
    )

    results_df.to_csv(
        OUTPUT_DIR
        / "domain_kfold_results.csv",
        index=False,
    )

    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall_TPR",
        "Specificity_TNR",
        "F1",
        "Balanced_Accuracy",
        "ROC_AUC",
        "PR_AUC_AveragePrecision",
        "Brier_Score",
    ]

    summary = {}

    for metric in metric_columns:

        summary[metric] = {
            "Mean": float(
                results_df[metric].mean()
            ),

            "Std": float(
                results_df[metric].std(
                    ddof=1
                )
            ),
        }

    with open(
        OUTPUT_DIR
        / "domain_kfold_summary.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            indent=4,
        )

    print("\n")
    print("=" * 78)
    print("5-FOLD CROSS-VALIDATION SUMMARY")
    print("=" * 78)

    for metric, values in summary.items():

        print(
            f"{metric:30s}: "
            f"{values['Mean']:.4f} "
            f"+/- {values['Std']:.4f}"
        )

    return results_df, summary


# =====================================================================
# FINAL INTERNAL TRAINING + EXTERNAL VALIDATION
# =====================================================================

def run_external_validation(
    internal_urls,
    internal_y,
    internal_features,
    internal_domains,
    internal_sequences,
    internal_lengths,
):

    print("\n")
    print("=" * 78)
    print("EXPERIMENT 3B: FINAL EXTERNAL VALIDATION")
    print("=" * 78)

    start = time.time()

    X = internal_features.to_numpy(
        dtype=np.float32
    )

    y = np.asarray(
        internal_y,
        dtype=np.int64,
    )

    domains = np.asarray(
        internal_domains
    )

    # -------------------------------------------------------------
    # Create original internal domain-disjoint split.
    # -------------------------------------------------------------

    split = base.make_domain_split(
        domains,
        y,
    )

    fit_idx = base.cap_training_indices(
        split["fit"],
        y,
    )

    val_idx = split["validation"]
    cal_idx = split["calibration"]
    internal_test_idx = split["test"]

    # Verify all four partitions are domain-disjoint.
    names = [
        "fit",
        "validation",
        "calibration",
        "test",
    ]

    for i in range(len(names)):

        for j in range(i + 1, len(names)):

            overlap = (
                set(domains[split[names[i]]])
                & set(domains[split[names[j]]])
            )

            if overlap:

                raise AssertionError(
                    f"Domain overlap: "
                    f"{names[i]} vs {names[j]}"
                )

    print(
        "\nInternal domain separation: PASSED"
    )

    # -------------------------------------------------------------
    # Fit scaler only on internal fit partition.
    # -------------------------------------------------------------

    scaler = StandardScaler()

    scaler.fit(
        X[fit_idx]
    )

    X_scaled = scaler.transform(
        X
    ).astype(np.float32)

    # -------------------------------------------------------------
    # Train final CNN-LSTM.
    # -------------------------------------------------------------

    print(
        "\nTraining final CNN-LSTM..."
    )

    model, history = base.train_dl_model(
        "Final External-validation CNN-LSTM",
        base.DL_BUILDERS[
            "09 Character CNN-LSTM"
        ],
        internal_sequences,
        internal_lengths,
        X_scaled,
        y,
        fit_idx,
        val_idx,
    )

    # -------------------------------------------------------------
    # Fit final calibrator using internal calibration data.
    # -------------------------------------------------------------

    raw_cal_prob = base.predict_dl(
        model,
        internal_sequences[cal_idx],
        internal_lengths[cal_idx],
        X_scaled[cal_idx],
    )

    calibrator = base.PlattCalibrator(
        True
    ).fit(
        raw_cal_prob,
        y[cal_idx],
    )

    # -------------------------------------------------------------
    # Internal reference evaluation.
    # -------------------------------------------------------------

    raw_internal_test_prob = base.predict_dl(
        model,
        internal_sequences[internal_test_idx],
        internal_lengths[internal_test_idx],
        X_scaled[internal_test_idx],
    )

    internal_test_prob = calibrator.predict(
        raw_internal_test_prob
    )

    internal_metrics = compute_metrics(
        y[internal_test_idx],
        internal_test_prob,
    )

    # -------------------------------------------------------------
    # Load external dataset.
    # -------------------------------------------------------------

    print(
        "\nLoading independent external dataset..."
    )

    external_urls, external_y, external_df = (
        load_external_csv(
            EXTERNAL_CSV
        )
    )

    # Extract features using the same base pipeline.
    external_features, external_domains = (
        base.extract_feature_table(
            external_urls
        )
    )

    external_X = external_features[
        base.FEATURE_NAMES
    ].to_numpy(
        dtype=np.float32
    )

    # Transform using internal scaler.
    external_X_scaled = scaler.transform(
        external_X
    ).astype(np.float32)

    external_sequences, external_lengths = (
        base.encode_urls(
            external_urls
        )
    )

    # -------------------------------------------------------------
    # Evaluate external dataset exactly once.
    # -------------------------------------------------------------

    print(
        "\nPredicting external dataset..."
    )

    raw_external_prob = base.predict_dl(
        model,
        external_sequences,
        external_lengths,
        external_X_scaled,
    )

    external_prob = calibrator.predict(
        raw_external_prob
    )

    external_metrics = compute_metrics(
        external_y,
        external_prob,
        threshold=0.5,
    )

    # -------------------------------------------------------------
    # Save external predictions.
    # -------------------------------------------------------------

    predictions = external_df.copy()

    predictions[
        "WebTrust_Raw_Phishing_Probability"
    ] = raw_external_prob

    predictions[
        "WebTrust_Calibrated_Phishing_Probability"
    ] = external_prob

    predictions[
        "WebTrust_Trust_Score_0_100"
    ] = np.round(
        100.0 * (1.0 - external_prob),
        2,
    )

    predictions[
        "WebTrust_Predicted_Label"
    ] = (
        external_prob >= 0.5
    ).astype(int)

    predictions[
        "WebTrust_Predicted_Category"
    ] = np.where(
        external_prob >= 0.5,
        "Phishing",
        "Legitimate",
    )

    predictions.to_csv(
        OUTPUT_DIR
        / "external_predictions.csv",
        index=False,
    )

    # -------------------------------------------------------------
    # Save metrics.
    # -------------------------------------------------------------

    metrics_df = pd.DataFrame([
        {
            "Evaluation": (
                "Internal domain-disjoint test"
            ),
            **internal_metrics,
        },
        {
            "Evaluation": (
                "External independent dataset"
            ),
            **external_metrics,
        },
    ])

    metrics_df.to_csv(
        OUTPUT_DIR
        / "external_validation_metrics.csv",
        index=False,
    )

    # -------------------------------------------------------------
    # Save summary JSON.
    # -------------------------------------------------------------

    summary = {
        "experiment": (
            "5-Fold Domain CV + "
            "External Dataset Validation"
        ),

        "model": (
            "WebTrust v4 CNN-LSTM"
        ),

        "internal_dataset": str(
            base.DATA_FILE
        ),

        "external_dataset": str(
            EXTERNAL_CSV
        ),

        "positive_class": (
            "phishing=1"
        ),

        "feature_names": list(
            base.FEATURE_NAMES
        ),

        "external_threshold": 0.5,

        "external_used_for_training": False,

        "external_used_for_scaler_fit": False,

        "external_used_for_calibration": False,

        "external_used_for_threshold_selection": False,

        "internal_reference_metrics": (
            internal_metrics
        ),

        "external_metrics": (
            external_metrics
        ),

        "runtime_minutes": (
            time.time() - start
        ) / 60.0,
    }

    with open(
        OUTPUT_DIR
        / "external_validation_summary.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            indent=4,
        )

    # -------------------------------------------------------------
    # Save model and preprocessing components.
    # -------------------------------------------------------------

    torch.save(
        {
            "model_state_dict": (
                model.state_dict()
            ),

            "feature_names": list(
                base.FEATURE_NAMES
            ),

            "max_char_length": (
                base.MAX_CHAR_LENGTH
            ),

            "vocab_size": (
                base.VOCAB_SIZE
            ),

            "random_seed": (
                RANDOM_SEED
            ),

            "architecture": (
                "base.CNNLSTMModel "
                "(WebTrust v4)"
            ),
        },

        OUTPUT_DIR
        / "webtrust_cnn_lstm_external_validation_weights.pt",
    )

    joblib.dump(
        scaler,
        OUTPUT_DIR
        / "feature_scaler.joblib",
    )

    joblib.dump(
        calibrator,
        OUTPUT_DIR
        / "platt_calibrator.joblib",
    )

    pd.DataFrame(
        history
    ).to_csv(
        OUTPUT_DIR
        / "training_history.csv",
        index=False,
    )

    print("\n")
    print("=" * 78)
    print("EXTERNAL VALIDATION RESULTS")
    print("=" * 78)

    for metric, value in external_metrics.items():

        print(
            f"{metric:30s}: {value}"
        )

    print(
        f"\nOutputs saved to:\n{OUTPUT_DIR}"
    )


# =====================================================================
# MAIN
# =====================================================================

def main():

    start = time.time()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    set_random_seed(
        RANDOM_SEED
    )

    print("=" * 78)

    print(
        "WEBTRUST EXPERIMENT 3"
    )

    print(
        "5-Fold Cross-Validation "
        "+ External Validation"
    )

    print(
        f"Device: {base.DEVICE}"
    )

    print(
        "Model: CNN-LSTM"
    )

    print(
        "Features: 14 URL/domain features"
    )

    print(
        "Labels: phishing=1, legitimate=0"
    )

    print("=" * 78)

    # -------------------------------------------------------------
    # Load internal PhiUSIIL data.
    # -------------------------------------------------------------

    print(
        "\n[1/4] Loading internal dataset..."
    )

    internal_urls, internal_y = (
        base.load_training_data(
            base.DATA_FILE
        )
    )

    # -------------------------------------------------------------
    # Extract internal features.
    # -------------------------------------------------------------

    print(
        "\n[2/4] Extracting internal URL features..."
    )

    internal_features, internal_domains = (
        base.extract_feature_table(
            internal_urls
        )
    )

    internal_sequences, internal_lengths = (
        base.encode_urls(
            internal_urls
        )
    )

    # -------------------------------------------------------------
    # Run 5-fold cross-validation.
    # -------------------------------------------------------------

    print(
        "\n[3/4] Running 5-fold domain CV..."
    )

    cv_results, cv_summary = (
        run_domain_kfold(
            internal_urls,
            internal_y,
            internal_features,
            internal_domains,
            internal_sequences,
            internal_lengths,
        )
    )

    # -------------------------------------------------------------
    # Final independent external validation.
    # -------------------------------------------------------------

    print(
        "\n[4/4] Running external validation..."
    )

    run_external_validation(
        internal_urls,
        internal_y,
        internal_features,
        internal_domains,
        internal_sequences,
        internal_lengths,
    )

    print("\n")
    print("=" * 78)
    print("EXPERIMENT 3 COMPLETED")
    print("=" * 78)

    print(
        f"Total runtime: "
        f"{(time.time() - start) / 60:.2f} minutes"
    )

    print(
        f"Output directory:\n{OUTPUT_DIR}"
    )


if __name__ == "__main__":

    main()
