# -*- coding: utf-8 -*-
"""
WebTrust - External Dataset Validation (Experiment 3)
=====================================================

Purpose:
  1. Train the approved WebTrust CNN-LSTM on the internal PhiUSIIL dataset.
  2. Fit the feature scaler on the internal training partition only.
  3. Fit probability calibration on the internal calibration partition only.
  4. Evaluate ONCE on a separate external URL dataset.
  5. Save external metrics, predictions, model weights, scaler, and calibrator.

IMPORTANT:
- Keep this file in the SAME folder as webtrust_v4_repeated_domain_splits.py.
- Set EXTERNAL_CSV and the external column/label settings below.
- External data must be independent of PhiUSIIL and not used for tuning.
- This script uses URL-only feature extraction; it does not visit websites.
- Labels are converted to: phishing=1, legitimate=0.
- The external dataset must contain URL and binary ground-truth label columns.
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import torch

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    balanced_accuracy_score, brier_score_loss,
)

import webtrust_v4_repeated_domain_splits as base


# ============================ USER SETTINGS ===================================

# External dataset CSV. Download/use an independently sourced labeled URL dataset.
EXTERNAL_CSV = r"C:\Users\Karthik Pai\Documents\WebTrust\Dataset.csv"

# Edit these to match the external CSV's actual column names.
EXTERNAL_URL_COLUMN = "url"
EXTERNAL_LABEL_COLUMN = "label"

# The raw value that means PHISHING in the external dataset.
# Examples: 1, "phishing", "malicious", 0
EXTERNAL_PHISHING_VALUE = 1

# Set True if external labels are strings such as phishing/legitimate.
# If False, labels are expected to be numeric/binary.
EXTERNAL_LABELS_ARE_TEXT = False

# For text labels, list recognized phishing and legitimate label spellings.
TEXT_PHISHING_LABELS = {"phishing", "malicious", "malware", "bad", "1"}
TEXT_LEGITIMATE_LABELS = {"legitimate", "benign", "safe", "good", "0"}

OUTPUT_DIR = Path(base.OUTPUT_DIR) / "External_Validation_CNNLSTM"

RANDOM_SEED = 42


# =============================== HELPERS ======================================

def load_external_csv(path):
    """Read external data and convert labels to phishing=1, legitimate=0."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"External CSV not found:\n{path}\n\n"
            "Download an independent labeled URL dataset and update EXTERNAL_CSV."
        )

    df = pd.read_csv(path, low_memory=False)

    # Resolve configured column names without case sensitivity. This accepts
    # either URL or url (and Label or label) without requiring another edit.
    actual_columns = {str(column).strip().casefold(): column for column in df.columns}

    url_key = str(EXTERNAL_URL_COLUMN).strip().casefold()
    label_key = str(EXTERNAL_LABEL_COLUMN).strip().casefold()

    if url_key in actual_columns:
        url_column = actual_columns[url_key]
    else:
        raise ValueError(
            f"Could not find the URL column '{EXTERNAL_URL_COLUMN}'.\n"
            f"Available columns: {list(df.columns)}\n"
            "Set EXTERNAL_URL_COLUMN to the URL field in your CSV."
        )

    if label_key in actual_columns:
        label_column = actual_columns[label_key]
    else:
        raise ValueError(
            f"Could not find the label column '{EXTERNAL_LABEL_COLUMN}'.\n"
            f"Available columns: {list(df.columns)}\n"
            "Set EXTERNAL_LABEL_COLUMN to the ground-truth label field."
        )

    # Use the actual CSV column names from this point onward.
    df = df.rename(columns={url_column: EXTERNAL_URL_COLUMN,
                            label_column: EXTERNAL_LABEL_COLUMN})

    df = df.dropna(subset=[EXTERNAL_URL_COLUMN, EXTERNAL_LABEL_COLUMN]).copy()
    df[EXTERNAL_URL_COLUMN] = df[EXTERNAL_URL_COLUMN].astype(str).str.strip()
    df = df[df[EXTERNAL_URL_COLUMN].str.len() > 0].copy()

    raw_labels = df[EXTERNAL_LABEL_COLUMN]

    if EXTERNAL_LABELS_ARE_TEXT:
        normalized = raw_labels.astype(str).str.strip().str.lower()
        phishing_set = {str(v).lower() for v in TEXT_PHISHING_LABELS}
        legitimate_set = {str(v).lower() for v in TEXT_LEGITIMATE_LABELS}

        unknown = sorted(set(normalized.unique()) - phishing_set - legitimate_set)
        if unknown:
            raise ValueError(
                "Unknown text labels found: "
                f"{unknown[:20]}. Update TEXT_PHISHING_LABELS / "
                "TEXT_LEGITIMATE_LABELS to match the dataset."
            )
        y = normalized.isin(phishing_set).astype(np.int64).to_numpy()
    else:
        numeric = pd.to_numeric(raw_labels, errors="raise")
        unique_values = set(numeric.unique())
        if len(unique_values) != 2:
            raise ValueError(
                f"Expected exactly two external label values; found {sorted(unique_values)}"
            )
        y = (numeric.to_numpy() == float(EXTERNAL_PHISHING_VALUE)).astype(np.int64)
        if y.sum() == 0 or y.sum() == len(y):
            raise ValueError(
                "EXTERNAL_PHISHING_VALUE did not identify one of the two label classes. "
                f"Observed values: {sorted(unique_values)}"
            )

    urls = df[EXTERNAL_URL_COLUMN].tolist()
    print(f"External rows after removing missing URLs/labels: {len(urls):,}")
    print(f"External phishing: {(y == 1).sum():,}")
    print(f"External legitimate: {(y == 0).sum():,}")
    return urls, y, df.reset_index(drop=True)


def compute_metrics(y_true, probabilities, threshold=0.5):
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.clip(np.asarray(probabilities, dtype=float), 1e-7, 1 - 1e-7)
    predicted = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()

    return {
        "Threshold": float(threshold),
        "Accuracy": float(accuracy_score(y_true, predicted)),
        "Precision": float(precision_score(y_true, predicted, zero_division=0)),
        "Recall_TPR": float(recall_score(y_true, predicted, zero_division=0)),
        "Specificity_TNR": float(tn / max(tn + fp, 1)),
        "F1": float(f1_score(y_true, predicted, zero_division=0)),
        "Balanced_Accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "ROC_AUC": float(roc_auc_score(y_true, probabilities)),
        "PR_AUC_AveragePrecision": float(average_precision_score(y_true, probabilities)),
        "Brier_Score": float(brier_score_loss(y_true, probabilities)),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        "FPR": float(fp / max(fp + tn, 1)),
        "FNR": float(fn / max(fn + tp, 1)),
    }


# ================================= MAIN ======================================

def main():
    start = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("WEBTRUST EXPERIMENT 3: EXTERNAL DATASET VALIDATION")
    print(f"Compute device: {base.DEVICE}")
    print("Model: WebTrust v4 CNN-LSTM + 14 URL/domain features")
    print("Labels: 1=phishing, 0=legitimate")
    print("=" * 78, flush=True)

    # 1. Load internal PhiUSIIL data.
    print("\n[1/8] Loading internal PhiUSIIL dataset ...", flush=True)
    internal_urls, internal_y = base.load_training_data(base.DATA_FILE)
    internal_features, internal_domains = base.extract_feature_table(internal_urls)
    internal_X = internal_features.to_numpy(dtype=np.float32)
    internal_sequences, internal_lengths = base.encode_urls(internal_urls)

    # 2. Make a domain-disjoint internal split. External data is not involved.
    print("[2/8] Creating internal domain-disjoint fit/validation/calibration/test split ...", flush=True)
    base.RANDOM_SEED = RANDOM_SEED
    base.set_seed(RANDOM_SEED)
    split = base.make_domain_split(internal_domains, internal_y)
    fit_idx = base.cap_training_indices(split["fit"], internal_y)
    val_idx = split["validation"]
    cal_idx = split["calibration"]
    internal_test_idx = split["test"]

    # Explicit domain leakage check across the internal partitions.
    names = ["fit", "validation", "calibration", "test"]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = set(internal_domains[split[names[i]]]) & set(internal_domains[split[names[j]]])
            if overlap:
                raise AssertionError(f"Domain overlap: {names[i]} vs {names[j]} ({len(overlap)})")
    print("Internal domain-disjoint audit passed.", flush=True)
    print(
        f"Fit={len(fit_idx):,} | Validation={len(val_idx):,} | "
        f"Calibration={len(cal_idx):,} | Internal test={len(internal_test_idx):,}"
    )

    # 3. Fit scaler using only internal fit data.
    print("[3/8] Fitting StandardScaler on internal fit partition ...", flush=True)
    scaler = StandardScaler()
    scaler.fit(internal_X[fit_idx])
    internal_X_scaled = scaler.transform(internal_X).astype(np.float32)

    # 4. Train the exact base CNN-LSTM architecture.
    print("[4/8] Training CNN-LSTM on internal fit partition ...", flush=True)
    model, history = base.train_dl_model(
        "External-validation CNN-LSTM",
        base.DL_BUILDERS["09 Character CNN-LSTM"],
        internal_sequences,
        internal_lengths,
        internal_X_scaled,
        internal_y,
        fit_idx,
        val_idx,
    )

    # 5. Fit calibration only on internal calibration partition.
    print("[5/8] Fitting Platt calibration on internal calibration partition ...", flush=True)
    raw_calibration_prob = base.predict_dl(
        model,
        internal_sequences[cal_idx],
        internal_lengths[cal_idx],
        internal_X_scaled[cal_idx],
    )
    calibrator = base.PlattCalibrator(True).fit(raw_calibration_prob, internal_y[cal_idx])

    # Report internal test as a reference only; external test remains primary.
    raw_internal_test_prob = base.predict_dl(
        model,
        internal_sequences[internal_test_idx],
        internal_lengths[internal_test_idx],
        internal_X_scaled[internal_test_idx],
    )
    internal_test_prob = calibrator.predict(raw_internal_test_prob)
    internal_metrics = compute_metrics(internal_y[internal_test_idx], internal_test_prob)

    # 6. Load external dataset and apply the exact same URL processing.
    print("[6/8] Loading external dataset and extracting matching URL features ...", flush=True)
    external_urls, external_y, external_df = load_external_csv(EXTERNAL_CSV)
    external_features, _ = base.extract_feature_table(external_urls)
    external_X = external_features[base.FEATURE_NAMES].to_numpy(dtype=np.float32)
    external_X_scaled = scaler.transform(external_X).astype(np.float32)
    external_sequences, external_lengths = base.encode_urls(external_urls)

    # 7. Evaluate externally. No fitting/tuning on external labels.
    print("[7/8] Predicting external dataset (no external training or threshold tuning) ...", flush=True)
    raw_external_prob = base.predict_dl(
        model, external_sequences, external_lengths, external_X_scaled
    )
    external_prob = calibrator.predict(raw_external_prob)
    external_metrics = compute_metrics(external_y, external_prob, threshold=0.5)

    # Save scores and row-level predictions.
    predictions = external_df.copy()
    predictions["WebTrust_Raw_Phishing_Probability"] = raw_external_prob
    predictions["WebTrust_Calibrated_Phishing_Probability"] = external_prob
    predictions["WebTrust_Trust_Score_0_100"] = np.round(100.0 * (1.0 - external_prob), 2)
    predictions["WebTrust_Predicted_Label"] = (external_prob >= 0.5).astype(int)
    predictions["WebTrust_Predicted_Category"] = np.where(
        external_prob >= 0.5, "Phishing", "Legitimate"
    )
    predictions.to_csv(OUTPUT_DIR / "external_predictions.csv", index=False)

    pd.DataFrame([
        {"Evaluation": "Internal domain-disjoint test", **internal_metrics},
        {"Evaluation": "External independent dataset", **external_metrics},
    ]).to_csv(OUTPUT_DIR / "external_validation_metrics.csv", index=False)

    with open(OUTPUT_DIR / "external_validation_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "experiment": "External dataset validation",
            "model": "WebTrust v4 CNN-LSTM with 14 URL/domain features",
            "internal_dataset": str(base.DATA_FILE),
            "external_dataset": str(EXTERNAL_CSV),
            "positive_class": "phishing=1",
            "feature_names": list(base.FEATURE_NAMES),
            "external_threshold": 0.5,
            "external_used_for_training": False,
            "external_used_for_scaler_fit": False,
            "external_used_for_calibration": False,
            "external_used_for_threshold_selection": False,
            "internal_reference_metrics": internal_metrics,
            "external_metrics": external_metrics,
            "runtime_minutes": (time.time() - start) / 60.0,
        }, f, indent=2)

    # Save trained components for reproducibility and later inference.
    torch.save({
        "model_state_dict": model.state_dict(),
        "feature_names": list(base.FEATURE_NAMES),
        "max_char_length": base.MAX_CHAR_LENGTH,
        "vocab_size": base.VOCAB_SIZE,
        "random_seed": RANDOM_SEED,
        "architecture": "base.CNNLSTMModel (WebTrust v4)",
    }, OUTPUT_DIR / "webtrust_cnn_lstm_external_validation_weights.pt")
    joblib.dump(scaler, OUTPUT_DIR / "feature_scaler.joblib")
    joblib.dump(calibrator, OUTPUT_DIR / "platt_calibrator.joblib")
    pd.DataFrame(history).to_csv(OUTPUT_DIR / "training_history.csv", index=False)

    print("\n[8/8] External validation completed.")
    print("\nEXTERNAL METRICS")
    for metric, value in external_metrics.items():
        print(f"{metric:26s}: {value}")
    print(f"\nOutputs saved to:\n{OUTPUT_DIR}")
    print(f"Total runtime: {(time.time() - start) / 60:.1f} minutes", flush=True)


if __name__ == "__main__":
    main()
