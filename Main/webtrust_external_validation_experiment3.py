# -*- coding: utf-8 -*-
"""
WebTrust - External Dataset Validation (Experiment 3, v2)
===========================================================

Changes from the v1 external validation script:
  1. Forces GPU (CUDA) use when available, instead of CPU.
  2. Picks the decision threshold from the INTERNAL validation partition only
     (targeting a chosen specificity/TNR), rather than using a fixed 0.5 cutoff.
     External labels are still never used for calibration or threshold selection.
  3. Reports external metrics at BOTH 0.5 and the internally-tuned threshold,
     so you can see the effect of thresholding vs. calibration separately.
  4. Adds a raw-probability-by-true-label percentile breakdown on the external
     set, to diagnose whether the problem is ranking (AUC) or threshold placement.
  5. Adds a domain-overlap split: external metrics are reported separately for
     URLs whose domain also appears in the internal training data vs. URLs from
     domains unseen during training (this was an open item in the investigation
     notes - previously only internal_domains was captured, external domains
     were discarded).

Keep this file in the SAME folder as webtrust_v4_repeated_domain_splits.py.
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

EXTERNAL_CSV = r"C:\Users\Karthik Pai\Documents\WebTrust\Dataset.csv"

EXTERNAL_URL_COLUMN = "url"
EXTERNAL_LABEL_COLUMN = "label"
EXTERNAL_PHISHING_VALUE = 1
EXTERNAL_LABELS_ARE_TEXT = False
TEXT_PHISHING_LABELS = {"phishing", "malicious", "malware", "bad", "1"}
TEXT_LEGITIMATE_LABELS = {"legitimate", "benign", "safe", "good", "0"}

OUTPUT_DIR = Path(base.OUTPUT_DIR) / "External_Validation_CNNLSTM_v2"

RANDOM_SEED = 42

# Target specificity (TNR) to aim for when picking the threshold on the
# INTERNAL validation partition. Mirrors the TNR>=95% target used in the
# 13-model comparison iteration's threshold tuning.
TARGET_TNR = 0.95


# =============================== DEVICE SETUP =================================

def get_device():
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        print(f"CUDA available: using GPU -> {torch.cuda.get_device_name(0)}", flush=True)
    else:
        dev = torch.device("cpu")
        print(
            "CUDA not available (torch.cuda.is_available() is False). "
            "Falling back to CPU. If you expected GPU, check that your PyTorch "
            "install has CUDA support (pip show torch) and that nvidia-smi works.",
            flush=True,
        )
    return dev


# =============================== HELPERS ======================================

def load_external_csv(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"External CSV not found:\n{path}\n\n"
            "Download an independent labeled URL dataset and update EXTERNAL_CSV."
        )

    df = pd.read_csv(path, low_memory=False)

    required = {EXTERNAL_URL_COLUMN, EXTERNAL_LABEL_COLUMN}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"External CSV is missing columns: {sorted(missing)}\n"
            f"Available columns: {list(df.columns)}\n"
            "Update EXTERNAL_URL_COLUMN and EXTERNAL_LABEL_COLUMN."
        )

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
                f"Unknown text labels found: {unknown[:20]}. Update "
                "TEXT_PHISHING_LABELS / TEXT_LEGITIMATE_LABELS to match the dataset."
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
    if len(y_true) == 0:
        return None
    probabilities = np.clip(np.asarray(probabilities, dtype=float), 1e-7, 1 - 1e-7)
    predicted = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()

    # ROC/PR AUC need both classes present.
    has_both_classes = len(set(y_true.tolist())) == 2
    roc_auc = float(roc_auc_score(y_true, probabilities)) if has_both_classes else float("nan")
    pr_auc = float(average_precision_score(y_true, probabilities)) if has_both_classes else float("nan")

    return {
        "Threshold": float(threshold),
        "N": int(len(y_true)),
        "Accuracy": float(accuracy_score(y_true, predicted)),
        "Precision": float(precision_score(y_true, predicted, zero_division=0)),
        "Recall_TPR": float(recall_score(y_true, predicted, zero_division=0)),
        "Specificity_TNR": float(tn / max(tn + fp, 1)),
        "F1": float(f1_score(y_true, predicted, zero_division=0)),
        "Balanced_Accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "ROC_AUC": roc_auc,
        "PR_AUC_AveragePrecision": pr_auc,
        "Brier_Score": float(brier_score_loss(y_true, probabilities)),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        "FPR": float(fp / max(fp + tn, 1)),
        "FNR": float(fn / max(fn + tp, 1)),
    }


def tune_threshold_for_tnr(y_val, probabilities, target_tnr=0.95):
    """
    Pick the smallest threshold on INTERNAL validation data that achieves at
    least target_tnr specificity, mirroring the project's earlier
    "TNR>=95%"-style threshold tuning. Uses validation labels only -
    never external labels.
    """
    y_val = np.asarray(y_val, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    candidates = np.unique(np.concatenate([probabilities, [0.0, 1.0]]))
    candidates = np.sort(candidates)

    best_threshold = 0.5
    best_found = False
    for t in candidates:
        predicted = (probabilities >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, predicted, labels=[0, 1]).ravel()
        tnr = tn / max(tn + fp, 1)
        if tnr >= target_tnr:
            best_threshold = float(t)
            best_found = True
            break  # candidates sorted ascending -> first hit is smallest threshold reaching target

    if not best_found:
        print(
            f"WARNING: no threshold on internal validation reached TNR>={target_tnr}. "
            "Using 0.5 as fallback.",
            flush=True,
        )
        best_threshold = 0.5

    return best_threshold


def probability_percentiles(y_true, probabilities, label=""):
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    rows = []
    for cls, name in [(0, "Legitimate"), (1, "Phishing")]:
        vals = probabilities[y_true == cls]
        if len(vals) == 0:
            continue
        pct = np.percentile(vals, [5, 25, 50, 75, 95])
        rows.append({
            "Subset": label,
            "True_Class": name,
            "N": int(len(vals)),
            "Mean_Prob": float(vals.mean()),
            "P5": float(pct[0]), "P25": float(pct[1]), "P50_Median": float(pct[2]),
            "P75": float(pct[3]), "P95": float(pct[4]),
        })
    return rows


def domain_of(url_series_domains):
    return np.asarray(url_series_domains)


# ================================= MAIN ======================================

def main():
    start = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()

    # Point the base module's device at ours, so base.train_dl_model /
    # base.predict_dl (which reference base.DEVICE internally) run on GPU.
    base.DEVICE = device

    print("=" * 78)
    print("WEBTRUST EXPERIMENT 3 (v2): EXTERNAL DATASET VALIDATION")
    print(f"Compute device: {base.DEVICE}")
    print("Model: WebTrust v4 CNN-LSTM + 14 URL/domain features")
    print("Labels: 1=phishing, 0=legitimate")
    print("=" * 78, flush=True)

    # 1. Load internal PhiUSIIL data.
    print("\n[1/9] Loading internal PhiUSIIL dataset ...", flush=True)
    internal_urls, internal_y = base.load_training_data(base.DATA_FILE)
    internal_features, internal_domains = base.extract_feature_table(internal_urls)
    internal_X = internal_features.to_numpy(dtype=np.float32)
    internal_sequences, internal_lengths = base.encode_urls(internal_urls)

    # 2. Internal domain-disjoint split.
    print("[2/9] Creating internal domain-disjoint fit/validation/calibration/test split ...", flush=True)
    base.RANDOM_SEED = RANDOM_SEED
    base.set_seed(RANDOM_SEED)
    split = base.make_domain_split(internal_domains, internal_y)
    fit_idx = base.cap_training_indices(split["fit"], internal_y)
    val_idx = split["validation"]
    cal_idx = split["calibration"]
    internal_test_idx = split["test"]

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

    # 3. Scaler on internal fit only.
    print("[3/9] Fitting StandardScaler on internal fit partition ...", flush=True)
    scaler = StandardScaler()
    scaler.fit(internal_X[fit_idx])
    internal_X_scaled = scaler.transform(internal_X).astype(np.float32)

    # 4. Train CNN-LSTM.
    print("[4/9] Training CNN-LSTM on internal fit partition (GPU if available) ...", flush=True)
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

    # 5. Platt calibration on internal calibration partition only.
    print("[5/9] Fitting Platt calibration on internal calibration partition ...", flush=True)
    raw_calibration_prob = base.predict_dl(
        model, internal_sequences[cal_idx], internal_lengths[cal_idx], internal_X_scaled[cal_idx],
    )
    calibrator = base.PlattCalibrator(True).fit(raw_calibration_prob, internal_y[cal_idx])

    raw_internal_test_prob = base.predict_dl(
        model, internal_sequences[internal_test_idx], internal_lengths[internal_test_idx],
        internal_X_scaled[internal_test_idx],
    )
    internal_test_prob = calibrator.predict(raw_internal_test_prob)
    internal_metrics_default = compute_metrics(internal_y[internal_test_idx], internal_test_prob, threshold=0.5)

    # 5b. Tune threshold on INTERNAL VALIDATION partition only (never external).
    print(f"[5b/9] Tuning decision threshold on internal validation for TNR>={TARGET_TNR} ...", flush=True)
    raw_val_prob = base.predict_dl(
        model, internal_sequences[val_idx], internal_lengths[val_idx], internal_X_scaled[val_idx],
    )
    val_prob = calibrator.predict(raw_val_prob)
    tuned_threshold = tune_threshold_for_tnr(internal_y[val_idx], val_prob, target_tnr=TARGET_TNR)
    print(f"Tuned threshold (from internal validation only): {tuned_threshold:.4f}", flush=True)

    internal_metrics_tuned = compute_metrics(internal_y[internal_test_idx], internal_test_prob, threshold=tuned_threshold)

    # 6. Load external dataset; KEEP external domains this time (previously discarded).
    print("[6/9] Loading external dataset and extracting matching URL features ...", flush=True)
    external_urls, external_y, external_df = load_external_csv(EXTERNAL_CSV)
    external_features, external_domains = base.extract_feature_table(external_urls)
    external_X = external_features[base.FEATURE_NAMES].to_numpy(dtype=np.float32)
    external_X_scaled = scaler.transform(external_X).astype(np.float32)
    external_sequences, external_lengths = base.encode_urls(external_urls)

    # 7. Predict external. No fitting/tuning on external labels at any point.
    print("[7/9] Predicting external dataset (no external training, calibration, or threshold tuning) ...", flush=True)
    raw_external_prob = base.predict_dl(model, external_sequences, external_lengths, external_X_scaled)
    external_prob = calibrator.predict(raw_external_prob)

    external_metrics_default = compute_metrics(external_y, external_prob, threshold=0.5)
    external_metrics_tuned = compute_metrics(external_y, external_prob, threshold=tuned_threshold)

    # 7b. Domain-overlap split: internal training domains vs external domains.
    print("[7b/9] Splitting external results by domain overlap with internal training data ...", flush=True)
    internal_domain_set = set(internal_domains.tolist()) if hasattr(internal_domains, "tolist") else set(internal_domains)
    external_domains_arr = domain_of(external_domains)
    is_seen_domain = np.array([d in internal_domain_set for d in external_domains_arr])

    seen_metrics_tuned = compute_metrics(external_y[is_seen_domain], external_prob[is_seen_domain], threshold=tuned_threshold)
    unseen_metrics_tuned = compute_metrics(external_y[~is_seen_domain], external_prob[~is_seen_domain], threshold=tuned_threshold)
    seen_metrics_default = compute_metrics(external_y[is_seen_domain], external_prob[is_seen_domain], threshold=0.5)
    unseen_metrics_default = compute_metrics(external_y[~is_seen_domain], external_prob[~is_seen_domain], threshold=0.5)

    print(f"External URLs with domain seen in training: {int(is_seen_domain.sum()):,}")
    print(f"External URLs from unseen domains: {int((~is_seen_domain).sum()):,}")

    # 7c. Raw-probability-by-true-label percentile breakdown (diagnostic).
    print("[7c/9] Computing raw-probability percentile breakdown by true label ...", flush=True)
    percentile_rows = []
    percentile_rows += probability_percentiles(internal_y[internal_test_idx], raw_internal_test_prob, "Internal test (raw)")
    percentile_rows += probability_percentiles(internal_y[internal_test_idx], internal_test_prob, "Internal test (calibrated)")
    percentile_rows += probability_percentiles(external_y, raw_external_prob, "External all (raw)")
    percentile_rows += probability_percentiles(external_y, external_prob, "External all (calibrated)")
    percentile_rows += probability_percentiles(external_y[is_seen_domain], external_prob[is_seen_domain], "External seen-domain (calibrated)")
    percentile_rows += probability_percentiles(external_y[~is_seen_domain], external_prob[~is_seen_domain], "External unseen-domain (calibrated)")
    percentile_df = pd.DataFrame(percentile_rows)
    percentile_df.to_csv(OUTPUT_DIR / "probability_percentile_breakdown.csv", index=False)

    # 8. Save predictions and metrics.
    predictions = external_df.copy()
    predictions["Domain_Seen_In_Training"] = is_seen_domain
    predictions["WebTrust_Raw_Phishing_Probability"] = raw_external_prob
    predictions["WebTrust_Calibrated_Phishing_Probability"] = external_prob
    predictions["WebTrust_Trust_Score_0_100"] = np.round(100.0 * (1.0 - external_prob), 2)
    predictions["WebTrust_Predicted_Label_Threshold_0.5"] = (external_prob >= 0.5).astype(int)
    predictions[f"WebTrust_Predicted_Label_Threshold_{tuned_threshold:.4f}"] = (external_prob >= tuned_threshold).astype(int)
    predictions.to_csv(OUTPUT_DIR / "external_predictions.csv", index=False)

    metrics_rows = [
        {"Evaluation": "Internal domain-disjoint test (thr=0.5)", **internal_metrics_default},
        {"Evaluation": f"Internal domain-disjoint test (thr={tuned_threshold:.4f}, tuned on val)", **internal_metrics_tuned},
        {"Evaluation": "External all (thr=0.5)", **external_metrics_default},
        {"Evaluation": f"External all (thr={tuned_threshold:.4f}, tuned on internal val)", **external_metrics_tuned},
        {"Evaluation": "External seen-domain (thr=0.5)", **seen_metrics_default},
        {"Evaluation": f"External seen-domain (thr={tuned_threshold:.4f})", **seen_metrics_tuned},
        {"Evaluation": "External unseen-domain (thr=0.5)", **unseen_metrics_default},
        {"Evaluation": f"External unseen-domain (thr={tuned_threshold:.4f})", **unseen_metrics_tuned},
    ]
    pd.DataFrame(metrics_rows).to_csv(OUTPUT_DIR / "external_validation_metrics.csv", index=False)

    with open(OUTPUT_DIR / "external_validation_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "experiment": "External dataset validation v2 (GPU + tuned threshold + domain split)",
            "model": "WebTrust v4 CNN-LSTM with 14 URL/domain features",
            "device": str(base.DEVICE),
            "internal_dataset": str(base.DATA_FILE),
            "external_dataset": str(EXTERNAL_CSV),
            "positive_class": "phishing=1",
            "feature_names": list(base.FEATURE_NAMES),
            "target_tnr_for_tuning": TARGET_TNR,
            "tuned_threshold_source": "internal validation partition only",
            "tuned_threshold_value": tuned_threshold,
            "external_used_for_training": False,
            "external_used_for_scaler_fit": False,
            "external_used_for_calibration": False,
            "external_used_for_threshold_selection": False,
            "external_domains_seen_in_training_count": int(is_seen_domain.sum()),
            "external_domains_unseen_count": int((~is_seen_domain).sum()),
            "internal_metrics_default_threshold": internal_metrics_default,
            "internal_metrics_tuned_threshold": internal_metrics_tuned,
            "external_metrics_default_threshold": external_metrics_default,
            "external_metrics_tuned_threshold": external_metrics_tuned,
            "runtime_minutes": (time.time() - start) / 60.0,
        }, f, indent=2)

    torch.save({
        "model_state_dict": model.state_dict(),
        "feature_names": list(base.FEATURE_NAMES),
        "max_char_length": base.MAX_CHAR_LENGTH,
        "vocab_size": base.VOCAB_SIZE,
        "random_seed": RANDOM_SEED,
        "tuned_threshold": tuned_threshold,
        "architecture": "base.CNNLSTMModel (WebTrust v4)",
    }, OUTPUT_DIR / "webtrust_cnn_lstm_external_validation_weights.pt")
    joblib.dump(scaler, OUTPUT_DIR / "feature_scaler.joblib")
    joblib.dump(calibrator, OUTPUT_DIR / "platt_calibrator.joblib")
    pd.DataFrame(history).to_csv(OUTPUT_DIR / "training_history.csv", index=False)

    print("\n[9/9] External validation (v2) completed.")
    print(f"\nTuned threshold (from internal validation, target TNR>={TARGET_TNR}): {tuned_threshold:.4f}")
    print("\nEXTERNAL METRICS (default threshold 0.5)")
    for metric, value in external_metrics_default.items():
        print(f"{metric:26s}: {value}")
    print(f"\nEXTERNAL METRICS (tuned threshold {tuned_threshold:.4f})")
    for metric, value in external_metrics_tuned.items():
        print(f"{metric:26s}: {value}")
    print(f"\nOutputs saved to:\n{OUTPUT_DIR}")
    print(f"Total runtime: {(time.time() - start) / 60:.1f} minutes", flush=True)


if __name__ == "__main__":
    main()