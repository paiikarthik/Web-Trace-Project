# -*- coding: utf-8 -*-
"""
WebTrust - Feature Ablation Study (Experiment 2)
================================================

 Runs six feature configurations with the same CNN-LSTM architecture and five
random seeds. It imports the user's existing v4 repeated-domain script so the
URL cleaning, 14 feature extraction, domain grouping, split logic, character
encoding, and CNN-LSTM hyperparameters remain consistent.

IMPORTANT
---------
1. Put this file in the SAME folder as:
   webtrust_v4_repeated_domain_splits.py
2. Open the base script and verify DATA_FILE points to your PhiUSIIL CSV.
3. This study is computationally expensive: 6 conditions x 5 seeds = 30 fits.
4. Results are saved incrementally after each fit, so progress is not lost.
5. Test partition is never used to select features, models, or thresholds.
6. This is an ablation of the CNN-LSTM model, not every model in your paper.

Install if needed:
    pip install pandas numpy scikit-learn torch matplotlib xgboost joblib
"""

import time
import json 
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    balanced_accuracy_score,
)

# Import the original, already-used WebTrust code. Keep both files together.
import webtrust_v4_repeated_domain_splits as base

warnings.filterwarnings("ignore", category=UserWarning)

# ----------------------------- SETTINGS --------------------------------------
SEEDS = [42, 52, 62, 72, 82]
FEATURES = list(base.FEATURE_NAMES)
OUTPUT_ROOT = Path(base.OUTPUT_DIR) / "Feature_Ablation_Study_5Seeds"

# Exact feature groups. Adjust only if your approved project feature definition
# differs; record any change in the paper/report.
KEYWORD_FEATURES = ["kw_count", "has_kw"]
ENTROPY_OBFUSCATION_FEATURES = [
    "HasObfuscation", "NoOfObfuscatedChar", "netloc_entropy"
]
DOMAIN_STRUCTURE_FEATURES = [
    "DomainLength", "IsDomainIP", "TLDLength", "NoOfSubDomain",
    "hyphen_domain", "dot_domain", "is_susp_tld",
    "digits_domain", "digit_ratio_domain",
]

ABLATIONS = {
    "A_All_14_Features": FEATURES,
    "B_Without_Keyword": [f for f in FEATURES if f not in KEYWORD_FEATURES],
    "C_Without_Domain_Structure": [
        f for f in FEATURES if f not in DOMAIN_STRUCTURE_FEATURES
    ],
    "D_Without_Entropy_Obfuscation": [
        f for f in FEATURES if f not in ENTROPY_OBFUSCATION_FEATURES
    ],
    "E_Domain_Features_Only": DOMAIN_STRUCTURE_FEATURES,
    "F_Character_Sequence_Only": [],
}


# ------------------------- MODEL ARCHITECTURE -------------------------------
class CharacterOnlyCNNLSTM(nn.Module):
    """Same character CNN-BiLSTM trunk, with no tabular-feature branch."""
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(base.VOCAB_SIZE, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 48, kernel_size=3, padding=1)
        self.lstm = nn.LSTM(48, 48, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Linear(96, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 1),
        )

    def forward(self, seq, lengths, tab):
        x = torch.relu(self.conv(self.embedding(seq).transpose(1, 2))).transpose(1, 2)
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)
        pooled = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return self.head(pooled).squeeze(1)


def make_ablation_model(n_features):
    # Conditions A-E use the original CNNLSTMModel definition from the base file.
    # F removes the engineered-feature branch entirely.
    if n_features == 0:
        return CharacterOnlyCNNLSTM()
    return base.CNNLSTMModel(n_features)


# --------------------------- TRAINING ----------------------------------------
def train_model(model, seq_all, lengths_all, X_scaled, y, fit_idx, val_idx, seed):
    base.set_seed(seed)
    model = model.to(base.DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base.DL_LEARNING_RATE,
        weight_decay=base.DL_WEIGHT_DECAY,
    )
    criterion = nn.BCEWithLogitsLoss()

    loader = base.make_loader(
        seq_all[fit_idx], X_scaled[fit_idx], y[fit_idx], shuffle=True
    )
    best_val_loss = float("inf")
    best_state = None
    patience_count = 0

    for epoch in range(base.DL_EPOCHS):
        model.train()
        epoch_losses = []
        for seq_batch, tab_batch, labels in loader:
            seq_batch = seq_batch.long().to(base.DEVICE)
            tab_batch = tab_batch.to(base.DEVICE)
            labels = labels.to(base.DEVICE)
            batch_lengths = (seq_batch != 0).sum(dim=1).clamp(min=1)

            optimizer.zero_grad(set_to_none=True)
            logits = model(seq_batch, batch_lengths, tab_batch)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))

        val_prob = base.predict_dl(
            model, seq_all[val_idx], lengths_all[val_idx], X_scaled[val_idx]
        )
        val_prob = np.clip(val_prob, 1e-7, 1.0 - 1e-7)
        val_loss = float(
            -np.mean(
                y[val_idx] * np.log(val_prob)
                + (1 - y[val_idx]) * np.log(1 - val_prob)
            )
        )
        print(
            f"      Epoch {epoch + 1}/{base.DL_EPOCHS} | "
            f"train loss={np.mean(epoch_losses):.4f} | "
            f"validation log-loss={val_loss:.4f}",
            flush=True,
        )

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= base.DL_PATIENCE:
                print("      Early stopping.", flush=True)
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a best checkpoint.")
    model.load_state_dict(best_state)
    model.to(base.DEVICE)
    return model


# ---------------------------- EVALUATION -------------------------------------
def evaluate(y_true, p_phishing):
    p_phishing = np.clip(np.asarray(p_phishing, dtype=float), 1e-7, 1 - 1e-7)
    predicted = (p_phishing >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y_true, predicted),
        "Precision": precision_score(y_true, predicted, zero_division=0),
        "Recall_TPR": recall_score(y_true, predicted, zero_division=0),
        "Specificity_TNR": tn / max(tn + fp, 1),
        "F1": f1_score(y_true, predicted, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, p_phishing),
        "PR_AUC": average_precision_score(y_true, p_phishing),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, predicted),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
    }


def summarize_results(results_df):
    metrics = [
        "Accuracy", "Precision", "Recall_TPR", "Specificity_TNR",
        "F1", "ROC_AUC", "PR_AUC", "Balanced_Accuracy",
    ]
    grouped = results_df.groupby("Ablation")[metrics].agg(["mean", "std"])
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    return grouped.reset_index()


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    started = time.time()

    print("=" * 78)
    print("WEBTRUST EXPERIMENT 2: FEATURE ABLATION")
    print(f"Device: {base.DEVICE}")
    print(f"Seeds: {SEEDS}")
    print(f"Runs: {len(SEEDS) * len(ABLATIONS)} CNN-LSTM fits")
    print(f"Results folder: {OUTPUT_ROOT}")
    print("=" * 78, flush=True)

    # One shared URL/feature extraction pass; splits are generated per seed.
    urls, y = base.load_training_data(base.DATA_FILE)
    feature_df, domain_groups = base.extract_feature_table(urls)
    feature_df = feature_df[FEATURES]
    X_all = feature_df.to_numpy(dtype=np.float32)
    sequences, sequence_lengths = base.encode_urls(urls)

    results = []
    progress_file = OUTPUT_ROOT / "ablation_results_progress.csv"

    for seed in SEEDS:
        print(f"\n{'#' * 75}\nSEED {seed}\n{'#' * 75}", flush=True)
        base.RANDOM_SEED = int(seed)
        base.set_seed(seed)
        split = base.make_domain_split(domain_groups, y)

        # Match the base repeated-seed experiment's optional training cap.
        fit_idx = base.cap_training_indices(split["fit"], y)
        val_idx = split["validation"]
        cal_idx = split["calibration"]
        test_idx = split["test"]

        # Explicit no-overlap audit for the four partitions.
        partition_names = ["fit", "validation", "calibration", "test"]
        for i in range(len(partition_names)):
            for j in range(i + 1, len(partition_names)):
                left, right = partition_names[i], partition_names[j]
                overlap = set(domain_groups[split[left]]) & set(domain_groups[split[right]])
                if overlap:
                    raise AssertionError(
                        f"Domain leakage in seed {seed}: {left} / {right}"
                    )
        print(
            f"Partition sizes: fit={len(fit_idx):,}, val={len(val_idx):,}, "
            f"cal={len(cal_idx):,}, test={len(test_idx):,}; domain check PASSED.",
            flush=True,
        )

        for ablation, selected_features in ABLATIONS.items():
            print(
                f"\n--- {ablation} | {len(selected_features)} tabular features ---",
                flush=True,
            )
            run_started = time.time()

            if selected_features:
                positions = [FEATURES.index(feature) for feature in selected_features]
                selected_raw = X_all[:, positions]
                scaler = StandardScaler()
                # Fit scaler ONLY on training/fit partition.
                scaler.fit(selected_raw[fit_idx])
                selected_scaled = scaler.transform(selected_raw).astype(np.float32)
            else:
                # Character-only condition: no engineered columns.
                selected_scaled = np.zeros((len(urls), 0), dtype=np.float32)

            model = make_ablation_model(len(selected_features))
            model = train_model(
                model, sequences, sequence_lengths, selected_scaled,
                y, fit_idx, val_idx, seed,
            )

            # Calibration is learned from calibration partition only.
            calibration_prob = base.predict_dl(
                model, sequences[cal_idx], sequence_lengths[cal_idx],
                selected_scaled[cal_idx],
            )
            calibrator = base.PlattCalibrator(True).fit(calibration_prob, y[cal_idx])

            # Final test prediction: test partition is not used for tuning.
            raw_test_prob = base.predict_dl(
                model, sequences[test_idx], sequence_lengths[test_idx],
                selected_scaled[test_idx],
            )
            calibrated_test_prob = calibrator.predict(raw_test_prob)
            scores = evaluate(y[test_idx], calibrated_test_prob)

            results.append({
                "Ablation": ablation,
                "Seed": seed,
                "Feature_Count": len(selected_features),
                "Features": ";".join(selected_features) if selected_features else "URL character sequence only",
                "Architecture": "Original v4 CNN-LSTM" if selected_features else "CNN-LSTM character-only branch",
                **scores,
                "Fit_Runtime_Minutes": (time.time() - run_started) / 60.0,
            })

            # Save after each trained condition to preserve completed work.
            current = pd.DataFrame(results)
            current.to_csv(progress_file, index=False)
            print(
                f"TEST: accuracy={scores['Accuracy']:.4f}, "
                f"precision={scores['Precision']:.4f}, "
                f"recall={scores['Recall_TPR']:.4f}, "
                f"F1={scores['F1']:.4f}, "
                f"ROC-AUC={scores['ROC_AUC']:.4f}; "
                f"time={(time.time() - run_started) / 60:.1f} min",
                flush=True,
            )

    all_results = pd.DataFrame(results)
    all_results.to_csv(OUTPUT_ROOT / "ablation_all_seed_results.csv", index=False)
    summary = summarize_results(all_results)
    summary.to_csv(OUTPUT_ROOT / "ablation_mean_std_5seeds.csv", index=False)

    # Record the feature grouping/methodology alongside the numeric outputs.
    method = {
        "experiment": "Feature ablation study",
        "seeds": SEEDS,
        "positive_class": "phishing = 1",
        "base_architecture": "v4 Character CNN-LSTM",
        "threshold": 0.5,
        "calibration": "Platt scaling fitted only on calibration partition",
        "test_policy": "Test set used only for final evaluation",
        "feature_groups": {
            "keywords": KEYWORD_FEATURES,
            "domain_structure": DOMAIN_STRUCTURE_FEATURES,
            "entropy_obfuscation": ENTROPY_OBFUSCATION_FEATURES,
        },
        "ablation_conditions": ABLATIONS,
    }
    with open(OUTPUT_ROOT / "ablation_methodology.json", "w", encoding="utf-8") as file:
        json.dump(method, file, indent=2)

    # Plot mean and standard deviation of headline metrics.
    headline = ["Accuracy", "F1", "ROC_AUC"]
    x = np.arange(len(summary))
    bar_width = 0.24
    fig, ax = plt.subplots(figsize=(13, 6))
    for metric_index, metric in enumerate(headline):
        mean_values = summary[f"{metric}_mean"].to_numpy()
        std_values = summary[f"{metric}_std"].fillna(0).to_numpy()
        ax.bar(
            x + (metric_index - 1) * bar_width,
            mean_values,
            bar_width,
            yerr=std_values,
            capsize=3,
            label=metric,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(summary["Ablation"], rotation=25, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Test score (mean ± standard deviation)")
    ax.set_title("WebTrust Feature Ablation — 5 Domain-Disjoint Seeds")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_ROOT / "ablation_mean_std_plot.png", dpi=180)
    plt.close(fig)

    print("\n" + "=" * 78)
    print("FINAL FEATURE ABLATION SUMMARY: MEAN ± STANDARD DEVIATION")
    print("=" * 78)
    display_cols = ["Ablation"]
    for metric in headline + ["Precision", "Recall_TPR", "Specificity_TNR", "PR_AUC"]:
        display_cols.extend([f"{metric}_mean", f"{metric}_std"])
    print(summary[display_cols].to_string(
        index=False, float_format=lambda value: f"{value:.4f}"
    )) 
    print(f"\nTotal runtime: {(time.time() - started) / 60:.1f} minutes")
    print(f"Saved results in: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
