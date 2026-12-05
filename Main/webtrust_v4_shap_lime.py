# -*- coding: utf-8 -*-
"""
WebTrust v4 SHAP + LIME add-on
--------------------------------
This module adds model explainability without changing the v4 training,
feature extraction, domain-disjoint split, or evaluation pipeline.

Supports:
- Standalone ML models
- Deep-learning models (explains tabular features while holding URL sequence fixed)
- ML + DNN soft-voting combinations

Target convention: 1 = phishing, 0 = legitimate
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import shap

from lime.lime_tabular import LimeTabularExplainer

 
@torch.no_grad()
def predict_dl(model, seq, lengths, tab, batch_size=512):
    """Inference helper matching the v4 model input format."""
    model.eval()
    probabilities = []
    device = next(model.parameters()).device

    for start in range(0, len(seq), batch_size):
        end = min(start + batch_size, len(seq))
        seq_batch = torch.from_numpy(
            np.asarray(seq[start:end], dtype=np.int64)
        ).to(device)
        length_batch = torch.from_numpy(
            np.asarray(lengths[start:end], dtype=np.int64)
        ).to(device)
        tab_batch = torch.from_numpy(
            np.asarray(tab[start:end], dtype=np.float32)
        ).to(device)

        logits = model(seq_batch, length_batch, tab_batch)
        probabilities.append(
            torch.sigmoid(logits).detach().cpu().numpy()
        )

    return (
        np.concatenate(probabilities)
        if probabilities
        else np.array([], dtype=float)
    )


def explain_webtrust_model(
    selected_model,
    X_raw,
    scaler,
    seq_all,
    lengths_all,
    fit_idx,
    val_idx,
    y,
    ml_models,
    dl_models,
    calibrators,
    output_dir,
    feature_names,
    seed=42,
    shap_examples=5,
    lime_examples=5,
    shap_background=30,
    shap_nsamples=100,
    lime_samples=1500,
):
    """
    Generate SHAP and LIME explanations for the validation-selected model.

    Parameters are objects already created by the v4 training script.
    X_raw must contain the 14 unscaled engineered features.
    The final test partition is intentionally not used for explanation
    selection; examples are sampled from validation.
    """

    output_dir = Path(output_dir) / "explainability"
    output_dir.mkdir(parents=True, exist_ok=True)

    X_raw = np.asarray(X_raw, dtype=np.float32)
    rng = np.random.default_rng(seed)

    if len(fit_idx) == 0 or len(val_idx) == 0:
        raise ValueError("fit_idx and val_idx must both contain rows.")

    # Sample background rows only from the fit partition.
    bg_n = min(int(shap_background), len(fit_idx))
    background_idx = rng.choice(fit_idx, size=bg_n, replace=False)
    background_raw = X_raw[background_idx]

    # Explain only validation examples.
    n_explain = min(
        max(int(shap_examples), int(lime_examples)),
        len(val_idx)
    )
    explanation_idx = rng.choice(val_idx, size=n_explain, replace=False)

    def calibrated_ml_probability(model_name, rows_raw):
        rows_raw = np.asarray(rows_raw, dtype=np.float32)
        rows_scaled = scaler.transform(rows_raw).astype(np.float32)
        model = ml_models[model_name]
        calibrator = calibrators[model_name]

        if model_name == "04 Logistic Regression":
            raw_score = model.predict_proba(rows_scaled)[:, 1]
        elif model_name == "05 Linear SVM":
            raw_score = model.decision_function(rows_scaled)
        else:
            raw_score = model.predict_proba(rows_raw)[:, 1]

        return calibrator.predict(raw_score)

    def calibrated_dl_probability(model_name, rows_raw, fixed_idx):
        rows_raw = np.asarray(rows_raw, dtype=np.float32)
        rows_scaled = scaler.transform(rows_raw).astype(np.float32)

        model = dl_models[model_name]
        calibrator = calibrators[model_name]

        # Preserve this example's character sequence for every perturbed row.
        fixed_seq = np.asarray(seq_all[fixed_idx])
        fixed_length = int(lengths_all[fixed_idx])

        seq_batch = np.repeat(fixed_seq[None, :], len(rows_raw), axis=0)
        length_batch = np.full(len(rows_raw), fixed_length, dtype=np.int64)

        raw_probability = predict_dl(
            model,
            seq_batch,
            length_batch,
            rows_scaled,
        )
        return calibrator.predict(raw_probability)

    def predict_selected(rows_raw, fixed_idx):
        rows_raw = np.asarray(rows_raw, dtype=np.float32)

        # Standalone ML model
        if selected_model in ml_models:
            return calibrated_ml_probability(selected_model, rows_raw)

        # Standalone deep-learning model
        if selected_model in dl_models:
            return calibrated_dl_probability(
                selected_model, rows_raw, fixed_idx
            )

        # Soft-voting model
        combinations = {
            "RF + DNN (soft voting)": (
                "01 Random Forest", "06 DNN / MLP"
            ),
            "XGBoost + DNN (soft voting)": (
                "02 XGBoost", "06 DNN / MLP"
            ),
            "Linear SVM + DNN (soft voting)": (
                "05 Linear SVM", "06 DNN / MLP"
            ),
        }

        if selected_model not in combinations:
            raise ValueError(
                "Selected model is not supported by the explainability "
                f"module: {selected_model}"
            )

        ml_name, dl_name = combinations[selected_model]
        ml_probability = calibrated_ml_probability(ml_name, rows_raw)
        dl_probability = calibrated_dl_probability(
            dl_name, rows_raw, fixed_idx
        )
        return 0.5 * (ml_probability + dl_probability)

    # ---------------- SHAP ----------------
    print("\n[SHAP] Explaining validation examples...")
    shap_rows = []
    shap_values_rows = []

    for number, idx in enumerate(
        explanation_idx[:int(shap_examples)], start=1
    ):
        idx = int(idx)
        print(f"  SHAP example {number}/{min(shap_examples, n_explain)}")

        def prediction_for_this_url(rows):
            return predict_selected(rows, fixed_idx=idx)

        kernel_explainer = shap.KernelExplainer(
            prediction_for_this_url,
            background_raw,
        )

        row = X_raw[idx:idx + 1]
        values = kernel_explainer.shap_values(
            row,
            nsamples=int(shap_nsamples),
        )

        if isinstance(values, list):
            values = values[-1]
        values = np.asarray(values)

        # Normalize common SHAP return shapes to one vector.
        if values.ndim == 3:
            values = values[0, :, -1]
        elif values.ndim == 2:
            values = values[0]
        values = values.reshape(-1)

        if len(values) != len(feature_names):
            raise RuntimeError(
                "SHAP returned an unexpected feature dimension: "
                f"{len(values)} versus {len(feature_names)}"
            )

        shap_values_rows.append(values)
        shap_rows.append(row[0])

    shap_matrix = np.vstack(shap_values_rows)
    feature_matrix = np.vstack(shap_rows)

    # SHAP summary plot
    plt.figure()
    shap.summary_plot(
        shap_matrix,
        feature_matrix,
        feature_names=list(feature_names),
        show=False,
    )
    plt.savefig(
        output_dir / "shap_summary.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close("all")

    # SHAP mean absolute feature importance
    shap_importance = pd.DataFrame({
        "Feature": list(feature_names),
        "Mean_Absolute_SHAP": np.mean(np.abs(shap_matrix), axis=0),
    }).sort_values("Mean_Absolute_SHAP", ascending=False)

    shap_importance.to_csv(
        output_dir / "shap_feature_importance.csv",
        index=False,
    )

    # Per-example SHAP values
    per_example = pd.DataFrame(
        shap_matrix,
        columns=list(feature_names),
    )
    per_example.insert(
        0, "Validation_Row_Index",
        [int(i) for i in explanation_idx[:len(shap_matrix)]]
    )
    per_example.to_csv(
        output_dir / "shap_values_per_validation_example.csv",
        index=False,
    )

    # ---------------- LIME ----------------
    print("\n[LIME] Explaining validation examples...")

    lime_explainer = LimeTabularExplainer(
        training_data=X_raw[fit_idx],
        feature_names=list(feature_names),
        class_names=["Legitimate", "Phishing"],
        mode="classification",
        discretize_continuous=True,
        random_state=seed,
    )

    lime_output_rows = []

    for number, idx in enumerate(
        explanation_idx[:int(lime_examples)], start=1
    ):
        idx = int(idx)
        print(f"  LIME example {number}/{min(lime_examples, n_explain)}")

        def lime_predict(rows):
            phishing_probability = predict_selected(
                rows, fixed_idx=idx
            )
            phishing_probability = np.clip(
                phishing_probability, 0.0, 1.0
            )
            legitimate_probability = 1.0 - phishing_probability
            return np.column_stack((
                legitimate_probability,
                phishing_probability,
            ))

        explanation = lime_explainer.explain_instance(
            data_row=X_raw[idx],
            predict_fn=lime_predict,
            num_features=len(feature_names),
            num_samples=int(lime_samples),
        )

        html_path = output_dir / f"lime_validation_example_{number}.html"
        explanation.save_to_file(str(html_path))

        predicted_probability = float(
            predict_selected(
                X_raw[idx:idx + 1], fixed_idx=idx
            )[0]
        )

        for feature_condition, weight in explanation.as_list():
            lime_output_rows.append({
                "Example_Number": number,
                "Validation_Row_Index": idx,
                "True_Label_Phishing_1": int(y[idx]),
                "Predicted_Phishing_Probability": predicted_probability,
                "Feature_Condition": feature_condition,
                "LIME_Weight": float(weight),
                "HTML_File": html_path.name,
            })

    pd.DataFrame(lime_output_rows).to_csv(
        output_dir / "lime_explanations.csv",
        index=False,
    )

    print("\nSHAP and LIME finished.")
    print(f"Explainability outputs: {output_dir.resolve()}")
    return output_dir
