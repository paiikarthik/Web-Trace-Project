# -*- coding: utf-8 -*-
"""
Created on Sat Nov 21 17:51:42 2026

@author: Karthik Pai
"""

# -*- coding: utf-8 -*-
"""
WebTrust: 13-model URL-only phishing detection comparison (v2 - tab-feature fix)
=================================================================================

CHANGE FROM v1
--------------
All four character-level deep learning models (CNN-1D, BiLSTM, CNN-LSTM,
Self-Attention) previously accepted the 14 engineered tabular features as a
`tab` argument but never used them inside forward() - only the raw character
sequence was used. This version fixes that: every deep model now projects the
14-feature tabular vector through a small dense layer and concatenates it with
the pooled character representation before the final classification head.

Nothing else changed: same data loading, same domain-disjoint split logic,
same calibration, same evaluation, same outputs. This isolates the effect of
the single fix so you can compare directly against your v1 results.

Models
------
5 Machine Learning:
  1. Random Forest
  2. XGBoost
  3. Decision Tree
  4. Logistic Regression
  5. Linear SVM

5 Deep Learning (now character sequence + 14 tabular features):
  6. DNN / MLP (14 engineered URL features only, unchanged)
  7. Character-level 1D CNN + tabular features
  8. Character-level BiLSTM + tabular features
  9. Character-level CNN-BiLSTM + tabular features
 10. Character-level Self-Attention Transformer + tabular features

3 Mixed ML + DL soft-voting combinations:
 11. Random Forest + DNN
 12. XGBoost + DNN
 13. Linear SVM + DNN

Research safeguards
-------------------
- Uses URL text only; it does not download or scrape website pages.
- Uses the 14 URL-only features documented in the WebTrust project audit.
- PhiUSIIL label mapping: 0 = phishing, 1 = legitimate. Internally, 1 = phishing.
- Removes duplicate canonical URLs.
- Uses a domain-disjoint 60/10/10/20 fit/validation/calibration/test split.
- Fits scaling and probability calibration without using the final test set.
- Uses the same fit/validation/calibration/test partitions for all models.
- Mixed models average calibrated probabilities (soft voting).

Run in Spyder: set DATA_FILE below, then press Run.
Required packages:
  pip install pandas numpy scikit-learn xgboost torch matplotlib joblib

Optional external CSV:
  columns: url (or URL), label; EXTERNAL_LABEL_PHISHING=1 means label 1 is phishing.
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import re
import math
import json
import time
import random
import warnings
import ipaddress
from urllib.parse import urlsplit
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    balanced_accuracy_score, brier_score_loss, log_loss,
)

try:
    from xgboost import XGBClassifier
except Exception as exc:
    raise ImportError(
        "XGBoost is required for this 13-model experiment. Install it with: pip install xgboost"
    ) from exc

# Prefer the Public Suffix List (including private hosting suffixes) for domain grouping.
# A curated offline fallback below is used if tldextract is not installed.
try:
    import tldextract
    _PSL_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)
except Exception:
    _PSL_EXTRACT = None

warnings.filterwarnings("ignore", category=UserWarning)

# =============================================================================
# 1. USER SETTINGS - CHANGE ONLY THESE PATHS / RUNTIME SETTINGS FIRST
# =============================================================================
DATA_FILE = "PhiUSIIL_Phishing_URL_Dataset.csv"  # Put full path here if needed.
OUTPUT_DIR = "WebTrust_13_Model_Results_v2_tabfix"
EXTERNAL_FILE = None  # Example: r"C:\Users\Karthik Pai\Documents\WebTrust\Dataset.csv"

# PhiUSIIL: 0 = phishing, 1 = legitimate. Internally the code converts phishing to 1.
PHIUSIIL_PHISHING_LABEL = 0
# Optional external file: set this to 1 if external label 1 means phishing, or 0 otherwise.
EXTERNAL_LABEL_PHISHING = 1

RANDOM_SEED = 42
TEST_GROUP_FRACTION = 0.20
VALIDATION_FRACTION_OF_REMAINDER = 0.25  # makes val and calibration 10% each overall
MAX_TRAIN_ROWS = 100000  # identical cap for every model; set None to use all fit rows
MAX_CHAR_LENGTH = 120
DL_EPOCHS = 5
DL_PATIENCE = 2
DL_BATCH_SIZE = 512
DL_LEARNING_RATE = 0.001
DL_WEIGHT_DECAY = 0.0001
SHOW_PROGRESS_EVERY_EPOCH = True

# For a quick smoke test only, set e.g. 12000. Keep None for research runs.
QUICK_TEST_ROWS = None

# CPU/GPU setup
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CPU_THREADS = max(1, min(8, os.cpu_count() or 4))
torch.set_num_threads(CPU_THREADS)

# =============================================================================
# 2. REPRODUCIBILITY AND URL-ONLY FEATURE EXTRACTION
# =============================================================================

def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# The feature list is intentionally restricted to URL/domain information.
FEATURE_NAMES = [
    "DomainLength", "IsDomainIP", "TLDLength", "NoOfSubDomain",
    "HasObfuscation", "NoOfObfuscatedChar", "netloc_entropy",
    "hyphen_domain", "dot_domain", "kw_count", "has_kw",
    "is_susp_tld", "digits_domain", "digit_ratio_domain",
]

SUSPICIOUS_TLDS = {
    "gq", "tk", "ml", "cf", "ga", "xyz", "top", "shop", "club",
    "online", "site", "live", "icu", "buzz", "ru", "work", "click",
}
PHISHING_KEYWORDS = {
    "login", "logon", "signin", "sign-in", "verify", "verification",
    "secure", "security", "account", "banking", "wallet", "payment",
    "pay", "confirm", "password", "update", "recover", "webscr",
    "credential", "auth", "authenticate", "support",
}
MULTI_LABEL_SUFFIXES = {
    "co.uk", "org.uk", "gov.uk", "ac.uk", "com.au", "net.au", "org.au",
    "edu.au", "gov.au", "co.in", "com.in", "org.in", "net.in", "ac.in",
    "edu.in", "gov.in", "co.nz", "org.nz", "net.nz", "com.br", "com.cn",
    "com.sg", "com.my", "com.ph", "co.za", "com.mx", "co.jp", "ne.jp",
}
SHARED_HOST_SUFFIXES = {
    "vercel.app", "netlify.app", "firebaseapp.com", "web.app", "pages.dev",
    "workers.dev", "github.io", "herokuapp.com", "ngrok.io", "ngrok-free.app",
    "blogspot.com", "000webhostapp.com", "duckdns.org", "azurewebsites.net",
    "repl.co", "glitch.me", "onrender.com", "weebly.com", "weeblysite.com",
}

CHARACTERS = "abcdefghijklmnopqrstuvwxyz0123456789-._~:/?#[]@!$&'()*+,;=%\\"
CHAR_TO_ID = {ch: i + 2 for i, ch in enumerate(CHARACTERS)}  # 0 = padding, 1 = unknown
VOCAB_SIZE = len(CHAR_TO_ID) + 2
UNKNOWN_ID = 1


def canonical_url(url):
    """Normalize scheme and leading www away for model input; do not access the website."""
    text = str(url).strip().lower()
    text = re.sub(r"^[a-z][a-z0-9+.-]*://", "", text)
    text = re.sub(r"^www\.", "", text)
    return text


def get_url_parts(url):
    text = str(url).strip()
    candidate = text if re.match(r"^[a-z][a-z0-9+.-]*://", text, flags=re.I) else "http://" + text
    try:
        parsed = urlsplit(candidate)
        host = (parsed.hostname or "").strip(".").lower()
        netloc = (parsed.netloc or host).lower()
        path = parsed.path or ""
        query = parsed.query or ""
    except Exception:
        host, netloc, path, query = "", "", "", ""
    return host, netloc, path, query


def entropy(value):
    value = str(value)
    if not value:
        return 0.0
    counts = Counter(value)
    n = len(value)
    return float(-sum((count / n) * math.log2(count / n) for count in counts.values()))


def domain_parts(host):
    """Return (tld, subdomain_count, registrable-domain group) without external PSL downloads."""
    host = (host or "").lower().strip(".")
    if not host:
        return "", 0, "unknown"
    try:
        ipaddress.ip_address(host)
        return "", 0, host
    except ValueError:
        pass

    # Use PSL parsing when available; this handles public multi-label suffixes and
    # private hosting tenants such as tenant.vercel.app correctly.
    if _PSL_EXTRACT is not None:
        try:
            extracted = _PSL_EXTRACT(host)
            if extracted.domain and extracted.suffix:
                suffix_labels = extracted.suffix.split(".")
                tld = suffix_labels[-1]
                sub_count = len(extracted.subdomain.split(".")) if extracted.subdomain else 0
                registrable = f"{extracted.domain}.{extracted.suffix}"
                return tld, sub_count, registrable
        except Exception:
            pass

    labels = [part for part in host.split(".") if part]
    if len(labels) == 1:
        return labels[-1], 0, host

    for suffix in SHARED_HOST_SUFFIXES:
        if host == suffix or host.endswith("." + suffix):
            prefix = host[: -(len(suffix) + 1)] if host != suffix else ""
            tenant = prefix.split(".")[-1] if prefix else "unknown-tenant"
            return suffix.split(".")[-1], max(0, len(prefix.split(".")) - 1), tenant + "." + suffix

    last_two = ".".join(labels[-2:])
    if last_two in MULTI_LABEL_SUFFIXES and len(labels) >= 3:
        tld = last_two
        registrable = ".".join(labels[-3:])
        sub_count = max(0, len(labels) - 3)
    else:
        tld = labels[-1]
        registrable = ".".join(labels[-2:])
        sub_count = max(0, len(labels) - 2)
    return tld, sub_count, registrable


def extract_one(url):
    host, netloc, path, query = get_url_parts(url)
    host_no_www = host[4:] if host.startswith("www.") else host
    tld, sub_count, group = domain_parts(host_no_www)

    try:
        ipaddress.ip_address(host_no_www)
        is_ip = 1
    except ValueError:
        is_ip = 0

    full = canonical_url(url)
    # Count encoded bytes and common URL obfuscation markers. This is URL-only.
    encoded_count = len(re.findall(r"%[0-9a-f]{2}", full, flags=re.I))
    obfuscated_count = encoded_count + full.count("@") + full.count("\\")
    tokens = set(re.findall(r"[a-z0-9]+", full))
    kw_count = len(tokens.intersection(PHISHING_KEYWORDS))
    digits = sum(ch.isdigit() for ch in host_no_www)
    host_len = max(len(host_no_www), 1)

    row = {
        "DomainLength": len(host_no_www),
        "IsDomainIP": is_ip,
        "TLDLength": len(tld),
        "NoOfSubDomain": sub_count,
        "HasObfuscation": int(obfuscated_count > 0),
        "NoOfObfuscatedChar": obfuscated_count,
        "netloc_entropy": entropy(netloc),
        "hyphen_domain": host_no_www.count("-"),
        "dot_domain": host_no_www.count("."),
        "kw_count": kw_count,
        "has_kw": int(kw_count > 0),
        "is_susp_tld": int(tld in SUSPICIOUS_TLDS),
        "digits_domain": digits,
        "digit_ratio_domain": digits / host_len,
    }
    return row, group


def extract_feature_table(urls):
    rows, groups = [], []
    for url in urls:
        row, group = extract_one(url)
        rows.append(row)
        groups.append(group)
    frame = pd.DataFrame.from_records(rows, columns=FEATURE_NAMES)
    frame = frame.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return frame.astype(np.float32), np.asarray(groups, dtype=str)


def encode_urls(urls):
    """Compact uint8 character encoding; convert to torch.long only per mini-batch."""
    out = np.zeros((len(urls), MAX_CHAR_LENGTH), dtype=np.uint8)
    lengths = np.ones(len(urls), dtype=np.int64)
    for i, url in enumerate(urls):
        text = canonical_url(url)[:MAX_CHAR_LENGTH]
        if not text:
            text = "x"
        ids = [CHAR_TO_ID.get(ch, UNKNOWN_ID) for ch in text]
        out[i, :len(ids)] = np.asarray(ids, dtype=np.uint8)
        lengths[i] = len(ids)
    return out, lengths

# =============================================================================
# 3. DATA LOADING AND DOMAIN-DISJOINT SPLIT
# =============================================================================

def load_training_data(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Training CSV not found: {os.path.abspath(path)}\n"
            "Set DATA_FILE at the top of this script to the correct PhiUSIIL CSV path."
        )
    df = pd.read_csv(path, low_memory=False)
    required = {"URL", "label"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"PhiUSIIL file is missing required columns: {sorted(missing)}")
    df = df.dropna(subset=["URL", "label"]).copy()
    df["URL"] = df["URL"].astype(str).str.strip()
    df = df[df["URL"].str.len() > 0].copy()
    df["label"] = pd.to_numeric(df["label"], errors="raise").astype(int)
    observed = set(df["label"].unique())
    if observed != {0, 1}:
        raise ValueError(f"Expected binary labels 0 and 1, found {sorted(observed)}")

    df["_canonical"] = df["URL"].map(canonical_url)
    before = len(df)
    # If one canonical URL has conflicting labels, remove that URL group rather than
    # silently keeping whichever label happens to appear first.
    label_counts = df.groupby("_canonical")["label"].nunique()
    conflicting_urls = set(label_counts[label_counts > 1].index)
    if conflicting_urls:
        df = df[~df["_canonical"].isin(conflicting_urls)].copy()
        print(f"Removed {len(conflicting_urls):,} canonical URLs with conflicting labels.")
    before_dedup = len(df)
    df = df.drop_duplicates(subset="_canonical").reset_index(drop=True)
    print(f"Removed {before_dedup - len(df):,} duplicate canonical URLs; {before - len(df):,} rows removed in total.")

    if QUICK_TEST_ROWS is not None:
        df = df.sample(n=min(int(QUICK_TEST_ROWS), len(df)), random_state=RANDOM_SEED).reset_index(drop=True)
        print(f"QUICK TEST MODE: using {len(df):,} rows only. Do not report this as final research results.")

    # Convert PhiUSIIL labels to a consistent target: 1 = phishing, 0 = legitimate.
    y = (df["label"].to_numpy() == PHIUSIIL_PHISHING_LABEL).astype(np.int64)
    urls = df["URL"].tolist()
    return urls, y


def make_domain_split(groups, y):
    """Create domain-disjoint fit/val/cal/test sets; retry seeds if any split is single-class."""
    indices = np.arange(len(y))
    for seed in range(RANDOM_SEED, RANDOM_SEED + 50):
        outer = GroupShuffleSplit(n_splits=1, test_size=TEST_GROUP_FRACTION, random_state=seed)
        rest_idx, test_idx = next(outer.split(indices, y, groups))

        inner = GroupShuffleSplit(n_splits=1, test_size=VALIDATION_FRACTION_OF_REMAINDER, random_state=seed + 100)
        fit_rel, hold_rel = next(inner.split(rest_idx, y[rest_idx], groups[rest_idx]))
        fit_idx, hold_idx = rest_idx[fit_rel], rest_idx[hold_rel]

        hold_split = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 200)
        val_rel, cal_rel = next(hold_split.split(hold_idx, y[hold_idx], groups[hold_idx]))
        val_idx, cal_idx = hold_idx[val_rel], hold_idx[cal_rel]

        splits = {"fit": fit_idx, "validation": val_idx, "calibration": cal_idx, "test": test_idx}
        if all(len(np.unique(y[idx])) == 2 for idx in splits.values()):
            # Assert no domain crosses partitions.
            keys = list(splits)
            valid = True
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    if set(groups[splits[keys[i]]]).intersection(set(groups[splits[keys[j]]])):
                        valid = False
            if valid:
                return splits
    raise RuntimeError("Could not create four two-class domain-disjoint partitions. Check dataset/domain groups.")


def cap_training_indices(fit_idx, y):
    """Apply the same optional training-row cap to every one of the 13 models."""
    if MAX_TRAIN_ROWS is None or len(fit_idx) <= int(MAX_TRAIN_ROWS):
        return fit_idx
    selected, _ = train_test_split(
        fit_idx,
        train_size=int(MAX_TRAIN_ROWS),
        stratify=y[fit_idx],
        random_state=RANDOM_SEED,
    )
    return np.sort(selected)

# =============================================================================
# 4. ML MODELS AND CALIBRATION
# =============================================================================

class PlattCalibrator:
    """Fit a sigmoid mapping on the calibration split; supports probabilities or decision scores."""
    def __init__(self, input_is_probability):
        self.input_is_probability = bool(input_is_probability)
        self.model = LogisticRegression(C=1e6, max_iter=2000, random_state=RANDOM_SEED)

    def _transform_input(self, values):
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        if self.input_is_probability:
            values = np.clip(values, 1e-6, 1 - 1e-6)
            values = np.log(values / (1 - values))
        return values.reshape(-1, 1)

    def fit(self, values, y):
        self.model.fit(self._transform_input(values), np.asarray(y, dtype=int))
        return self

    def predict(self, values):
        return self.model.predict_proba(self._transform_input(values))[:, 1]


def build_ml_models():
    return {
        "01 Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=18, min_samples_leaf=2,
            n_jobs=-1, random_state=RANDOM_SEED,
        ),
        "02 XGBoost": XGBClassifier(
            n_estimators=450, max_depth=6, learning_rate=0.05,
            subsample=0.80, colsample_bytree=0.80, reg_lambda=2.0,
            objective="binary:logistic", eval_metric="logloss",
            tree_method="hist", n_jobs=-1, random_state=RANDOM_SEED,
        ),
        "03 Decision Tree": DecisionTreeClassifier(
            max_depth=18, min_samples_leaf=3, random_state=RANDOM_SEED,
        ),
        "04 Logistic Regression": LogisticRegression(
            max_iter=3000, C=1.0, solver="lbfgs", random_state=RANDOM_SEED,
        ),
        "05 Linear SVM": LinearSVC(
            C=0.5, dual=False, max_iter=10000, random_state=RANDOM_SEED,
        ),
    }


def raw_ml_prediction(model, name, X_raw, X_scaled):
    if name == "04 Logistic Regression":
        return model.predict_proba(X_scaled)[:, 1], True
    if name == "05 Linear SVM":
        return model.decision_function(X_scaled), False
    return model.predict_proba(X_raw)[:, 1], True

# =============================================================================
# 5. DEEP-LEARNING ARCHITECTURES
#    FIX APPLIED: every character-based model now also consumes the 14-dim
#    tabular feature vector (`tab`) through a small projection layer, and
#    concatenates it with the pooled character representation before the
#    classification head. Previously `tab` was accepted but silently ignored
#    in CharCNNModel, BiLSTMModel, CNNLSTMModel and SelfAttentionModel.
# =============================================================================

TAB_PROJECTION_DIM = 32  # size of the dense projection of the 14 tabular features


class MLPModel(nn.Module):
    """Unchanged: this model already used only the tabular features."""
    def __init__(self, n_tab_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_tab_features, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(128, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.20),
            nn.Linear(64, 1),
        )

    def forward(self, seq, lengths, tab):
        return self.net(tab).squeeze(1)


class CharCNNModel(nn.Module):
    def __init__(self, n_tab_features):
        super().__init__()
        emb = 32
        self.embedding = nn.Embedding(VOCAB_SIZE, emb, padding_idx=0)
        self.conv3 = nn.Conv1d(emb, 48, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(emb, 48, kernel_size=5, padding=2)
        self.tab_proj = nn.Sequential(
            nn.Linear(n_tab_features, TAB_PROJECTION_DIM), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(96 + TAB_PROJECTION_DIM, 64), nn.ReLU(), nn.Dropout(0.25), nn.Linear(64, 1)
        )

    def forward(self, seq, lengths, tab):
        mask = (seq != 0).unsqueeze(1)
        x = self.embedding(seq).transpose(1, 2)
        a = torch.relu(self.conv3(x)).masked_fill(~mask, -1e9).max(dim=2).values
        b = torch.relu(self.conv5(x)).masked_fill(~mask, -1e9).max(dim=2).values
        tab_vec = self.tab_proj(tab)
        combined = torch.cat([a, b, tab_vec], dim=1)
        return self.head(combined).squeeze(1)


class BiLSTMModel(nn.Module):
    def __init__(self, n_tab_features):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, 32, padding_idx=0)
        self.lstm = nn.LSTM(32, 48, batch_first=True, bidirectional=True)
        self.tab_proj = nn.Sequential(
            nn.Linear(n_tab_features, TAB_PROJECTION_DIM), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(96 + TAB_PROJECTION_DIM, 64), nn.ReLU(), nn.Dropout(0.25), nn.Linear(64, 1)
        )

    def forward(self, seq, lengths, tab):
        emb = self.embedding(seq)
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)
        pooled = torch.cat([hidden[-2], hidden[-1]], dim=1)
        tab_vec = self.tab_proj(tab)
        combined = torch.cat([pooled, tab_vec], dim=1)
        return self.head(combined).squeeze(1)


class CNNLSTMModel(nn.Module):
    def __init__(self, n_tab_features):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 48, kernel_size=3, padding=1)
        self.lstm = nn.LSTM(48, 48, batch_first=True, bidirectional=True)
        self.tab_proj = nn.Sequential(
            nn.Linear(n_tab_features, TAB_PROJECTION_DIM), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(96 + TAB_PROJECTION_DIM, 64), nn.ReLU(), nn.Dropout(0.25), nn.Linear(64, 1)
        )

    def forward(self, seq, lengths, tab):
        x = torch.relu(self.conv(self.embedding(seq).transpose(1, 2))).transpose(1, 2)
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)
        pooled = torch.cat([hidden[-2], hidden[-1]], dim=1)
        tab_vec = self.tab_proj(tab)
        combined = torch.cat([pooled, tab_vec], dim=1)
        return self.head(combined).squeeze(1)


class SelfAttentionModel(nn.Module):
    def __init__(self, n_tab_features):
        super().__init__()
        d_model = 48
        self.embedding = nn.Embedding(VOCAB_SIZE, d_model, padding_idx=0)
        self.position = nn.Embedding(MAX_CHAR_LENGTH + 1, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=96,
            dropout=0.15, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.tab_proj = nn.Sequential(
            nn.Linear(n_tab_features, TAB_PROJECTION_DIM), nn.ReLU(),
        )
        combined_dim = d_model + TAB_PROJECTION_DIM
        self.head = nn.Sequential(
            nn.LayerNorm(combined_dim), nn.Linear(combined_dim, 32), nn.ReLU(),
            nn.Dropout(0.20), nn.Linear(32, 1),
        )

    def forward(self, seq, lengths, tab):
        batch_size, seq_len = seq.shape
        tok = self.embedding(seq)
        pos = torch.arange(1, seq_len + 1, device=seq.device).unsqueeze(0)
        tok = tok + self.position(pos)
        cls = self.cls.expand(batch_size, -1, -1)
        x = torch.cat([cls, tok], dim=1)
        padding_mask = torch.cat([
            torch.zeros(batch_size, 1, dtype=torch.bool, device=seq.device),
            seq == 0,
        ], dim=1)
        encoded = self.encoder(x, src_key_padding_mask=padding_mask)
        pooled = encoded[:, 0, :]
        tab_vec = self.tab_proj(tab)
        combined = torch.cat([pooled, tab_vec], dim=1)
        return self.head(combined).squeeze(1)


DL_BUILDERS = {
    "06 DNN / MLP": lambda n_tab: MLPModel(n_tab),
    "07 Character CNN-1D": lambda n_tab: CharCNNModel(n_tab),
    "08 Character BiLSTM": lambda n_tab: BiLSTMModel(n_tab),
    "09 Character CNN-LSTM": lambda n_tab: CNNLSTMModel(n_tab),
    "10 Character Self-Attention": lambda n_tab: SelfAttentionModel(n_tab),
}


def make_loader(seq, tab, y, shuffle):
    dataset = TensorDataset(
        torch.from_numpy(seq),
        torch.from_numpy(tab.astype(np.float32, copy=False)),
        torch.from_numpy(y.astype(np.float32, copy=False)),
    )
    return DataLoader(dataset, batch_size=DL_BATCH_SIZE, shuffle=shuffle, num_workers=0, pin_memory=(DEVICE.type == "cuda"))


@torch.no_grad()
def predict_dl(model, seq, lengths, tab, batch_size=1024):
    model.eval()
    predictions = []
    for start in range(0, len(seq), batch_size):
        end = min(start + batch_size, len(seq))
        s = torch.from_numpy(seq[start:end].astype(np.int64, copy=False)).to(DEVICE)
        l = torch.from_numpy(lengths[start:end]).to(DEVICE)
        t = torch.from_numpy(tab[start:end].astype(np.float32, copy=False)).to(DEVICE)
        logits = model(s, l, t)
        predictions.append(torch.sigmoid(logits).detach().cpu().numpy())
    return np.concatenate(predictions) if predictions else np.array([], dtype=float)


def train_dl_model(name, builder, seq_all, lengths_all, X_scaled, y, fit_idx, val_idx):
    set_seed(RANDOM_SEED)
    model = builder(len(FEATURE_NAMES)).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=DL_LEARNING_RATE, weight_decay=DL_WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss()

    train_loader = make_loader(seq_all[fit_idx], X_scaled[fit_idx], y[fit_idx], shuffle=True)
    best_loss = float("inf")
    best_state = None
    patience_counter = 0
    history = []

    for epoch in range(DL_EPOCHS):
        model.train()
        epoch_losses = []
        for seq_batch, tab_batch, y_batch in train_loader:
            seq_batch = seq_batch.long().to(DEVICE)
            tab_batch = tab_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)
            lengths_batch = (seq_batch != 0).sum(dim=1).clamp(min=1)

            optimizer.zero_grad(set_to_none=True)
            logits = model(seq_batch, lengths_batch, tab_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))

        val_prob = predict_dl(model, seq_all[val_idx], lengths_all[val_idx], X_scaled[val_idx])
        val_prob = np.clip(val_prob, 1e-6, 1 - 1e-6)
        val_loss = float(log_loss(y[val_idx], val_prob, labels=[0, 1]))
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(epoch_losses)), "val_log_loss": val_loss})
        if SHOW_PROGRESS_EVERY_EPOCH:
            print(f"      {name}: epoch {epoch + 1}/{DL_EPOCHS} | train={np.mean(epoch_losses):.4f} | val_logloss={val_loss:.4f}", flush=True)

        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= DL_PATIENCE:
                break

    if best_state is None:
        raise RuntimeError(f"Training failed to produce a valid checkpoint for {name}.")
    model.load_state_dict(best_state)
    model.to(DEVICE)
    return model, history

# =============================================================================
# 6. METRICS, PLOTS AND OUTPUTS
# =============================================================================

def expected_calibration_error(y_true, probabilities, bins=10):
    y_true = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        mask = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if mask.any():
            ece += float(mask.mean()) * abs(float(p[mask].mean()) - float(y_true[mask].mean()))
    return float(ece)


def calculate_metrics(y_true, p_phish):
    y_true = np.asarray(y_true, dtype=int)
    p_phish = np.clip(np.asarray(p_phish, dtype=float), 1e-7, 1 - 1e-7)
    pred = (p_phish >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall_TPR": recall_score(y_true, pred, zero_division=0),
        "Specificity_TNR": tnr,
        "F1": f1_score(y_true, pred, zero_division=0),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, pred),
        "ROC_AUC": roc_auc_score(y_true, p_phish) if len(np.unique(y_true)) == 2 else np.nan,
        "PR_AUC_AveragePrecision": average_precision_score(y_true, p_phish) if len(np.unique(y_true)) == 2 else np.nan,
        "Brier_Score": brier_score_loss(y_true, p_phish),
        "ECE_10_Bins": expected_calibration_error(y_true, p_phish),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        "FPR": fp / max(fp + tn, 1),
        "FNR": fn / max(fn + tp, 1),
    }


def plot_results(results, y_test, predictions, histories, out_dir):
    plots_dir = Path(out_dir) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    ordered = results.sort_values("Accuracy", ascending=False)
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(ordered["Model"], ordered["Accuracy"])
    ax.set_title("Domain-disjoint test accuracy: all 13 models")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=55, labelsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "01_accuracy_all_models.png", dpi=180)
    plt.close(fig)

    metrics = ["Accuracy", "Precision", "Recall_TPR", "F1", "ROC_AUC", "PR_AUC_AveragePrecision"]
    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(ordered))
    width = 0.13
    for i, metric in enumerate(metrics):
        ax.bar(x + (i - (len(metrics) - 1) / 2) * width, ordered[metric], width, label=metric)
    ax.set_xticks(x)
    ax.set_xticklabels(ordered["Model"], rotation=55, ha="right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_title("Comparative performance metrics")
    ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(plots_dir / "02_comparative_metrics.png", dpi=180)
    plt.close(fig)

    # ROC and precision-recall curves.
    from sklearn.metrics import roc_curve, precision_recall_curve
    fig, ax = plt.subplots(figsize=(8, 7))
    for name, prob in predictions.items():
        fpr, tpr, _ = roc_curve(y_test, prob)
        ax.plot(fpr, tpr, linewidth=1.2, label=name)
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC curves - domain-disjoint test")
    ax.legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    fig.savefig(plots_dir / "03_roc_curves.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 7))
    for name, prob in predictions.items():
        precision, recall, _ = precision_recall_curve(y_test, prob)
        ax.plot(recall, precision, linewidth=1.2, label=name)
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves - domain-disjoint test")
    ax.legend(fontsize=6, loc="best")
    fig.tight_layout()
    fig.savefig(plots_dir / "04_precision_recall_curves.png", dpi=180)
    plt.close(fig)

    if histories:
        fig, ax = plt.subplots(figsize=(9, 6))
        for name, hist in histories.items():
            ax.plot([h["epoch"] for h in hist], [h["val_log_loss"] for h in hist], marker="o", label=name)
        ax.set(xlabel="Epoch", ylabel="Validation log loss", title="Deep-learning validation loss")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(plots_dir / "05_deep_learning_validation_loss.png", dpi=180)
        plt.close(fig)

    # Confusion matrices for the three best test performers (descriptive, not model-selection evidence).
    top_names = ordered["Model"].head(3).tolist()
    for rank, name in enumerate(top_names, 1):
        pred = (predictions[name] >= 0.5).astype(int)
        cm = confusion_matrix(y_test, pred, labels=[0, 1])
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm, interpolation="nearest")
        ax.set_title(f"{rank}. {name} - confusion matrix")
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_xticks([0, 1], labels=["Legitimate", "Phishing"])
        ax.set_yticks([0, 1], labels=["Legitimate", "Phishing"])
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, str(value), ha="center", va="center")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(plots_dir / f"06_confusion_matrix_top{rank}.png", dpi=180)
        plt.close(fig)

def calculate_metrics_at_threshold(y_true, p_phish, threshold=0.5):
    """Calculate classification metrics using a caller-selected threshold."""
    y_true = np.asarray(y_true, dtype=int)
    p_phish = np.clip(np.asarray(p_phish, dtype=float), 1e-7, 1 - 1e-7)
    pred = (p_phish >= float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    return {
        "Threshold": float(threshold),
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall_TPR": tpr,
        "Specificity_TNR": tnr,
        "F1": f1_score(y_true, pred, zero_division=0),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, pred),
        "ROC_AUC": roc_auc_score(y_true, p_phish) if len(np.unique(y_true)) == 2 else np.nan,
        "PR_AUC_AveragePrecision": average_precision_score(y_true, p_phish) if len(np.unique(y_true)) == 2 else np.nan,
        "Brier_Score": brier_score_loss(y_true, p_phish),
        "ECE_10_Bins": expected_calibration_error(y_true, p_phish),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        "FPR": fp / max(fp + tn, 1),
        "FNR": fn / max(fn + tp, 1),
    }


# =============================================================================
# 7. MAIN EXPERIMENT
# =============================================================================

def main():
    set_seed(RANDOM_SEED)
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 88)
    print("WEBTRUST - 13 MODEL COMPARISON (v2: tabular features wired into all DL models)")
    print(f"Device: {DEVICE} | CPU threads: {CPU_THREADS}")
    print("Target convention: 1 = phishing, 0 = legitimate")
    print("=" * 88)

    start_all = time.time()
    print("[1/8] Loading dataset ...", flush=True)
    urls, y = load_training_data(DATA_FILE)
    print(f"Rows: {len(urls):,} | phishing: {(y == 1).sum():,} | legitimate: {(y == 0).sum():,}", flush=True)

    print("[2/8] Extracting URL-only features and character sequences ...", flush=True)
    X_df, groups = extract_feature_table(urls)
    X_raw = X_df.to_numpy(dtype=np.float32)
    seq_all, lengths_all = encode_urls(urls)
    print(f"Features: {X_raw.shape[1]} | Unique domain groups: {len(np.unique(groups)):,}", flush=True)

    print("[3/8] Creating domain-disjoint fit / validation / calibration / test partitions ...", flush=True)
    splits = make_domain_split(groups, y)
    fit_idx = cap_training_indices(splits["fit"], y)
    val_idx, cal_idx, test_idx = splits["validation"], splits["calibration"], splits["test"]
    for name, idx in [("fit", fit_idx), ("validation", val_idx), ("calibration", cal_idx), ("test", test_idx)]:
        print(f"  {name:12s}: {len(idx):8,d} rows | phishing share={y[idx].mean():.4f} | domains={len(np.unique(groups[idx])):,}")

    # Assert there is no domain overlap among any of the four original partitions.
    partition_names = ["fit", "validation", "calibration", "test"]
    for i in range(len(partition_names)):
        for j in range(i + 1, len(partition_names)):
            a, b = partition_names[i], partition_names[j]
            overlap = set(groups[splits[a]]).intersection(set(groups[splits[b]]))
            if overlap:
                raise AssertionError(f"Domain leakage detected between {a} and {b}: {len(overlap)} groups")
    print("  Domain-overlap check: PASSED (zero shared domain groups).", flush=True)

    print("[4/8] Fitting feature scaler on fit data only ...", flush=True)
    scaler = StandardScaler()
    scaler.fit(X_raw[fit_idx])
    X_scaled = scaler.transform(X_raw).astype(np.float32)

    # The same training rows and partitions are used by every model.
    raw_predictions = {}
    calibrated_predictions = {}
    validation_predictions = {}
    calibrators = {}
    ml_models = {}
    dl_models = {}
    histories = {}
    is_probability_map = {}

    print("[5/8] Training 5 standalone ML models ...", flush=True)
    ml_builders = build_ml_models()
    for name, model in ml_builders.items():
        t0 = time.time()
        print(f"  Training {name} ...", flush=True)
        if name in ("04 Logistic Regression", "05 Linear SVM"):
            model.fit(X_scaled[fit_idx], y[fit_idx])
            p_cal_raw, is_prob = raw_ml_prediction(model, name, X_raw[cal_idx], X_scaled[cal_idx])
            p_val_raw, _ = raw_ml_prediction(model, name, X_raw[val_idx], X_scaled[val_idx])
            p_test_raw, _ = raw_ml_prediction(model, name, X_raw[test_idx], X_scaled[test_idx])
        else:
            model.fit(X_raw[fit_idx], y[fit_idx])
            p_cal_raw, is_prob = raw_ml_prediction(model, name, X_raw[cal_idx], X_scaled[cal_idx])
            p_val_raw, _ = raw_ml_prediction(model, name, X_raw[val_idx], X_scaled[val_idx])
            p_test_raw, _ = raw_ml_prediction(model, name, X_raw[test_idx], X_scaled[test_idx])
        calibrator = PlattCalibrator(is_prob).fit(p_cal_raw, y[cal_idx])
        p_val = calibrator.predict(p_val_raw)
        p_test = calibrator.predict(p_test_raw)
        validation_predictions[name] = p_val
        raw_predictions[name] = (p_cal_raw, p_test_raw)
        calibrated_predictions[name] = p_test
        calibrators[name] = calibrator
        ml_models[name] = model
        is_probability_map[name] = is_prob
        print(f"    Done in {(time.time() - t0) / 60:.1f} min", flush=True)

    print("[6/8] Training 5 standalone DL models (now with tabular features wired in) ...", flush=True)
    for name, builder in DL_BUILDERS.items():
        t0 = time.time()
        print(f"  Training {name} ...", flush=True)
        model, history = train_dl_model(
            name, builder, seq_all, lengths_all, X_scaled, y, fit_idx, val_idx
        )
        p_cal_raw = predict_dl(model, seq_all[cal_idx], lengths_all[cal_idx], X_scaled[cal_idx])
        p_val_raw = predict_dl(model, seq_all[val_idx], lengths_all[val_idx], X_scaled[val_idx])
        p_test_raw = predict_dl(model, seq_all[test_idx], lengths_all[test_idx], X_scaled[test_idx])
        calibrator = PlattCalibrator(True).fit(p_cal_raw, y[cal_idx])
        p_val = calibrator.predict(p_val_raw)
        p_test = calibrator.predict(p_test_raw)
        validation_predictions[name] = p_val
        raw_predictions[name] = (p_cal_raw, p_test_raw)
        calibrated_predictions[name] = p_test
        calibrators[name] = calibrator
        dl_models[name] = model
        histories[name] = history
        is_probability_map[name] = True
        print(f"    Done in {(time.time() - t0) / 60:.1f} min", flush=True)

    print("[7/8] Evaluating 3 ML + DL soft-voting combinations ...", flush=True)
    combinations = {
        "11 RF + DNN (soft voting)": ("01 Random Forest", "06 DNN / MLP"),
        "12 XGBoost + DNN (soft voting)": ("02 XGBoost", "06 DNN / MLP"),
        "13 Linear SVM + DNN (soft voting)": ("05 Linear SVM", "06 DNN / MLP"),
    }
    # Keep calibration and test predictions for each component.
    for combo_name, (left, right) in combinations.items():
        left_test_raw = raw_predictions[left][1]
        right_test_raw = raw_predictions[right][1]
        left_test = calibrators[left].predict(left_test_raw)
        right_test = calibrators[right].predict(right_test_raw)
        validation_predictions[combo_name] = 0.5 * (validation_predictions[left] + validation_predictions[right])
        # Average the already calibrated component probabilities (soft voting).
        calibrated_predictions[combo_name] = 0.5 * (left_test + right_test)
        print(f"  {combo_name}: evaluated", flush=True)

    # Select a candidate using validation data only. The final test set remains untouched
    # until all model training, calibration and validation-based selection are complete.
    validation_rows = []
    for name, probability in validation_predictions.items():
        validation_rows.append({"Model": name, **calculate_metrics(y[val_idx], probability)})
    validation_results = pd.DataFrame(validation_rows).sort_values(
        ["Accuracy", "F1", "PR_AUC_AveragePrecision"], ascending=False
    ).reset_index(drop=True)
    validation_results.insert(0, "Validation_Rank_By_Accuracy", np.arange(1, len(validation_results) + 1))
    validation_results.to_csv(out_dir / "results_validation_13_models.csv", index=False)
    selected_model = str(validation_results.iloc[0]["Model"])
    with open(out_dir / "selected_model_by_validation.json", "w", encoding="utf-8") as f:
        json.dump({
            "selection_rule": "Highest validation accuracy; ties broken by F1 then PR-AUC",
            "selected_model": selected_model,
            "validation_accuracy": float(validation_results.iloc[0]["Accuracy"]),
            "warning": "Use the domain-disjoint test results for final unbiased reporting; do not retune using test data.",
        }, f, indent=2)

    # Test metrics are computed only after all models and calibrators are fixed.
    results_rows = []
    for name, probability in calibrated_predictions.items():
        row = {"Model": name, **calculate_metrics(y[test_idx], probability)}
        results_rows.append(row)
    results = pd.DataFrame(results_rows).sort_values(
        ["Accuracy", "F1", "PR_AUC_AveragePrecision"], ascending=False
    ).reset_index(drop=True)
    results.insert(0, "Test_Rank_By_Accuracy", np.arange(1, len(results) + 1))

    # -------------------------------------------------------------------------
    # BiLSTM threshold optimization: choose threshold on validation data only.
    # The test set is not used to select the threshold.
    # -------------------------------------------------------------------------
    bilstm_name = "08 Character BiLSTM"
    if bilstm_name not in validation_predictions or bilstm_name not in calibrated_predictions:
        raise RuntimeError("BiLSTM calibrated predictions are missing.")

    MIN_TNR_FOR_THRESHOLD = 0.95
    threshold_candidates = np.round(np.arange(0.05, 0.501, 0.005), 3)
    threshold_rows = []
    p_bilstm_val = np.asarray(validation_predictions[bilstm_name], dtype=float)

    for threshold in threshold_candidates:
        row = calculate_metrics_at_threshold(
            y[val_idx], p_bilstm_val, threshold=float(threshold)
        )
        threshold_rows.append(row)

    threshold_table = pd.DataFrame(threshold_rows)
    eligible_thresholds = threshold_table[
        threshold_table["Specificity_TNR"] >= MIN_TNR_FOR_THRESHOLD
    ].copy()

    if eligible_thresholds.empty:
        # Fallback: choose the candidate with highest TNR, then highest TPR.
        eligible_thresholds = threshold_table.sort_values(
            ["Specificity_TNR", "Recall_TPR", "F1"],
            ascending=[False, False, False]
        ).head(1)
        print("WARNING: No threshold met the target TNR; using the best available TNR.")
    else:
        eligible_thresholds = eligible_thresholds.sort_values(
            ["Recall_TPR", "F1", "Specificity_TNR"],
            ascending=[False, False, False]
        )

    selected_threshold = float(eligible_thresholds.iloc[0]["Threshold"])
    threshold_table.to_csv(
        out_dir / "BiLSTM_threshold_search_validation.csv", index=False
    )

    p_bilstm_test = np.asarray(calibrated_predictions[bilstm_name], dtype=float)
    optimized_bilstm_metrics = calculate_metrics_at_threshold(
        y[test_idx], p_bilstm_test, threshold=selected_threshold
    )
    optimized_bilstm_results = pd.DataFrame([{
        "Model": bilstm_name,
        **optimized_bilstm_metrics,
        "Validation_TNR_Target": MIN_TNR_FOR_THRESHOLD,
        "Validation_Selected_TPR": float(eligible_thresholds.iloc[0]["Recall_TPR"]),
        "Validation_Selected_TNR": float(eligible_thresholds.iloc[0]["Specificity_TNR"]),
    }])
    optimized_bilstm_results.to_csv(
        out_dir / "BiLSTM_threshold_optimized_test_results.csv", index=False
    )

    print("\n" + "=" * 100)
    print("BiLSTM THRESHOLD-OPTIMIZED TEST RESULTS")
    print("=" * 100)
    print(f"Threshold selected on validation: {selected_threshold:.3f}")
    print(f"Validation TNR target          : {MIN_TNR_FOR_THRESHOLD * 100:.2f}%")
    print(f"Validation TPR at threshold    : {eligible_thresholds.iloc[0]['Recall_TPR'] * 100:.2f}%")
    print(f"Validation TNR at threshold    : {eligible_thresholds.iloc[0]['Specificity_TNR'] * 100:.2f}%")
    print("\nFinal test metrics (threshold applied to test probabilities):")
    print(optimized_bilstm_results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nTest phishing URLs: {optimized_bilstm_metrics['TP'] + optimized_bilstm_metrics['FN']:,}")
    print(f"Detected phishing : {optimized_bilstm_metrics['TP']:,}")
    print(f"Missed phishing   : {optimized_bilstm_metrics['FN']:,}")

    # Save test results and predictions.
    results.to_csv(out_dir / "results_domain_disjoint_13_models.csv", index=False)
    prediction_frame = pd.DataFrame({
        "URL": np.asarray(urls, dtype=object)[test_idx],
        "y_true_phishing_1": y[test_idx],
    })
    for name, probability in calibrated_predictions.items():
        safe_name = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
        prediction_frame[f"p_{safe_name}"] = probability
        prediction_frame[f"pred_{safe_name}"] = (probability >= 0.5).astype(int)
    prediction_frame["pred_08_Character_BiLSTM_threshold_optimized"] = (
        p_bilstm_test >= selected_threshold
    ).astype(int)
    prediction_frame.to_csv(out_dir / "test_predictions_all_13_models.csv", index=False)

    with open(out_dir / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "seed": RANDOM_SEED,
            "target": "1=phishing, 0=legitimate",
            "split": {k: int(len(v)) for k, v in splits.items()},
            "fit_rows_after_common_cap": int(len(fit_idx)),
            "domain_overlap": 0,
            "feature_names": FEATURE_NAMES,
            "max_train_rows": MAX_TRAIN_ROWS,
            "version_note": "v2: tabular features wired into all DL models (see header comment).",
        }, f, indent=2)

    # Optional independent external dataset; label convention is configured above.
    if EXTERNAL_FILE:
        print("[8/8] Running optional external validation ...", flush=True)
        ext_path = Path(EXTERNAL_FILE)
        if not ext_path.is_file():
            raise FileNotFoundError(f"External validation CSV not found: {ext_path.resolve()}")
        ext = pd.read_csv(ext_path, low_memory=False)
        url_col = "url" if "url" in ext.columns else ("URL" if "URL" in ext.columns else None)
        if url_col is None or "label" not in ext.columns:
            raise ValueError("External CSV must contain url (or URL) and label columns.")
        ext = ext.dropna(subset=[url_col, "label"]).copy()
        ext[url_col] = ext[url_col].astype(str).str.strip()
        ext["label"] = pd.to_numeric(ext["label"], errors="raise").astype(int)
        if set(ext["label"].unique()) != {0, 1}:
            raise ValueError("External validation labels must contain both binary classes 0 and 1.")
        ext["_canonical"] = ext[url_col].map(canonical_url)
        ext_label_counts = ext.groupby("_canonical")["label"].nunique()
        ext_conflicts = set(ext_label_counts[ext_label_counts > 1].index)
        if ext_conflicts:
            ext = ext[~ext["_canonical"].isin(ext_conflicts)].copy()
        ext = ext.drop_duplicates(subset="_canonical").reset_index(drop=True)
        ext_urls = ext[url_col].tolist()
        ext_raw_labels = ext["label"].to_numpy(dtype=int)
        ext_y = (ext_raw_labels == EXTERNAL_LABEL_PHISHING).astype(int)
        ext_features, ext_groups = extract_feature_table(ext_urls)

        # Remove external URLs whose registrable domains already occur anywhere in
        # the PhiUSIIL source dataset. This prevents calling overlapping domains
        # an independent unseen-domain external validation set.
        source_domains = set(np.unique(groups))
        external_overlap = np.isin(ext_groups, list(source_domains))
        overlap_count = int(external_overlap.sum())
        if overlap_count:
            print(f"  Excluding {overlap_count:,} external rows from domains already present in PhiUSIIL.", flush=True)
        keep_external = ~external_overlap
        ext_urls = [u for u, keep in zip(ext_urls, keep_external) if keep]
        ext_y = ext_y[keep_external]
        ext_features = ext_features.loc[keep_external].reset_index(drop=True)
        ext_groups = ext_groups[keep_external]
        if len(ext_y) == 0 or len(np.unique(ext_y)) != 2:
            raise ValueError("After removing overlapping domains, external validation must still contain both classes. Check the external dataset.")
        print(f"  External rows after URL cleanup/domain-overlap filtering: {len(ext_y):,} | domain overlap remaining: {len(set(ext_groups).intersection(source_domains))}", flush=True)

        ext_X_raw = ext_features.to_numpy(dtype=np.float32)
        ext_X_scaled = scaler.transform(ext_X_raw).astype(np.float32)
        ext_seq, ext_lengths = encode_urls(ext_urls)
        ext_predictions = {}

        for name, model in ml_models.items():
            if name in ("04 Logistic Regression", "05 Linear SVM"):
                p_raw, _ = raw_ml_prediction(model, name, ext_X_raw, ext_X_scaled)
            else:
                p_raw, _ = raw_ml_prediction(model, name, ext_X_raw, ext_X_scaled)
            ext_predictions[name] = calibrators[name].predict(p_raw)
        for name, model in dl_models.items():
            p_raw = predict_dl(model, ext_seq, ext_lengths, ext_X_scaled)
            ext_predictions[name] = calibrators[name].predict(p_raw)
        for combo_name, (left, right) in combinations.items():
            ext_predictions[combo_name] = 0.5 * (ext_predictions[left] + ext_predictions[right])

        ext_rows = [{"Model": name, **calculate_metrics(ext_y, prob)} for name, prob in ext_predictions.items()]
        ext_results = pd.DataFrame(ext_rows).sort_values(
            ["Accuracy", "F1", "PR_AUC_AveragePrecision"], ascending=False
        ).reset_index(drop=True)
        ext_results.insert(0, "External_Rank_By_Accuracy", np.arange(1, len(ext_results) + 1))
        ext_results.to_csv(out_dir / "results_external_validation_13_models.csv", index=False)
        pd.DataFrame({"URL": ext_urls, "y_true_phishing_1": ext_y, **{
            "p_" + re.sub(r"[^A-Za-z0-9]+", "_", k).strip("_"): v for k, v in ext_predictions.items()
        }}).to_csv(out_dir / "external_predictions_all_13_models.csv", index=False)
        print("External validation results saved.", flush=True)
    else:
        print("[8/8] External validation skipped (EXTERNAL_FILE=None).", flush=True)

    # Persist all fitted models and calibrators. Torch state dictionaries are separate.
    # Save sklearn calibrator estimators + flags instead of custom wrapper instances.
    # This keeps the artifact easier to reload from a separate Python process.
    calibrator_payload = {
        name: {
            "estimator": calibrator.model,
            "input_is_probability": calibrator.input_is_probability,
        }
        for name, calibrator in calibrators.items()
    }
    joblib.dump({
        "ml_models": ml_models,
        "calibrators": calibrator_payload,
        "scaler": scaler,
        "feature_names": FEATURE_NAMES,
        "target_convention": "1=phishing, 0=legitimate",
        "seed": RANDOM_SEED,
        "max_char_length": MAX_CHAR_LENGTH,
        "char_to_id": CHAR_TO_ID,
        "vocab_size": VOCAB_SIZE,
        "tab_projection_dim": TAB_PROJECTION_DIM,
    }, out_dir / "webtrust_ml_models_and_calibrators.joblib")
    torch.save({name: model.state_dict() for name, model in dl_models.items()}, out_dir / "webtrust_dl_state_dicts.pt")
    with open(out_dir / "deep_model_histories.json", "w", encoding="utf-8") as f:
        json.dump(histories, f, indent=2)

    plot_results(results, y[test_idx], calibrated_predictions, histories, out_dir)

    print("\n" + "=" * 100)
    print("VALIDATION MODEL SELECTION - USE THIS TO CHOOSE A CANDIDATE")
    print("=" * 100)
    print(validation_results[["Validation_Rank_By_Accuracy", "Model", "Accuracy", "F1", "ROC_AUC", "PR_AUC_AveragePrecision"]].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSelected using validation only: {selected_model}")

    print("\n" + "=" * 100)
    print("FINAL DOMAIN-DISJOINT TEST RESULTS - ALL 13 MODELS")
    print("=" * 100)
    display_cols = ["Test_Rank_By_Accuracy", "Model", "Accuracy", "Precision", "Recall_TPR", "Specificity_TNR", "F1", "ROC_AUC", "PR_AUC_AveragePrecision", "Brier_Score", "TP", "TN", "FP", "FN"]
    print(results[display_cols].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nBest test accuracy (descriptive comparison only):", results.iloc[0]["Model"], f"({results.iloc[0]['Accuracy']:.4f})")
    print(f"Model selected before test evaluation (validation): {selected_model}")
    print("Do not change model settings based on test results; report this test set once.")
    print(f"\nOutputs saved to: {out_dir.resolve()}")
    print(f"Total runtime: {(time.time() - start_all) / 60:.1f} minutes")


if __name__ == "__main__":
    main()