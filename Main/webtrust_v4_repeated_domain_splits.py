# -*- coding: utf-8 -*-
"""
Created on Sat Nov 21 22:46:54 2026

@author: Karthik Pai
"""

# -*- coding: utf-8 -*-
"""
WebTrust: 12-entry URL-only phishing detection comparison (v4)
================================================================

WHAT CHANGED FROM YOUR LAST TWO RUNS
-------------------------------------
v2 (tabfix) proved: wiring the 14 engineered features into the character
   models (CharCNN, BiLSTM, CNN-LSTM, Self-Attention) helps a little on its
   own - biggest gain was on Self-Attention (+1.4pp accuracy).
v3 (NoCNN) proved: removing the MAX_TRAIN_ROWS cap (100k -> ~139k fit rows)
   helps a little on its own, but it also accidentally reverted the
   tab-feature fix and dropped 3 of the 5 character models.

This script stacks BOTH proven changes together, cleanly, so we can see
their combined effect:
  1. MAX_TRAIN_ROWS = None (full ~139k-row fit partition, like v3)
  2. Tab-feature fix restored (character models use both text AND the
     14 engineered features, like v2)

Self-Attention is left OUT of this run on purpose: it was your slowest
model (70-80 min) and your weakest of the four character models in v2,
so keeping it out keeps this comparison fast while we isolate what
actually helps. Add it back into DL_BUILDERS below if you want it later -
 the SelfAttentionModel class is still defined, just not included.

Models in this run
-------------------
5 Machine Learning:  Random Forest, XGBoost, Decision Tree, Logistic Regression, Linear SVM
3 Deep Learning (character sequence + 14 tabular features):
    DNN / MLP (tabular only, unchanged)
    Character CNN-1D + tabular features
    Character BiLSTM + tabular features
    Character CNN-LSTM + tabular features
3 ML + DNN soft-voting combinations: RF+DNN, XGBoost+DNN, Linear SVM+DNN

Research safeguards (unchanged from your original design)
-----------------------------------------------------------
- Uses URL text only; it does not download or scrape website pages.
- Uses the 14 URL-only features documented in the WebTrust project audit.
- PhiUSIIL label mapping: 0 = phishing, 1 = legitimate. Internally, 1 = phishing.
- Removes duplicate canonical URLs.
- Uses a domain-disjoint 60/10/10/20 fit/validation/calibration/test split.
- Fits scaling and probability calibration without using the final test set.
- Uses the same fit/validation/calibration/test partitions for all models.
- Mixed models average calibrated probabilities (soft voting).

Run in Spyder: check DATA_FILE below, then press Run.
Required packages:
  pip install pandas numpy scikit-learn xgboost torch matplotlib joblib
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
try:
    from webtrust_v4_shap_lime import explain_webtrust_model
except ImportError:
    explain_webtrust_model = None  # Needed only for optional SHAP/LIME generation
  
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
        "XGBoost is required for this experiment. Install it with: pip install xgboost"
    ) from exc

try:
    import tldextract
    _PSL_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)
except Exception:
    _PSL_EXTRACT = None

warnings.filterwarnings("ignore", category=UserWarning)

# =============================================================================
# 1. USER SETTINGS
# =============================================================================
DATA_FILE = r"C:\Users\Karthik Pai\Documents\WebTrust\PhiUSIIL_Phishing_URL_Dataset.csv"
OUTPUT_DIR = r"C:\Users\Karthik Pai\Documents\WebTrust\WebTrust_v4_TabFix_FullData"
EXTERNAL_FILE = None

PHIUSIIL_PHISHING_LABEL = 0
EXTERNAL_LABEL_PHISHING = 1

RANDOM_SEED = 42  # First seed; repeated experiment below uses [42, 52, 62, 72, 82]
TEST_GROUP_FRACTION = 0.20
VALIDATION_FRACTION_OF_REMAINDER = 0.25
MAX_TRAIN_ROWS = None  # CHANGE 1: use the full fit partition (~139k rows), not capped at 100k
MAX_CHAR_LENGTH = 120
DL_EPOCHS = 5
DL_PATIENCE = 2
DL_BATCH_SIZE = 512
DL_LEARNING_RATE = 0.001
DL_WEIGHT_DECAY = 0.0001
SHOW_PROGRESS_EVERY_EPOCH = True

QUICK_TEST_ROWS = None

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
CHAR_TO_ID = {ch: i + 2 for i, ch in enumerate(CHARACTERS)}
VOCAB_SIZE = len(CHAR_TO_ID) + 2
UNKNOWN_ID = 1


def canonical_url(url):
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
    host = (host or "").lower().strip(".")
    if not host:
        return "", 0, "unknown"
    try:
        ipaddress.ip_address(host)
        return "", 0, host
    except ValueError:
        pass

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

    y = (df["label"].to_numpy() == PHIUSIIL_PHISHING_LABEL).astype(np.int64)
    urls = df["URL"].tolist()
    return urls, y


def make_domain_split(groups, y):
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
    """Apply the same optional training-row cap to every model. MAX_TRAIN_ROWS=None -> use all."""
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
# 5. DEEP-LEARNING ARCHITECTURES (tab-feature fix restored on all char models)
# =============================================================================

TAB_PROJECTION_DIM = 32


class MLPModel(nn.Module):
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
        self.tab_proj = nn.Sequential(nn.Linear(n_tab_features, TAB_PROJECTION_DIM), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(96 + TAB_PROJECTION_DIM, 64), nn.ReLU(), nn.Dropout(0.25), nn.Linear(64, 1)
        )

    def forward(self, seq, lengths, tab):
        mask = (seq != 0).unsqueeze(1)
        x = self.embedding(seq).transpose(1, 2)
        a = torch.relu(self.conv3(x)).masked_fill(~mask, -1e9).max(dim=2).values
        b = torch.relu(self.conv5(x)).masked_fill(~mask, -1e9).max(dim=2).values
        tab_vec = self.tab_proj(tab)
        return self.head(torch.cat([a, b, tab_vec], dim=1)).squeeze(1)


class BiLSTMModel(nn.Module):
    def __init__(self, n_tab_features):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, 32, padding_idx=0)
        self.lstm = nn.LSTM(32, 48, batch_first=True, bidirectional=True)
        self.tab_proj = nn.Sequential(nn.Linear(n_tab_features, TAB_PROJECTION_DIM), nn.ReLU())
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
        return self.head(torch.cat([pooled, tab_vec], dim=1)).squeeze(1)


class CNNLSTMModel(nn.Module):
    def __init__(self, n_tab_features):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 48, kernel_size=3, padding=1)
        self.lstm = nn.LSTM(48, 48, batch_first=True, bidirectional=True)
        self.tab_proj = nn.Sequential(nn.Linear(n_tab_features, TAB_PROJECTION_DIM), nn.ReLU())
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
        return self.head(torch.cat([pooled, tab_vec], dim=1)).squeeze(1)


class SelfAttentionModel(nn.Module):
    """Defined but NOT included in DL_BUILDERS below for this run (slow + weakest in v2).
    Add "10 Character Self-Attention": lambda n_tab: SelfAttentionModel(n_tab) to DL_BUILDERS
    if you want to include it."""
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
        self.tab_proj = nn.Sequential(nn.Linear(n_tab_features, TAB_PROJECTION_DIM), nn.ReLU())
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
        return self.head(torch.cat([pooled, tab_vec], dim=1)).squeeze(1)


DL_BUILDERS = {
    "06 DNN / MLP": lambda n_tab: MLPModel(n_tab),
    "07 Character CNN-1D": lambda n_tab: CharCNNModel(n_tab),
    "08 Character BiLSTM": lambda n_tab: BiLSTMModel(n_tab),
    "09 Character CNN-LSTM": lambda n_tab: CNNLSTMModel(n_tab),
    # "10 Character Self-Attention": lambda n_tab: SelfAttentionModel(n_tab),  # left out, see note above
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
    ax.set_title("Domain-disjoint test accuracy: all models")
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

def main(seed=None, output_dir=None, run_explainability=True):
    global RANDOM_SEED
    if seed is not None:
        RANDOM_SEED = int(seed)
    set_seed(RANDOM_SEED)
    out_dir = Path(output_dir) if output_dir is not None else Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 88)
    print("WEBTRUST v4 - TAB-FEATURE FIX + FULL TRAINING DATA (12 evaluated entries)")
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

    partition_names = ["fit", "validation", "calibration", "test"]
    for i in range(len(partition_names)):
        for j in range(i + 1, len(partition_names)):
            a, b = partition_names[i], partition_names[j]
            overlap = set(groups[splits[a]]).intersection(set(groups[splits[b]]))
            if overlap:
                raise AssertionError(f"Domain leakage detected between {a} and {b}: {len(overlap)} groups")
    print("  Domain-overlap check: PASSED (zero shared domain groups).", flush=True)

    assigned_rows = len(splits["fit"]) + len(val_idx) + len(cal_idx) + len(test_idx)
    if assigned_rows != len(urls):
        raise AssertionError(
            f"Split accounting failed: {assigned_rows:,} assigned from {len(urls):,}."
        )
    print(f"  Split accounting: {assigned_rows:,}/{len(urls):,} rows assigned; none omitted.", flush=True)

    print("[4/8] Fitting feature scaler on fit data only ...", flush=True)
    scaler = StandardScaler()
    scaler.fit(X_raw[fit_idx])
    X_scaled = scaler.transform(X_raw).astype(np.float32)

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

    print("[6/8] Training deep learning models (tabular features wired in) ...", flush=True)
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

    print("[7/8] Evaluating ML + DNN soft-voting combinations ...", flush=True)
    combinations = {
        "RF + DNN (soft voting)": ("01 Random Forest", "06 DNN / MLP"),
        "XGBoost + DNN (soft voting)": ("02 XGBoost", "06 DNN / MLP"),
        "Linear SVM + DNN (soft voting)": ("05 Linear SVM", "06 DNN / MLP"),
    }
    for combo_name, (left, right) in combinations.items():
        left_test_raw = raw_predictions[left][1]
        right_test_raw = raw_predictions[right][1]
        left_test = calibrators[left].predict(left_test_raw)
        right_test = calibrators[right].predict(right_test_raw)
        validation_predictions[combo_name] = 0.5 * (validation_predictions[left] + validation_predictions[right])
        calibrated_predictions[combo_name] = 0.5 * (left_test + right_test)
        print(f"  {combo_name}: evaluated", flush=True)

    validation_rows = []
    for name, probability in validation_predictions.items():
        validation_rows.append({"Model": name, **calculate_metrics(y[val_idx], probability)})
    validation_results = pd.DataFrame(validation_rows).sort_values(
        ["Accuracy", "F1", "PR_AUC_AveragePrecision"], ascending=False
    ).reset_index(drop=True)
    validation_results.insert(0, "Validation_Rank_By_Accuracy", np.arange(1, len(validation_results) + 1))
    validation_results.to_csv(
    out_dir / "results_validation.csv",
    index=False )

# Select the best model based on validation results
    selected_model = str(validation_results.iloc[0]["Model"])

# Explainability is disabled during repeated-split stability runs.
    # Run it separately on one chosen seed to avoid 5x extra SHAP/LIME work.
    if run_explainability:
        if explain_webtrust_model is None:
            raise ImportError(
                "For SHAP/LIME, place webtrust_v4_shap_lime.py beside this script."
            )
        explain_webtrust_model(
            selected_model=selected_model,
            X_raw=X_raw,
            scaler=scaler,
            seq_all=seq_all,
            lengths_all=lengths_all,
            fit_idx=fit_idx,
            val_idx=val_idx,
            y=y,
            ml_models=ml_models,
            dl_models=dl_models,
            calibrators=calibrators,
            output_dir=out_dir,
            feature_names=FEATURE_NAMES,
        )
    with open(out_dir / "selected_model_by_validation.json", "w", encoding="utf-8") as f:
        json.dump({
            "selection_rule": "Highest validation accuracy; ties broken by F1 then PR-AUC",
            "selected_model": selected_model,
            "validation_accuracy": float(validation_results.iloc[0]["Accuracy"]),
            "warning": "Use the domain-disjoint test results for final unbiased reporting; do not retune using test data.",
        }, f, indent=2)

    results_rows = []
    for name, probability in calibrated_predictions.items():
        row = {"Model": name, **calculate_metrics(y[test_idx], probability)}
        results_rows.append(row)
    results = pd.DataFrame(results_rows).sort_values(
        ["Accuracy", "F1", "PR_AUC_AveragePrecision"], ascending=False
    ).reset_index(drop=True)
    results.insert(0, "Test_Rank_By_Accuracy", np.arange(1, len(results) + 1))

    threshold_model_name = selected_model
    MIN_TNR_FOR_THRESHOLD = 0.95
    threshold_candidates = np.round(np.arange(0.01, 0.991, 0.005), 3)
    threshold_rows = []
    p_selected_val = np.asarray(validation_predictions[threshold_model_name], dtype=float)

    for threshold in threshold_candidates:
        row = calculate_metrics_at_threshold(y[val_idx], p_selected_val, threshold=float(threshold))
        threshold_rows.append(row)

    threshold_table = pd.DataFrame(threshold_rows)
    eligible_thresholds = threshold_table[threshold_table["Specificity_TNR"] >= MIN_TNR_FOR_THRESHOLD].copy()
    if eligible_thresholds.empty:
        eligible_thresholds = threshold_table.sort_values(
            ["Specificity_TNR", "Recall_TPR", "F1"], ascending=[False, False, False]
        ).head(1)
        print("WARNING: No threshold met the target TNR; using the best available TNR.")
    else:
        eligible_thresholds = eligible_thresholds.sort_values(
            ["Recall_TPR", "F1", "Specificity_TNR"], ascending=[False, False, False]
        )

    selected_threshold = float(eligible_thresholds.iloc[0]["Threshold"])
    threshold_table.to_csv(out_dir / "selected_model_threshold_search_validation.csv", index=False)

    p_selected_test = np.asarray(calibrated_predictions[threshold_model_name], dtype=float)
    optimized_metrics = calculate_metrics_at_threshold(y[test_idx], p_selected_test, threshold=selected_threshold)
    optimized_results = pd.DataFrame([{
        "Model": threshold_model_name,
        **optimized_metrics,
        "Validation_TNR_Target": MIN_TNR_FOR_THRESHOLD,
        "Validation_Selected_TPR": float(eligible_thresholds.iloc[0]["Recall_TPR"]),
        "Validation_Selected_TNR": float(eligible_thresholds.iloc[0]["Specificity_TNR"]),
    }])
    optimized_results.to_csv(out_dir / "selected_model_threshold_optimized_test_results.csv", index=False)

    print("\n" + "=" * 100)
    print("VALIDATION-SELECTED MODEL THRESHOLD-OPTIMIZED TEST RESULTS")
    print("=" * 100)
    print(f"Threshold selected on validation: {selected_threshold:.3f}")
    print(f"Validation TNR target          : {MIN_TNR_FOR_THRESHOLD * 100:.2f}%")
    print(f"Validation TPR at threshold    : {eligible_thresholds.iloc[0]['Recall_TPR'] * 100:.2f}%")
    print(f"Validation TNR at threshold    : {eligible_thresholds.iloc[0]['Specificity_TNR'] * 100:.2f}%")
    print("\nFinal test metrics (threshold applied to test probabilities):")
    print(optimized_results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nTest phishing URLs: {optimized_metrics['TP'] + optimized_metrics['FN']:,}")
    print(f"Detected phishing : {optimized_metrics['TP']:,}")
    print(f"Missed phishing   : {optimized_metrics['FN']:,}")

    results.to_csv(out_dir / "results_domain_disjoint.csv", index=False)
    prediction_frame = pd.DataFrame({
        "URL": np.asarray(urls, dtype=object)[test_idx],
        "y_true_phishing_1": y[test_idx],
    })
    for name, probability in calibrated_predictions.items():
        safe_name = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
        prediction_frame[f"p_{safe_name}"] = probability
        prediction_frame[f"pred_{safe_name}"] = (probability >= 0.5).astype(int)
    prediction_frame["pred_selected_model_threshold_optimized"] = (p_selected_test >= selected_threshold).astype(int)
    prediction_frame.to_csv(out_dir / "test_predictions.csv", index=False)

    with open(out_dir / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "seed": RANDOM_SEED,
            "target": "1=phishing, 0=legitimate",
            "split": {k: int(len(v)) for k, v in splits.items()},
            "fit_rows_used": int(len(fit_idx)),
            "domain_overlap": 0,
            "feature_names": FEATURE_NAMES,
            "max_train_rows": MAX_TRAIN_ROWS,
            "version_note": "v4: tab-feature fix + full uncapped training data, Self-Attention excluded.",
        }, f, indent=2)

    calibrator_payload = {
        name: {"estimator": calibrator.model, "input_is_probability": calibrator.input_is_probability}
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
    print("VALIDATION MODEL SELECTION")
    print("=" * 100)
    print(validation_results[["Validation_Rank_By_Accuracy", "Model", "Accuracy", "F1", "ROC_AUC", "PR_AUC_AveragePrecision"]].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSelected using validation only: {selected_model}")

    print("\n" + "=" * 100)
    print("FINAL DOMAIN-DISJOINT TEST RESULTS")
    print("=" * 100)
    display_cols = ["Test_Rank_By_Accuracy", "Model", "Accuracy", "Precision", "Recall_TPR", "Specificity_TNR", "F1", "ROC_AUC", "PR_AUC_AveragePrecision", "Brier_Score", "TP", "TN", "FP", "FN"]
    print(results[display_cols].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nBest test accuracy (descriptive comparison only):", results.iloc[0]["Model"], f"({results.iloc[0]['Accuracy']:.4f})")
    print(f"Model selected before test evaluation (validation): {selected_model}")
    print("Do not change model settings based on test results; report this test set once.")
    print(f"\nOutputs saved to: {out_dir.resolve()}")
    print(f"Total runtime: {(time.time() - start_all) / 60:.1f} minutes")


    print(f"Total runtime: {(time.time() - start_all) / 60:.1f} minutes")
    results.insert(0, "Seed", RANDOM_SEED)
    optimized_results.insert(0, "Seed", RANDOM_SEED)
    return results, optimized_results, selected_model


def run_repeated_domain_disjoint_experiment():
    """Run the same v4 pipeline across five domain-disjoint split seeds."""
    seeds = [42,  52, 62, 72, 82]
    root = Path(OUTPUT_DIR) / "Repeated_Domain_Disjoint_5Seeds"
    root.mkdir(parents=True, exist_ok=True)

    all_model_results = []
    all_threshold_results = []
    selected_models = []

    for run_number, seed in enumerate(seeds, start=1):
        print("\n" + "#" * 90)
        print(f"REPEATED DOMAIN SPLIT {run_number}/{len(seeds)} | SEED={seed}")
        print("#" * 90, flush=True)
        seed_dir = root / f"seed_{seed}"
        model_results, threshold_results, selected_model = main(
            seed=seed,
            output_dir=seed_dir,
            run_explainability=False,
        )
        all_model_results.append(model_results)
        all_threshold_results.append(threshold_results)
        selected_models.append({
            "Seed": seed,
            "Validation_Selected_Model": selected_model,
        })

    raw_results = pd.concat(all_model_results, ignore_index=True)
    raw_results.to_csv(root / "all_seeds_model_test_metrics.csv", index=False)

    numeric_metrics = [
        column for column in raw_results.columns
        if column not in {"Seed", "Model"}
        and pd.api.types.is_numeric_dtype(raw_results[column])
    ]
    summary = raw_results.groupby("Model")[numeric_metrics].agg(["mean", "std"])
    summary.columns = [
        f"{metric}_{stat}" for metric, stat in summary.columns
    ]
    summary = summary.reset_index()
    summary.to_csv(root / "model_metrics_mean_std_5seeds.csv", index=False)

    threshold_results = pd.concat(all_threshold_results, ignore_index=True)
    threshold_results.to_csv(
        root / "selected_model_threshold_metrics_all_seeds.csv", index=False
    )
    pd.DataFrame(selected_models).to_csv(
        root / "validation_selected_models_by_seed.csv", index=False
    )

    print("\n" + "=" * 90)
    print("REPEATED DOMAIN-DISJOINT TEST SUMMARY (MEAN ± SD)")
    print("=" * 90)
    display_metrics = [
        "Accuracy_mean", "Accuracy_std", "F1_mean", "F1_std",
        "ROC_AUC_mean", "ROC_AUC_std", "Recall_TPR_mean",
        "Recall_TPR_std", "Specificity_TNR_mean", "Specificity_TNR_std",
    ]
    print(
        summary[["Model"] + [c for c in display_metrics if c in summary.columns]]
        .to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )
    print(f"\nRepeated-run results saved to: {root.resolve()}")
    print("Every seed uses a separate domain-disjoint test partition.")
    print("Report metrics as mean ± standard deviation; do not pool test predictions.")


if __name__ == "__main__":
    run_repeated_domain_disjoint_experiment()
