# -*- coding: utf-8 -*-
"""
WebTrust v3 — Combined-Dataset Retraining Pipeline
===================================================

PURPOSE:
  Fixes probability saturation caused by:
  1) Prior probability shift (PhiUSIIL: 42.3% -> External: 14.38%)
  2) Covariate shift (external legitimate URLs having features that only
     appeared in phishing URLs in the original training set)

APPROACH:
  - Combine PhiUSIIL (233k) and Dataset.csv (114k)
  - Properly standardize labels: 1 = Phishing, 0 = Legitimate
  - Rebalance dataset to realistic prior (~20% phishing prevalence)
  - Domain-disjoint split (GroupShuffleSplit on registrable domains, SEED=42)
  - Retrain LightGBM and CharCNN1D
  - Calibrate with both Isotonic and Platt scaling (liblinear solver)
  - Save to artifacts/trust_artifacts_v3.joblib and artifacts/char_cnn_v3.pt
  - Does NOT overwrite original v1 artifacts!

Can be run directly in Spyder (F5) or via Python CLI.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TLDEXTRACT_CACHE"] = r"C:\Users\Karthik Pai\AppData\Local\tldextract_cache"

# Torch imported first on Windows to avoid WinError 127
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import math
import re
import json
import time
import warnings
from pathlib import Path
from collections import Counter
from typing import Dict, List, Optional
from urllib.parse import urlparse

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import tldextract

from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, log_loss, precision_score,
    recall_score, roc_auc_score
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ==============================================================================
# CONFIG & PATHS
# ==============================================================================
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TARGET_PHISH_PREVALENCE = 0.20   # Balanced realistic prevalence

MAX_CHAR_LEN = 100
CHARS = "abcdefghijklmnopqrstuvwxyz0123456789-._~:/?#[]@!$&'()*+,;=%"
CHAR2IDX = {c: i + 1 for i, c in enumerate(CHARS)}   # 0 = pad, len(CHARS)+1 = unk
VOCAB_SIZE = len(CHARS) + 2

DL_EPOCHS = 8
DL_PATIENCE = 3
DL_MAX_TRAIN = 150000

BASE = Path(r"C:\Users\Karthik Pai\Documents\WebTrust")
TRAIN_CSV = BASE / "PhiUSIIL_Phishing_URL_Dataset.csv"
EXT_CSV   = BASE / "Dataset.csv"
OUT_DIR   = BASE / "artifacts"
PLOTS_DIR = OUT_DIR / "plots" / "v3_training"

OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# PSL Extractors with cache directory configured
_PSL_PUB  = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True,
                                  cache_dir=os.environ["TLDEXTRACT_CACHE"])
_PSL_BASE = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=False,
                                  cache_dir=os.environ["TLDEXTRACT_CACHE"])

CURATED_SHARED = [
    "vercel.app", "netlify.app", "firebaseapp.com", "web.app", "pages.dev", "workers.dev", "github.io",
    "herokuapp.com", "ngrok.io", "ngrok-free.app", "weebly.com", "weeblysite.com", "blogspot.com",
    "000webhostapp.com", "duckdns.org", "azurewebsites.net", "repl.co", "glitch.me", "onrender.com",
    "r2.dev", "framer.app",
]

TARGET_BRANDS = [
    "paypal", "microsoft", "apple", "google", "amazon", "netflix", "facebook", "instagram", "whatsapp",
    "sbi", "hdfc", "icici", "chase", "wellsfargo", "citibank", "binance", "coinbase", "metamask", "dhl",
    "fedex", "usps", "adobe", "dropbox", "linkedin", "yahoo", "outlook", "office365",
]

INTENT_KEYWORDS = [
    "login", "signin", "sign-in", "verify", "verification", "secure", "security", "update",
    "account", "banking", "wallet", "checkout", "payment", "pay", "confirm", "auth", "kyc",
    "password"
]

SUSPICIOUS_TLDS = {
    "gq", "tk", "ml", "cf", "ga", "xyz", "top", "shop", "club", "online", "site", "live",
    "icu", "buzz", "ru"
}

_BRAND_RES = [re.compile(rf"(?<![a-z]){re.escape(b)}(?![a-z])") for b in TARGET_BRANDS]
_INTENT_RES = [re.compile(rf"(?<![a-z]){re.escape(k)}(?![a-z])") for k in INTENT_KEYWORDS]
IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.\-]*://", re.I)

FEATURE_GROUPS = {
    "random_name": ["host_entropy", "sub_entropy", "label_entropy", "label_digit_ratio", "digit_ratio",
                    "label_len", "label_hyphens", "letter_ratio"],
    "free_hosting": ["is_shared_host", "shared_x_risky", "hosting_risk_score"],
    "brand_misuse": ["brand_in_sub", "brand_in_label", "brand_in_path"],
    "sensitive_words": ["intent_count", "has_intent"],
    "odd_ending": ["is_suspicious_tld", "tld_len"],
    "disguise": ["has_at", "has_hex", "is_ip", "special_ratio", "num_eq", "num_amp", "num_qmark", "has_query",
                 "query_len"],
    "link_structure": ["url_len", "host_len", "path_len", "path_depth", "has_path", "subdomain_count", "sub_len",
                       "num_dots", "num_hyphens", "num_slashes", "path_entropy"],
}

# ==============================================================================
# FEATURE EXTRACTION (Matches v1 exactly)
# ==============================================================================
def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in Counter(text).values())

def canonicalize(url: str) -> str:
    u = SCHEME_RE.sub("", str(url).strip())
    return re.sub(r"^www\.", "", u, flags=re.I)

def parse_host(host: str) -> dict:
    if IP_RE.match(host):
        return dict(subdomain="", label=host, suffix="", group=host, is_shared=0, is_ip=1)
    for sfx in CURATED_SHARED:
        if host.endswith("." + sfx):
            parts = host[: -(len(sfx) + 1)].split(".")
            return dict(subdomain=".".join(parts[:-1]), label=parts[-1], suffix=sfx,
                        group=f"{parts[-1]}.{sfx}", is_shared=1, is_ip=0)
    e_pub, e_base = _PSL_PUB(host), _PSL_BASE(host)
    if not e_pub.domain:
        return dict(subdomain="", label=host, suffix=e_pub.suffix, group=host, is_shared=0, is_ip=0)
    is_shared = int(e_pub.suffix != e_base.suffix)
    group = f"{e_pub.domain}.{e_pub.suffix}" if e_pub.suffix else e_pub.domain
    return dict(subdomain=e_pub.subdomain, label=e_pub.domain, suffix=e_pub.suffix, group=group,
                is_shared=is_shared, is_ip=0)

def _brands_in(text: str) -> set:
    return {b for b, r in zip(TARGET_BRANDS, _BRAND_RES) if r.search(text)}

def extract_one(url: str) -> dict:
    canon = canonicalize(url)
    try:
        p = urlparse("http://" + canon)
        host, path, query = (p.hostname or "").strip(".").lower(), p.path or "", p.query or ""
    except ValueError:
        host, path, query = canon.split("/")[0].lower(), "", ""
    h = parse_host(host)
    sub, label, sfx = h["subdomain"], h["label"], h["suffix"]
    tld = sfx.split(".")[-1] if sfx else ""
    low = canon.lower()
    L = max(len(canon), 1)
    letters, digits = sum(c.isalpha() for c in canon), sum(c.isdigit() for c in canon)

    brand_sub = int(bool(_brands_in(sub) - {label}))
    brand_label = int(label not in TARGET_BRANDS and bool(_brands_in(label)))
    brand_path = int(bool(_brands_in(path.lower() + " " + query.lower())))
    intent_n = sum(1 for r in _INTENT_RES if r.search(low))
    risky_ctx = int(intent_n > 0 or brand_sub or brand_label)

    return {
        "group_domain": h["group"], "TLD_cat": tld or "unknown",
        "url_len": len(canon), "host_len": len(host), "path_len": len(path), "query_len": len(query),
        "path_depth": path.count("/"), "has_path": int(len(path) > 1), "has_query": int(len(query) > 0),
        "subdomain_count": len(sub.split(".")) if sub else 0, "sub_len": len(sub), "sub_entropy": shannon_entropy(sub),
        "label_len": len(label), "label_entropy": shannon_entropy(label),
        "label_digit_ratio": sum(c.isdigit() for c in label) / max(len(label), 1), "label_hyphens": label.count("-"),
        "tld_len": len(tld), "is_suspicious_tld": int(tld in SUSPICIOUS_TLDS),
        "is_ip": h["is_ip"], "is_shared_host": h["is_shared"],
        "letter_ratio": letters / L, "digit_ratio": digits / L, "special_ratio": (len(canon) - letters - digits) / L,
        "num_dots": canon.count("."), "num_hyphens": canon.count("-"), "num_slashes": canon.count("/"),
        "num_qmark": canon.count("?"), "num_eq": canon.count("="), "num_amp": canon.count("&"),
        "has_at": int("@" in canon), "has_hex": int(bool(re.search(r"%[0-9a-fA-F]{2}", canon))),
        "host_entropy": shannon_entropy(host), "path_entropy": shannon_entropy(path + query),
        "brand_in_sub": brand_sub, "brand_in_label": brand_label, "brand_in_path": brand_path,
        "intent_count": intent_n, "has_intent": int(intent_n > 0),
        "shared_x_risky": h["is_shared"] * risky_ctx,
        "hosting_risk_score": h["is_shared"] * (brand_sub + brand_label + intent_n),
    }

def extract_features(urls) -> pd.DataFrame:
    return pd.DataFrame([extract_one(u) for u in urls])

# ==============================================================================
# ENCODING & SPLITTING
# ==============================================================================
def encode_urls(urls):
    seq = np.zeros((len(urls), MAX_CHAR_LEN), dtype=np.int64)
    lens = np.ones(len(urls), dtype=np.int64)
    unk = len(CHARS) + 1
    for i, u in enumerate(urls):
        s = canonicalize(u).lower()[:MAX_CHAR_LEN]
        if s:
            seq[i, :len(s)] = [CHAR2IDX.get(c, unk) for c in s]
            lens[i] = len(s)
    return torch.from_numpy(seq), torch.from_numpy(lens)

def extract_domain_key(url: str) -> str:
    try:
        h = canonicalize(str(url)).split("/")[0].lower()
        e = _PSL_PUB(h)
        if e.domain and e.suffix:
            return f"{e.domain}.{e.suffix}"
        return h or str(url)[:50]
    except Exception:
        return str(url)[:50]

def grouped_split(df, url_col="url"):
    """Domain-disjoint split: fit 60%, val 10%, cal 10%, test 20%"""
    groups = np.array(df[url_col].apply(extract_domain_key).tolist())
    idx = np.arange(len(df))
    rest_idx, test_idx = next(GroupShuffleSplit(1, test_size=0.20, random_state=SEED).split(idx, groups=groups))
    a_idx, b_idx = next(GroupShuffleSplit(1, test_size=0.25, random_state=SEED).split(rest_idx, groups=groups[rest_idx]))
    fit_idx, hold_idx = rest_idx[a_idx], rest_idx[b_idx]
    v_idx, c_idx = next(GroupShuffleSplit(1, test_size=0.50, random_state=SEED).split(hold_idx, groups=groups[hold_idx]))
    return fit_idx, hold_idx[v_idx], hold_idx[c_idx], test_idx

# ==============================================================================
# NEURAL NETWORK ARCHITECTURE (Matches v1 CharCNN1D)
# ==============================================================================
class CharCNN1D(nn.Module):
    def __init__(self, vocab=VOCAB_SIZE, emb=64):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.c3 = nn.Conv1d(emb, 64, 3, padding=1)
        self.c5 = nn.Conv1d(emb, 64, 5, padding=2)
        self.fc = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, seq, lens=None, tab=None):
        mask = (seq != 0).unsqueeze(1)
        x = self.emb(seq).transpose(1, 2)
        pooled = [torch.relu(c(x)).masked_fill(~mask, -1e9).max(dim=-1)[0] for c in (self.c3, self.c5)]
        return self.fc(torch.cat(pooled, 1)).squeeze(-1)

# ==============================================================================
# MODEL TRAINING FUNCTIONS
# ==============================================================================
def train_lgbm(X_fit, y_fit, X_val, y_val):
    n_pos = int((y_fit == 1).sum())
    n_neg = int((y_fit == 0).sum())
    scale_pos_weight = float(n_neg / max(n_pos, 1))
    
    m = lgb.LGBMClassifier(
        n_estimators=1500,
        learning_rate=0.03,
        num_leaves=63,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=3.0,
        scale_pos_weight=scale_pos_weight,
        n_jobs=-1,
        random_state=SEED,
        verbose=-1
    )
    m.fit(X_fit, y_fit,
          eval_set=[(X_val, y_val)],
          callbacks=[lgb.early_stopping(80, verbose=False)])
    return m

@torch.no_grad()
def predict_cnn(model, urls, batch_size=512):
    model.eval()
    out = []
    for i in range(0, len(urls), batch_size):
        seq, lens = encode_urls(urls[i:i+batch_size])
        seq = seq.to(DEVICE)
        out.append(torch.sigmoid(model(seq)).cpu().numpy())
    return np.concatenate(out)

def train_cnn(urls_fit, y_fit, urls_val, y_val, epochs=DL_EPOCHS, patience=DL_PATIENCE):
    torch.manual_seed(SEED)
    model = CharCNN1D().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    pos_count = max(int((y_fit == 1).sum()), 1)
    neg_count = max(int((y_fit == 0).sum()), 1)
    pos_weight = torch.tensor([neg_count / pos_count], device=DEVICE)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    n_train = min(len(urls_fit), DL_MAX_TRAIN)
    rng = np.random.RandomState(SEED)
    idx = rng.permutation(len(urls_fit))[:n_train]
    urls_tr = [urls_fit[i] for i in idx]
    y_tr = y_fit[idx]

    seq_tr, lens_tr = encode_urls(urls_tr)
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32))
    loader = DataLoader(TensorDataset(seq_tr, lens_tr, y_tr_t), batch_size=512, shuffle=True)

    seq_val, _ = encode_urls(urls_val)
    y_val_t = torch.from_numpy(y_val.astype(np.float32))

    best_loss, best_state, bad = float("inf"), None, 0
    for ep in range(epochs):
        model.train()
        for s, l, y_b in loader:
            s, y_b = s.to(DEVICE), y_b.to(DEVICE)
            opt.zero_grad()
            crit(model(s), y_b).backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_pred = torch.sigmoid(model(seq_val.to(DEVICE))).cpu()
            vloss = float(nn.BCELoss()(val_pred, y_val_t))
        print(f"    CNN epoch {ep+1}/{epochs} | val_loss={vloss:.4f}", flush=True)

        if vloss < best_loss - 1e-4:
            best_loss, bad = vloss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                print(f"    Early stop at epoch {ep+1}", flush=True)
                break

    model.load_state_dict(best_state)
    return model

# ==============================================================================
# CALIBRATION & EVALUATION
# ==============================================================================
def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)

def fit_calibrators(p_cal, y_cal):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p_cal, y_cal)
    # liblinear solver prevents OpenMP/MKL DLL collision on Windows
    platt = LogisticRegression(C=1e6, max_iter=2000, solver="liblinear").fit(_logit(p_cal), y_cal)
    thr = float(np.quantile(p_cal[y_cal == 1], 0.05))
    return iso, platt, thr

def compute_ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & ((p < edges[i + 1]) if i < bins - 1 else (p <= edges[i + 1]))
        if m.any():
            ece += abs(p[m].mean() - y[m].mean()) * m.mean()
    return float(ece)

def report_metrics(label, y, p_raw, p_iso, p_platt, thr=0.5):
    print(f"\n{'='*75}")
    print(f"  {label}")
    print(f"{'='*75}")
    print(f"  N={len(y):,} | Phishing={y.sum():,} | Prevalence={100*y.mean():.2f}%")
    for name, p in [("Raw", p_raw), ("Isotonic", p_iso), ("Platt", p_platt)]:
        pred = (p >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        print(f"\n  [{name}]")
        print(f"    ROC-AUC : {roc_auc_score(y, p):.5f}")
        print(f"    PR-AUC  : {average_precision_score(y, p):.5f}")
        print(f"    Brier   : {brier_score_loss(y, p):.5f}")
        print(f"    ECE     : {compute_ece(y, p):.5f}")
        print(f"    Accuracy: {accuracy_score(y, pred):.5f}")
        print(f"    Precision:{precision_score(y, pred, zero_division=0):.5f}")
        print(f"    Recall  : {recall_score(y, pred, zero_division=0):.5f}")
        print(f"    F1      : {f1_score(y, pred, zero_division=0):.5f}")
        print(f"    Confusion Matrix: TN={tn:,}  FP={fp:,}  FN={fn:,}  TP={tp:,}")
        pct99 = 100 * (p >= 0.99).mean()
        pct50 = 100 * (p >= 0.50).mean()
        print(f"    >=0.99  : {pct99:.1f}%  |  >=0.50: {pct50:.1f}%")
        print(f"    Legit >=0.99: {100*(p[y==0]>=0.99).mean():.1f}%  |  "
              f"Phish >=0.99: {100*(p[y==1]>=0.99).mean():.1f}%")

# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
if __name__ == "__main__":
    print("\n" + "="*75)
    print("WebTrust v3: Combined-Dataset Retraining Pipeline")
    print("="*75)

    # 1. Load datasets
    print("\n[1/8] Loading and parsing datasets...")
    phi = pd.read_csv(TRAIN_CSV)
    ext = pd.read_csv(EXT_CSV)

    # Invert PhiUSIIL label: label=1 in raw PhiUSIIL means legitimate!
    # Standardize to 1 = Phishing, 0 = Legitimate
    phi["y"] = (phi["label"] == 0).astype(int)
    phi["url_clean"] = phi["url"] if "url" in phi.columns else phi.iloc[:, 0]

    ext_url_col = "url" if "url" in ext.columns else ext.columns[0]
    ext_label_col = "label" if "label" in ext.columns else ext.columns[-1]
    ext["y"] = ext[ext_label_col].astype(int)
    ext["url_clean"] = ext[ext_url_col]

    print(f"  PhiUSIIL: {len(phi):,} URLs | Phishing: {phi['y'].sum():,} ({100*phi['y'].mean():.2f}%)")
    print(f"  External: {len(ext):,} URLs | Phishing: {ext['y'].sum():,} ({100*ext['y'].mean():.2f}%)")

    # 2. Combine & Deduplicate
    print("\n[2/8] Combining datasets...")
    combined = pd.DataFrame({
        "url": pd.concat([phi["url_clean"], ext["url_clean"]], ignore_index=True),
        "y":   pd.concat([phi["y"],         ext["y"]],         ignore_index=True),
        "src": ["phi"] * len(phi) + ["ext"] * len(ext)
    })
    combined = combined.drop_duplicates(subset=["url"]).reset_index(drop=True)
    print(f"  Combined unique URLs: {len(combined):,}")
    print(f"  Overall Phishing    : {combined['y'].sum():,} ({100*combined['y'].mean():.2f}%)")

    # 3. Rebalance prevalence to realistic prior
    print(f"\n[3/8] Rebalancing to realistic prior (~{TARGET_PHISH_PREVALENCE*100:.0f}% phishing)...")
    legit_df = combined[combined["y"] == 0].reset_index(drop=True)
    phish_df = combined[combined["y"] == 1].reset_index(drop=True)

    n_legit = len(legit_df)
    n_phish_target = int(n_legit * TARGET_PHISH_PREVALENCE / (1 - TARGET_PHISH_PREVALENCE))
    n_phish_target = min(n_phish_target, len(phish_df))

    # Stratified-style sample of phishing from both sources
    phish_sample = phish_df.sample(n=n_phish_target, random_state=SEED)
    combined_bal = pd.concat([legit_df, phish_sample]).sample(frac=1, random_state=SEED).reset_index(drop=True)

    print(f"  Balanced dataset    : {len(combined_bal):,} URLs")
    print(f"  Legitimate (y=0)    : {(combined_bal['y']==0).sum():,} ({100*(combined_bal['y']==0).mean():.2f}%)")
    print(f"  Phishing   (y=1)    : {combined_bal['y'].sum():,} ({100*combined_bal['y'].mean():.2f}%)")

    # 4. Domain-disjoint split
    print("\n[4/8] Generating domain-disjoint split (SEED=42)...")
    fit_idx, val_idx, cal_idx, test_idx = grouped_split(combined_bal, url_col="url")
    urls_all = combined_bal["url"].tolist()
    y_all    = combined_bal["y"].values

    urls_fit,  y_fit  = [urls_all[i] for i in fit_idx],  y_all[fit_idx]
    urls_val,  y_val  = [urls_all[i] for i in val_idx],  y_all[val_idx]
    urls_cal,  y_cal  = [urls_all[i] for i in cal_idx],  y_all[cal_idx]
    urls_test, y_test = [urls_all[i] for i in test_idx], y_all[test_idx]

    print(f"  Fit Split  : {len(y_fit):,} URLs | Phishing: {y_fit.sum():,} ({100*y_fit.mean():.2f}%)")
    print(f"  Val Split  : {len(y_val):,} URLs | Phishing: {y_val.sum():,} ({100*y_val.mean():.2f}%)")
    print(f"  Cal Split  : {len(y_cal):,} URLs | Phishing: {y_cal.sum():,} ({100*y_cal.mean():.2f}%)")
    print(f"  Test Split : {len(y_test):,} URLs | Phishing: {y_test.sum():,} ({100*y_test.mean():.2f}%)")

    dom_fit  = set(pd.Series(urls_fit).apply(extract_domain_key))
    dom_test = set(pd.Series(urls_test).apply(extract_domain_key))
    print(f"  Domain leakage (Fit intersect Test): {len(dom_fit & dom_test)} domains")

    # 5. Extract features
    print("\n[5/8] Extracting features for all splits...")
    print("  Extracting fit split...")
    feat_fit  = extract_features(urls_fit)
    print("  Extracting val split...")
    feat_val  = extract_features(urls_val)
    print("  Extracting cal split...")
    feat_cal  = extract_features(urls_cal)
    print("  Extracting test split...")
    feat_test = extract_features(urls_test)

    cols = [c for c in feat_fit.columns if c not in ("group_domain", "TLD_cat")]
    print(f"  Total features extracted: {len(cols)}")

    scaler = StandardScaler().fit(feat_fit[cols])
    X_fit  = scaler.transform(feat_fit[cols])
    X_val  = scaler.transform(feat_val[cols])
    X_cal  = scaler.transform(feat_cal[cols])
    X_test = scaler.transform(feat_test[cols])

    # 6. Train LightGBM
    print("\n[6/8] Training LightGBM on balanced features...")
    lgbm_model = train_lgbm(feat_fit[cols], y_fit, feat_val[cols], y_val)
    p_lgbm_cal  = lgbm_model.predict_proba(feat_cal[cols])[:, 1]
    p_lgbm_test = lgbm_model.predict_proba(feat_test[cols])[:, 1]
    print(f"  LightGBM Test ROC-AUC : {roc_auc_score(y_test, p_lgbm_test):.5f}")
    print(f"  LightGBM Test >= 0.99 : {100*(p_lgbm_test>=0.99).mean():.2f}%")

    # 7. Train CharCNN1D
    print("\n[7/8] Training CharCNN1D on raw URL sequences...")
    cnn_model = train_cnn(urls_fit, y_fit, urls_val, y_val)
    p_cnn_cal  = predict_cnn(cnn_model, urls_cal)
    p_cnn_test = predict_cnn(cnn_model, urls_test)
    print(f"  CNN Test ROC-AUC      : {roc_auc_score(y_test, p_cnn_test):.5f}")
    print(f"  CNN Test >= 0.99      : {100*(p_cnn_test>=0.99).mean():.2f}%")

    # Ensemble & Calibrators
    p_raw_cal  = 0.5 * (p_lgbm_cal  + p_cnn_cal)
    p_raw_test = 0.5 * (p_lgbm_test + p_cnn_test)

    print("\n  Fitting Platt & Isotonic calibrators on calibration split...")
    iso_ens,   platt_ens,   thr_ens   = fit_calibrators(p_raw_cal,   y_cal)
    iso_lgbm,  platt_lgbm,  thr_lgbm  = fit_calibrators(p_lgbm_cal,  y_cal)
    iso_cnn,   platt_cnn,   thr_cnn   = fit_calibrators(p_cnn_cal,   y_cal)

    p_iso_test   = iso_ens.predict(p_raw_test)
    p_platt_test = platt_ens.predict_proba(_logit(p_raw_test))[:, 1]

    # Report Test Evaluation
    report_metrics("v3 BALANCED DOMAIN-DISJOINT TEST SET EVALUATION",
                   y_test, p_raw_test, p_iso_test, p_platt_test)

    # 8. Save artifacts
    print("\n[8/8] Saving v3 artifacts...")
    art_path = OUT_DIR / "trust_artifacts_v3.joblib"
    cnn_path = OUT_DIR / "char_cnn_v3.pt"

    joblib.dump({
        "lgbm":                  lgbm_model,
        "iso_lgbm":              iso_lgbm,
        "iso_cnn":               iso_cnn,
        "iso_final":             iso_ens,
        "platt_lgbm":            platt_lgbm,
        "platt_cnn":             platt_cnn,
        "platt_final":           platt_ens,
        "use_ens":               True,
        "cols":                  cols,
        "scaler":                scaler,
        "thr_tpr95_ens":         thr_ens,
        "thr_tpr95_lgbm":        thr_lgbm,
        "thr_tpr95_cnn":         thr_cnn,
        "train_phish_prevalence": float(y_fit.mean()),
        "version":               "v3_combined_balanced",
    }, art_path)
    torch.save(cnn_model.state_dict(), cnn_path)

    print(f"  Artifacts successfully saved:")
    print(f"    - {art_path}")
    print(f"    - {cnn_path}")

    # Save test predictions for external verification
    test_preds_df = pd.DataFrame({
        "url": urls_test,
        "actual_label": y_test,
        "lgbm_phishing_prob": p_lgbm_test,
        "cnn_phishing_prob":  p_cnn_test,
        "raw_phishing_prob":  p_raw_test,
        "iso_phishing_prob":  p_iso_test,
        "platt_phishing_prob":p_platt_test
    })
    pred_path = OUT_DIR / "v3_internal_test_predictions.csv"
    test_preds_df.to_csv(pred_path, index=False)
    print(f"    - {pred_path}")

    print("\n" + "="*75)
    print("v3 Retraining Script Finished.")
    print("="*75)
