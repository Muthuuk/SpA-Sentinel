"""Early-detection screening for axial spondyloarthritis, using public NHANES 2009-2010 data.

This module adds the "prevention and early detection" stage to SpA-Sentinel. It has two parts:

1. NICE NG65 referral rule (plain code, no data needed). It applies the NICE guideline on
   spondyloarthritis (NG65): refer adults whose low back pain started before 45 and has lasted
   more than 3 months if they meet 4 or more of the listed criteria, or 3 or more and are HLA-B27
   positive. Like the other safety rules, this always wins over the model.

2. A screening model trained on REAL public data from the US National Health and Nutrition
   Examination Survey (NHANES) 2009-2010: the arthritis questionnaire (ARQ_F), arthritis body
   measures (ARX_F), C-reactive protein (CRP_F) and demographics (DEMO_F). The label is
   "ever told by a doctor you had ankylosing spondylitis" (ARQ125E).

Notes and limits
- The NHANES HLA-B27 file (B27_F_R) is restricted ("not available publicly"), so the model does
  not use HLA-B27. Clinicians can still enter a known HLA-B27 result for the NICE rule.
- Doctor-diagnosed AS is rare in a general population sample, so the model is trained on few
  cases. Its cross-validated scores are reported honestly in the app and must be read that way.
- Survey weights are not applied: the model predicts for individuals; it does not estimate
  national prevalence.
- NHANES files are US government data in the public domain.

Usage
  python -m spa_sentinel.nhanes download     # fetch the four .xpt files into data/nhanes/
  python -m spa_sentinel.nhanes train        # train and print cross-validated metrics
"""
from __future__ import annotations

import os
import sys
import urllib.request

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NHANES_DIR = os.path.join(ROOT, "data", "nhanes")
BASE_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/"
FILES = ["ARQ_F", "ARX_F", "CRP_F", "DEMO_F"]

# Model features, in plain English for the app (see build_features for how each is derived).
FEATURES = {
    "age": "age (years)",
    "male": "male sex",
    "back_pain_3m": "back pain almost daily for 3+ months",
    "onset_before_45": "back pain started before age 45",
    "insidious_onset": "pain came on gradually",
    "morning_stiffness_30": "morning stiffness over 30 minutes",
    "worse_with_rest": "pain worse with rest",
    "night_waking": "woken by pain in the second half of the night",
    "better_with_exercise": "pain improves with exercise",
    "nsaid_response": "good response to anti-inflammatory painkillers",
    "alternating_buttock": "buttock pain switching sides",
    "heel_pain": "heel or Achilles pain (enthesitis)",
    "uveitis": "history of iritis or uveitis",
    "ibd": "history of Crohn's disease or ulcerative colitis",
    "crp_mg_l": "CRP (mg/L)",
}


# ---------------------------------------------------------------- 1. NICE NG65 referral rule
NICE_CRITERIA = {
    "onset_before_35": "low back pain started before age 35",
    "night_waking": "waking in the second half of the night because of pain",
    "buttock_pain": "buttock pain",
    "better_with_movement": "pain improves with movement",
    "nsaid_48h": "pain improves within 48 hours of anti-inflammatory painkillers",
    "family_history": "parent or sibling with spondyloarthritis",
    "arthritis": "current or past arthritis",
    "enthesitis": "current or past enthesitis (e.g. heel pain)",
    "psoriasis": "current or past psoriasis",
}


def nice_ng65(answers: dict) -> dict:
    """Apply the NICE NG65 referral rule for suspected axial spondyloarthritis.

    answers: the keys of NICE_CRITERIA (True/False), plus back_pain_over_3m, onset_before_45
    (True/False) and hla_b27 ("positive", "negative" or "unknown").
    Returns refer (bool), the criteria met, the count and a plain-English reason.
    """
    met = [k for k in NICE_CRITERIA if answers.get(k)]
    n = len(met)
    eligible = bool(answers.get("back_pain_over_3m")) and bool(answers.get("onset_before_45"))
    b27 = answers.get("hla_b27", "unknown") == "positive"
    if not eligible:
        refer, reason = False, ("NICE criteria not applicable: they cover low back pain that started before "
                                "age 45 and has lasted more than 3 months.")
    elif n >= 4:
        refer, reason = True, f"{n} of 9 criteria met (4 or more): refer to rheumatology for assessment."
    elif n == 3 and b27:
        refer, reason = True, "3 criteria met and HLA-B27 positive: refer to rheumatology for assessment."
    elif n == 3:
        refer, reason = False, ("3 criteria met: NICE suggests considering an HLA-B27 test; refer if it is "
                                "positive.")
    else:
        refer, reason = False, f"{n} of 9 criteria met: below the NICE referral threshold. Review if symptoms change."
    return dict(refer=refer, met=met, count=n, eligible=eligible, reason=reason)


# ---------------------------------------------------------------- 2. NHANES data
def download(out_dir: str = NHANES_DIR, timeout: int = 60) -> list[str]:
    """Download the four NHANES 2009-2010 .xpt files. Returns the paths written."""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for name in FILES:
        path = os.path.join(out_dir, f"{name}.xpt")
        if not os.path.exists(path):
            req = urllib.request.Request(BASE_URL + f"{name}.xpt", headers={"User-Agent": "SpA-Sentinel research demo"})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(path, "wb") as f:
                f.write(r.read())
        paths.append(path)
    return paths


def available(data_dir: str = NHANES_DIR) -> bool:
    return all(os.path.exists(os.path.join(data_dir, f"{n}.xpt")) for n in FILES)


def load_raw(data_dir: str = NHANES_DIR) -> pd.DataFrame:
    """Read and merge the four files on SEQN (respondent number). Keeps adults 20-69 with ARQ data."""
    frames = [pd.read_sas(os.path.join(data_dir, f"{n}.xpt"), format="xport") for n in FILES]
    df = frames[0]
    for f in frames[1:]:
        df = df.merge(f, on="SEQN", how="left")
    return df


def _any(df, cols, values):
    cols = [c for c in cols if c in df.columns]
    if not cols:
        return pd.Series(np.nan, index=df.index)
    return df[cols].isin(values).any(axis=1).astype(float)


def _is(df, col, values):
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index)
    return df[col].isin(values).astype(float).where(df[col].notna(), np.nan)


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn raw NHANES columns into the model features and the label.

    Variable names follow the NHANES 2009-2010 codebooks (ARQ_F, ARX_F, CRP_F, DEMO_F).
    Answers coded 7 (refused) or 9 (don't know) count as 'no' for symptom items.
    """
    letters = "ABCDEFG"
    X = pd.DataFrame(index=raw.index)
    X["age"] = raw.get("RIDAGEYR")
    X["male"] = (raw.get("RIAGENDR") == 1).astype(float)
    X["back_pain_3m"] = _any(raw, [f"ARQ024{l}" for l in letters], [1])
    onset = raw[[c for c in [f"ARQ022{l}" for l in letters] if c in raw.columns]]
    onset = onset.where(onset < 120)  # drop 777/999 codes
    X["onset_before_45"] = (onset.min(axis=1) < 45).astype(float)
    X["insidious_onset"] = _any(raw, [f"ARQ025{l}" for l in letters], [4, 5])
    X["morning_stiffness_30"] = _is(raw, "ARQ040", [3, 4, 5]).fillna(0)
    X["worse_with_rest"] = _is(raw, "ARQ060", [1]).fillna(0)
    X["night_waking"] = _is(raw, "ARQ073", [1]).fillna(0)
    X["better_with_exercise"] = _is(raw, "ARQ080", [1]).fillna(0)
    X["nsaid_response"] = _any(raw, [f"ARQ034{l}" for l in "ABCDE"], [2, 3]).fillna(0)
    X["alternating_buttock"] = _is(raw, "ARQ100", [1]).fillna(0)
    X["heel_pain"] = _is(raw, "ARQ110", [1]).fillna(0)
    X["uveitis"] = _is(raw, "ARD125A", [1]).fillna(0)
    X["ibd"] = ((_is(raw, "ARQ125C", [1]).fillna(0) + _is(raw, "ARQ125D", [1]).fillna(0)) > 0).astype(float)
    X["crp_mg_l"] = raw.get("LBXCRP") * 10 if "LBXCRP" in raw.columns else np.nan  # NHANES reports mg/dL
    X["as_diagnosis"] = _is(raw, "ARQ125E", [1])
    keep = X["as_diagnosis"].notna() & X["age"].between(20, 69)
    return X[keep].reset_index(drop=True)


def train_screen(feats: pd.DataFrame, seed: int = 0) -> dict:
    """Train a logistic-regression screening model with 5-fold cross-validation.

    Logistic regression is used on purpose: with few cases it is more stable than tree models,
    and its weights are easy to explain. Class weights balance the rare positive class.
    """
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, average_precision_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = feats[list(FEATURES)]
    X = X.assign(crp_mg_l=np.log1p(X["crp_mg_l"]))
    y = feats["as_diagnosis"].astype(int)
    cases = int(y.sum())
    if cases < 10:
        return dict(model=None, n=len(y), cases=cases, note="Too few AS cases to train a model.")
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(class_weight="balanced", C=0.5, max_iter=2000))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    p = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    pipe.fit(X, y)
    coefs = dict(zip(FEATURES, pipe[-1].coef_[0]))
    return dict(model=pipe, n=len(y), cases=cases, prevalence=float(y.mean()),
                auroc=float(roc_auc_score(y, p)), avg_precision=float(average_precision_score(y, p)),
                coefs=coefs, oof=(y.values, p),
                note="5-fold cross-validated on NHANES 2009-2010 adults aged 20-69.")


def screen(trained: dict, inputs: dict) -> float | None:
    """Model probability for one person (inputs keyed like FEATURES), or None if no model."""
    if not trained or trained.get("model") is None:
        return None
    row = pd.DataFrame([{k: inputs.get(k, np.nan) for k in FEATURES}])
    row["crp_mg_l"] = np.log1p(row["crp_mg_l"].astype(float))
    return float(trained["model"].predict_proba(row)[0, 1])


def load_or_train(data_dir: str = NHANES_DIR) -> dict | None:
    """Train from local files if present; return None when the NHANES files are not available."""
    if not available(data_dir):
        return None
    return train_screen(build_features(load_raw(data_dir)))


def main(argv=None):
    cmd = (argv or sys.argv[1:] or ["train"])[0]
    if cmd == "download":
        for p in download():
            print("ok", p)
    elif cmd == "train":
        t = load_or_train()
        if t is None:
            print("NHANES files not found; run: python -m spa_sentinel.nhanes download")
        else:
            print({k: v for k, v in t.items() if k not in ("model", "oof", "coefs")})


if __name__ == "__main__":
    main()
