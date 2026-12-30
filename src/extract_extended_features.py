"""Extract all 21 Table 3.4 features across the validated dataset and prepare splits."""

import json
import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extended_features import FEATURE_COLUMNS, extract_extended_features

DATA_PATH = "dataset/processed/validated_emails.csv"
EXT_VAL_PATH = "dataset/external_validation/Phishing_validation_emails_v4.csv"
CSV_OUT = "dataset/processed/emails_with_21_features.csv"
OUT_DIR = "dataset/processed/extended21"
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    print("Loading validated dataset...", flush=True)
    df = pd.read_csv(DATA_PATH)
    print(f"Extracting 21 Table 3.4 features for {len(df)} emails...", flush=True)

    feat_rows = [extract_extended_features(t, is_eml_bytes=False) for t in df["Email Text"]]
    feat_df = pd.DataFrame(feat_rows, columns=FEATURE_COLUMNS)

    full_df = pd.concat([df.reset_index(drop=True), feat_df.reset_index(drop=True)], axis=1)
    full_df.to_csv(CSV_OUT, index=False)

    # Report real feature coverage (honest audit of missing headers in Hugging Face dataset)
    coverage = {}
    print("\n=== 21-FEATURE NON-ZERO COVERAGE ON VALIDATED DATASET ===")
    for col in FEATURE_COLUMNS:
        nz = int((feat_df[col] != 0).sum())
        pct = round(nz / len(feat_df) * 100, 2)
        coverage[col] = {"non_zero_count": nz, "non_zero_pct": pct, "max": float(feat_df[col].max()), "min": float(feat_df[col].min())}
        print(f"  {col:36s}: {nz:6d} ({pct:6.2f}%)  min={feat_df[col].min():.2f} max={feat_df[col].max():.2f}")

    # Same stratified 80:20 split as Track A/B/C (random_state=42)
    le = LabelEncoder()
    y = le.fit_transform(df["Email Type"])  # Phishing=0, Safe=1 (consistent with Keras tracks)
    indices = np.arange(len(df))
    tr_idx, te_idx = train_test_split(indices, test_size=0.20, random_state=42, stratify=y)

    X_tr = feat_df.iloc[tr_idx].values.astype(np.float32)
    X_te = feat_df.iloc[te_idx].values.astype(np.float32)

    scaler = StandardScaler()
    X_tr_scaled = np.clip(scaler.fit_transform(X_tr), -10.0, 10.0).astype(np.float32)
    X_te_scaled = np.clip(scaler.transform(X_te), -10.0, 10.0).astype(np.float32)

    # External validation v4
    ext_df = pd.read_csv(EXT_VAL_PATH)
    ext_feat_df = pd.DataFrame(
        [extract_extended_features(t, is_eml_bytes=False) for t in ext_df["email_text"]],
        columns=FEATURE_COLUMNS,
    )
    X_v4_scaled = np.clip(scaler.transform(ext_feat_df.values.astype(np.float32)), -10.0, 10.0).astype(np.float32)
    y_v4 = np.where(ext_df["email_type"] == "Phishing Email", 0, 1).astype(np.int64)

    np.save(f"{OUT_DIR}/X_feat_train.npy", X_tr_scaled)
    np.save(f"{OUT_DIR}/X_feat_test.npy", X_te_scaled)
    np.save(f"{OUT_DIR}/X_feat_v4.npy", X_v4_scaled)
    np.save(f"{OUT_DIR}/y_train.npy", y[tr_idx])
    np.save(f"{OUT_DIR}/y_test.npy", y[te_idx])
    np.save(f"{OUT_DIR}/y_v4.npy", y_v4)

    joblib.dump(scaler, f"{OUT_DIR}/extended_scaler.pkl")
    with open(f"{OUT_DIR}/feature_names.json", "w", encoding="utf-8") as f:
        json.dump(FEATURE_COLUMNS, f, indent=2)
    with open(f"{OUT_DIR}/feature_coverage.json", "w", encoding="utf-8") as f:
        json.dump(coverage, f, indent=2)

    print(f"\nSaved CSV: {CSV_OUT}")
    print(f"Saved arrays & scaler in: {OUT_DIR}")


if __name__ == "__main__":
    main()
