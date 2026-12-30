"""Train Extended 21-Feature Multimodal CNN+BiLSTM & Tabular RandomForest Baseline.

Fixes two issues present in the earlier src/train_multimodal.py:
  1. Sets deterministic random seeds (np + tf = 42).
  2. Removes mask_zero=True before Conv1D (which drops masks in TF/Keras 2.10).
"""

import json
import os
import re
import time
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (
    Bidirectional, Concatenate, Conv1D, Dense, Dropout,
    Embedding, GlobalMaxPooling1D, Input, LSTM,
)
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)

# Reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

MAX_WORDS = 30000
MAX_LEN = 256
EMBEDDING_DIM = 128
EPOCHS = 10
BATCH_SIZE = 32

EXT_DIR = "dataset/processed/extended21"
TEXT_DIR = "dataset/processed"
EXT_VAL_CSV = "dataset/external_validation/Phishing_validation_emails_v4.csv"

MODEL_PATH = "models/extended21_cnn_bilstm_model.keras"
RF_PATH = "models/extended21_tabular_rf.pkl"
METRICS_PATH = "results/extended21_metrics.json"
CM_PATH = "results/extended21_confusion_matrix.png"

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)


def clean_text_track_a(text):
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " URLTOKEN ", text)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b", " EMAILTOKEN ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def evaluate_probs(y_true, safe_probs, thr=0.50):
    ph_probs = 1.0 - safe_probs
    y_pred = np.where(ph_probs >= thr, 0, 1)  # 0=Phishing, 1=Safe
    return {
        "accuracy_pct": round(float(accuracy_score(y_true, y_pred) * 100), 2),
        "phishing_precision_pct": round(float(precision_score(y_true, y_pred, pos_label=0, zero_division=0) * 100), 2),
        "phishing_recall_pct": round(float(recall_score(y_true, y_pred, pos_label=0, zero_division=0) * 100), 2),
        "phishing_f1_pct": round(float(f1_score(y_true, y_pred, pos_label=0, zero_division=0) * 100), 2),
        "roc_auc_pct": round(float(roc_auc_score((y_true == 0).astype(int), ph_probs) * 100), 2),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def main():
    t0 = time.time()
    # Load matching Track A text sequences & 21 scaled features (same random_state=42 split!)
    X_text_tr = np.load(f"{TEXT_DIR}/X_train.npy")
    X_text_te = np.load(f"{TEXT_DIR}/X_test.npy")
    X_feat_tr = np.load(f"{EXT_DIR}/X_feat_train.npy")
    X_feat_te = np.load(f"{EXT_DIR}/X_feat_test.npy")
    X_feat_v4 = np.load(f"{EXT_DIR}/X_feat_v4.npy")
    y_tr = np.load(f"{EXT_DIR}/y_train.npy")
    y_te = np.load(f"{EXT_DIR}/y_test.npy")
    y_v4 = np.load(f"{EXT_DIR}/y_v4.npy")

    assert np.array_equal(y_tr, np.load(f"{TEXT_DIR}/y_train.npy")), "Train labels misaligned!"
    assert np.array_equal(y_te, np.load(f"{TEXT_DIR}/y_test.npy")), "Test labels misaligned!"

    # Prepare external v4 text sequences with Track A tokenizer
    with open(f"{TEXT_DIR}/tokenizer.json", "r", encoding="utf-8") as f:
        tok = tokenizer_from_json(f.read())
    ext_df = pd.read_csv(EXT_VAL_CSV)
    X_text_v4 = pad_sequences(
        tok.texts_to_sequences(ext_df["email_text"].apply(clean_text_track_a)),
        maxlen=MAX_LEN, padding="post", truncating="post",
    )

    # 1. Tabular 21-Feature RandomForest Baseline
    print("=== Training 21-Feature RandomForest Baseline ===", flush=True)
    rf = RandomForestClassifier(n_estimators=200, random_state=SEED, class_weight="balanced", n_jobs=-1)
    rf.fit(X_feat_tr, y_tr)
    rf_te_safe = rf.predict_proba(X_feat_te)[:, 1]
    rf_v4_safe = rf.predict_proba(X_feat_v4)[:, 1]
    rf_te_m = evaluate_probs(y_te, rf_te_safe)
    rf_v4_m = evaluate_probs(y_v4, rf_v4_safe)
    joblib.dump(rf, RF_PATH)
    print(f"  RF Test: Acc={rf_te_m['accuracy_pct']:.2f}% PhF1={rf_te_m['phishing_f1_pct']:.2f}% AUC={rf_te_m['roc_auc_pct']:.2f}%", flush=True)
    print(f"  RF v4  : Acc={rf_v4_m['accuracy_pct']:.2f}% PhF1={rf_v4_m['phishing_f1_pct']:.2f}% AUC={rf_v4_m['roc_auc_pct']:.2f}%", flush=True)

    # 2. Extended 21-Feature Multimodal CNN + BiLSTM
    print("\n=== Training Extended 21-Feature Multimodal CNN + BiLSTM ===", flush=True)
    text_in = Input(shape=(MAX_LEN,), name="text_input")
    t = Embedding(input_dim=MAX_WORDS, output_dim=EMBEDDING_DIM)(text_in)  # no mask_zero before Conv1D
    t = Conv1D(filters=128, kernel_size=5, activation="relu", padding="same")(t)
    t = Bidirectional(LSTM(64, return_sequences=True))(t)
    text_vec = GlobalMaxPooling1D()(t)

    feat_in = Input(shape=(21,), name="extended_21_features")
    f = Dense(64, activation="relu")(feat_in)
    f = Dropout(0.3)(f)
    feat_vec = Dense(32, activation="relu")(f)

    merged = Concatenate()([text_vec, feat_vec])
    x = Dense(64, activation="relu")(merged)
    x = Dropout(0.4)(x)
    out = Dense(1, activation="sigmoid", name="output")(x)

    model = Model(inputs=[text_in, feat_in], outputs=out)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    es = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    history = model.fit(
        [X_text_tr, X_feat_tr], y_tr,
        validation_split=0.1, epochs=EPOCHS, batch_size=BATCH_SIZE,
        callbacks=[es], verbose=1,
    )

    te_safe = model.predict([X_text_te, X_feat_te], verbose=0).ravel()
    v4_safe = model.predict([X_text_v4, X_feat_v4], verbose=0).ravel()
    mm_te_m = evaluate_probs(y_te, te_safe)
    mm_v4_m = evaluate_probs(y_v4, v4_safe)

    model.save(MODEL_PATH)
    np.save("results/extended21_test_safe_prob.npy", te_safe)
    np.save("results/extended21_v4_safe_prob.npy", v4_safe)

    # Save confusion matrix
    cm = np.array(mm_te_m["confusion_matrix"])
    plt.figure(figsize=(6.5, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Phishing", "Safe"], yticklabels=["Phishing", "Safe"])
    plt.title("Extended 21-Feature Multimodal CNN + BiLSTM")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()
    plt.savefig(CM_PATH, dpi=200)
    plt.close()

    results = {
        "model": "Extended 21-Feature Multimodal CNN + BiLSTM",
        "features_count": 21,
        "epochs_run": len(history.history["loss"]),
        "elapsed_sec": round(time.time() - t0, 1),
        "save_path": MODEL_PATH,
        "rf_baseline_path": RF_PATH,
        "multimodal_21_test_050": mm_te_m,
        "multimodal_21_ext_v4_050": mm_v4_m,
        "rf_21_test_050": rf_te_m,
        "rf_21_ext_v4_050": rf_v4_m,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n========== EXTENDED 21-FEATURE RESULTS ==========", flush=True)
    print(f"Multimodal-21 Test: Acc={mm_te_m['accuracy_pct']:.2f}% | PhP={mm_te_m['phishing_precision_pct']:.2f}% | PhR={mm_te_m['phishing_recall_pct']:.2f}% | PhF1={mm_te_m['phishing_f1_pct']:.2f}% | AUC={mm_te_m['roc_auc_pct']:.2f}% | CM={mm_te_m['confusion_matrix']}", flush=True)
    print(f"Multimodal-21 v4  : Acc={mm_v4_m['accuracy_pct']:.2f}% | PhP={mm_v4_m['phishing_precision_pct']:.2f}% | PhR={mm_v4_m['phishing_recall_pct']:.2f}% | PhF1={mm_v4_m['phishing_f1_pct']:.2f}% | AUC={mm_v4_m['roc_auc_pct']:.2f}% | CM={mm_v4_m['confusion_matrix']}", flush=True)
    print(f"Saved: {MODEL_PATH}, {RF_PATH}, {METRICS_PATH}, {CM_PATH}", flush=True)


if __name__ == "__main__":
    main()
