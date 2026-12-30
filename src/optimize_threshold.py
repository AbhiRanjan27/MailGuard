import os
import json
import numpy as np
import pandas as pd

from tensorflow.keras.models import load_model
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# =====================================
# CONFIGURATION
# =====================================

DATA_DIR = "dataset/processed/multimodal"
MODEL_PATH = "models/multimodal_cnn_bilstm_model.keras"
RESULT_DIR = "results"
MODEL_DIR = "models"

os.makedirs(RESULT_DIR, exist_ok=True)

# =====================================
# LOAD DATA
# =====================================

print("Loading data...")

X_text_train = np.load(f"{DATA_DIR}/X_text_train.npy")
X_url_train = np.load(f"{DATA_DIR}/X_url_train.npy")

X_text_test = np.load(f"{DATA_DIR}/X_text_test.npy")
X_url_test = np.load(f"{DATA_DIR}/X_url_test.npy")

y_train = np.load(f"{DATA_DIR}/y_train.npy")
y_test = np.load(f"{DATA_DIR}/y_test.npy")

# Keras validation_split=0.1 uses the last 10%
# of the training arrays as validation data.

split_index = int(len(y_train) * 0.9)

X_text_val = X_text_train[split_index:]
X_url_val = X_url_train[split_index:]
y_val = y_train[split_index:]

print("Validation samples:", len(y_val))
print("Test samples:", len(y_test))

# =====================================
# LOAD MODEL
# =====================================

print("\nLoading multimodal model...")

model = load_model(MODEL_PATH)

# =====================================
# VALIDATION PREDICTIONS
# =====================================

print("\nPredicting validation data...")

val_safe_probability = model.predict(
    [X_text_val, X_url_val],
    verbose=0
).ravel()

val_phishing_probability = 1 - val_safe_probability

# =====================================
# THRESHOLD COMPARISON
# =====================================

thresholds = np.arange(0.30, 0.71, 0.05)

results = []

print("\nVALIDATION THRESHOLD RESULTS")
print("=" * 65)

for threshold in thresholds:

    y_pred = (
        val_phishing_probability >= threshold
    ).astype(int)

    # Convert to original label convention:
    # 0 = Phishing, 1 = Safe
    y_pred_labels = 1 - y_pred

    phishing_precision = precision_score(
        y_val,
        y_pred_labels,
        pos_label=0,
        zero_division=0
    )

    phishing_recall = recall_score(
        y_val,
        y_pred_labels,
        pos_label=0,
        zero_division=0
    )

    phishing_f1 = f1_score(
        y_val,
        y_pred_labels,
        pos_label=0,
        zero_division=0
    )

    accuracy = accuracy_score(y_val, y_pred_labels)

    results.append({
        "Threshold": round(float(threshold), 2),
        "Accuracy (%)": round(accuracy * 100, 2),
        "Phishing Precision (%)": round(
            phishing_precision * 100, 2
        ),
        "Phishing Recall (%)": round(
            phishing_recall * 100, 2
        ),
        "Phishing F1 (%)": round(
            phishing_f1 * 100, 2
        )
    })

results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))

# =====================================
# SELECT BEST THRESHOLD
# =====================================

best_index = results_df["Phishing F1 (%)"].idxmax()

best_threshold = float(
    results_df.loc[best_index, "Threshold"]
)

print("\nBest threshold based on validation phishing F1:")
print(best_threshold)

# =====================================
# TEST EVALUATION
# =====================================

print("\nEvaluating selected threshold on test data...")

test_safe_probability = model.predict(
    [X_text_test, X_url_test],
    verbose=0
).ravel()

test_phishing_probability = 1 - test_safe_probability

test_pred = (
    test_phishing_probability >= best_threshold
).astype(int)

# Convert back to original labels
test_pred_labels = 1 - test_pred

print("\nFINAL TEST RESULTS")
print("=" * 55)

print(
    classification_report(
        y_test,
        test_pred_labels,
        labels=[0, 1],
        target_names=["Phishing Email", "Safe Email"],
        digits=4,
        zero_division=0
    )
)

cm = confusion_matrix(
    y_test,
    test_pred_labels,
    labels=[0, 1]
)

print("Confusion Matrix:")
print(cm)

print(
    f"\nTest Accuracy: "
    f"{accuracy_score(y_test, test_pred_labels) * 100:.2f}%"
)

print(
    f"Phishing Precision: "
    f"{precision_score(y_test, test_pred_labels, pos_label=0, zero_division=0) * 100:.2f}%"
)

print(
    f"Phishing Recall: "
    f"{recall_score(y_test, test_pred_labels, pos_label=0, zero_division=0) * 100:.2f}%"
)

print(
    f"Phishing F1: "
    f"{f1_score(y_test, test_pred_labels, pos_label=0, zero_division=0) * 100:.2f}%"
)

# =====================================
# SAVE RESULTS
# =====================================

results_df.to_csv(
    f"{RESULT_DIR}/threshold_comparison.csv",
    index=False
)

with open(
    f"{MODEL_DIR}/optimal_threshold.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        {"phishing_probability_threshold": best_threshold},
        file,
        indent=4
    )

np.save(
    f"{RESULT_DIR}/threshold_test_predictions.npy",
    test_pred_labels
)

print("\nThreshold comparison saved.")
print("Selected threshold saved.")
print("\nProcess completed successfully!")