import os
import numpy as np
import pandas as pd

from tensorflow.keras.models import load_model
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

DATA_DIR = "dataset/processed/multimodal"
MODEL_DIR = "models"
RESULT_DIR = "results"

os.makedirs(RESULT_DIR, exist_ok=True)

# Load test data
X_text_test = np.load(f"{DATA_DIR}/X_text_test.npy")
X_url_test = np.load(f"{DATA_DIR}/X_url_test.npy")
y_test = np.load(f"{DATA_DIR}/y_test.npy")

# Load trained models
text_model = load_model(
    f"{MODEL_DIR}/text_only_comparison_model.keras"
)

url_model = load_model(
    f"{MODEL_DIR}/url_only_model.keras"
)

multimodal_model = load_model(
    f"{MODEL_DIR}/multimodal_cnn_bilstm_model.keras"
)

# Generate predictions
predictions = {
    "Text-only CNN + BiLSTM":
        (text_model.predict(X_text_test).ravel() >= 0.5).astype(int),

    "URL-only Dense Network":
        (url_model.predict(X_url_test).ravel() >= 0.5).astype(int),

    "Multimodal CNN + BiLSTM":
        (multimodal_model.predict(
            [X_text_test, X_url_test]
        ).ravel() >= 0.5).astype(int)
}

results = []

for name, y_pred in predictions.items():

    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Phishing Email", "Safe Email"],
            digits=4,
            zero_division=0
        )
    )

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    print("Confusion Matrix:")
    print(cm)

    accuracy = accuracy_score(y_test, y_pred)

    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Phishing Email", "Safe Email"],
        output_dict=True,
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy (%)": round(accuracy * 100, 2),
        "Phishing Precision (%)": round(
            report["Phishing Email"]["precision"] * 100, 2
        ),
        "Phishing Recall (%)": round(
            report["Phishing Email"]["recall"] * 100, 2
        ),
        "Phishing F1 (%)": round(
            report["Phishing Email"]["f1-score"] * 100, 2
        )
    })

# Final comparison
results_df = pd.DataFrame(results)

print("\nFINAL PHISHING DETECTION COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(
    f"{RESULT_DIR}/corrected_modality_comparison.csv",
    index=False
)

print("\nCorrected results saved successfully!")