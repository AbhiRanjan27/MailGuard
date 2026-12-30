import numpy as np
import tensorflow as tf
import os

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    Conv1D,
    GlobalMaxPooling1D,
    Bidirectional,
    LSTM,
    GRU,
    Dense,
    Dropout
)

from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Load dataset
X_train = np.load("dataset/processed/X_train.npy")
X_test = np.load("dataset/processed/X_test.npy")
y_train = np.load("dataset/processed/y_train.npy")
y_test = np.load("dataset/processed/y_test.npy")

MAX_WORDS = 30000
MAX_LEN = 256

N_FOLDS = 3
EPOCHS = 5
BATCH_SIZE = 32

# Build CNN
def build_cnn():
    model = Sequential([
        Embedding(MAX_WORDS, 128, input_length=MAX_LEN),
        Conv1D(128, 5, activation="relu"),
        GlobalMaxPooling1D(),
        Dense(64, activation="relu"),
        Dropout(0.5),
        Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


# Build BiLSTM
def build_bilstm():
    model = Sequential([
        Embedding(MAX_WORDS, 128, input_length=MAX_LEN),
        Bidirectional(LSTM(64)),
        Dropout(0.5),
        Dense(32, activation="relu"),
        Dropout(0.3),
        Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


# Build GRU
def build_gru():
    model = Sequential([
        Embedding(MAX_WORDS, 128, input_length=MAX_LEN),
        GRU(64),
        Dropout(0.5),
        Dense(32, activation="relu"),
        Dropout(0.3),
        Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


model_builders = [
    ("CNN", build_cnn),
    ("BiLSTM", build_bilstm),
    ("GRU", build_gru)
]

# Create OOF and test prediction arrays
oof_predictions = np.zeros(
    (len(X_train), len(model_builders))
)

test_predictions = np.zeros(
    (len(X_test), len(model_builders))
)

# Stratified K-Fold
skf = StratifiedKFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=42
)

# Generate OOF predictions
for model_index, (model_name, builder) in enumerate(model_builders):

    print(f"\n========== Training {model_name} ==========")

    fold_test_predictions = []

    for fold, (train_idx, valid_idx) in enumerate(
        skf.split(X_train, y_train), start=1
    ):

        print(f"\n{model_name} - Fold {fold}/{N_FOLDS}")

        tf.keras.backend.clear_session()
        tf.random.set_seed(42 + fold)

        model = builder()

        model.fit(
            X_train[train_idx],
            y_train[train_idx],
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            verbose=1
        )

        # Predict held-out fold
        oof_predictions[valid_idx, model_index] = (
            model.predict(X_train[valid_idx], verbose=0).ravel()
        )

        # Predict test data
        fold_test_predictions.append(
            model.predict(X_test, verbose=0).ravel()
        )

        del model

    # Average predictions from all folds
    test_predictions[:, model_index] = np.mean(
        fold_test_predictions,
        axis=0
    )

    print(f"{model_name} completed!")

# Save prediction features
os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

np.save("results/stacking_oof_predictions.npy", oof_predictions)
np.save("results/stacking_test_predictions.npy", test_predictions)

# Train Meta-Learner
print("\n========== TRAINING META-LEARNER ==========")

meta_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

meta_model.fit(oof_predictions, y_train)

# Final predictions
final_probabilities = meta_model.predict_proba(
    test_predictions
)[:, 1]

final_predictions = (
    final_probabilities >= 0.5
).astype(int)

# Evaluation
accuracy = accuracy_score(y_test, final_predictions)

print("\n========== STACKING ENSEMBLE RESULTS ==========")

print("Test Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")

print(classification_report(
    y_test,
    final_predictions,
    target_names=["Phishing Email", "Safe Email"]
))

# Save meta-model and predictions
import joblib

joblib.dump(
    meta_model,
    "models/stacking_meta_model.pkl"
)

np.save(
    "results/stacking_final_predictions.npy",
    final_predictions
)

# Confusion Matrix
cm = confusion_matrix(y_test, final_predictions)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Phishing", "Safe"]
)

display.plot()

plt.title("Stacking Ensemble Confusion Matrix")

plt.savefig(
    "results/stacking_confusion_matrix.png"
)

plt.show()

print("\nStacking Ensemble Completed!")