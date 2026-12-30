import os
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (
    Input, Embedding, Conv1D, Bidirectional,
    LSTM, GlobalMaxPooling1D, Dense, Dropout
)
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# =====================================
# CONFIGURATION
# =====================================

DATA_DIR = "dataset/processed/multimodal"
MODEL_DIR = "models"
RESULT_DIR = "results"

MAX_WORDS = 30000
MAX_LEN = 256
EMBEDDING_DIM = 128
EPOCHS = 10
BATCH_SIZE = 32

os.makedirs(RESULT_DIR, exist_ok=True)

# =====================================
# LOAD DATA
# =====================================

print("Loading datasets...")

X_text_train = np.load(f"{DATA_DIR}/X_text_train.npy")
X_text_test = np.load(f"{DATA_DIR}/X_text_test.npy")

X_url_train = np.load(f"{DATA_DIR}/X_url_train.npy")
X_url_test = np.load(f"{DATA_DIR}/X_url_test.npy")

y_train = np.load(f"{DATA_DIR}/y_train.npy")
y_test = np.load(f"{DATA_DIR}/y_test.npy")

# =====================================
# COMMON CALLBACK
# =====================================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

# =====================================
# 1. TEXT-ONLY MODEL
# =====================================

print("\n==============================")
print("TRAINING TEXT-ONLY MODEL")
print("==============================")

text_input = Input(shape=(MAX_LEN,), name="text_input")

x = Embedding(
    input_dim=MAX_WORDS,
    output_dim=EMBEDDING_DIM,
    mask_zero=True
)(text_input)

x = Conv1D(
    filters=128,
    kernel_size=5,
    activation="relu",
    padding="same"
)(x)

x = Bidirectional(
    LSTM(64, return_sequences=True)
)(x)

x = GlobalMaxPooling1D()(x)
x = Dense(64, activation="relu")(x)
x = Dropout(0.4)(x)

text_output = Dense(1, activation="sigmoid")(x)

text_model = Model(text_input, text_output)

text_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

text_model.fit(
    X_text_train,
    y_train,
    validation_split=0.1,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stop],
    verbose=1
)

text_prob = text_model.predict(X_text_test).ravel()
text_pred = (text_prob >= 0.5).astype(int)

# =====================================
# 2. URL-ONLY MODEL
# =====================================

print("\n==============================")
print("TRAINING URL-ONLY MODEL")
print("==============================")

url_input = Input(shape=(14,), name="url_input")

x = Dense(64, activation="relu")(url_input)
x = Dropout(0.3)(x)
x = Dense(32, activation="relu")(x)
x = Dropout(0.2)(x)

url_output = Dense(1, activation="sigmoid")(x)

url_model = Model(url_input, url_output)

url_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

url_model.fit(
    X_url_train,
    y_train,
    validation_split=0.1,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stop],
    verbose=1
)

url_prob = url_model.predict(X_url_test).ravel()
url_pred = (url_prob >= 0.5).astype(int)

# =====================================
# 3. MULTIMODAL MODEL
# =====================================

print("\n==============================")
print("LOADING MULTIMODAL MODEL")
print("==============================")

multimodal_model = load_model(
    f"{MODEL_DIR}/multimodal_cnn_bilstm_model.keras"
)

multimodal_prob = multimodal_model.predict(
    [X_text_test, X_url_test]
).ravel()

multimodal_pred = (
    multimodal_prob >= 0.5
).astype(int)

# =====================================
# EVALUATION FUNCTION
# =====================================

def evaluate_model(name, y_true, y_pred):

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    print(f"\n{name}")
    print("-" * 40)

    print(f"Accuracy : {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall   : {recall * 100:.2f}%")
    print(f"F1-score : {f1 * 100:.2f}%")

    return {
        "Model": name,
        "Accuracy (%)": round(accuracy * 100, 2),
        "Precision (%)": round(precision * 100, 2),
        "Recall (%)": round(recall * 100, 2),
        "F1-score (%)": round(f1 * 100, 2)
    }

# =====================================
# COMPARE ALL MODELS
# =====================================

print("\n====================================")
print("MODALITY COMPARISON RESULTS")
print("====================================")

results = []

results.append(
    evaluate_model("Text-only CNN + BiLSTM", y_test, text_pred)
)

results.append(
    evaluate_model("URL-only Dense Network", y_test, url_pred)
)

results.append(
    evaluate_model("Multimodal CNN + BiLSTM", y_test, multimodal_pred)
)

results_df = pd.DataFrame(results)

print("\nFINAL COMPARISON TABLE")
print(results_df.to_string(index=False))

# =====================================
# SAVE RESULTS
# =====================================

results_df.to_csv(
    f"{RESULT_DIR}/modality_comparison.csv",
    index=False
)

text_model.save(f"{MODEL_DIR}/text_only_comparison_model.keras")
url_model.save(f"{MODEL_DIR}/url_only_model.keras")

print("\nComparison saved:")
print(f"{RESULT_DIR}/modality_comparison.csv")

print("\nAll experiments completed successfully!")