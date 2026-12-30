import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Embedding, Conv1D, Bidirectional, LSTM,
    GlobalMaxPooling1D, Dense, Dropout, Concatenate
)
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)

# =====================================
# CONFIGURATION
# =====================================

MAX_WORDS = 30000
MAX_LEN = 256
EMBEDDING_DIM = 128
EPOCHS = 10
BATCH_SIZE = 32

DATA_DIR = "dataset/processed/multimodal"
MODEL_DIR = "models"
RESULT_DIR = "results"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# =====================================
# LOAD DATA
# =====================================

print("Loading multimodal dataset...")

X_text_train = np.load(f"{DATA_DIR}/X_text_train.npy")
X_text_test = np.load(f"{DATA_DIR}/X_text_test.npy")

X_url_train = np.load(f"{DATA_DIR}/X_url_train.npy")
X_url_test = np.load(f"{DATA_DIR}/X_url_test.npy")

y_train = np.load(f"{DATA_DIR}/y_train.npy")
y_test = np.load(f"{DATA_DIR}/y_test.npy")

print("Text Training:", X_text_train.shape)
print("URL Training:", X_url_train.shape)

# =====================================
# TEXT INPUT BRANCH
# =====================================

text_input = Input(shape=(MAX_LEN,), name="text_input")

embedding = Embedding(
    input_dim=MAX_WORDS,
    output_dim=EMBEDDING_DIM,
    mask_zero=True
)(text_input)

cnn = Conv1D(
    filters=128,
    kernel_size=5,
    activation="relu",
    padding="same"
)(embedding)

bilstm = Bidirectional(
    LSTM(64, return_sequences=True)
)(cnn)

text_features = GlobalMaxPooling1D()(bilstm)

# =====================================
# URL INPUT BRANCH
# =====================================

url_input = Input(shape=(14,), name="url_input")

url_dense = Dense(64, activation="relu")(url_input)
url_dense = Dropout(0.3)(url_dense)

url_features = Dense(32, activation="relu")(url_dense)

# =====================================
# FEATURE FUSION
# =====================================

combined = Concatenate()([text_features, url_features])

fusion = Dense(64, activation="relu")(combined)
fusion = Dropout(0.4)(fusion)

output = Dense(1, activation="sigmoid", name="output")(fusion)

# =====================================
# BUILD MODEL
# =====================================

model = Model(
    inputs=[text_input, url_input],
    outputs=output
)

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nMODEL ARCHITECTURE")
model.summary()

# =====================================
# TRAIN MODEL
# =====================================

print("\nTraining Multimodal CNN + BiLSTM Model...")

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

history = model.fit(
    [X_text_train, X_url_train],
    y_train,
    validation_split=0.1,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stop],
    verbose=1
)

# =====================================
# EVALUATE MODEL
# =====================================

print("\nEvaluating model on test data...")

y_prob = model.predict(
    [X_text_test, X_url_test]
).ravel()

y_pred = (y_prob >= 0.5).astype(int)

accuracy = accuracy_score(y_test, y_pred)

print("\n====================================")
print("MULTIMODAL MODEL RESULTS")
print("====================================")

print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Phishing Email", "Safe Email"]
    )
)

# =====================================
# CONFUSION MATRIX
# =====================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Phishing", "Safe"],
    yticklabels=["Phishing", "Safe"]
)

plt.title("Multimodal CNN + BiLSTM Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()

plt.savefig(
    f"{RESULT_DIR}/multimodal_confusion_matrix.png",
    dpi=300
)

plt.close()

# =====================================
# ACCURACY GRAPH
# =====================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Multimodal Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    f"{RESULT_DIR}/multimodal_accuracy.png",
    dpi=300
)

plt.close()

# =====================================
# SAVE MODEL
# =====================================

model.save(
    f"{MODEL_DIR}/multimodal_cnn_bilstm_model.keras"
)

print("\nModel saved successfully!")

print("Model:", f"{MODEL_DIR}/multimodal_cnn_bilstm_model.keras")

print("\nResults saved in:", RESULT_DIR)

print("\nTraining and evaluation completed!")