import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import os

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    GRU,
    Bidirectional,
    Dense,
    Dropout
)
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

np.random.seed(42)
tf.random.set_seed(42)

# Load dataset
X_train = np.load("dataset/processed/X_train.npy")
X_test = np.load("dataset/processed/X_test.npy")
y_train = np.load("dataset/processed/y_train.npy")
y_test = np.load("dataset/processed/y_test.npy")

MAX_WORDS = 30000
MAX_LEN = 256

# Build BiGRU model
model = Sequential([
    Embedding(MAX_WORDS, 128, input_length=MAX_LEN),
    Bidirectional(GRU(64)),
    Dropout(0.5),
    Dense(32, activation="relu"),
    Dropout(0.3),
    Dense(1, activation="sigmoid")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Early stopping
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

# Train model
history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)

# Evaluate model
y_prob = model.predict(X_test)
y_pred = (y_prob >= 0.5).astype(int).ravel()

accuracy = accuracy_score(y_test, y_pred)

print("\n========== BiGRU RESULTS ==========")
print("Test Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Phishing Email", "Safe Email"]
))

# Save model
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

model.save("models/bigru_phishing_model.keras")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Phishing", "Safe"]
)

display.plot()
plt.title("BiGRU Confusion Matrix")
plt.savefig("results/bigru_confusion_matrix.png")
plt.show()

# Accuracy graph
plt.figure(figsize=(8, 5))

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("BiGRU Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.savefig("results/bigru_accuracy.png")
plt.show()

print("\nBiGRU Training Completed!")