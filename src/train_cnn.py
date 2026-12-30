import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import os

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    Conv1D,
    GlobalMaxPooling1D,
    Dense,
    Dropout
)

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Load processed data
X_train = np.load("dataset/processed/X_train.npy")
X_test = np.load("dataset/processed/X_test.npy")

y_train = np.load("dataset/processed/y_train.npy")
y_test = np.load("dataset/processed/y_test.npy")

# Model parameters
MAX_WORDS = 30000
MAX_LEN = 256

# CNN Architecture
model = Sequential([
    Embedding(MAX_WORDS, 128, input_length=MAX_LEN),

    Conv1D(128, 5, activation="relu"),

    GlobalMaxPooling1D(),

    Dense(64, activation="relu"),

    Dropout(0.5),

    Dense(1, activation="sigmoid")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Display architecture
model.summary()

# Train model
history = model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.1,
    verbose=1
)

# Predictions
y_prob = model.predict(X_test)

y_pred = (y_prob >= 0.5).astype(int).ravel()

# Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("\n========== CNN RESULTS ==========")

print("Test Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Phishing Email", "Safe Email"]
    )
)

# Create results directory
os.makedirs("results", exist_ok=True)

# Save model
model.save("models/cnn_phishing_model.keras")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Phishing", "Safe"]
)

display.plot()

plt.title("CNN Confusion Matrix")
plt.savefig("results/cnn_confusion_matrix.png")
plt.show()

# Accuracy graph
plt.figure(figsize=(8, 5))

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("CNN Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()
plt.savefig("results/cnn_accuracy.png")
plt.show()

print("\nCNN Training Completed!")