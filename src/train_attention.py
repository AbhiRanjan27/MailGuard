import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import os

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    LSTM,
    Bidirectional,
    Dense,
    Dropout,
    Layer
)
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)


# Custom Attention Layer
class Attention(Layer):

    def __init__(self, **kwargs):
        super(Attention, self).__init__(**kwargs)
        self.score_layer = Dense(1, activation="tanh")

    def call(self, inputs, mask=None):

        scores = self.score_layer(inputs)
        scores = tf.squeeze(scores, axis=-1)

        # Ignore padding tokens
        if mask is not None:
            mask = tf.cast(mask, tf.bool)
            scores = tf.where(
                mask,
                scores,
                tf.cast(-1e9, scores.dtype)
            )

        attention_weights = tf.nn.softmax(
            scores,
            axis=1
        )

        attention_weights = tf.expand_dims(
            attention_weights,
            axis=-1
        )

        context_vector = tf.reduce_sum(
            inputs * attention_weights,
            axis=1
        )

        return context_vector

    def compute_mask(self, inputs, mask=None):
        return None


# Load dataset
X_train = np.load("dataset/processed/X_train.npy")
X_test = np.load("dataset/processed/X_test.npy")
y_train = np.load("dataset/processed/y_train.npy")
y_test = np.load("dataset/processed/y_test.npy")

MAX_WORDS = 30000
MAX_LEN = 256


# Build Attention-Based BiLSTM
model = Sequential([
    Embedding(
        MAX_WORDS,
        128,
        input_length=MAX_LEN,
        mask_zero=True
    ),

    Bidirectional(
        LSTM(64, return_sequences=True)
    ),

    Attention(),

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


# Early Stopping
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

print("\n========== ATTENTION BiLSTM RESULTS ==========")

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

model.save("models/attention_bilstm_model.keras")


# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Phishing", "Safe"]
)

display.plot()

plt.title("Attention BiLSTM Confusion Matrix")

plt.savefig(
    "results/attention_bilstm_confusion_matrix.png"
)

plt.show()


# Training Accuracy Graph
plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Attention BiLSTM Training Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()

plt.savefig(
    "results/attention_bilstm_accuracy.png"
)

plt.show()

print("\nAttention BiLSTM Training Completed!")