import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import os

from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Layer, Dense

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# Custom Attention Layer
class Attention(Layer):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.score_layer = Dense(1, activation="tanh")

    def call(self, inputs, mask=None):

        scores = self.score_layer(inputs)
        scores = tf.squeeze(scores, axis=-1)

        if mask is not None:
            mask = tf.cast(mask, tf.bool)
            scores = tf.where(
                mask,
                scores,
                tf.cast(-1e9, scores.dtype)
            )

        weights = tf.nn.softmax(scores, axis=1)
        weights = tf.expand_dims(weights, axis=-1)

        context = tf.reduce_sum(
            inputs * weights,
            axis=1
        )

        return context

    def get_config(self):
        return super().get_config()


# Load test dataset
X_test = np.load("dataset/processed/X_test.npy")
y_test = np.load("dataset/processed/y_test.npy")


# Load all trained models
print("Loading trained models...")

cnn = load_model(
    "models/cnn_phishing_model.keras",
    compile=False
)

bilstm = load_model(
    "models/bilstm_phishing_model.keras",
    compile=False
)

gru = load_model(
    "models/gru_phishing_model.keras",
    compile=False
)

bigru = load_model(
    "models/bigru_phishing_model.keras",
    compile=False
)

attention = load_model(
    "models/attention_bilstm_model.keras",
    custom_objects={"Attention": Attention},
    compile=False
)

print("All models loaded successfully!")


# Generate probability predictions
print("\nGenerating predictions...")

cnn_prob = cnn.predict(X_test, verbose=0).ravel()
bilstm_prob = bilstm.predict(X_test, verbose=0).ravel()
gru_prob = gru.predict(X_test, verbose=0).ravel()
bigru_prob = bigru.predict(X_test, verbose=0).ravel()
attention_prob = attention.predict(X_test, verbose=0).ravel()


# Soft Voting
ensemble_prob = np.mean(
    [
        cnn_prob,
        bilstm_prob,
        gru_prob,
        bigru_prob,
        attention_prob
    ],
    axis=0
)

ensemble_pred = (ensemble_prob >= 0.5).astype(int)


# Evaluate Ensemble
accuracy = accuracy_score(y_test, ensemble_pred)

print("\n========== SOFT VOTING ENSEMBLE RESULTS ==========")

print("Test Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")

print(classification_report(
    y_test,
    ensemble_pred,
    target_names=["Phishing Email", "Safe Email"]
))


# Save results
os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

np.save(
    "results/ensemble_probabilities.npy",
    ensemble_prob
)

np.save(
    "results/ensemble_predictions.npy",
    ensemble_pred
)


# Confusion Matrix
cm = confusion_matrix(y_test, ensemble_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Phishing", "Safe"]
)

display.plot()

plt.title("Soft Voting Ensemble Confusion Matrix")

plt.savefig(
    "results/ensemble_confusion_matrix.png"
)

plt.show()


print("\nSoft Voting Ensemble Completed!")