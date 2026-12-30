"""Persistent JSON-lines worker serving:
  1. The 5-model Keras Soft Voting Ensemble (CNN, BiLSTM, GRU, BiGRU, Attention BiLSTM)
  2. The Extended 21-Feature Multimodal CNN + BiLSTM (Table 3.4 features)

Launched by app.py (running in bert_env with PyTorch/CUDA) using venv\\Scripts\\python.exe
so TensorFlow 2.10 (numpy 1.23.5) and PyTorch CUDA (numpy 2.2.6) never conflict.
"""

import json
import os
import re
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

# Reserve stdout strictly for JSON protocol lines; route TF logs to stderr.
_protocol_out = sys.stdout
sys.stdout = sys.stderr

import joblib
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Dense, Layer
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKENIZER_PATH = os.path.join(BASE_DIR, "dataset", "processed", "tokenizer.json")
EXT21_MODEL_PATH = os.path.join(BASE_DIR, "models", "extended21_cnn_bilstm_model.keras")
EXT21_SCALER_PATH = os.path.join(BASE_DIR, "dataset", "processed", "extended21", "extended_scaler.pkl")

MAX_LEN = 256
THRESHOLD = 0.50

ENSEMBLE_MODELS = [
    ("CNN", os.path.join(BASE_DIR, "models", "cnn_phishing_model.keras"), False),
    ("BiLSTM", os.path.join(BASE_DIR, "models", "bilstm_phishing_model.keras"), False),
    ("GRU", os.path.join(BASE_DIR, "models", "gru_phishing_model.keras"), False),
    ("BiGRU", os.path.join(BASE_DIR, "models", "bigru_phishing_model.keras"), False),
    ("Attention BiLSTM", os.path.join(BASE_DIR, "models", "attention_bilstm_model.keras"), True),
]


class Attention(Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.score_layer = Dense(1, activation="tanh")

    def call(self, inputs, mask=None):
        scores = tf.squeeze(self.score_layer(inputs), axis=-1)
        if mask is not None:
            mask = tf.cast(mask, tf.bool)
            scores = tf.where(mask, scores, tf.cast(-1e9, scores.dtype))
        weights = tf.expand_dims(tf.nn.softmax(scores, axis=1), axis=-1)
        return tf.reduce_sum(inputs * weights, axis=1)

    def compute_mask(self, inputs, mask=None):
        return None

    def get_config(self):
        return super().get_config()


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " URLTOKEN ", text)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b", " EMAILTOKEN ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def send(payload):
    _protocol_out.write(json.dumps(payload) + "\n")
    _protocol_out.flush()


def main():
    loaded = []
    for name, path, needs_attn in ENSEMBLE_MODELS:
        co = {"Attention": Attention} if needs_attn else None
        model = load_model(path, custom_objects=co, compile=False)
        loaded.append((name, model))

    ext21_model = None
    ext21_scaler = None
    if os.path.exists(EXT21_MODEL_PATH) and os.path.exists(EXT21_SCALER_PATH):
        ext21_model = load_model(EXT21_MODEL_PATH, compile=False)
        ext21_scaler = joblib.load(EXT21_SCALER_PATH)

    with open(TOKENIZER_PATH, "r", encoding="utf-8") as f:
        tokenizer = tokenizer_from_json(f.read())

    # Warm up graph once
    dummy_text = tf.zeros((1, MAX_LEN), dtype=tf.int32)
    for _, model in loaded:
        model(dummy_text, training=False)
    if ext21_model is not None:
        dummy_feat = tf.zeros((1, 21), dtype=tf.float32)
        ext21_model([dummy_text, dummy_feat], training=False)

    send({
        "status": "ready",
        "models": [n for n, _ in loaded],
        "extended21_ready": ext21_model is not None,
    })

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get("cmd") == "quit":
                break
            text = req.get("text", "")
            processed = clean_text(text)
            seq = tokenizer.texts_to_sequences([processed])
            padded = pad_sequences(seq, maxlen=MAX_LEN, padding="post", truncating="post")
            tensor = tf.constant(padded, dtype=tf.int32)

            safe_probs = []
            breakdown = []
            for name, model in loaded:
                safe_p = float(model(tensor, training=False).numpy()[0][0])
                phish_p = 1.0 - safe_p
                safe_probs.append(safe_p)
                breakdown.append({
                    "name": name,
                    "phishing_prob": phish_p,
                    "safe_prob": safe_p,
                    "vote": "PHISHING" if phish_p >= THRESHOLD else "SAFE",
                })

            ext21_result = None
            raw_feats = req.get("extended_features")
            if ext21_model is not None and raw_feats is not None and len(raw_feats) == 21:
                arr = np.asarray([raw_feats], dtype=np.float32)
                scaled = np.clip(ext21_scaler.transform(arr), -10.0, 10.0).astype(np.float32)
                ext_safe = float(ext21_model([tensor, tf.constant(scaled)], training=False).numpy()[0][0])
                ext_phish = 1.0 - ext_safe
                ext21_result = {
                    "phishing_prob": ext_phish,
                    "safe_prob": ext_safe,
                    "vote": "PHISHING" if ext_phish >= THRESHOLD else "SAFE",
                }

            avg_safe = float(np.mean(safe_probs))
            send({
                "ok": True,
                "avg_phishing_prob": 1.0 - avg_safe,
                "avg_safe_prob": avg_safe,
                "models": breakdown,
                "extended21": ext21_result,
            })
        except Exception as exc:
            send({"ok": False, "error": str(exc)})


if __name__ == "__main__":
    main()
