"""Read-only adapter layer wrapping MailGuard's existing ML models and feature extractor.

IMPORTANT:
  - Does NOT retrain, modify, or replace any existing ML model, weight, or preprocessing code.
  - Delegates Keras 5+1 inference to the existing `src/keras_ensemble_worker.py` inside `venv`.
  - Loads existing `models/bert_phishing_model/` and `models/roberta_phishing_model/` directly.
  - Calls existing `src/extended_features.py` for the 21 Table 3.4 features.
"""

import atexit
import json
import os
import subprocess
import sys
import threading

from django.conf import settings

# Make existing read-only src/ modules importable without modifying them
_SRC_DIR = str(settings.MAILGUARD_PROJECT_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from extended_features import (  # noqa: E402
    DOMAIN_FEATURES,
    FEATURE_COLUMNS,
    HEADER_FEATURES,
    URL_FEATURES,
    extract_extended_features,
    summarize_risk_flags,
)

MAX_LEN = 256
THRESHOLD = 0.50
SUPER_WEIGHTS = {"keras_sv": 0.60, "bert": 0.25, "roberta": 0.15}

MODEL_MODES = {
    "super_ensemble": {
        "label": "Super-Ensemble (All 7 Models)",
        "summary": "60% Keras Soft Voting + 25% BERT + 15% RoBERTa",
        "test_acc": 98.94,
        "test_f1": 98.59,
        "test_auc": 99.93,
        "ext_v4_acc": 75.85,
        "ext_v4_auc": 88.70,
    },
    "extended21": {
        "label": "Extended 21-Feature CNN+BiLSTM",
        "summary": "Email text + all 21 Table 3.4 features (8 Header + 8 URL + 5 Domain)",
        "test_acc": 97.92,
        "test_f1": 97.20,
        "test_auc": 99.83,
        "ext_v4_acc": 75.05,
        "ext_v4_auc": 82.59,
    },
    "keras_soft_voting": {
        "label": "Keras Soft Voting (5 Models)",
        "summary": "CNN + BiLSTM + GRU + BiGRU + Attention BiLSTM",
        "test_acc": 98.86,
        "test_f1": 98.48,
        "test_auc": 99.88,
        "ext_v4_acc": 77.45,
        "ext_v4_auc": 86.32,
    },
    "bert": {
        "label": "BERT (bert-base-uncased)",
        "summary": "Transformer encoder fine-tuned on email text",
        "test_acc": 98.29,
        "test_f1": 97.69,
        "test_auc": 99.86,
        "ext_v4_acc": 69.45,
        "ext_v4_auc": 90.86,
    },
    "roberta": {
        "label": "RoBERTa (roberta-base)",
        "summary": "Transformer encoder fine-tuned on email text",
        "test_acc": 98.34,
        "test_f1": 97.76,
        "test_auc": 99.85,
        "ext_v4_acc": 60.05,
        "ext_v4_auc": 91.55,
    },
}


class _KerasWorkerClient:
    """Thread-safe subprocess client for the existing `src/keras_ensemble_worker.py`."""

    def __init__(self, python_exe, script_path, cwd):
        self.python_exe = str(python_exe)
        self.script_path = str(script_path)
        self.cwd = str(cwd)
        self._lock = threading.Lock()
        self._proc = None
        self.extended21_ready = False
        atexit.register(self.close)

    def _ensure_started(self):
        if self._proc is not None and self._proc.poll() is None:
            return
        env = os.environ.copy()
        env["TF_CPP_MIN_LOG_LEVEL"] = "3"
        self._proc = subprocess.Popen(
            [self.python_exe, self.script_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
            cwd=self.cwd,
        )
        ready_line = self._proc.stdout.readline().strip()
        if not ready_line:
            err = self._proc.stderr.read()
            raise RuntimeError(f"Keras worker failed to start: {err}")
        status = json.loads(ready_line)
        if status.get("status") != "ready":
            raise RuntimeError(f"Unexpected Keras worker startup response: {status}")
        self.extended21_ready = bool(status.get("extended21_ready", False))

    def predict(self, body_text, extended_features):
        with self._lock:
            self._ensure_started()
            payload = {"text": body_text, "extended_features": extended_features}
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()
            resp_line = self._proc.stdout.readline().strip()
            if not resp_line:
                err = self._proc.stderr.read()
                raise RuntimeError(f"Keras worker exited unexpectedly: {err}")
            resp = json.loads(resp_line)
            if not resp.get("ok"):
                raise RuntimeError(f"Keras worker error: {resp.get('error')}")
            return resp

    def close(self):
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                try:
                    self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=3)
                except Exception:
                    self._proc.kill()
            self._proc = None


class MailGuardModelAdapter:
    """Lazy-loading singleton adapter serving existing MailGuard models cleanly."""

    def __init__(self):
        self._lock = threading.Lock()
        self._loaded = False
        self._device = None
        self._device_name = "Not loaded"
        self._bert_tok = None
        self._bert_model = None
        self._roberta_tok = None
        self._roberta_model = None
        self._keras_client = _KerasWorkerClient(
            settings.MAILGUARD_VENV_PYTHON,
            settings.MAILGUARD_KERAS_WORKER,
            settings.MAILGUARD_PROJECT_ROOT,
        )

    def ensure_loaded(self):
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self._device = device
            self._device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
            self._bert_tok = AutoTokenizer.from_pretrained(str(settings.MAILGUARD_BERT_DIR))
            self._bert_model = AutoModelForSequenceClassification.from_pretrained(
                str(settings.MAILGUARD_BERT_DIR)
            ).to(device).eval()
            self._roberta_tok = AutoTokenizer.from_pretrained(str(settings.MAILGUARD_ROBERTA_DIR))
            self._roberta_model = AutoModelForSequenceClassification.from_pretrained(
                str(settings.MAILGUARD_ROBERTA_DIR)
            ).to(device).eval()
            self._keras_client._ensure_started()
            self._loaded = True

    def health(self):
        return {
            "status": "ok",
            "models_loaded": self._loaded,
            "device": self._device_name if self._loaded else self._probe_device_name(),
            "extended21_ready": self._keras_client.extended21_ready if self._loaded else (
                (settings.MAILGUARD_PROJECT_ROOT / "models" / "extended21_cnn_bilstm_model.keras").exists()
            ),
            "modes": MODEL_MODES,
            "threshold": THRESHOLD,
        }

    @staticmethod
    def _probe_device_name():
        try:
            import torch
            return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        except Exception:
            return "CPU"

    def _predict_transformer(self, text, tokenizer, model):
        import torch

        enc = tokenizer(
            [str(text)], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt"
        ).to(self._device)
        with torch.no_grad():
            logits = model(**enc).logits
            # Existing BERT/RoBERTa label convention: Safe=0, Phishing=1
            return float(torch.softmax(logits.float(), dim=-1)[0, 1].item())

    def analyze(self, raw_input, mode="super_ensemble", is_eml_bytes=False):
        """Run existing feature extraction + real ML models and return structured output."""
        if mode not in MODEL_MODES:
            mode = "super_ensemble"

        self.ensure_loaded()

        features, metadata = extract_extended_features(
            raw_input, is_eml_bytes=is_eml_bytes, return_metadata=True
        )
        body_text = metadata["body_text"] or (
            raw_input.decode("utf-8", errors="replace") if is_eml_bytes else str(raw_input)
        )
        feat_vector = [float(features[c]) for c in FEATURE_COLUMNS]

        keras_res = self._keras_client.predict(body_text, feat_vector)
        keras_sv = float(keras_res["avg_phishing_prob"])
        ext21_res = keras_res.get("extended21")
        ext21_p = float(ext21_res["phishing_prob"]) if ext21_res else None

        bert_p = self._predict_transformer(body_text, self._bert_tok, self._bert_model)
        roberta_p = self._predict_transformer(body_text, self._roberta_tok, self._roberta_model)

        super_p = (
            SUPER_WEIGHTS["keras_sv"] * keras_sv
            + SUPER_WEIGHTS["bert"] * bert_p
            + SUPER_WEIGHTS["roberta"] * roberta_p
        )

        scores = {
            "super_ensemble": super_p,
            "extended21": ext21_p if ext21_p is not None else super_p,
            "keras_soft_voting": keras_sv,
            "bert": bert_p,
            "roberta": roberta_p,
        }
        final_p = scores[mode]

        breakdown = []
        for row in keras_res["models"]:
            breakdown.append({
                "model": row["name"],
                "family": "Keras (CPU)",
                "features": "Text",
                "phishing_pct": round(row["phishing_prob"] * 100, 2),
                "safe_pct": round(row["safe_prob"] * 100, 2),
                "vote": row["vote"],
            })
        if ext21_res is not None:
            breakdown.append({
                "model": "Extended 21-Feat CNN+BiLSTM",
                "family": "Keras (CPU)",
                "features": "Text + 21 (Table 3.4)",
                "phishing_pct": round(ext21_res["phishing_prob"] * 100, 2),
                "safe_pct": round(ext21_res["safe_prob"] * 100, 2),
                "vote": ext21_res["vote"],
            })
        dev_label = self._device.type.upper()
        breakdown.append({
            "model": "BERT (bert-base-uncased)",
            "family": f"PyTorch ({dev_label})",
            "features": "Text",
            "phishing_pct": round(bert_p * 100, 2),
            "safe_pct": round((1.0 - bert_p) * 100, 2),
            "vote": "PHISHING" if bert_p >= THRESHOLD else "SAFE",
        })
        breakdown.append({
            "model": "RoBERTa (roberta-base)",
            "family": f"PyTorch ({dev_label})",
            "features": "Text",
            "phishing_pct": round(roberta_p * 100, 2),
            "safe_pct": round((1.0 - roberta_p) * 100, 2),
            "vote": "PHISHING" if roberta_p >= THRESHOLD else "SAFE",
        })

        risk_flags = summarize_risk_flags(features, metadata)

        return {
            "mode": mode,
            "mode_info": MODEL_MODES[mode],
            "threshold": THRESHOLD,
            "verdict": "PHISHING" if final_p >= THRESHOLD else "SAFE",
            "phishing_pct": round(final_p * 100, 2),
            "safe_pct": round((1.0 - final_p) * 100, 2),
            "phishing_votes": sum(1 for r in breakdown if r["vote"] == "PHISHING"),
            "total_models": len(breakdown),
            "groups": {
                "super_ensemble": round(super_p * 100, 2),
                "extended21": round(ext21_p * 100, 2) if ext21_p is not None else None,
                "keras_soft_voting": round(keras_sv * 100, 2),
                "bert": round(bert_p * 100, 2),
                "roberta": round(roberta_p * 100, 2),
            },
            "breakdown": breakdown,
            "features": {
                "header": {k: features[k] for k in HEADER_FEATURES},
                "url": {k: features[k] for k in URL_FEATURES},
                "domain": {k: features[k] for k in DOMAIN_FEATURES},
            },
            "metadata": {
                "had_rfc_headers": metadata["had_rfc_headers"],
                "from_address": metadata["from_address"],
                "from_domain": metadata["from_domain"],
                "reply_to_address": metadata["reply_to_address"],
                "return_path_domain": metadata["return_path_domain"],
                "x_mailer": metadata["x_mailer"],
                "url_count": len(metadata["urls"]),
                "unique_domains": metadata["unique_domains"],
                "https_count": metadata["https_count"],
                "http_count": metadata["http_count"],
            },
            "risk_flags": risk_flags,
        }


_adapter_instance = None
_adapter_lock = threading.Lock()


def get_model_adapter():
    global _adapter_instance
    if _adapter_instance is None:
        with _adapter_lock:
            if _adapter_instance is None:
                _adapter_instance = MailGuardModelAdapter()
    return _adapter_instance
