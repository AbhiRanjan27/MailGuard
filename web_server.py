"""Lightweight Starlette + Uvicorn server for the HTML/CSS/JS Phishing Detector frontend.

Uses packages already installed in `bert_env` (starlette, uvicorn, python-multipart, torch, transformers)
and delegates Keras inference to `src/keras_ensemble_worker.py` inside `venv` so there are zero
dependency conflicts.

Run:
    .\\bert_env\\Scripts\\python.exe web_server.py
"""

import atexit
import json
import os
import subprocess
import sys
import threading
from contextlib import asynccontextmanager

import torch
import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
VENV_PYTHON = os.path.join(BASE_DIR, "venv", "Scripts", "python.exe")
KERAS_WORKER_SCRIPT = os.path.join(BASE_DIR, "src", "keras_ensemble_worker.py")
BERT_DIR = os.path.join(BASE_DIR, "models", "bert_phishing_model")
ROBERTA_DIR = os.path.join(BASE_DIR, "models", "roberta_phishing_model")

sys.path.insert(0, os.path.join(BASE_DIR, "src"))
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


class KerasEnsembleClient:
    def __init__(self, python_exe, script_path):
        self.python_exe = python_exe
        self.script_path = script_path
        self._lock = threading.Lock()
        self._proc = None
        self.extended21_ready = False
        self._start()
        atexit.register(self.close)

    def _start(self):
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
            cwd=BASE_DIR,
        )
        ready_line = self._proc.stdout.readline().strip()
        if not ready_line:
            err = self._proc.stderr.read()
            raise RuntimeError(f"Keras worker failed to start:\n{err}")
        status = json.loads(ready_line)
        if status.get("status") != "ready":
            raise RuntimeError(f"Unexpected Keras worker response: {status}")
        self.extended21_ready = bool(status.get("extended21_ready", False))

    def predict(self, body_text, extended_features):
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._start()
            payload = {"text": body_text, "extended_features": extended_features}
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()
            resp_line = self._proc.stdout.readline().strip()
            if not resp_line:
                err = self._proc.stderr.read()
                raise RuntimeError(f"Keras worker exited unexpectedly:\n{err}")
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


STATE = {}


def _predict_transformer(text, tokenizer, model, device):
    enc = tokenizer(
        [str(text)], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        logits = model(**enc).logits
        return float(torch.softmax(logits.float(), dim=-1)[0, 1].item())


def _run_analysis(raw_input, mode, is_eml_bytes=False):
    if mode not in MODEL_MODES:
        mode = "super_ensemble"

    features, metadata = extract_extended_features(
        raw_input, is_eml_bytes=is_eml_bytes, return_metadata=True
    )
    body_text = metadata["body_text"] or (
        raw_input.decode("utf-8", errors="replace") if is_eml_bytes else str(raw_input)
    )
    feat_vector = [float(features[c]) for c in FEATURE_COLUMNS]

    device = STATE["device"]
    keras_res = STATE["keras_client"].predict(body_text, feat_vector)
    keras_sv = float(keras_res["avg_phishing_prob"])
    ext21_res = keras_res.get("extended21")
    ext21_p = float(ext21_res["phishing_prob"]) if ext21_res else None

    bert_p = _predict_transformer(body_text, STATE["bert_tok"], STATE["bert_model"], device)
    roberta_p = _predict_transformer(body_text, STATE["roberta_tok"], STATE["roberta_model"], device)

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
    breakdown.append({
        "model": "BERT (bert-base-uncased)",
        "family": f"PyTorch ({device.type.upper()})",
        "features": "Text",
        "phishing_pct": round(bert_p * 100, 2),
        "safe_pct": round((1.0 - bert_p) * 100, 2),
        "vote": "PHISHING" if bert_p >= THRESHOLD else "SAFE",
    })
    breakdown.append({
        "model": "RoBERTa (roberta-base)",
        "family": f"PyTorch ({device.type.upper()})",
        "features": "Text",
        "phishing_pct": round(roberta_p * 100, 2),
        "safe_pct": round((1.0 - roberta_p) * 100, 2),
        "vote": "PHISHING" if roberta_p >= THRESHOLD else "SAFE",
    })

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
        "risk_flags": summarize_risk_flags(features, metadata),
    }


async def api_health(request):
    device = STATE.get("device")
    return JSONResponse({
        "status": "ok",
        "device": torch.cuda.get_device_name(0) if device and device.type == "cuda" else "CPU",
        "extended21_ready": bool(STATE.get("keras_client") and STATE["keras_client"].extended21_ready),
        "modes": MODEL_MODES,
        "threshold": THRESHOLD,
    })


async def api_analyze(request):
    try:
        ctype = request.headers.get("content-type", "")
        if "multipart/form-data" in ctype:
            form = await request.form()
            mode = str(form.get("mode", "super_ensemble"))
            upload = form.get("file")
            if upload is None:
                return JSONResponse({"error": "No .eml file uploaded."}, status_code=400)
            raw_bytes = await upload.read()
            if not raw_bytes.strip():
                return JSONResponse({"error": "Uploaded file is empty."}, status_code=400)
            result = _run_analysis(raw_bytes, mode, is_eml_bytes=True)
            result["filename"] = getattr(upload, "filename", "uploaded.eml")
            return JSONResponse(result)

        body = await request.json()
        text = str(body.get("text", ""))
        mode = str(body.get("mode", "super_ensemble"))
        if not text.strip():
            return JSONResponse({"error": "Email text cannot be empty."}, status_code=400)
        result = _run_analysis(text, mode, is_eml_bytes=False)
        return JSONResponse(result)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)


@asynccontextmanager
async def lifespan(app):
    print("Loading BERT & RoBERTa + starting Keras 5+1 worker...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    STATE["device"] = device
    STATE["bert_tok"] = AutoTokenizer.from_pretrained(BERT_DIR)
    STATE["bert_model"] = AutoModelForSequenceClassification.from_pretrained(BERT_DIR).to(device).eval()
    STATE["roberta_tok"] = AutoTokenizer.from_pretrained(ROBERTA_DIR)
    STATE["roberta_model"] = AutoModelForSequenceClassification.from_pretrained(ROBERTA_DIR).to(device).eval()
    STATE["keras_client"] = KerasEnsembleClient(VENV_PYTHON, KERAS_WORKER_SCRIPT)
    print(f"Server ready on {device}. Open http://localhost:8000", flush=True)
    try:
        yield
    finally:
        kc = STATE.get("keras_client")
        if kc:
            kc.close()


routes = [
    Route("/api/health", api_health, methods=["GET"]),
    Route("/api/analyze", api_analyze, methods=["POST"]),
    Mount("/", app=StaticFiles(directory=FRONTEND_DIR, html=True), name="static"),
]

app = Starlette(debug=False, routes=routes, lifespan=lifespan)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
