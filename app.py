import atexit
import json
import os
import subprocess
import sys
import threading

import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from extended_features import (  # noqa: E402
    DOMAIN_FEATURES,
    FEATURE_COLUMNS,
    HEADER_FEATURES,
    URL_FEATURES,
    extract_extended_features,
    summarize_risk_flags,
)


# =========================================
# CONFIGURATION
# =========================================

VENV_PYTHON = os.path.join(BASE_DIR, "venv", "Scripts", "python.exe")
KERAS_WORKER_SCRIPT = os.path.join(BASE_DIR, "src", "keras_ensemble_worker.py")

BERT_DIR = os.path.join(BASE_DIR, "models", "bert_phishing_model")
ROBERTA_DIR = os.path.join(BASE_DIR, "models", "roberta_phishing_model")

MAX_LEN = 256
THRESHOLD = 0.50

# Verified best blend on Test (N=3,503): 98.94% Acc | 98.59% Phish F1 | 99.93% AUC
SUPER_WEIGHTS = {
    "keras_sv": 0.60,
    "bert": 0.25,
    "roberta": 0.15,
}

MODE_DESCRIPTIONS = {
    "Super-Ensemble (All 7 Models)": (
        "60% Keras Soft Voting + 25% BERT + 15% RoBERTa | "
        "Test: 98.94% Acc • 98.59% Phish F1 • 99.93% AUC | "
        "Ext v4: 75.85% Acc • 88.70% AUC"
    ),
    "Extended 21-Feature CNN+BiLSTM": (
        "Uses email text + all 21 Table 3.4 features (8 Header + 8 URL + 5 Domain)"
    ),
    "Keras Soft Voting (5 Models)": (
        "CNN + BiLSTM + GRU + BiGRU + Attention BiLSTM | "
        "Test: 98.86% Acc • 98.48% Phish F1 • 99.88% AUC"
    ),
    "BERT (bert-base-uncased)": (
        "Test: 98.29% Acc • 97.69% Phish F1 • 99.86% AUC | Ext v4 AUC: 90.86%"
    ),
    "RoBERTa (roberta-base)": (
        "Test: 98.34% Acc • 97.76% Phish F1 • 99.85% AUC | Ext v4 AUC: 91.55%"
    ),
}

FEATURE_LABELS = {
    # Email Header (8)
    "sender_domain_mismatch": "Sender / Return-Path Domain Mismatch",
    "reply_to_mismatch": "Reply-To Address Mismatch",
    "received_hops_count": "Received Mail Server Hops",
    "has_auth_results": "Authentication-Results Header Present",
    "spf_result": "SPF Validation Result (-1 / 0 / 1)",
    "dkim_result": "DKIM Verification Result (-1 / 0 / 1)",
    "has_message_id": "Message-ID Header Present",
    "has_x_mailer": "X-Mailer / User-Agent Present",
    # URL Analysis (8)
    "url_count": "Total URL Count",
    "unique_domain_count": "Unique Domains Referenced",
    "ip_url_count": "IP-Based URL Count",
    "suspicious_tld_count": "Suspicious TLD URLs (.tk/.ml/.ga/.xyz…)",
    "avg_url_length": "Average URL Character Length",
    "at_symbol_url_count": "URLs Containing '@' Symbol",
    "excessive_subdomain_url_count": "URLs With >3 Subdomains",
    "https_to_http_ratio": "HTTPS-to-HTTP Ratio",
    # Domain Reputation (5)
    "sender_domain_length": "Sender Domain Character Length",
    "sender_domain_dot_count": "Dots in Sender Domain",
    "sender_domain_has_digits": "Numeric Characters in Sender Domain",
    "sender_domain_suspicious_kw_count": "Suspicious Keywords in Sender Domain",
    "is_known_email_provider": "Well-Known Email Provider Indicator",
}


def _format_feature_value(key, val):
    if key in ("spf_result", "dkim_result"):
        return {1: "1 (PASS)", -1: "-1 (FAIL)", 0: "0 (NONE / N/A)"}.get(int(val), str(val))
    if key in (
        "sender_domain_mismatch", "reply_to_mismatch", "has_auth_results",
        "has_message_id", "has_x_mailer", "sender_domain_has_digits",
        "is_known_email_provider",
    ):
        return "1 (Yes)" if int(val) == 1 else "0 (No)"
    if isinstance(val, float):
        return f"{val:.2f}"
    return str(val)


# =========================================
# PERSISTENT KERAS WORKER CLIENT
# =========================================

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
            raise RuntimeError(f"Unexpected Keras worker startup response: {status}")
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


# =========================================
# LOAD ALL MODELS (Cached Once)
# =========================================

@st.cache_resource
def load_all_components():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bert_tok = AutoTokenizer.from_pretrained(BERT_DIR)
    bert_model = AutoModelForSequenceClassification.from_pretrained(BERT_DIR).to(device).eval()

    roberta_tok = AutoTokenizer.from_pretrained(ROBERTA_DIR)
    roberta_model = AutoModelForSequenceClassification.from_pretrained(ROBERTA_DIR).to(device).eval()

    keras_client = KerasEnsembleClient(VENV_PYTHON, KERAS_WORKER_SCRIPT)

    return {
        "device": device,
        "bert_tok": bert_tok,
        "bert_model": bert_model,
        "roberta_tok": roberta_tok,
        "roberta_model": roberta_model,
        "keras_client": keras_client,
    }


def predict_transformer(email_text, tokenizer, model, device):
    enc = tokenizer(
        [str(email_text)],
        padding=True,
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        logits = model(**enc).logits
        # Label convention for BERT & RoBERTa tracks: Safe=0, Phishing=1
        return float(torch.softmax(logits.float(), dim=-1)[0, 1].item())


# =========================================
# UNIFIED ANALYSIS
# =========================================

def analyze_email(raw_input, components, mode, is_eml_bytes=False):
    features, metadata = extract_extended_features(
        raw_input, is_eml_bytes=is_eml_bytes, return_metadata=True
    )
    body_text = metadata["body_text"] or (
        raw_input.decode("utf-8", errors="replace") if is_eml_bytes else str(raw_input)
    )
    feat_vector = [float(features[col]) for col in FEATURE_COLUMNS]

    device = components["device"]
    keras_res = components["keras_client"].predict(body_text, feat_vector)
    keras_sv_phish = float(keras_res["avg_phishing_prob"])
    ext21_res = keras_res.get("extended21")
    ext21_phish = float(ext21_res["phishing_prob"]) if ext21_res else None

    bert_phish = predict_transformer(
        body_text, components["bert_tok"], components["bert_model"], device
    )
    roberta_phish = predict_transformer(
        body_text, components["roberta_tok"], components["roberta_model"], device
    )

    super_phish = (
        SUPER_WEIGHTS["keras_sv"] * keras_sv_phish
        + SUPER_WEIGHTS["bert"] * bert_phish
        + SUPER_WEIGHTS["roberta"] * roberta_phish
    )

    mode_scores = {
        "Super-Ensemble (All 7 Models)": super_phish,
        "Extended 21-Feature CNN+BiLSTM": ext21_phish if ext21_phish is not None else super_phish,
        "Keras Soft Voting (5 Models)": keras_sv_phish,
        "BERT (bert-base-uncased)": bert_phish,
        "RoBERTa (roberta-base)": roberta_phish,
    }
    final_phish = mode_scores[mode]
    final_safe = 1.0 - final_phish

    breakdown = []
    for row in keras_res["models"]:
        breakdown.append({
            "Model": row["name"],
            "Family": "Keras (CPU)",
            "Features": "Text",
            "Phishing Probability (%)": round(row["phishing_prob"] * 100, 2),
            "Safe Probability (%)": round(row["safe_prob"] * 100, 2),
            "Vote": row["vote"],
        })
    if ext21_res is not None:
        breakdown.append({
            "Model": "Extended 21-Feat CNN+BiLSTM",
            "Family": "Keras (CPU)",
            "Features": "Text + 21 (Table 3.4)",
            "Phishing Probability (%)": round(ext21_res["phishing_prob"] * 100, 2),
            "Safe Probability (%)": round(ext21_res["safe_prob"] * 100, 2),
            "Vote": ext21_res["vote"],
        })
    breakdown.append({
        "Model": "BERT (bert-base-uncased)",
        "Family": f"PyTorch ({device.type.upper()})",
        "Features": "Text",
        "Phishing Probability (%)": round(bert_phish * 100, 2),
        "Safe Probability (%)": round((1.0 - bert_phish) * 100, 2),
        "Vote": "PHISHING" if bert_phish >= THRESHOLD else "SAFE",
    })
    breakdown.append({
        "Model": "RoBERTa (roberta-base)",
        "Family": f"PyTorch ({device.type.upper()})",
        "Features": "Text",
        "Phishing Probability (%)": round(roberta_phish * 100, 2),
        "Safe Probability (%)": round((1.0 - roberta_phish) * 100, 2),
        "Vote": "PHISHING" if roberta_phish >= THRESHOLD else "SAFE",
    })

    return {
        "prediction": "PHISHING EMAIL" if final_phish >= THRESHOLD else "SAFE EMAIL",
        "phishing_probability": final_phish,
        "safe_probability": final_safe,
        "super_probability": super_phish,
        "keras_sv_probability": keras_sv_phish,
        "ext21_probability": ext21_phish,
        "bert_probability": bert_phish,
        "roberta_probability": roberta_phish,
        "breakdown": breakdown,
        "features": features,
        "metadata": metadata,
        "risk_flags": summarize_risk_flags(features, metadata),
    }


# =========================================
# STREAMLIT INTERFACE
# =========================================

st.set_page_config(
    page_title="Phishing Email Detector — 21 Features + Super-Ensemble",
    page_icon="🛡️",
    layout="wide",
)

with st.sidebar:
    st.header("Model Settings")
    selected_mode = st.selectbox(
        "Active Decision Model",
        list(MODE_DESCRIPTIONS.keys()),
        index=0,
    )
    st.caption(MODE_DESCRIPTIONS[selected_mode])
    st.markdown("---")
    st.markdown(
        "**Implemented Feature Set (Table 3.4)**\n"
        "- Email Header Features: **8**\n"
        "- URL Analysis Features: **8**\n"
        "- Domain Reputation Features: **5**\n"
        "- **Total: 21 Features**\n\n"
        f"**Threshold:** `{THRESHOLD:.2f}`"
    )
    st.markdown("---")
    st.info(
        "Tip: Upload a raw **`.eml`** file (or paste full RFC 5322 headers) "
        "to activate real SPF, DKIM, Reply-To, hop count, X-Mailer & sender-domain checks."
    )

st.title("🛡️ Phishing Email Detection System")
st.caption(
    f"Active Mode: **{selected_mode}** | All **21 Table 3.4 Security Features** Implemented"
)
st.markdown("---")

with st.spinner("Loading models (5 Keras + Extended 21-Feat + BERT + RoBERTa)..."):
    try:
        components = load_all_components()
        dev_label = (
            torch.cuda.get_device_name(0)
            if components["device"].type == "cuda"
            else "CPU"
        )
        ext_status = "enabled" if components["keras_client"].extended21_ready else "not found"
        st.success(
            f"Ready — Transformers on **{dev_label}**, Keras 5-Model Ensemble ready, "
            f"Extended 21-Feature CNN+BiLSTM **{ext_status}**."
        )
    except Exception as error:
        st.error(f"Could not load models: {error}")
        st.stop()

st.subheader("Email Analysis")

tab_paste, tab_eml = st.tabs(["Paste Email Text (or Raw Headers)", "Upload Raw .eml File"])

raw_input = None
is_eml = False

with tab_paste:
    pasted_text = st.text_area(
        "Paste your email content (or raw RFC 5322 email with headers) here",
        height=230,
        placeholder=(
            "From: alert@paypa1-verify.com\n"
            "Reply-To: support@evil.tk\n"
            "Authentication-Results: spf=fail; dkim=fail\n"
            "Subject: Urgent Account Verification\n\n"
            "Verify your account at http://192.168.1.5/login"
        ),
    )
    paste_clicked = st.button("🔍 Analyze Pasted Email", type="primary", width="stretch")
    if paste_clicked:
        if not pasted_text.strip():
            st.warning("Please enter email content first.")
        else:
            raw_input = pasted_text
            is_eml = False

with tab_eml:
    uploaded_file = st.file_uploader(
        "Upload a raw `.eml` file (preserves full headers for all 21 features)",
        type=["eml", "txt"],
    )
    eml_clicked = st.button("🔍 Analyze Uploaded .eml", type="primary", width="stretch")
    if eml_clicked:
        if uploaded_file is None:
            st.warning("Please upload an `.eml` file first.")
        else:
            raw_input = uploaded_file.getvalue()
            is_eml = True

if raw_input is not None:
    with st.spinner("Running all models & extracting all 21 Table 3.4 features..."):
        result = analyze_email(raw_input, components, selected_mode, is_eml_bytes=is_eml)

    st.markdown("---")
    st.subheader(f"Detection Results — {selected_mode}")

    meta = result["metadata"]
    if meta["had_rfc_headers"]:
        st.info(
            f"Full RFC 5322 headers detected — Sender: `{meta['from_address'] or 'N/A'}` | "
            f"X-Mailer: `{meta['x_mailer'] or 'N/A'}`"
        )
    else:
        st.warning(
            "Plain text mode (no raw RFC 5322 headers found). Missing header/sender-domain "
            "features default neutrally to `0`; upload a raw `.eml` file for full 21-feature analysis."
        )

    phishing_prob = result["phishing_probability"]
    safe_prob = result["safe_probability"]
    phishing_votes = sum(1 for row in result["breakdown"] if row["Vote"] == "PHISHING")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Phishing Probability", f"{phishing_prob * 100:.2f}%")
    with col2:
        st.metric("Safe Probability", f"{safe_prob * 100:.2f}%")
    with col3:
        st.metric("Model Votes (Phishing)", f"{phishing_votes} / {len(result['breakdown'])}")

    if result["prediction"] == "PHISHING EMAIL":
        st.error("⚠️ PHISHING EMAIL DETECTED")
    else:
        st.success("✅ CLASSIFIED AS SAFE EMAIL")

    # Security risk flags from the 21 features
    if result["risk_flags"]:
        st.subheader("Security Risk Flags (From 21 Features)")
        for flag in result["risk_flags"]:
            st.warning(f"• {flag}")
    elif meta["had_rfc_headers"]:
        st.success("No header, URL, or sender-domain risk flags triggered.")

    # Model group comparison chart
    st.subheader("Model Group Comparison (Phishing Probability)")
    group_labels = ["Super-Ensemble (7)", "Keras Soft Voting (5)", "BERT", "RoBERTa"]
    group_vals = [
        round(result["super_probability"] * 100, 2),
        round(result["keras_sv_probability"] * 100, 2),
        round(result["bert_probability"] * 100, 2),
        round(result["roberta_probability"] * 100, 2),
    ]
    if result["ext21_probability"] is not None:
        group_labels.insert(1, "Extended 21-Feat CNN+BiLSTM")
        group_vals.insert(1, round(result["ext21_probability"] * 100, 2))
    st.bar_chart(pd.DataFrame({"Model": group_labels, "Phishing Probability (%)": group_vals}).set_index("Model"))

    st.subheader("All Models — Individual Breakdown")
    st.dataframe(pd.DataFrame(result["breakdown"]), width="stretch")

    # Full Table 3.4 (21 Features) grouped neatly
    st.subheader("Table 3.4: Extended Feature Breakdown (All 21 Features)")
    feats = result["features"]
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("**Email Header Features (8)**")
        st.dataframe(
            pd.DataFrame([
                {"Feature": FEATURE_LABELS[k], "Value": _format_feature_value(k, feats[k])}
                for k in HEADER_FEATURES
            ]),
            width="stretch",
            hide_index=True,
        )

    with c2:
        st.markdown("**URL Analysis Features (8)**")
        st.dataframe(
            pd.DataFrame([
                {"Feature": FEATURE_LABELS[k], "Value": _format_feature_value(k, feats[k])}
                for k in URL_FEATURES
            ]),
            width="stretch",
            hide_index=True,
        )

    with c3:
        st.markdown("**Domain Reputation Features (5)**")
        st.dataframe(
            pd.DataFrame([
                {"Feature": FEATURE_LABELS[k], "Value": _format_feature_value(k, feats[k])}
                for k in DOMAIN_FEATURES
            ]),
            width="stretch",
            hide_index=True,
        )

    st.caption(f"Classification threshold: {THRESHOLD:.2f}")
    st.warning(
        "Research prototype only. A SAFE classification "
        "does not guarantee that an email is legitimate."
    )

st.markdown("---")
st.caption(
    "Research Project | 21 Table 3.4 Security Features | "
    "CNN • BiLSTM • GRU • BiGRU • Attention BiLSTM • Extended-21 CNN+BiLSTM • BERT • RoBERTa"
)
