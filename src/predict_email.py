import re
import json
import ipaddress
import numpy as np
import joblib

from urllib.parse import urlparse
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json

# =========================================
# CONFIGURATION
# =========================================

DATA_DIR = "dataset/processed/multimodal"
MODEL_PATH = "models/multimodal_cnn_bilstm_model.keras"

MAX_LEN = 256

# =========================================
# LOAD SAVED COMPONENTS
# =========================================

print("Loading phishing detection system...")

model = load_model(MODEL_PATH)

with open(
    f"{DATA_DIR}/tokenizer.json",
    "r",
    encoding="utf-8"
) as file:
    tokenizer = tokenizer_from_json(file.read())

scaler = joblib.load(f"{DATA_DIR}/url_scaler.pkl")

with open(
    "models/optimal_threshold.json",
    "r",
    encoding="utf-8"
) as file:
    threshold_data = json.load(file)

THRESHOLD = threshold_data["phishing_probability_threshold"]

print("Model loaded successfully!")
print(f"Phishing threshold: {THRESHOLD}")

# =========================================
# URL FEATURE CONFIGURATION
# =========================================

URL_PATTERN = r'https?://[^\s<>"\']+|www\.[^\s<>"\']+'

SUSPICIOUS_KEYWORDS = [
    "login", "verify", "update", "secure", "account",
    "password", "confirm", "banking", "signin",
    "authentication"
]

SHORTENERS = [
    "bit.ly", "tinyurl.com", "t.co", "goo.gl",
    "ow.ly", "is.gd", "buff.ly", "cutt.ly"
]

URL_COLUMNS = [
    "url_count",
    "max_url_length",
    "avg_url_length",
    "https_count",
    "ip_url_count",
    "dot_count",
    "subdomain_count",
    "hyphen_count",
    "digit_count",
    "special_char_count",
    "shortened_url_count",
    "suspicious_keyword_count",
    "at_symbol_count",
    "invalid_url_count"
]

# =========================================
# TEXT CLEANING
# =========================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"<[^>]+>", " ", text)

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " URLTOKEN ",
        text
    )

    text = re.sub(
        r"\S+@\S+",
        " EMAILTOKEN ",
        text
    )

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# =========================================
# URL FEATURE EXTRACTION
# =========================================

def extract_url_features(email_text):

    urls = re.findall(
        URL_PATTERN,
        str(email_text),
        flags=re.IGNORECASE
    )

    features = {
        "url_count": len(urls),
        "max_url_length": 0,
        "avg_url_length": 0,
        "https_count": 0,
        "ip_url_count": 0,
        "dot_count": 0,
        "subdomain_count": 0,
        "hyphen_count": 0,
        "digit_count": 0,
        "special_char_count": 0,
        "shortened_url_count": 0,
        "suspicious_keyword_count": 0,
        "at_symbol_count": 0,
        "invalid_url_count": 0
    }

    url_lengths = []

    for url in urls:

        url = url.rstrip(".,;:!?)]}")

        try:
            parsed = urlparse(
                url if url.startswith(("http://", "https://"))
                else "http://" + url
            )

            domain = parsed.hostname or ""

            if not domain:
                raise ValueError("Invalid URL")

        except ValueError:
            features["invalid_url_count"] += 1
            continue

        url_lengths.append(len(url))

        if parsed.scheme == "https":
            features["https_count"] += 1

        try:
            ipaddress.ip_address(domain)
            features["ip_url_count"] += 1

        except ValueError:
            pass

        features["dot_count"] += domain.count(".")

        features["subdomain_count"] += max(
            len(domain.split(".")) - 2, 0
        )

        features["hyphen_count"] += domain.count("-")

        features["digit_count"] += sum(
            char.isdigit() for char in url
        )

        features["special_char_count"] += sum(
            not char.isalnum() for char in url
        )

        if any(
            domain == shortener or
            domain.endswith("." + shortener)
            for shortener in SHORTENERS
        ):
            features["shortened_url_count"] += 1

        features["suspicious_keyword_count"] += sum(
            keyword in url.lower()
            for keyword in SUSPICIOUS_KEYWORDS
        )

        if "@" in url:
            features["at_symbol_count"] += 1

    if url_lengths:

        features["max_url_length"] = max(url_lengths)

        features["avg_url_length"] = (
            sum(url_lengths) / len(url_lengths)
        )

    return features


# =========================================
# EMAIL PREDICTION
# =========================================

def predict_email(email_text):

    # Text preprocessing
    processed_text = clean_text(email_text)

    sequence = tokenizer.texts_to_sequences(
        [processed_text]
    )

    padded_text = pad_sequences(
        sequence,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    # URL feature extraction
    url_features = extract_url_features(email_text)

    url_array = np.array(
        [[url_features[column] for column in URL_COLUMNS]],
        dtype=np.float32
    )

    # URL scaling
    scaled_url = scaler.transform(url_array)

    # Model prediction
    safe_probability = float(
        model.predict(
            [padded_text, scaled_url],
            verbose=0
        )[0][0]
    )

    phishing_probability = 1 - safe_probability

    # Classification
    if phishing_probability >= THRESHOLD:
        prediction = "PHISHING EMAIL"
        status = "WARNING"
    else:
        prediction = "SAFE EMAIL"
        status = "NORMAL"

    # Display results
    print("\n" + "=" * 45)
    print("       PHISHING EMAIL DETECTION")
    print("=" * 45)

    print(f"\nPrediction       : {prediction}")
    print(f"Status           : {status}")

    print(
        f"Phishing Probability: "
        f"{phishing_probability * 100:.2f}%"
    )

    print(
        f"Safe Probability    : "
        f"{safe_probability * 100:.2f}%"
    )

    print(f"\nURLs Detected    : {url_features['url_count']}")

    print("\nURL Feature Summary:")

    for key, value in url_features.items():
        print(f"{key:28}: {value}")

    print("\n" + "=" * 45)

    print(
        "Note: This is an ML-based prediction, "
        "not a guarantee of email safety."
    )


# =========================================
# MAIN PROGRAM
# =========================================

if __name__ == "__main__":

    print("\nPhishing Email Detection System")
    print("Paste your email content below.")
    print("Type END on a new line when finished.\n")

    email_lines = []

    while True:

        line = input()

        if line.strip().upper() == "END":
            break

        email_lines.append(line)

    email_text = "\n".join(email_lines)

    if not email_text.strip():

        print("\nNo email content provided.")

    else:

        predict_email(email_text)