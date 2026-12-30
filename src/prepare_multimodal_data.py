import os
import re
import json
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -------------------------------
# CONFIGURATION
# -------------------------------

DATA_PATH = "dataset/processed/emails_with_url_features.csv"

MAX_WORDS = 30000
MAX_LEN = 256
TEST_SIZE = 0.20
RANDOM_STATE = 42

# -------------------------------
# LOAD DATASET
# -------------------------------

print("Loading feature-augmented dataset...")

df = pd.read_csv(DATA_PATH)

print("Original Dataset Shape:", df.shape)

# -------------------------------
# CLEAN EMAIL TEXT
# -------------------------------

def clean_text(text):
    text = str(text).lower()

    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " URLTOKEN ", text)
    text = re.sub(r"\S+@\S+", " EMAILTOKEN ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


df["Email Text"] = df["Email Text"].apply(clean_text)

# -------------------------------
# SELECT URL FEATURES
# -------------------------------

url_columns = [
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

X_text = df["Email Text"]
X_url = df[url_columns].fillna(0)
y = df["Email Type"]

# -------------------------------
# ENCODE LABELS
# -------------------------------

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print("\nLabel Mapping:")

label_mapping = {
    str(label): int(index)
    for index, label in enumerate(label_encoder.classes_)
}

print(label_mapping)

# -------------------------------
# TRAIN-TEST SPLIT
# -------------------------------

indices = np.arange(len(df))

train_idx, test_idx = train_test_split(
    indices,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_encoded
)

X_text_train = X_text.iloc[train_idx]
X_text_test = X_text.iloc[test_idx]

X_url_train = X_url.iloc[train_idx]
X_url_test = X_url.iloc[test_idx]

y_train = y_encoded[train_idx]
y_test = y_encoded[test_idx]

print("\nTraining Samples:", len(train_idx))
print("Testing Samples:", len(test_idx))

# -------------------------------
# TEXT TOKENIZATION
# -------------------------------

print("\nTokenizing email text...")

tokenizer = Tokenizer(
    num_words=MAX_WORDS,
    oov_token="<OOV>",
    filters=""
)

tokenizer.fit_on_texts(X_text_train)

train_sequences = tokenizer.texts_to_sequences(X_text_train)
test_sequences = tokenizer.texts_to_sequences(X_text_test)

X_text_train_pad = pad_sequences(
    train_sequences,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

X_text_test_pad = pad_sequences(
    test_sequences,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

# -------------------------------
# SCALE URL FEATURES
# -------------------------------

print("Scaling URL features...")

scaler = StandardScaler()

X_url_train_scaled = scaler.fit_transform(X_url_train)
X_url_test_scaled = scaler.transform(X_url_test)

# -------------------------------
# SAVE PROCESSED DATA
# -------------------------------

os.makedirs("dataset/processed/multimodal", exist_ok=True)

output_dir = "dataset/processed/multimodal"

np.save(
    f"{output_dir}/X_text_train.npy",
    X_text_train_pad
)

np.save(
    f"{output_dir}/X_text_test.npy",
    X_text_test_pad
)

np.save(
    f"{output_dir}/X_url_train.npy",
    X_url_train_scaled
)

np.save(
    f"{output_dir}/X_url_test.npy",
    X_url_test_scaled
)

np.save(
    f"{output_dir}/y_train.npy",
    y_train
)

np.save(
    f"{output_dir}/y_test.npy",
    y_test
)

# Save tokenizer
tokenizer_json = tokenizer.to_json()

with open(f"{output_dir}/tokenizer.json", "w", encoding="utf-8") as file:
    file.write(tokenizer_json)

# Save label mapping
with open(f"{output_dir}/label_mapping.json", "w", encoding="utf-8") as file:
    json.dump(label_mapping, file, indent=4)

# Save scaler for future prediction
import joblib
joblib.dump(scaler, f"{output_dir}/url_scaler.pkl")

# -------------------------------
# FINAL SUMMARY
# -------------------------------

print("\n====================================")
print("MULTIMODAL DATA PREPARATION COMPLETE")
print("====================================")

print("\nText Training Shape:", X_text_train_pad.shape)
print("Text Testing Shape:", X_text_test_pad.shape)

print("URL Training Shape:", X_url_train_scaled.shape)
print("URL Testing Shape:", X_url_test_scaled.shape)

print("Y Training Shape:", y_train.shape)
print("Y Testing Shape:", y_test.shape)

print("\nSaved all processed files in:")
print(output_dir)

print("\nProcess completed successfully!")