import pandas as pd
import numpy as np
import re
import json
from pathlib import Path

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder


# =====================================
# 1. Load Train and Test Dataset
# =====================================

train_df = pd.read_csv("dataset/splits/train.csv")
test_df = pd.read_csv("dataset/splits/test.csv")

print("Training Samples:", len(train_df))
print("Testing Samples:", len(test_df))


# =====================================
# 2. Text Cleaning Function
# =====================================

def clean_text(text):

    text = str(text).lower()

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Normalize URLs but preserve their presence
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " URLTOKEN ",
        text
    )

    # Normalize email addresses
    text = re.sub(
        r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b",
        " EMAILTOKEN ",
        text
    )

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


train_df["Email Text"] = train_df["Email Text"].apply(clean_text)
test_df["Email Text"] = test_df["Email Text"].apply(clean_text)


# =====================================
# 3. Convert Labels into Numbers
# =====================================

label_encoder = LabelEncoder()

y_train = label_encoder.fit_transform(train_df["Email Type"])
y_test = label_encoder.transform(test_df["Email Type"])

print("\nLabel Mapping:")

for label, number in zip(
    label_encoder.classes_,
    label_encoder.transform(label_encoder.classes_)
):
    print(label, "=", number)


# =====================================
# 4. Tokenization
# =====================================

MAX_WORDS = 30000
MAX_LEN = 256

tokenizer = Tokenizer(
    num_words=MAX_WORDS,
    oov_token="<OOV>",
    filters=""
)

# Fit tokenizer ONLY on training data
tokenizer.fit_on_texts(train_df["Email Text"])

X_train = tokenizer.texts_to_sequences(train_df["Email Text"])
X_test = tokenizer.texts_to_sequences(test_df["Email Text"])


# =====================================
# 5. Padding
# =====================================

X_train = pad_sequences(
    X_train,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

X_test = pad_sequences(
    X_test,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)


# =====================================
# 6. Create Output Directory
# =====================================

output_dir = Path("dataset/processed")
output_dir.mkdir(parents=True, exist_ok=True)


# =====================================
# 7. Save Processed Data
# =====================================

np.save(output_dir / "X_train.npy", X_train)
np.save(output_dir / "X_test.npy", X_test)

np.save(output_dir / "y_train.npy", y_train)
np.save(output_dir / "y_test.npy", y_test)

# Save tokenizer configuration
with open(output_dir / "tokenizer.json", "w", encoding="utf-8") as f:
    f.write(tokenizer.to_json())

# Save label mapping
with open(output_dir / "label_mapping.json", "w", encoding="utf-8") as f:
    json.dump(
        {
            str(label): int(number)
            for label, number in zip(
                label_encoder.classes_,
                label_encoder.transform(label_encoder.classes_)
            )
        },
        f,
        indent=4
    )


# =====================================
# 8. Final Verification
# =====================================

print("\n========== PREPROCESSING RESULTS ==========")

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

print("Training Labels:", y_train.shape)
print("Testing Labels:", y_test.shape)

print("Vocabulary Size:", len(tokenizer.word_index))

print("\nPreprocessing Completed Successfully!")