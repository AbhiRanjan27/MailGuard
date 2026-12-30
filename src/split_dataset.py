import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

# Load validated dataset
df = pd.read_csv(
    "dataset/processed/validated_emails.csv"
)

# Separate features and labels
X = df["Email Text"]
y = df["Email Type"]

# Split dataset: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create DataFrames
train_df = pd.DataFrame({
    "Email Text": X_train,
    "Email Type": y_train
})

test_df = pd.DataFrame({
    "Email Text": X_test,
    "Email Type": y_test
})

# Create output directory
Path("dataset/splits").mkdir(
    parents=True,
    exist_ok=True
)

# Save datasets
train_df.to_csv(
    "dataset/splits/train.csv",
    index=False
)

test_df.to_csv(
    "dataset/splits/test.csv",
    index=False
)

# Display results
print("========== TRAIN TEST SPLIT ==========")

print("Training Samples:", len(train_df))
print("Testing Samples:", len(test_df))

print("\nTraining Distribution:")
print(y_train.value_counts())

print("\nTesting Distribution:")
print(y_test.value_counts())

print("\nDataset splitting completed!")