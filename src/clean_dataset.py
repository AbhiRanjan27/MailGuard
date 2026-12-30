import pandas as pd

# Load dataset
df = pd.read_csv("dataset/raw/Phishing_Email.csv")

print("Original Dataset:", len(df))

# Remove unnecessary index column
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

# Remove missing email text
df = df.dropna(subset=["Email Text"])

# Remove empty emails
df["Email Text"] = df["Email Text"].astype(str).str.strip()
df = df[df["Email Text"] != ""]

# Normalize whitespace
df["Email Text"] = df["Email Text"].str.replace(
    r"\s+", " ", regex=True
).str.strip()

# Check conflicting labels
conflicts = df.groupby("Email Text")["Email Type"].nunique()

conflict_texts = conflicts[conflicts > 1].index

conflict_df = df[df["Email Text"].isin(conflict_texts)]

print("\nConflicting Emails:", len(conflict_texts))

# Save conflicting records separately
conflict_df.to_csv(
    "dataset/processed/conflicting_emails.csv",
    index=False
)

# Exclude conflicting records from training dataset
df = df[~df["Email Text"].isin(conflict_texts)]

# Remove exact duplicate emails
df = df.drop_duplicates(subset=["Email Text"])

# Reset index
df = df.reset_index(drop=True)

# Save clean dataset
df.to_csv(
    "dataset/processed/clean_phishing_emails.csv",
    index=False
)

print("\n========== CLEANING RESULTS ==========")

print("Final Emails:", len(df))

print("\nClass Distribution:")
print(df["Email Type"].value_counts())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nRemaining Duplicates:")
print(df["Email Text"].duplicated().sum())

print("\nClean dataset saved successfully!")