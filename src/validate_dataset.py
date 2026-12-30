import pandas as pd

# Load cleaned dataset
df = pd.read_csv(
    "dataset/processed/clean_phishing_emails.csv"
)

print("Original Records:", len(df))

# Identify corrupted records
def is_corrupted(text):

    text = str(text).lower()

    notebook_markers = [
        '"nbformat"',
        '"cell_type"',
        '"execution_count"',
        "df1.to_csv"
    ]

    marker_count = sum(
        marker in text for marker in notebook_markers
    )

    # Extremely large notebook-contaminated records
    return (
        len(text) > 1_000_000
        and marker_count >= 2
    )


# Identify corrupted emails
mask = df["Email Text"].apply(is_corrupted)

corrupted = df[mask].copy()

print("Corrupted Records Found:", len(corrupted))

# Save excluded records for research audit
corrupted.to_csv(
    "dataset/processed/excluded_corrupted_emails.csv",
    index=False
)

# Remove corrupted records
df = df[~mask].copy()

df.reset_index(drop=True, inplace=True)

# Save validated dataset
df.to_csv(
    "dataset/processed/validated_emails.csv",
    index=False
)

print("\n========== VALIDATION RESULTS ==========")

print("Remaining Records:", len(df))

print("\nClass Distribution:")
print(df["Email Type"].value_counts())

print("\nRemaining Duplicates:")
print(df["Email Text"].duplicated().sum())

print("\nValidated dataset saved successfully!")