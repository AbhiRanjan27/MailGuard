import pandas as pd

# Load cleaned dataset
df = pd.read_csv(
    "dataset/processed/clean_phishing_emails.csv"
)

# Calculate text length and word count
df["Email_Length"] = df["Email Text"].str.len()

df["Word_Count"] = (
    df["Email Text"].str.split().str.len()
)

# Display 10 longest emails
print("\n========== TOP 10 LONGEST EMAILS ==========")

longest = df.nlargest(10, "Email_Length")

for index, row in longest.iterrows():

    print("\n-----------------------------")
    print("Index:", index)
    print("Category:", row["Email Type"])
    print("Characters:", row["Email_Length"])
    print("Words:", row["Word_Count"])
    print("Preview:")
    print(row["Email Text"][:500])

# Save outlier information
longest.to_csv(
    "results/longest_emails.csv",
    index=False
)

# Display percentiles
print("\n========== EMAIL LENGTH PERCENTILES ==========")

print(
    df.groupby("Email Type")["Email_Length"]
    .quantile([0.50, 0.75, 0.90, 0.95, 0.99, 1.00])
)

print("\nOutlier investigation completed!")