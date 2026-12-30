import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load validated dataset
df = pd.read_csv(
    "dataset/processed/validated_emails.csv"
)

os.makedirs("results", exist_ok=True)

# Calculate email statistics
df["Email_Length"] = df["Email Text"].str.len()
df["Word_Count"] = df["Email Text"].str.split().str.len()

sns.set_style("whitegrid")

# 1. Class Distribution
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Email Type")

plt.title("Safe vs Phishing Email Distribution")
plt.xlabel("Email Category")
plt.ylabel("Number of Emails")

plt.tight_layout()
plt.savefig("results/class_distribution.png")
plt.show()

# 2. Email Length - Log Scale
plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Email Type",
    y="Email_Length"
)

plt.yscale("log")

plt.title("Email Length Comparison (Log Scale)")
plt.ylabel("Email Length - Log Scale")

plt.tight_layout()
plt.savefig("results/email_length_log.png")
plt.show()

# 3. Word Count - Log Scale
plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Email Type",
    y="Word_Count"
)

plt.yscale("log")

plt.title("Word Count Comparison (Log Scale)")
plt.ylabel("Word Count - Log Scale")

plt.tight_layout()
plt.savefig("results/word_count_log.png")
plt.show()

# 4. Statistical Summary
print("\n========== FINAL EMAIL STATISTICS ==========")

print(
    df.groupby("Email Type")[
        ["Email_Length", "Word_Count"]
    ].describe(percentiles=[0.50, 0.75, 0.90, 0.95, 0.99])
)

print("\nEDA Completed Successfully!")