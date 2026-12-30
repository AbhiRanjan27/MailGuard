from datasets import load_dataset
import pandas as pd

# Load dataset
dataset = load_dataset("zefang-liu/phishing-email-dataset")

df = dataset["train"].to_pandas()

# Remove unnecessary index column
df = df.drop(columns=["Unnamed: 0"])

print("\n========== DATASET INFORMATION ==========")

print("Total Emails:", len(df))

print("\nColumn Names:")
print(df.columns.tolist())

print("\nEmail Type Distribution:")
print(df["Email Type"].value_counts())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Emails:")
print(df["Email Text"].duplicated().sum())

print("\nDataset Information:")
print(df.info())

print("\n========== ANALYSIS COMPLETED ==========")