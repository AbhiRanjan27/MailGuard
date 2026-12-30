from datasets import load_dataset

print("Downloading dataset...")

dataset = load_dataset("zefang-liu/phishing-email-dataset")

print("\nDataset downloaded successfully!")

print(dataset)

for split in dataset:
    print(f"\nSplit: {split}")
    print(dataset[split].to_pandas().head())