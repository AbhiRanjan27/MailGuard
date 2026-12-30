import pandas as pd

df = pd.read_csv(
    "dataset/processed/clean_phishing_emails.csv"
)

# Select the extremely long email
email = df.loc[11828, "Email Text"]

print("Email Length:", len(email))

print("\nFirst 1000 Characters:")
print(email[:1000])

print("\nLast 1000 Characters:")
print(email[-1000:])

print("\nNewline Count:", email.count("\n"))

print("\nCarriage Return Count:", email.count("\r"))

print("\nRepeated CSV-like Pattern Count:", email.count(',"Subject:'))

print("\nEmail Category:", df.loc[11828, "Email Type"])