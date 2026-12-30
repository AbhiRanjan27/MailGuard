import pandas as pd
import re
import ipaddress
import os

from urllib.parse import urlparse


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv(
    "dataset/processed/validated_emails.csv"
)


# ==========================================
# 2. URL EXTRACTION PATTERN
# ==========================================

URL_PATTERN = r'https?://[^\s<>"\']+|www\.[^\s<>"\']+'


# ==========================================
# 3. SUSPICIOUS KEYWORDS
# ==========================================

SUSPICIOUS_KEYWORDS = [
    "login",
    "verify",
    "update",
    "secure",
    "account",
    "password",
    "confirm",
    "banking",
    "signin",
    "authentication"
]


# ==========================================
# 4. COMMON URL SHORTENERS
# ==========================================

SHORTENERS = [
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "buff.ly",
    "cutt.ly"
]


# ==========================================
# 5. URL FEATURE EXTRACTION FUNCTION
# ==========================================

def extract_url_features(email_text):

    urls = re.findall(
        URL_PATTERN,
        str(email_text),
        flags=re.IGNORECASE
    )

    features = {
        "url_count": len(urls),
        "max_url_length": 0,
        "avg_url_length": 0,
        "https_count": 0,
        "ip_url_count": 0,
        "dot_count": 0,
        "subdomain_count": 0,
        "hyphen_count": 0,
        "digit_count": 0,
        "special_char_count": 0,
        "shortened_url_count": 0,
        "suspicious_keyword_count": 0,
        "at_symbol_count": 0,
        "invalid_url_count": 0
    }

    url_lengths = []

    for url in urls:

        # Remove trailing punctuation
        url = url.rstrip(".,;:!?)]}")

        # Safely parse URL
        try:

            parsed = urlparse(
                url if url.startswith(("http://", "https://"))
                else "http://" + url
            )

            domain = parsed.hostname or ""

            # Accessing port or hostname can also raise ValueError
            if not domain:
                raise ValueError("Invalid URL")

        except ValueError:

            features["invalid_url_count"] += 1
            continue

        url_lengths.append(len(url))

        # HTTPS count
        if parsed.scheme == "https":
            features["https_count"] += 1

        # IP address detection
        try:

            ipaddress.ip_address(domain)

            features["ip_url_count"] += 1

        except ValueError:
            pass

        # Dot count
        features["dot_count"] += domain.count(".")

        # Subdomain count (approximation)
        if domain:

            features["subdomain_count"] += max(
                len(domain.split(".")) - 2,
                0
            )

        # Hyphen count
        features["hyphen_count"] += domain.count("-")

        # Digit count
        features["digit_count"] += sum(
            char.isdigit() for char in url
        )

        # Special character count
        features["special_char_count"] += sum(
            not char.isalnum() for char in url
        )

        # Shortened URL detection
        if any(
            domain == shortener
            or domain.endswith("." + shortener)
            for shortener in SHORTENERS
        ):

            features["shortened_url_count"] += 1

        # Suspicious keyword count
        features["suspicious_keyword_count"] += sum(
            keyword in url.lower()
            for keyword in SUSPICIOUS_KEYWORDS
        )

        # @ symbol detection
        if "@" in url:

            features["at_symbol_count"] += 1

    # Calculate URL length statistics
    if url_lengths:

        features["max_url_length"] = max(url_lengths)

        features["avg_url_length"] = (
            sum(url_lengths) / len(url_lengths)
        )

    return features


# ==========================================
# 6. EXTRACT FEATURES FROM DATASET
# ==========================================

print("Extracting URL features...")

url_features = df["Email Text"].apply(
    extract_url_features
)

url_features_df = pd.DataFrame(
    url_features.tolist()
)


# ==========================================
# 7. COMBINE ORIGINAL DATA AND FEATURES
# ==========================================

result = pd.concat(
    [
        df.reset_index(drop=True),
        url_features_df.reset_index(drop=True)
    ],
    axis=1
)


# ==========================================
# 8. SAVE PROCESSED DATASET
# ==========================================

os.makedirs(
    "dataset/processed",
    exist_ok=True
)

output_path = (
    "dataset/processed/emails_with_url_features.csv"
)

result.to_csv(
    output_path,
    index=False
)


# ==========================================
# 9. DISPLAY RESULTS
# ==========================================

print("\n================================")
print("URL FEATURE EXTRACTION COMPLETED")
print("================================")

print("\nDataset Shape:", result.shape)

print("\nExtracted Feature Columns:")

print(url_features_df.columns.tolist())

print("\nFirst Five Records:")

print(url_features_df.head())


# ==========================================
# 10. URL STATISTICS
# ==========================================

print("\n========== URL STATISTICS ==========")

print(
    "Total URLs:",
    url_features_df["url_count"].sum()
)

print(
    "Emails containing URLs:",
    (url_features_df["url_count"] > 0).sum()
)

print(
    "Emails without URLs:",
    (url_features_df["url_count"] == 0).sum()
)

print(
    "Invalid URLs:",
    url_features_df["invalid_url_count"].sum()
)

print("\nSaved successfully at:")

print(output_path)

print("\nProcess completed successfully!")
