"""Unit tests for all 21 Table 3.4 features in src/extended_features.py."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extended_features import (
    FEATURE_COLUMNS,
    HEADER_FEATURES,
    URL_FEATURES,
    DOMAIN_FEATURES,
    extract_extended_features,
    summarize_risk_flags,
)


PHISHING_EML = b"""From: Security Alert <alert@paypa1-verify-secure.com>
Sender: bounce@evil-mailer.xyz
Return-Path: <bounce@evil-mailer.xyz>
Reply-To: support@attacker-reply.tk
Received: from relay1.bad.example (relay1.bad.example [1.2.3.4]) by mx.victim.example
Received: from relay2.bad.example (relay2.bad.example [5.6.7.8]) by relay1.bad.example
Authentication-Results: mx.victim.example; spf=fail smtp.mailfrom=evil-mailer.xyz; dkim=fail header.d=paypa1-verify-secure.com
X-Mailer: BulkPhishMailer 2.1
Subject: Urgent Account Verification Required
Content-Type: text/html; charset="utf-8"

<html><body>
<p>Verify your account immediately!</p>
<a href="http://192.168.10.20/login">Click here</a>
<a href="http://a.b.c.d.evil.tk/confirm">Backup</a>
<a href="https://trusted.com@phish.xyz/update">Mirror</a>
</body></html>
"""

SAFE_EML = b"""From: Alex Smith <alex.smith@gmail.com>
Reply-To: alex.smith@gmail.com
Return-Path: <alex.smith@gmail.com>
Received: from mail-sor.google.com by mx.company.example
Authentication-Results: mx.company.example; spf=pass smtp.mailfrom=gmail.com; dkim=pass header.d=gmail.com
Message-ID: <abc123@mail.gmail.com>
X-Mailer: Gmail Web
Subject: Friday Meeting Notes
Content-Type: text/plain; charset="utf-8"

Hi team,
Notes are uploaded at https://docs.google.com/document/d/12345 and https://calendar.google.com/event.
Best, Alex
"""

PLAIN_TEXT = "Urgent! Visit http://login-bank.ml/verify or https://safe.example.com/home for details."


def test_schema_length():
    assert len(HEADER_FEATURES) == 8
    assert len(URL_FEATURES) == 8
    assert len(DOMAIN_FEATURES) == 5
    assert len(FEATURE_COLUMNS) == 21


def test_phishing_eml():
    f, meta = extract_extended_features(PHISHING_EML, is_eml_bytes=True, return_metadata=True)
    assert meta["had_rfc_headers"] is True
    assert f["sender_domain_mismatch"] == 1
    assert f["reply_to_mismatch"] == 1
    assert f["received_hops_count"] == 2
    assert f["has_auth_results"] == 1
    assert f["spf_result"] == -1
    assert f["dkim_result"] == -1
    assert f["has_message_id"] == 0
    assert f["has_x_mailer"] == 1

    assert f["url_count"] >= 3
    assert f["unique_domain_count"] == 3
    assert f["ip_url_count"] >= 1
    assert f["suspicious_tld_count"] >= 2
    assert f["avg_url_length"] > 0
    assert f["at_symbol_url_count"] >= 1
    assert f["excessive_subdomain_url_count"] >= 1
    assert f["https_to_http_ratio"] > 0

    assert f["sender_domain_length"] == len("paypa1-verify-secure.com")
    assert f["sender_domain_dot_count"] == 1
    assert f["sender_domain_has_digits"] == 1
    assert f["sender_domain_suspicious_kw_count"] >= 2
    assert f["is_known_email_provider"] == 0

    flags = summarize_risk_flags(f, meta)
    assert len(flags) >= 7
    print("PHISHING_EML passed:", len(flags), "risk flags triggered")


def test_safe_eml():
    f, meta = extract_extended_features(SAFE_EML, is_eml_bytes=True, return_metadata=True)
    assert meta["had_rfc_headers"] is True
    assert f["sender_domain_mismatch"] == 0
    assert f["reply_to_mismatch"] == 0
    assert f["received_hops_count"] == 1
    assert f["has_auth_results"] == 1
    assert f["spf_result"] == 1
    assert f["dkim_result"] == 1
    assert f["has_message_id"] == 1
    assert f["has_x_mailer"] == 1

    assert f["url_count"] == 2
    assert f["unique_domain_count"] == 2
    assert f["ip_url_count"] == 0
    assert f["suspicious_tld_count"] == 0
    assert f["at_symbol_url_count"] == 0
    assert f["excessive_subdomain_url_count"] == 0
    assert f["https_to_http_ratio"] == 2.0

    assert f["sender_domain_length"] == len("gmail.com")
    assert f["sender_domain_dot_count"] == 1
    assert f["sender_domain_has_digits"] == 0
    assert f["sender_domain_suspicious_kw_count"] == 0
    assert f["is_known_email_provider"] == 1

    flags = summarize_risk_flags(f, meta)
    assert len(flags) == 0, f"Unexpected flags on safe email: {flags}"
    print("SAFE_EML passed: 0 risk flags")


def test_plain_text_fallback():
    f, meta = extract_extended_features(PLAIN_TEXT, is_eml_bytes=False, return_metadata=True)
    assert meta["had_rfc_headers"] is False
    assert f["spf_result"] == 0
    assert f["dkim_result"] == 0
    assert f["sender_domain_length"] == 0
    assert f["url_count"] == 2
    assert f["unique_domain_count"] == 2
    assert f["suspicious_tld_count"] == 1
    assert f["https_to_http_ratio"] == 1.0
    print("PLAIN_TEXT fallback passed")


if __name__ == "__main__":
    test_schema_length()
    test_phishing_eml()
    test_safe_eml()
    test_plain_text_fallback()
    print("ALL 21-FEATURE UNIT TESTS PASSED!")
