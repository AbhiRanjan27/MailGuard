"""Extended 21-Feature Security Extractor (Table 3.4 Implementation).

Implements all 21 features across 3 categories:
  1. Email Header Features (8)
  2. URL Analysis Features (8)
  3. Domain Reputation Features (5)

Supports:
  - Raw RFC 5322 `.eml` bytes or strings (full header, MIME body & HTML link parsing)
  - Plain email text with or without inline pasted headers (graceful fallback;
    missing authentication headers default to neutral `0`).
"""

import ipaddress
import re
from email import policy
from email.parser import BytesParser, Parser
from email.utils import parseaddr
from urllib.parse import urlparse


# =========================================
# FEATURE SCHEMA (EXACT 21 FEATURES)
# =========================================

HEADER_FEATURES = [
    "sender_domain_mismatch",
    "reply_to_mismatch",
    "received_hops_count",
    "has_auth_results",
    "spf_result",
    "dkim_result",
    "has_message_id",
    "has_x_mailer",
]

URL_FEATURES = [
    "url_count",
    "unique_domain_count",
    "ip_url_count",
    "suspicious_tld_count",
    "avg_url_length",
    "at_symbol_url_count",
    "excessive_subdomain_url_count",
    "https_to_http_ratio",
]

DOMAIN_FEATURES = [
    "sender_domain_length",
    "sender_domain_dot_count",
    "sender_domain_has_digits",
    "sender_domain_suspicious_kw_count",
    "is_known_email_provider",
]

FEATURE_COLUMNS = HEADER_FEATURES + URL_FEATURES + DOMAIN_FEATURES
assert len(FEATURE_COLUMNS) == 21


# =========================================
# CONSTANTS
# =========================================

URL_PATTERN = re.compile(r'https?://[^\s<>"\')]+|www\.[^\s<>"\')]+', re.IGNORECASE)
HREF_PATTERN = re.compile(r'href\s*=\s*["\']([^"\']+)["\']', re.IGNORECASE)

SUSPICIOUS_TLDS = {
    ".tk", ".ml", ".ga", ".cf", ".gq", ".xyz",
    ".top", ".click", ".zip", ".buzz", ".work",
    ".info", ".ru", ".cn",
}

SUSPICIOUS_DOMAIN_KEYWORDS = [
    "verify", "account", "update", "secure", "banking", "confirm",
    "login", "password", "signin", "auth",
]

KNOWN_EMAIL_PROVIDERS = {
    "gmail.com", "googlemail.com", "outlook.com", "hotmail.com",
    "live.com", "msn.com", "yahoo.com", "ymail.com",
    "icloud.com", "me.com", "mac.com", "proton.me", "protonmail.com",
    "aol.com", "zoho.com", "gmx.com", "gmx.net", "mail.com",
    "yandex.com", "fastmail.com",
}

MULTI_PART_TLDS = (
    ".co.uk", ".org.uk", ".ac.uk", ".gov.uk",
    ".com.au", ".net.au", ".org.au",
    ".co.in", ".net.in", ".org.in",
    ".co.jp", ".co.nz", ".com.br",
)

EMAIL_ADDR_PATTERN = re.compile(r"\b[\w.+-]+@([\w.-]+\.[a-zA-Z]{2,})\b")


# =========================================
# HELPERS
# =========================================

def _extract_email_domain(header_value):
    """Return lowercase (address, domain) parsed from a header value."""
    if not header_value:
        return "", ""
    _, addr = parseaddr(str(header_value))
    addr = addr.strip().lower()
    if "@" not in addr:
        m = re.search(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}", str(header_value))
        if m:
            addr = m.group(0).lower()
        else:
            return "", ""
    domain = addr.split("@", 1)[1].strip().strip(">").strip(".").lower()
    return addr, domain


def _parse_auth_result(auth_values, scheme):
    """Map SPF/DKIM result text to -1 (fail), 0 (neutral/missing), 1 (pass)."""
    if not auth_values:
        return 0
    combined = " ; ".join(str(v) for v in auth_values).lower()
    pattern = rf"\b{scheme}\s*=\s*(pass|fail|softfail|hardfail|permerror|temperror|invalid|neutral|none)"
    match = re.search(pattern, combined)
    if not match:
        if scheme == "spf":
            # Support standalone Received-SPF: pass/fail headers
            spf_m = re.search(r"\b(pass|fail|softfail|permerror|temperror|neutral|none)\b", combined)
            if spf_m:
                token = spf_m.group(1)
            else:
                return 0
        else:
            return 0
    else:
        token = match.group(1)

    if token == "pass":
        return 1
    if token in {"fail", "softfail", "hardfail", "permerror", "invalid"}:
        return -1
    return 0


def _count_subdomains(domain):
    """Approximate subdomain count accounting for common multi-part TLDs."""
    if not domain:
        return 0
    try:
        ipaddress.ip_address(domain)
        return 0
    except ValueError:
        pass
    parts = [p for p in domain.split(".") if p]
    suffix_parts = 3 if any(domain.endswith(suf) for suf in MULTI_PART_TLDS) else 2
    return max(len(parts) - suffix_parts, 0)


def _extract_body_and_html(msg):
    """Extract combined plain text and HTML from an email.message.EmailMessage."""
    plain_parts = []
    html_parts = []
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            disp = str(part.get_content_disposition() or "")
            if disp == "attachment":
                continue
            try:
                payload = part.get_content()
            except Exception:
                raw = part.get_payload(decode=True) or b""
                payload = raw.decode("utf-8", errors="replace")
            if ctype == "text/plain":
                plain_parts.append(str(payload))
            elif ctype == "text/html":
                html_parts.append(str(payload))
    else:
        ctype = msg.get_content_type()
        try:
            payload = msg.get_content()
        except Exception:
            raw = msg.get_payload(decode=True) or b""
            payload = raw.decode("utf-8", errors="replace")
        if ctype == "text/html":
            html_parts.append(str(payload))
        else:
            plain_parts.append(str(payload))
    return "\n".join(plain_parts), "\n".join(html_parts)


def _strip_html(html_text):
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html_text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _extract_inline_header_fallback(text):
    """Extract header-like fields from plain/flattened email text when RFC headers are absent."""
    headers = {}
    inline_specs = [
        ("From", r"(?i)\bfrom\s*:\s*([^\n]{3,160}?)(?=\s+(?:to|cc|reply-to|return-path|subject|date|received|message-id|x-mailer|authentication-results)\s*:|\n|$)"),
        ("Reply-To", r"(?i)\breply-to\s*:\s*([^\n]{3,160}?)(?=\s+(?:to|cc|from|return-path|subject|date|received|message-id|x-mailer|authentication-results)\s*:|\n|$)"),
        ("Return-Path", r"(?i)\breturn-path\s*:\s*([^\n]{3,160}?)(?=\s+(?:to|cc|from|reply-to|subject|date|received|message-id|x-mailer|authentication-results)\s*:|\n|$)"),
        ("Message-ID", r"(?i)\bmessage-id\s*:\s*([^\s\n]+)"),
        ("X-Mailer", r"(?i)\bx-mailer\s*:\s*([^\n]{2,120}?)(?=\s+(?:to|cc|from|subject|date|message-id|mime-version|content-type)\s*:|\n|$)"),
        ("Authentication-Results", r"(?i)\bauthentication-results\s*:\s*([^\n]{3,400})"),
        ("Received-SPF", r"(?i)\breceived-spf\s*:\s*([^\n]{3,200})"),
    ]
    for name, pat in inline_specs:
        matches = re.findall(pat, text)
        if matches:
            headers[name] = matches
    received_matches = re.findall(r"(?im)(?:^|\s)received\s*:", text)
    if received_matches:
        headers["Received"] = received_matches
    return headers


def _extract_urls(body_text, html_text=""):
    """Collect URLs from plain body and HTML href attributes."""
    urls = URL_PATTERN.findall(body_text or "")
    if html_text:
        for href in HREF_PATTERN.findall(html_text):
            href = href.strip()
            if href.lower().startswith(("http://", "https://", "www.")):
                urls.append(href)
        urls.extend(URL_PATTERN.findall(_strip_html(html_text)))
    return [u.rstrip(".,;:!?)]}>") for u in urls]


def _looks_like_rfc_email(text):
    """Heuristic: check whether raw text begins with standard email header lines."""
    head = "\n".join(str(text).splitlines()[:15])
    header_hits = len(
        re.findall(
            r"(?im)^(from|to|subject|date|received|reply-to|return-path|message-id|x-mailer|authentication-results|received-spf|mime-version)\s*:",
            head,
        )
    )
    return header_hits >= 2


# =========================================
# PUBLIC API
# =========================================

def parse_email_input(raw_input, is_eml_bytes=False):
    """Parse raw `.eml` bytes or pasted email text into headers, body, and html."""
    if is_eml_bytes:
        raw_bytes = raw_input if isinstance(raw_input, (bytes, bytearray)) else str(raw_input).encode("utf-8", errors="replace")
        msg = BytesParser(policy=policy.default).parsebytes(raw_bytes)
        plain, html = _extract_body_and_html(msg)
        headers = {}
        for k in msg.keys():
            headers.setdefault(k, []).append(str(msg.get(k)))
        # Collect multi-value headers accurately
        for multi_k in ("Received", "Authentication-Results", "ARC-Authentication-Results", "Received-SPF"):
            vals = msg.get_all(multi_k)
            if vals:
                headers[multi_k] = [str(v) for v in vals]
        subject = str(msg.get("Subject") or "")
        body = (f"Subject: {subject}\n\n" if subject else "") + (plain or _strip_html(html))
        return headers, body, html, True

    text = str(raw_input or "")
    if _looks_like_rfc_email(text):
        msg = Parser(policy=policy.default).parsestr(text)
        plain, html = _extract_body_and_html(msg)
        headers = {}
        for k in msg.keys():
            headers.setdefault(k, []).append(str(msg.get(k)))
        for multi_k in ("Received", "Authentication-Results", "ARC-Authentication-Results", "Received-SPF"):
            vals = msg.get_all(multi_k)
            if vals:
                headers[multi_k] = [str(v) for v in vals]
        subject = str(msg.get("Subject") or "")
        body = (f"Subject: {subject}\n\n" if subject else "") + (plain or _strip_html(html))
        return headers, body, html, True

    # Plain pasted text (possibly containing inline flattened headers)
    headers = _extract_inline_header_fallback(text)
    return headers, text, "", False


def _get_header_list(headers, key):
    low_key = key.lower()
    for k, v in headers.items():
        if k.lower() == low_key:
            return v if isinstance(v, list) else [v]
    return []


def extract_extended_features(raw_input, is_eml_bytes=False, return_metadata=False):
    """Extract all 21 Table 3.4 features from an email (raw `.eml` or text).

    Returns:
        dict mapping each of FEATURE_COLUMNS (21 keys) to float/int.
        If `return_metadata=True`, returns `(features_dict, metadata_dict)`.
    """
    headers, body_text, html_text, had_rfc_headers = parse_email_input(raw_input, is_eml_bytes=is_eml_bytes)

    # -----------------------------------------
    # 1. EMAIL HEADER FEATURES (8)
    # -----------------------------------------
    from_vals = _get_header_list(headers, "From")
    sender_vals = _get_header_list(headers, "Sender")
    return_path_vals = _get_header_list(headers, "Return-Path")
    reply_to_vals = _get_header_list(headers, "Reply-To")
    received_vals = _get_header_list(headers, "Received")
    auth_vals = _get_header_list(headers, "Authentication-Results") + _get_header_list(headers, "ARC-Authentication-Results")
    spf_header_vals = _get_header_list(headers, "Received-SPF")
    msg_id_vals = _get_header_list(headers, "Message-ID")
    x_mailer_vals = _get_header_list(headers, "X-Mailer") or _get_header_list(headers, "User-Agent")

    from_addr, from_domain = _extract_email_domain(from_vals[0] if from_vals else "")
    _, sender_domain = _extract_email_domain(sender_vals[0] if sender_vals else "")
    _, return_domain = _extract_email_domain(return_path_vals[0] if return_path_vals else "")
    reply_addr, reply_domain = _extract_email_domain(reply_to_vals[0] if reply_to_vals else "")

    compare_domains = [d for d in (sender_domain, return_domain) if d]
    sender_domain_mismatch = int(bool(from_domain) and any(d != from_domain for d in compare_domains))
    reply_to_mismatch = int(bool(from_addr and reply_addr) and (reply_domain != from_domain or reply_addr != from_addr))

    received_hops_count = len(received_vals)
    has_auth_results = int(bool(auth_vals or spf_header_vals))
    spf_result = _parse_auth_result(auth_vals, "spf") if auth_vals else _parse_auth_result(spf_header_vals, "spf")
    if spf_result == 0 and spf_header_vals:
        spf_result = _parse_auth_result(spf_header_vals, "spf")
    dkim_result = _parse_auth_result(auth_vals, "dkim")
    has_message_id = int(bool(msg_id_vals))
    has_x_mailer = int(bool(x_mailer_vals))

    # -----------------------------------------
    # 2. URL ANALYSIS FEATURES (8)
    # -----------------------------------------
    urls = _extract_urls(body_text, html_text)
    url_count = len(urls)
    unique_domains = set()
    ip_url_count = 0
    suspicious_tld_count = 0
    url_lengths = []
    at_symbol_url_count = 0
    excessive_subdomain_url_count = 0
    https_count = 0
    http_count = 0

    for url in urls:
        url_lengths.append(len(url))
        if "@" in url:
            at_symbol_url_count += 1
        try:
            normalized = url if url.lower().startswith(("http://", "https://")) else "http://" + url
            parsed = urlparse(normalized)
            domain = (parsed.hostname or "").lower().strip(".")
            if not domain:
                continue
        except ValueError:
            continue

        unique_domains.add(domain)
        if parsed.scheme.lower() == "https":
            https_count += 1
        elif parsed.scheme.lower() == "http":
            http_count += 1

        try:
            ipaddress.ip_address(domain)
            ip_url_count += 1
        except ValueError:
            pass

        if any(domain.endswith(tld) for tld in SUSPICIOUS_TLDS):
            suspicious_tld_count += 1

        if _count_subdomains(domain) > 3:
            excessive_subdomain_url_count += 1

    avg_url_length = round(sum(url_lengths) / len(url_lengths), 4) if url_lengths else 0.0
    if http_count > 0:
        https_to_http_ratio = round(https_count / http_count, 4)
    elif https_count > 0:
        https_to_http_ratio = float(https_count)
    else:
        https_to_http_ratio = 0.0

    # -----------------------------------------
    # 3. DOMAIN REPUTATION FEATURES (5)
    # -----------------------------------------
    # Primary: sender domain from `From:` header; fallback: none (kept strictly neutral at 0)
    sender_domain_length = len(from_domain)
    sender_domain_dot_count = from_domain.count(".") if from_domain else 0
    sender_domain_has_digits = int(any(c.isdigit() for c in from_domain)) if from_domain else 0
    sender_domain_suspicious_kw_count = (
        sum(kw in from_domain for kw in SUSPICIOUS_DOMAIN_KEYWORDS) if from_domain else 0
    )
    is_known_email_provider = int(from_domain in KNOWN_EMAIL_PROVIDERS) if from_domain else 0

    features = {
        # Email Header (8)
        "sender_domain_mismatch": sender_domain_mismatch,
        "reply_to_mismatch": reply_to_mismatch,
        "received_hops_count": received_hops_count,
        "has_auth_results": has_auth_results,
        "spf_result": spf_result,
        "dkim_result": dkim_result,
        "has_message_id": has_message_id,
        "has_x_mailer": has_x_mailer,
        # URL Analysis (8)
        "url_count": url_count,
        "unique_domain_count": len(unique_domains),
        "ip_url_count": ip_url_count,
        "suspicious_tld_count": suspicious_tld_count,
        "avg_url_length": avg_url_length,
        "at_symbol_url_count": at_symbol_url_count,
        "excessive_subdomain_url_count": excessive_subdomain_url_count,
        "https_to_http_ratio": https_to_http_ratio,
        # Domain Reputation (5)
        "sender_domain_length": sender_domain_length,
        "sender_domain_dot_count": sender_domain_dot_count,
        "sender_domain_has_digits": sender_domain_has_digits,
        "sender_domain_suspicious_kw_count": sender_domain_suspicious_kw_count,
        "is_known_email_provider": is_known_email_provider,
    }

    if not return_metadata:
        return features

    metadata = {
        "had_rfc_headers": had_rfc_headers,
        "body_text": body_text,
        "from_address": from_addr,
        "from_domain": from_domain,
        "reply_to_address": reply_addr,
        "return_path_domain": return_domain,
        "x_mailer": x_mailer_vals[0].strip() if x_mailer_vals else "",
        "unique_domains": sorted(unique_domains),
        "https_count": https_count,
        "http_count": http_count,
        "urls": urls,
    }
    return features, metadata


def summarize_risk_flags(features, metadata=None):
    """Return human-readable security observations derived from the 21 features."""
    flags = []
    if features["sender_domain_mismatch"]:
        flags.append("Sender / Return-Path domain mismatch detected.")
    if features["reply_to_mismatch"]:
        flags.append("Reply-To address differs from From address.")
    if features["spf_result"] == -1:
        flags.append("SPF validation FAILED.")
    if features["dkim_result"] == -1:
        flags.append("DKIM verification FAILED.")
    if features["ip_url_count"] > 0:
        flags.append(f"{features['ip_url_count']} IP-based URL(s) detected.")
    if features["suspicious_tld_count"] > 0:
        flags.append(f"{features['suspicious_tld_count']} URL(s) use suspicious TLD(s) (e.g., .tk/.ml/.ga/.xyz).")
    if features["at_symbol_url_count"] > 0:
        flags.append(f"{features['at_symbol_url_count']} URL(s) contain '@' obfuscation.")
    if features["excessive_subdomain_url_count"] > 0:
        flags.append(f"{features['excessive_subdomain_url_count']} URL(s) have >3 subdomains.")
    if features["sender_domain_has_digits"]:
        flags.append("Sender domain contains numeric characters.")
    if features["sender_domain_suspicious_kw_count"] > 0:
        flags.append("Sender domain contains phishing-related keyword(s).")
    if metadata and metadata.get("had_rfc_headers") and not features["has_message_id"]:
        flags.append("Message-ID header is missing from raw email headers.")
    return flags
