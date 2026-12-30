"""Safe email parsing and forensic header extraction service.

Security guarantees:
  - Never executes attachments, macros, or embedded HTML/JS.
  - Validates .eml/.txt extension and file size.
  - Strictly distinguishes authentication status: Passed / Failed / Not available / Not verified.
  - Never claims a domain is safe simply because headers are present.
"""

import os
import re
from email import policy
from email.parser import BytesParser, Parser

from django.conf import settings

ALLOWED_EXTENSIONS = {".eml", ".txt"}


def validate_eml_upload(uploaded_file):
    """Validate uploaded email file extension, size, and non-empty bytes."""
    name = getattr(uploaded_file, "name", "") or ""
    ext = os.path.splitext(name)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported file type. Only .eml and .txt email files are accepted.")

    max_bytes = settings.MAX_EML_UPLOAD_BYTES
    if uploaded_file.size > max_bytes:
        raise ValueError(f"File exceeds maximum allowed size of {settings.MAX_EML_UPLOAD_MB} MB.")

    raw_bytes = uploaded_file.read()
    if not raw_bytes or not raw_bytes.strip():
        raise ValueError("Uploaded email file is empty.")

    return raw_bytes, os.path.basename(name)[:255]


def _classify_auth_header(values, scheme):
    """Accurately classify SPF / DKIM / DMARC status from actual header text.

    Returns one of: "Passed", "Failed", "Not verified", "Not available".
    """
    if not values:
        return {"status": "Not available", "detail": f"No {scheme.upper()} result header present."}

    combined = " ; ".join(str(v) for v in values)
    low = combined.lower()

    m = re.search(
        rf"\b{scheme}\s*=\s*(pass|fail|softfail|hardfail|permerror|temperror|invalid|neutral|none|bestguesspass)",
        low,
    )
    if not m and scheme == "spf":
        # Standalone Received-SPF header (e.g. "Received-SPF: fail (...)")
        m = re.search(r"^\s*(pass|fail|softfail|permerror|temperror|neutral|none)\b", low)

    if not m:
        if scheme in low:
            return {
                "status": "Not verified",
                "detail": f"{scheme.upper()} referenced in header, but no conclusive pass/fail token found.",
            }
        return {"status": "Not available", "detail": f"No {scheme.upper()} result recorded."}

    token = m.group(1)
    if token == "pass":
        return {
            "status": "Passed",
            "detail": f"Header reports {scheme.upper()}={token} (not independently re-verified via live DNS).",
        }
    if token in {"fail", "softfail", "hardfail", "permerror", "invalid"}:
        return {"status": "Failed", "detail": f"Header reports {scheme.upper()}={token}."}
    return {"status": "Not verified", "detail": f"Header reports {scheme.upper()}={token}."}


def extract_forensics(raw_input, is_eml_bytes=False):
    """Extract RFC 5322 forensic headers and strict authentication statuses."""
    if is_eml_bytes:
        raw_bytes = raw_input if isinstance(raw_input, (bytes, bytearray)) else str(raw_input).encode("utf-8", errors="replace")
        msg = BytesParser(policy=policy.default).parsebytes(raw_bytes)
    else:
        text = str(raw_input or "")
        msg = Parser(policy=policy.default).parsestr(text)

    auth_results = msg.get_all("Authentication-Results") or []
    arc_auth = msg.get_all("ARC-Authentication-Results") or []
    received_spf = msg.get_all("Received-SPF") or []
    dkim_sig = msg.get_all("DKIM-Signature") or []
    received_hops = msg.get_all("Received") or []

    all_auth = [str(v) for v in (auth_results + arc_auth)]
    spf_sources = all_auth + [str(v) for v in received_spf]

    spf_info = _classify_auth_header(spf_sources, "spf")
    dkim_info = _classify_auth_header(all_auth, "dkim")
    if dkim_info["status"] == "Not available" and dkim_sig:
        dkim_info = {
            "status": "Not verified",
            "detail": "DKIM-Signature header is present, but no Authentication-Results verification was found.",
        }
    dmarc_info = _classify_auth_header(all_auth, "dmarc")

    return {
        "from": str(msg.get("From") or ""),
        "to": str(msg.get("To") or ""),
        "reply_to": str(msg.get("Reply-To") or ""),
        "return_path": str(msg.get("Return-Path") or ""),
        "subject": str(msg.get("Subject") or ""),
        "date": str(msg.get("Date") or ""),
        "message_id": str(msg.get("Message-ID") or ""),
        "x_mailer": str(msg.get("X-Mailer") or msg.get("User-Agent") or ""),
        "received_count": len(received_hops),
        "received_headers": [str(h) for h in received_hops],
        "authentication_results_present": bool(all_auth or received_spf),
        "spf": spf_info,
        "dkim": dkim_info,
        "dmarc": dmarc_info,
        "note": (
            "Authentication statuses reflect header records only; live DNS/cryptographic "
            "re-verification is not performed by this offline analyzer."
        ),
    }
