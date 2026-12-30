"""Orchestrates MailGuard's existing ML adapter and stores real scan records via Django ORM."""

import math

from ml_integration.model_adapter import get_model_adapter
from scanner.models import DetectionResult, EmailScan


def validate_phishing_percentage(phishing_pct):
    """Ensure model phishing probability percentage is finite and within [0, 100]."""
    if phishing_pct is None or isinstance(phishing_pct, bool):
        raise ValueError("Model did not return a valid phishing probability percentage.")
    val = float(phishing_pct)
    if not math.isfinite(val) or val < 0.0 or val > 100.0:
        raise ValueError(f"Phishing probability percentage out of range [0, 100]: {val}")
    return round(val, 2)


def classify_phishing_percentage(phishing_pct):
    """Map actual model phishing probability (%) to final classification.

    Rules:
      - < 40%         -> LEGITIMATE (DB code: SAFE)
      - 40% to 60%    -> SUSPICIOUS (inclusive)
      - > 60%         -> PHISHING
    """
    pct = validate_phishing_percentage(phishing_pct)
    if pct > 60.0:
        return EmailScan.Classification.PHISHING, "Phishing", "PHISHING"
    if pct >= 40.0:
        return EmailScan.Classification.SUSPICIOUS, "Suspicious", "SUSPICIOUS"
    return EmailScan.Classification.SAFE, "Legitimate", "LEGITIMATE"


def _build_recommendations(classification, risk_flags):
    if classification == EmailScan.Classification.PHISHING:
        recs = [
            "Do not click any links, open attachments, or enter credentials.",
            "Report this email to your security team or IT administrator.",
            "Verify the sender independently via a known phone number or official portal.",
        ]
    elif classification == EmailScan.Classification.SUSPICIOUS:
        recs = [
            "Treat this email with caution — phishing probability falls in the 40%–60% suspicious range.",
            "Verify sender headers and inspect destination URLs before clicking.",
        ]
    else:
        recs = [
            "No immediate phishing threat detected (< 40% phishing probability).",
            "Continue exercising normal caution with unexpected payment or credential requests.",
        ]
    if any("SPF" in f or "DKIM" in f for f in risk_flags):
        recs.append("Email authentication checks reported failures — do not trust the displayed From address.")
    return recs


def run_and_store_scan(
    raw_input,
    *,
    mode="super_ensemble",
    is_eml_bytes=False,
    user=None,
    sender_override="",
    subject_override="",
    filename="",
):
    """Call existing ML model adapter, persist EmailScan + DetectionResult, and return structured dict."""
    adapter = get_model_adapter()
    ml_output = adapter.analyze(raw_input, mode=mode, is_eml_bytes=is_eml_bytes)

    phishing_pct = validate_phishing_percentage(ml_output.get("phishing_pct"))
    safe_pct = round(100.0 - phishing_pct, 2)
    classification_db, prediction_label, classification_code = classify_phishing_percentage(phishing_pct)
    recommendations = _build_recommendations(classification_db, ml_output["risk_flags"])
    sender = ml_output["metadata"]["from_address"] or sender_override or ""
    subject = (subject_override or filename or "").strip()[:500]
    risk_score = int(round(phishing_pct))

    scan = EmailScan.objects.create(
        user=user if (user and user.is_authenticated) else None,
        source_type=EmailScan.SourceType.EML_UPLOAD if is_eml_bytes else EmailScan.SourceType.TEXT,
        filename=filename[:255],
        sender=sender[:255],
        subject=subject,
        model_mode=ml_output["mode"],
        model_label=ml_output["mode_info"]["label"],
        verdict=classification_code,
        classification=classification_db,
        phishing_pct=phishing_pct,
        safe_pct=safe_pct,
        risk_score=risk_score,
        threshold=ml_output["threshold"],
        phishing_votes=ml_output["phishing_votes"],
        total_models=ml_output["total_models"],
        had_rfc_headers=bool(ml_output["metadata"]["had_rfc_headers"]),
    )

    DetectionResult.objects.create(
        scan=scan,
        groups_json=ml_output["groups"],
        breakdown_json=ml_output["breakdown"],
        features_json=ml_output["features"],
        metadata_json=ml_output["metadata"],
        risk_flags_json=ml_output["risk_flags"],
        recommendations_json=recommendations,
    )

    if classification_code == "PHISHING":
        message = f"Phishing email detected ({phishing_pct:.2f}% phishing probability)."
    elif classification_code == "SUSPICIOUS":
        message = f"Suspicious email detected ({phishing_pct:.2f}% phishing probability, 40%–60% range)."
    else:
        message = f"Legitimate email detected ({phishing_pct:.2f}% phishing probability)."

    result = dict(ml_output)
    result["phishing_pct"] = phishing_pct
    result["safe_pct"] = safe_pct
    result["verdict"] = classification_code

    return {
        "success": True,
        "scan_id": scan.pk,
        "timestamp": scan.created_at.isoformat(),
        "prediction": prediction_label,
        "classification": classification_code,
        "classification_rules": {
            "legitimate": "< 40%",
            "suspicious": "40% - 60%",
            "phishing": "> 60%",
        },
        "phishing_percentage": phishing_pct,
        "safe_percentage": safe_pct,
        "risk_score": risk_score,
        "message": message,
        "sender": sender,
        "subject": subject,
        "filename": filename,
        "analysis": {
            "indicators": ml_output["risk_flags"],
            "recommendations": recommendations,
        },
        **result,
    }
