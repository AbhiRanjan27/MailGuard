from django.conf import settings
from django.db import models


class EmailScan(models.Model):
    """Stores email scan metadata and real ML results without persisting full sensitive email bodies."""

    class Classification(models.TextChoices):
        PHISHING = "PHISHING", "Phishing"
        SUSPICIOUS = "SUSPICIOUS", "Suspicious"
        SAFE = "SAFE", "Legitimate"

    class SourceType(models.TextChoices):
        TEXT = "TEXT", "Manual / Raw Text"
        EML_UPLOAD = "EML_UPLOAD", "Uploaded .eml File"

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="email_scans",
        null=True,
        blank=True,
        db_index=True,
    )
    source_type = models.CharField(
        max_length=16, choices=SourceType.choices, default=SourceType.TEXT
    )
    filename = models.CharField(max_length=255, blank=True, default="")
    sender = models.CharField(max_length=255, blank=True, default="", db_index=True)
    subject = models.CharField(max_length=500, blank=True, default="", db_index=True)
    model_mode = models.CharField(max_length=40, default="super_ensemble")
    model_label = models.CharField(max_length=120, default="Super-Ensemble (All 7 Models)")

    # Exact ML outputs
    verdict = models.CharField(max_length=16, db_index=True)  # "PHISHING" or "SAFE"
    classification = models.CharField(
        max_length=16, choices=Classification.choices, default=Classification.SAFE, db_index=True
    )
    phishing_pct = models.FloatField()
    safe_pct = models.FloatField()
    risk_score = models.PositiveSmallIntegerField()  # rounded phishing_pct (0..100)
    threshold = models.FloatField(default=0.50)
    phishing_votes = models.PositiveSmallIntegerField(default=0)
    total_models = models.PositiveSmallIntegerField(default=0)
    had_rfc_headers = models.BooleanField(default=False)

    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["user", "-created_at"]),
            models.Index(fields=["classification", "-created_at"]),
        ]

    def __str__(self):
        return f"Scan #{self.pk} [{self.classification}] {self.sender or 'unknown'}"


class DetectionResult(models.Model):
    """Stores structured ML breakdown, extracted 21 features, metadata, and risk indicators."""

    scan = models.OneToOneField(
        EmailScan, on_delete=models.CASCADE, related_name="result"
    )
    groups_json = models.JSONField(default=dict)
    breakdown_json = models.JSONField(default=list)
    features_json = models.JSONField(default=dict)
    metadata_json = models.JSONField(default=dict)
    risk_flags_json = models.JSONField(default=list)
    recommendations_json = models.JSONField(default=list)

    def __str__(self):
        return f"DetectionResult for Scan #{self.scan_id}"
