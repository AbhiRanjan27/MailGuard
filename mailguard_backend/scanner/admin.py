from django.contrib import admin
from scanner.models import DetectionResult, EmailScan


class DetectionResultInline(admin.StackedInline):
    model = DetectionResult
    extra = 0
    readonly_fields = (
        "groups_json", "breakdown_json", "features_json",
        "metadata_json", "risk_flags_json", "recommendations_json",
    )


@admin.register(EmailScan)
class EmailScanAdmin(admin.ModelAdmin):
    list_display = ("id", "classification", "verdict", "risk_score", "sender", "subject", "user", "created_at")
    list_filter = ("classification", "verdict", "source_type", "model_mode", "had_rfc_headers")
    search_fields = ("sender", "subject", "filename")
    readonly_fields = ("created_at",)
    inlines = [DetectionResultInline]
