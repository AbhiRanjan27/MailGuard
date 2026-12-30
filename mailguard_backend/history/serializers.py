from rest_framework import serializers
from scanner.models import EmailScan


class ScanHistoryListSerializer(serializers.ModelSerializer):
    scan_id = serializers.IntegerField(source="id", read_only=True)
    prediction = serializers.SerializerMethodField()
    risk_flags_count = serializers.SerializerMethodField()

    class Meta:
        model = EmailScan
        fields = (
            "scan_id",
            "source_type",
            "filename",
            "sender",
            "subject",
            "model_mode",
            "model_label",
            "verdict",
            "classification",
            "prediction",
            "phishing_pct",
            "safe_pct",
            "risk_score",
            "threshold",
            "phishing_votes",
            "total_models",
            "had_rfc_headers",
            "risk_flags_count",
            "created_at",
        )

    def get_prediction(self, obj):
        mapping = {
            "PHISHING": "Phishing",
            "SUSPICIOUS": "Suspicious",
            "SAFE": "Legitimate",
        }
        return mapping.get(obj.classification, "Legitimate")

    def get_risk_flags_count(self, obj):
        res = getattr(obj, "result", None)
        return len(res.risk_flags_json) if res else 0


class ScanHistoryDetailSerializer(ScanHistoryListSerializer):
    groups = serializers.SerializerMethodField()
    breakdown = serializers.SerializerMethodField()
    features = serializers.SerializerMethodField()
    metadata = serializers.SerializerMethodField()
    risk_flags = serializers.SerializerMethodField()
    recommendations = serializers.SerializerMethodField()

    class Meta(ScanHistoryListSerializer.Meta):
        fields = ScanHistoryListSerializer.Meta.fields + (
            "groups",
            "breakdown",
            "features",
            "metadata",
            "risk_flags",
            "recommendations",
        )

    def get_groups(self, obj):
        res = getattr(obj, "result", None)
        return res.groups_json if res else {}

    def get_breakdown(self, obj):
        res = getattr(obj, "result", None)
        return res.breakdown_json if res else []

    def get_features(self, obj):
        res = getattr(obj, "result", None)
        return res.features_json if res else {}

    def get_metadata(self, obj):
        res = getattr(obj, "result", None)
        return res.metadata_json if res else {}

    def get_risk_flags(self, obj):
        res = getattr(obj, "result", None)
        return res.risk_flags_json if res else []

    def get_recommendations(self, obj):
        res = getattr(obj, "result", None)
        return res.recommendations_json if res else []
