from rest_framework import serializers


class AnalyzeEmailSerializer(serializers.Serializer):
    sender = serializers.CharField(max_length=255, required=False, allow_blank=True, default="")
    subject = serializers.CharField(max_length=500, required=False, allow_blank=True, default="")
    body = serializers.CharField(required=False, allow_blank=True, default="")
    text = serializers.CharField(required=False, allow_blank=True, default="")
    raw_email = serializers.CharField(required=False, allow_blank=True, default="")
    mode = serializers.CharField(max_length=40, required=False, default="super_ensemble")

    def validate(self, attrs):
        combined = attrs.get("raw_email") or attrs.get("text") or attrs.get("body") or ""
        if not combined.strip():
            raise serializers.ValidationError("Provide email body, text, or raw_email content.")
        return attrs

    def build_raw_input(self):
        data = self.validated_data
        if data.get("raw_email") and data["raw_email"].strip():
            return data["raw_email"].strip()
        text = (data.get("text") or data.get("body") or "").strip()
        sender = (data.get("sender") or "").strip()
        subject = (data.get("subject") or "").strip()
        has_raw_from = "\n" in text[:400] and any(
            line.lower().startswith("from:") for line in text.splitlines()[:6]
        )
        if not has_raw_from and (sender or subject):
            hdr = []
            if sender:
                hdr.append(f"From: {sender}")
            if subject:
                hdr.append(f"Subject: {subject}")
            return "\n".join(hdr) + "\n\n" + text
        return text


class UploadEmailSerializer(serializers.Serializer):
    file = serializers.FileField()
    mode = serializers.CharField(max_length=40, required=False, default="super_ensemble")


class ForensicsSerializer(serializers.Serializer):
    raw_email = serializers.CharField(required=False, allow_blank=True, default="")
    text = serializers.CharField(required=False, allow_blank=True, default="")
    file = serializers.FileField(required=False)

    def validate(self, attrs):
        if not attrs.get("file") and not (attrs.get("raw_email") or attrs.get("text") or "").strip():
            raise serializers.ValidationError("Provide raw_email, text, or upload a .eml file.")
        return attrs
