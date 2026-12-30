from drf_spectacular.utils import extend_schema
from rest_framework import permissions, status
from rest_framework.parsers import FormParser, JSONParser, MultiPartParser
from rest_framework.response import Response
from rest_framework.throttling import AnonRateThrottle, UserRateThrottle
from rest_framework.views import APIView

from ml_integration.model_adapter import get_model_adapter
from scanner.serializers import (
    AnalyzeEmailSerializer,
    ForensicsSerializer,
    UploadEmailSerializer,
)
from scanner.services.detection_service import run_and_store_scan
from scanner.services.email_parser import extract_forensics, validate_eml_upload


class ScanAnonThrottle(AnonRateThrottle):
    scope = "scan_anon"


class ScanUserThrottle(UserRateThrottle):
    scope = "scan_user"


class HealthView(APIView):
    permission_classes = [permissions.AllowAny]

    @extend_schema(summary="Backend health & ML model status")
    def get(self, request):
        return Response(get_model_adapter().health())


class AnalyzeEmailView(APIView):
    permission_classes = [permissions.AllowAny]
    throttle_classes = [ScanAnonThrottle, ScanUserThrottle]
    parser_classes = [JSONParser, FormParser, MultiPartParser]

    @extend_schema(
        request=AnalyzeEmailSerializer,
        summary="Analyze email text or raw RFC 5322 headers using existing MailGuard ML models",
    )
    def post(self, request):
        serializer = AnalyzeEmailSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        raw_input = serializer.build_raw_input()
        mode = serializer.validated_data.get("mode", "super_ensemble")
        sender = serializer.validated_data.get("sender", "")
        subject = serializer.validated_data.get("subject", "")

        try:
            result = run_and_store_scan(
                raw_input,
                mode=mode,
                is_eml_bytes=False,
                user=request.user,
                sender_override=sender,
                subject_override=subject,
            )
            return Response(result, status=status.HTTP_200_OK)
        except Exception:
            return Response(
                {"success": False, "error": "Unable to complete email analysis right now."},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )


class UploadEmailView(APIView):
    permission_classes = [permissions.AllowAny]
    throttle_classes = [ScanAnonThrottle, ScanUserThrottle]
    parser_classes = [MultiPartParser, FormParser]

    @extend_schema(
        request=UploadEmailSerializer,
        summary="Upload and safely analyze a raw .eml email file",
    )
    def post(self, request):
        serializer = UploadEmailSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        uploaded_file = serializer.validated_data["file"]
        mode = serializer.validated_data.get("mode", "super_ensemble")

        try:
            raw_bytes, safe_filename = validate_eml_upload(uploaded_file)
        except ValueError as exc:
            return Response({"success": False, "error": str(exc)}, status=status.HTTP_400_BAD_REQUEST)

        try:
            forensics = extract_forensics(raw_bytes, is_eml_bytes=True)
            result = run_and_store_scan(
                raw_bytes,
                mode=mode,
                is_eml_bytes=True,
                user=request.user,
                sender_override=forensics.get("from", ""),
                subject_override=forensics.get("subject", "") or safe_filename,
                filename=safe_filename,
            )
            result["forensics"] = forensics
            return Response(result, status=status.HTTP_200_OK)
        except Exception:
            return Response(
                {"success": False, "error": "Unable to parse or analyze uploaded email file."},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )


class ForensicsView(APIView):
    permission_classes = [permissions.AllowAny]
    throttle_classes = [ScanAnonThrottle, ScanUserThrottle]
    parser_classes = [JSONParser, MultiPartParser, FormParser]

    @extend_schema(
        request=ForensicsSerializer,
        summary="Extract RFC 5322 email header forensics and SPF/DKIM/DMARC statuses",
    )
    def post(self, request):
        serializer = ForensicsSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        uploaded = serializer.validated_data.get("file")
        if uploaded is not None:
            try:
                raw_bytes, _ = validate_eml_upload(uploaded)
            except ValueError as exc:
                return Response({"success": False, "error": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
            data = extract_forensics(raw_bytes, is_eml_bytes=True)
        else:
            raw_text = serializer.validated_data.get("raw_email") or serializer.validated_data.get("text")
            data = extract_forensics(raw_text, is_eml_bytes=False)

        return Response({"success": True, "forensics": data}, status=status.HTTP_200_OK)
