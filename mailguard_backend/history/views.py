from django.db.models import Q
from django.utils.dateparse import parse_date
from drf_spectacular.utils import extend_schema
from rest_framework import generics, permissions

from accounts.permissions import IsScanOwner
from history.serializers import (
    ScanHistoryDetailSerializer,
    ScanHistoryListSerializer,
)
from scanner.models import EmailScan


class ScanHistoryListView(generics.ListAPIView):
    """List scan history strictly scoped to the authenticated user with search, filters, and pagination."""

    permission_classes = [permissions.IsAuthenticated]
    serializer_class = ScanHistoryListSerializer

    @extend_schema(summary="List authenticated user's scan history (search, filter, date range, paginate)")
    def get(self, request, *args, **kwargs):
        return super().get(request, *args, **kwargs)

    def get_queryset(self):
        qs = EmailScan.objects.filter(user=self.request.user).select_related("result")

        search = (self.request.query_params.get("search") or "").strip()
        if search:
            qs = qs.filter(
                Q(sender__icontains=search)
                | Q(subject__icontains=search)
                | Q(filename__icontains=search)
            )

        classification = (self.request.query_params.get("classification") or "").strip().upper()
        if classification == "LEGITIMATE":
            classification = "SAFE"
        if classification in {"PHISHING", "SUSPICIOUS", "SAFE"}:
            qs = qs.filter(classification=classification)

        date_from = parse_date(self.request.query_params.get("date_from") or "")
        if date_from:
            qs = qs.filter(created_at__date__gte=date_from)

        date_to = parse_date(self.request.query_params.get("date_to") or "")
        if date_to:
            qs = qs.filter(created_at__date__lte=date_to)

        return qs


class ScanHistoryDetailView(generics.RetrieveDestroyAPIView):
    """Retrieve or delete a single scan record owned by the authenticated user."""

    permission_classes = [permissions.IsAuthenticated, IsScanOwner]
    serializer_class = ScanHistoryDetailSerializer
    lookup_url_kwarg = "scan_id"

    def get_queryset(self):
        return EmailScan.objects.filter(user=self.request.user).select_related("result")
