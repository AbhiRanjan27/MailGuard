from datetime import timedelta

from django.db.models import Count, Q
from django.db.models.functions import TruncDate
from django.utils import timezone
from drf_spectacular.utils import extend_schema
from rest_framework import permissions
from rest_framework.response import Response
from rest_framework.views import APIView

from history.serializers import ScanHistoryListSerializer
from scanner.models import EmailScan


class DashboardAnalyticsView(APIView):
    """Returns 100% live database analytics scoped to the authenticated user (no hardcoded stats)."""

    permission_classes = [permissions.IsAuthenticated]

    @extend_schema(summary="Real database dashboard statistics and 7-day detection trends")
    def get(self, request):
        qs = EmailScan.objects.filter(user=request.user)

        totals = qs.aggregate(
            total_emails=Count("id"),
            legitimate=Count("id", filter=Q(classification=EmailScan.Classification.SAFE)),
            phishing=Count("id", filter=Q(classification=EmailScan.Classification.PHISHING)),
            suspicious=Count("id", filter=Q(classification=EmailScan.Classification.SUSPICIOUS)),
        )
        total = totals["total_emails"] or 0

        def pct(n):
            return round((n / total) * 100, 1) if total else 0.0

        # Last 7 days trend
        today = timezone.now().date()
        start_date = today - timedelta(days=6)
        daily_rows = (
            qs.filter(created_at__date__gte=start_date)
            .annotate(day=TruncDate("created_at"))
            .values("day")
            .annotate(
                legitimate=Count("id", filter=Q(classification=EmailScan.Classification.SAFE)),
                threats=Count("id", filter=~Q(classification=EmailScan.Classification.SAFE)),
            )
        )
        row_map = {str(r["day"]): r for r in daily_rows}
        trends = []
        for i in range(6, -1, -1):
            d = today - timedelta(days=i)
            key = str(d)
            r = row_map.get(key, {})
            trends.append({
                "date": key,
                "legitimate": r.get("legitimate", 0),
                "threats": r.get("threats", 0),
            })

        recent_qs = qs.select_related("result")[:10]

        return Response({
            "total_emails_analyzed": total,
            "total_legitimate": totals["legitimate"],
            "total_phishing": totals["phishing"],
            "total_suspicious": totals["suspicious"],
            "distribution": {
                "legitimate_pct": pct(totals["legitimate"]),
                "phishing_pct": pct(totals["phishing"]),
                "suspicious_pct": pct(totals["suspicious"]),
            },
            "trends": trends,
            "recent_activity": ScanHistoryListSerializer(recent_qs, many=True).data,
        })
