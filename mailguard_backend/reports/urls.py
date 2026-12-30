from django.urls import path
from reports.views import ScanReportPDFView

urlpatterns = [
    path("<int:scan_id>/", ScanReportPDFView.as_view(), name="report-pdf"),
]
