from django.urls import path
from history.views import ScanHistoryDetailView, ScanHistoryListView

urlpatterns = [
    path("", ScanHistoryListView.as_view(), name="history-list"),
    path("<int:scan_id>/", ScanHistoryDetailView.as_view(), name="history-detail"),
]
