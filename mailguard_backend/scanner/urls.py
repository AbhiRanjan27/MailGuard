from django.urls import path
from scanner.views import AnalyzeEmailView, ForensicsView, UploadEmailView

urlpatterns = [
    path("analyze/", AnalyzeEmailView.as_view(), name="scanner-analyze"),
    path("upload/", UploadEmailView.as_view(), name="scanner-upload"),
    path("forensics/", ForensicsView.as_view(), name="scanner-forensics"),
]
