import mimetypes
from pathlib import Path

from django.conf import settings
from django.contrib import admin
from django.http import FileResponse, Http404
from django.urls import include, path
from drf_spectacular.views import SpectacularAPIView, SpectacularSwaggerView

from scanner.views import AnalyzeEmailView, HealthView


def serve_frontend(request, asset_path="index.html"):
    """Serve the existing untouched HTML/CSS/JS frontend directly from ../frontend/."""
    target = (Path(settings.FRONTEND_DIR) / asset_path).resolve()
    root = Path(settings.FRONTEND_DIR).resolve()
    if root not in target.parents and target != root:
        raise Http404("Not found")
    if not target.is_file():
        raise Http404("Not found")
    ctype, _ = mimetypes.guess_type(str(target))
    return FileResponse(open(target, "rb"), content_type=ctype or "application/octet-stream")


urlpatterns = [
    path("admin/", admin.site.urls),
    # OpenAPI / Swagger Docs
    path("api/schema/", SpectacularAPIView.as_view(), name="api-schema"),
    path("api/docs/", SpectacularSwaggerView.as_view(url_name="api-schema"), name="api-docs"),
    # Health & backwards-compatible endpoint for existing frontend
    path("api/health", HealthView.as_view(), name="api-health"),
    path("api/health/", HealthView.as_view(), name="api-health-slash"),
    path("api/analyze", AnalyzeEmailView.as_view(), name="api-analyze-compat"),
    # Canonical modular Django API routes
    path("api/auth/", include("accounts.urls")),
    path("api/scanner/", include("scanner.urls")),
    path("api/history/", include("history.urls")),
    path("api/analytics/", include("analytics.urls")),
    path("api/reports/", include("reports.urls")),
    # Existing frontend assets served at /
    path("", serve_frontend, {"asset_path": "index.html"}, name="frontend-index"),
    path("styles.css", serve_frontend, {"asset_path": "styles.css"}, name="frontend-css"),
    path("app.js", serve_frontend, {"asset_path": "app.js"}, name="frontend-js"),
    path("favicon.ico", serve_frontend, {"asset_path": "assets/mailguard-favicon-32.png"}, name="frontend-favicon"),
    path("assets/<path:asset_path>", lambda req, asset_path: serve_frontend(req, f"assets/{asset_path}"), name="frontend-assets"),
]
