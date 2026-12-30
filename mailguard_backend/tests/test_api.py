"""Automated Django REST API test suite for MailGuard backend."""

from unittest.mock import MagicMock, patch

from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from rest_framework import status
from rest_framework.test import APIClient

from scanner.models import EmailScan

User = get_user_model()


def _fake_ml_output(verdict="PHISHING", pct=94.5, flags=None):
    return {
        "mode": "super_ensemble",
        "mode_info": {
            "label": "Super-Ensemble (All 7 Models)",
            "summary": "60% Keras Soft Voting + 25% BERT + 15% RoBERTa",
            "test_acc": 98.94,
            "test_f1": 98.59,
            "test_auc": 99.93,
            "ext_v4_acc": 75.85,
            "ext_v4_auc": 88.70,
        },
        "threshold": 0.50,
        "verdict": verdict,
        "phishing_pct": pct,
        "safe_pct": round(100.0 - pct, 2),
        "phishing_votes": 8 if verdict == "PHISHING" else 0,
        "total_models": 8,
        "groups": {
            "super_ensemble": pct,
            "extended21": pct,
            "keras_soft_voting": pct,
            "bert": pct,
            "roberta": pct,
        },
        "breakdown": [
            {
                "model": "CNN",
                "family": "Keras (CPU)",
                "features": "Text",
                "phishing_pct": pct,
                "safe_pct": round(100.0 - pct, 2),
                "vote": verdict,
            }
        ],
        "features": {"header": {"spf_result": -1 if verdict == "PHISHING" else 1}, "url": {}, "domain": {}},
        "metadata": {
            "had_rfc_headers": True,
            "from_address": "alert@evil.tk" if verdict == "PHISHING" else "alex@gmail.com",
            "from_domain": "evil.tk" if verdict == "PHISHING" else "gmail.com",
            "reply_to_address": "",
            "return_path_domain": "",
            "x_mailer": "",
            "url_count": 1,
            "unique_domains": ["evil.tk"] if verdict == "PHISHING" else ["gmail.com"],
            "https_count": 0,
            "http_count": 1,
        },
        "risk_flags": flags if flags is not None else (["SPF validation FAILED."] if verdict == "PHISHING" else []),
    }


class MailGuardAPITests(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.u1 = User.objects.create_user(username="alice", email="alice@example.com", password="StrongPassword!123")
        self.u2 = User.objects.create_user(username="bob", email="bob@example.com", password="StrongPassword!456")

    def test_auth_lifecycle(self):
        # Register
        r = self.client.post("/api/auth/register/", {
            "username": "charlie",
            "email": "charlie@example.com",
            "first_name": "Charlie",
            "last_name": "Tester",
            "password": "ComplexPassword!99",
            "password_confirm": "ComplexPassword!99",
        }, format="json")
        self.assertEqual(r.status_code, status.HTTP_201_CREATED)
        access = r.data["tokens"]["access"]
        refresh = r.data["tokens"]["refresh"]

        # Profile requires auth
        self.assertEqual(self.client.get("/api/auth/profile/").status_code, status.HTTP_401_UNAUTHORIZED)
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {access}")
        prof = self.client.get("/api/auth/profile/")
        self.assertEqual(prof.status_code, status.HTTP_200_OK)
        self.assertEqual(prof.data["username"], "charlie")

        # Change password
        cp = self.client.post("/api/auth/change-password/", {
            "current_password": "ComplexPassword!99",
            "new_password": "EvenNewerPassword!88",
        }, format="json")
        self.assertEqual(cp.status_code, status.HTTP_200_OK)

        # Logout blacklists refresh token
        lo = self.client.post("/api/auth/logout/", {"refresh": refresh}, format="json")
        self.assertEqual(lo.status_code, status.HTTP_200_OK)
        self.assertEqual(
            self.client.post("/api/auth/refresh/", {"refresh": refresh}, format="json").status_code,
            status.HTTP_401_UNAUTHORIZED,
        )

    def test_private_endpoints_block_anonymous(self):
        for url in ["/api/history/", "/api/analytics/dashboard/", "/api/reports/1/"]:
            r = self.client.get(url)
            self.assertEqual(r.status_code, status.HTTP_401_UNAUTHORIZED, msg=url)

    def test_analyze_upload_history_analytics_pdf_and_isolation(self):
        adapter = MagicMock()
        adapter.analyze.side_effect = [
            _fake_ml_output("PHISHING", 96.2, ["SPF validation FAILED."]),
            _fake_ml_output("SAFE", 3.4, []),
            _fake_ml_output("PHISHING", 88.1, ["Reply-To address differs from From address."]),
        ]

        with patch("scanner.services.detection_service.get_model_adapter", return_value=adapter):
            # Alice logs in
            login = self.client.post("/api/auth/login/", {"username": "alice", "password": "StrongPassword!123"}, format="json")
            self.assertEqual(login.status_code, status.HTTP_200_OK)
            self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {login.data['tokens']['access']}")

            # Analyze phishing text
            r1 = self.client.post("/api/scanner/analyze/", {
                "sender": "alert@evil.tk",
                "subject": "Urgent Password Reset",
                "body": "Verify your account at http://evil.tk/login",
                "mode": "super_ensemble",
            }, format="json")
            self.assertEqual(r1.status_code, status.HTTP_200_OK)
            self.assertTrue(r1.data["success"])
            self.assertEqual(r1.data["prediction"], "Phishing")
            self.assertEqual(r1.data["risk_score"], 96)
            scan_id_1 = r1.data["scan_id"]

            # Analyze safe text
            r2 = self.client.post("/api/scanner/analyze/", {
                "sender": "alex@gmail.com",
                "subject": "Meeting Notes",
                "body": "Attached are the notes from Friday.",
            }, format="json")
            self.assertEqual(r2.status_code, status.HTTP_200_OK)
            self.assertEqual(r2.data["prediction"], "Legitimate")

            # Upload .eml file
            eml = SimpleUploadedFile(
                "suspicious.eml",
                b"From: fake@evil.tk\r\nReply-To: hacker@bad.ml\r\nSubject: Verify\r\n\r\nClick http://evil.tk",
                content_type="message/rfc822",
            )
            r3 = self.client.post("/api/scanner/upload/", {"file": eml, "mode": "super_ensemble"}, format="multipart")
            self.assertEqual(r3.status_code, status.HTTP_200_OK)
            self.assertEqual(r3.data["filename"], "suspicious.eml")
            self.assertIn("forensics", r3.data)

            # Reject unsafe file extension
            bad = SimpleUploadedFile("malware.exe", b"MZ...", content_type="application/octet-stream")
            r_bad = self.client.post("/api/scanner/upload/", {"file": bad}, format="multipart")
            self.assertEqual(r_bad.status_code, status.HTTP_400_BAD_REQUEST)

            # History search & filter
            hist = self.client.get("/api/history/")
            self.assertEqual(hist.status_code, status.HTTP_200_OK)
            self.assertEqual(hist.data["count"], 3)

            hist_ph = self.client.get("/api/history/?classification=phishing")
            self.assertEqual(hist_ph.data["count"], 2)

            hist_q = self.client.get("/api/history/?search=Meeting")
            self.assertEqual(hist_q.data["count"], 1)

            # Analytics live DB counts
            an = self.client.get("/api/analytics/dashboard/")
            self.assertEqual(an.status_code, status.HTTP_200_OK)
            self.assertEqual(an.data["total_emails_analyzed"], 3)
            self.assertEqual(an.data["total_phishing"], 2)
            self.assertEqual(an.data["total_legitimate"], 1)

            # PDF report download
            pdf = self.client.get(f"/api/reports/{scan_id_1}/")
            self.assertEqual(pdf.status_code, status.HTTP_200_OK)
            self.assertEqual(pdf["Content-Type"], "application/pdf")
            content = b"".join(pdf.streaming_content)
            self.assertTrue(content.startswith(b"%PDF-"))

            # Cross-user isolation: Bob CANNOT see or delete Alice's scan or PDF
            bob_login = self.client.post("/api/auth/login/", {"username": "bob", "password": "StrongPassword!456"}, format="json")
            self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {bob_login.data['tokens']['access']}")
            self.assertEqual(self.client.get("/api/history/").data["count"], 0)
            self.assertEqual(self.client.get(f"/api/history/{scan_id_1}/").status_code, status.HTTP_404_NOT_FOUND)
            self.assertEqual(self.client.delete(f"/api/history/{scan_id_1}/").status_code, status.HTTP_404_NOT_FOUND)
            self.assertEqual(self.client.get(f"/api/reports/{scan_id_1}/").status_code, status.HTTP_404_NOT_FOUND)

            # Alice deletes her own scan
            self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {login.data['tokens']['access']}")
            self.assertEqual(self.client.delete(f"/api/history/{scan_id_1}/").status_code, status.HTTP_204_NO_CONTENT)
            self.assertEqual(EmailScan.objects.filter(user=self.u1).count(), 2)

    def test_forensics_strict_auth_statuses(self):
        raw_fail = (
            "From: alert@evil.tk\n"
            "Reply-To: reply@bad.ml\n"
            "DKIM-Signature: v=1; a=rsa-sha256; d=evil.tk\n"
            "Authentication-Results: mx.example; spf=fail; dmarc=none\n"
            "Subject: Test\n\nBody"
        )
        r = self.client.post("/api/scanner/forensics/", {"raw_email": raw_fail}, format="json")
        self.assertEqual(r.status_code, status.HTTP_200_OK)
        f = r.data["forensics"]
        self.assertEqual(f["spf"]["status"], "Failed")
        self.assertEqual(f["dkim"]["status"], "Not verified")  # signature present without verification!
        self.assertEqual(f["dmarc"]["status"], "Not verified")

        # Plain text with no headers -> Not available
        r2 = self.client.post("/api/scanner/forensics/", {"text": "Hello team, meeting at 3pm."}, format="json")
        self.assertEqual(r2.status_code, status.HTTP_200_OK)
        self.assertEqual(r2.data["forensics"]["spf"]["status"], "Not available")
        self.assertEqual(r2.data["forensics"]["dkim"]["status"], "Not available")
        self.assertEqual(r2.data["forensics"]["dmarc"]["status"], "Not available")

    def test_openapi_schema_and_docs(self):
        self.assertEqual(self.client.get("/api/schema/").status_code, status.HTTP_200_OK)
        self.assertEqual(self.client.get("/api/docs/").status_code, status.HTTP_200_OK)

    def test_percentage_classification_boundaries_and_validation(self):
        from scanner.services.detection_service import (
            classify_phishing_percentage,
            validate_phishing_percentage,
        )

        # < 40% -> LEGITIMATE
        for pct in (0, 0.01, 25.5, 39.99):
            db_cls, label, code = classify_phishing_percentage(pct)
            self.assertEqual(code, "LEGITIMATE", msg=pct)
            self.assertEqual(label, "Legitimate", msg=pct)
            self.assertEqual(db_cls, EmailScan.Classification.SAFE, msg=pct)

        # 40% <= pct <= 60% -> SUSPICIOUS
        for pct in (40.0, 45.25, 50.0, 60.0):
            db_cls, label, code = classify_phishing_percentage(pct)
            self.assertEqual(code, "SUSPICIOUS", msg=pct)
            self.assertEqual(label, "Suspicious", msg=pct)
            self.assertEqual(db_cls, EmailScan.Classification.SUSPICIOUS, msg=pct)

        # > 60% -> PHISHING
        for pct in (60.01, 75.0, 99.9, 100.0):
            db_cls, label, code = classify_phishing_percentage(pct)
            self.assertEqual(code, "PHISHING", msg=pct)
            self.assertEqual(label, "Phishing", msg=pct)
            self.assertEqual(db_cls, EmailScan.Classification.PHISHING, msg=pct)

        # Invalid probabilities rejected
        for bad in (-0.01, 100.01, float("nan"), float("inf"), None, True):
            with self.assertRaises(ValueError, msg=repr(bad)):
                validate_phishing_percentage(bad)
