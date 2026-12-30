import io

from django.http import FileResponse, Http404
from drf_spectacular.utils import extend_schema
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from rest_framework import permissions
from rest_framework.views import APIView

from scanner.models import EmailScan


class ScanReportPDFView(APIView):
    """Generates a downloadable branded MailGuard PDF report strictly from stored DB scan data."""

    permission_classes = [permissions.IsAuthenticated]

    @extend_schema(summary="Download PDF security report for a specific scan owned by the user")
    def get(self, request, scan_id):
        scan = (
            EmailScan.objects.filter(pk=scan_id, user=request.user)
            .select_related("result")
            .first()
        )
        if scan is None:
            raise Http404("Scan record not found.")

        result = getattr(scan, "result", None)
        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4, title=f"MailGuard Report #{scan.pk}")
        styles = getSampleStyleSheet()

        title_style = ParagraphStyle(
            "MGTitle", parent=styles["Title"], textColor=colors.HexColor("#0f172a"), spaceAfter=6
        )
        h2_style = ParagraphStyle(
            "MGH2", parent=styles["Heading2"], textColor=colors.HexColor("#1d4ed8"), spaceBefore=14, spaceAfter=6
        )

        story = [
            Paragraph("MailGuard — Email Security Analysis Report", title_style),
            Paragraph(f"Scan ID: #{scan.pk} &nbsp;|&nbsp; Timestamp (UTC): {scan.created_at:%Y-%m-%d %H:%M:%S}", styles["Normal"]),
            Spacer(1, 0.2 * inch),
        ]

        summary_rows = [
            ["Field", "Value"],
            ["Sender", scan.sender or "Not available"],
            ["Subject", scan.subject or scan.filename or "Not provided"],
            ["Source", scan.get_source_type_display()],
            ["Model Used", scan.model_label],
            ["ML Verdict", scan.verdict],
            ["Classification", scan.get_classification_display()],
            ["Phishing Probability", f"{scan.phishing_pct:.2f}%"],
            ["Safe Probability", f"{scan.safe_pct:.2f}%"],
            ["Risk Score", f"{scan.risk_score} / 100"],
            ["Model Votes (Phishing)", f"{scan.phishing_votes} / {scan.total_models}"],
            ["RFC 5322 Headers Present", "Yes" if scan.had_rfc_headers else "No (Plain Text)"],
        ]
        tbl = Table(summary_rows, colWidths=[2.3 * inch, 4.3 * inch])
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("PADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(Paragraph("Detection Summary", h2_style))
        story.append(tbl)

        if result and result.risk_flags_json:
            story.append(Paragraph("Detected Risk Indicators", h2_style))
            for flag in result.risk_flags_json:
                story.append(Paragraph(f"&bull; {flag}", styles["Normal"]))
        else:
            story.append(Paragraph("Detected Risk Indicators", h2_style))
            story.append(Paragraph("No header, URL, or sender-domain risk flags triggered.", styles["Normal"]))

        if result and result.recommendations_json:
            story.append(Paragraph("Security Recommendations", h2_style))
            for rec in result.recommendations_json:
                story.append(Paragraph(f"&bull; {rec}", styles["Normal"]))

        if result and result.breakdown_json:
            story.append(Paragraph("Individual Model Breakdown", h2_style))
            m_rows = [["Model", "Features", "Phishing (%)", "Safe (%)", "Vote"]]
            for m in result.breakdown_json:
                m_rows.append([
                    m.get("model", ""),
                    m.get("features", ""),
                    f"{m.get('phishing_pct', 0):.2f}%",
                    f"{m.get('safe_pct', 0):.2f}%",
                    m.get("vote", ""),
                ])
            mtbl = Table(m_rows, colWidths=[2.1 * inch, 1.5 * inch, 1.0 * inch, 1.0 * inch, 1.0 * inch])
            mtbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]))
            story.append(mtbl)

        story.append(Spacer(1, 0.25 * inch))
        story.append(Paragraph(
            "Disclaimer: This report is generated by an academic ML research prototype and does not guarantee email safety.",
            ParagraphStyle("Disp", parent=styles["Italic"], fontSize=8.5, textColor=colors.HexColor("#64748b")),
        ))

        doc.build(story)
        buf.seek(0)
        return FileResponse(
            buf,
            as_attachment=True,
            filename=f"mailguard-report-{scan.pk}.pdf",
            content_type="application/pdf",
        )
