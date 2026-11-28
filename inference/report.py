"""Build a one-page report from the displayed analysis; no files are retained."""
import base64
from datetime import datetime
from io import BytesIO
from xml.sax.saxutils import escape
from zoneinfo import ZoneInfo

from PIL import Image as PillowImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image


def make_report(report):
    output = BytesIO()
    document = SimpleDocTemplate(output, pagesize=A4, rightMargin=36, leftMargin=36,
                                 topMargin=32, bottomMargin=32,
                                 title="Breast Tumour Analysis Report",
                                 author="Shared graduation project")
    text = ParagraphStyle("text", fontName="Helvetica", fontSize=10, leading=15,
                          textColor=colors.HexColor("#102a43"), wordWrap="CJK")
    heading = ParagraphStyle("heading", parent=text, fontName="Helvetica-Bold", fontSize=12, leading=17)
    caption = ParagraphStyle("caption", parent=text, fontSize=8, leading=12,
                             textColor=colors.HexColor("#526a76"))
    title = ParagraphStyle("title", parent=heading, fontSize=21, leading=27,
                           textColor=colors.HexColor("#0f766e"))

    def paragraph(value, style=text):
        return Paragraph(escape(str(value)), style)

    def image_cell(key, label, note):
        uri = getattr(report, key)
        if not uri.startswith("data:image/jpeg;base64,"):
            raise ValueError("Report images must be JPEG previews.")
        raw = base64.b64decode(uri.split(",", 1)[1], validate=True)
        with PillowImage.open(BytesIO(raw)) as preview:
            if preview.format != "JPEG" or max(preview.size) > 1024:
                raise ValueError("Report images exceed the preview limits.")
            width, height = preview.size
            preview.verify()
        scale = min(230 / width, 200 / height)
        return [paragraph(label, heading), Spacer(1, 8),
                Image(BytesIO(raw), width=width * scale, height=height * scale),
                Spacer(1, 8), paragraph(note, caption)]

    timestamp = report.generated_at.astimezone(ZoneInfo("Europe/Istanbul")).strftime("%d %b %Y, %H:%M %Z")
    confidence = "Not classified" if report.confidence is None else f"{report.confidence * 100:.1f}%"
    summary = [
        paragraph("Classification summary", heading), Spacer(1, 18),
        paragraph("Model prediction: " + report.label, heading), Spacer(1, 14),
        paragraph("Model confidence: " + confidence),
        paragraph("Detected regions: " + str(report.region_count)),
        paragraph(f"Analysis time: {report.elapsed_seconds:.2f} s"), Spacer(1, 16),
        paragraph("No classification was forced." if report.label == "No Detection"
                  else "A malignant prediction takes priority across detected regions."),
        Spacer(1, 16), paragraph("Research output, not a clinical diagnosis.", caption),
    ]
    cam_note = ("Original-preprocessing malignant-class activation; separate from the classification shown."
                if report.cam_available else "Activation map unavailable. Original scan is shown.")
    cells = [
        [image_cell("original", "Original scan", "Normalised display of the uploaded scan."),
         image_cell("segmentation", "Segmentation overlay", "Display uses the selected mask and region-box options.")],
        [image_cell("heatmap", "Grad-CAM++ overlay", cam_note), summary],
    ]
    grid = Table(cells, colWidths=[261, 261], hAlign="LEFT")
    grid.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#d7e3e8")),
        ("INNERGRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#d7e3e8")),
        ("LEFTPADDING", (0, 0), (-1, -1), 14),
        ("RIGHTPADDING", (0, 0), (-1, -1), 14),
        ("TOPPADDING", (0, 0), (-1, -1), 14),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 14),
    ]))
    document.build([
        paragraph("Breast Tumour Analysis Report", title),
        Spacer(1, 10), paragraph(report.file_name),
        paragraph("Analysed " + timestamp, caption), Spacer(1, 18), grid,
        Spacer(1, 16),
        paragraph("For research and demonstration only. Final interpretation requires a qualified clinician.", caption),
        Spacer(1, 5),
        paragraph("Shared graduation project: github.com/dilarasnmz/Tumor-Segmentation-Using-Deep-Learning", caption),
    ])
    return output.getvalue()
