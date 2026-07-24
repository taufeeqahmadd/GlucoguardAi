"""
Generates a downloadable, patient-named PDF report using ReportLab.
Styled like a clinical screening report — colored side accent, a visual
risk meter, BMI category tagging, and a branded footer on every page.
"""

import io
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Table,
    TableStyle,
    Paragraph,
    Spacer,
    HRFlowable,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.graphics.shapes import Drawing, Rect, Polygon, String, Line

PRIMARY = colors.HexColor("#1F6F5C")
PRIMARY_DARK = colors.HexColor("#14453A")
ACCENT = colors.HexColor("#E08E45")
DANGER = colors.HexColor("#C1443C")
DARK = colors.HexColor("#16241F")
MUTED = colors.HexColor("#5B6B66")
LIGHT_BORDER = colors.HexColor("#DDE5E2")
LIGHT_BG = colors.HexColor("#F3F7F5")

PAGE_W, PAGE_H = A4
SIDEBAR_W = 6  # pt, colored accent strip along the left edge


def bmi_category(bmi):
    if bmi < 18.5:
        return "Underweight", ACCENT
    elif bmi < 25:
        return "Normal", PRIMARY
    elif bmi < 30:
        return "Overweight", ACCENT
    else:
        return "Obese", DANGER


def build_risk_meter(risk_percent, width=480, height=20):
    """A horizontal green->amber->red gauge with a marker at risk_percent."""
    d = Drawing(width, height + 34)
    top = height + 14

    # segments (0-30 green, 30-60 amber, 60-100 red)
    seg_bounds = [(0, 30, PRIMARY), (30, 60, ACCENT), (60, 100, DANGER)]
    for lo, hi, color in seg_bounds:
        x = width * (lo / 100)
        w = width * ((hi - lo) / 100)
        d.add(Rect(x, top - height, w, height, fillColor=color, strokeColor=None))

    # thin border around the whole bar
    d.add(Rect(0, top - height, width, height, fillColor=None, strokeColor=colors.white, strokeWidth=1.2))

    # marker triangle + vertical line at the patient's risk position
    mx = width * (min(max(risk_percent, 0), 100) / 100)
    marker_color = colors.HexColor("#16241F")
    d.add(Line(mx, top - height - 3, mx, top + 3, strokeColor=marker_color, strokeWidth=1.6))
    d.add(Polygon(points=[mx - 5, top + 3, mx + 5, top + 3, mx, top + 11], fillColor=marker_color, strokeColor=None))
    d.add(String(mx, top + 15, f"{risk_percent}%", fontSize=9, fontName="Helvetica-Bold",
                  fillColor=marker_color, textAnchor="middle"))

    # scale labels
    d.add(String(0, top - height - 14, "0", fontSize=7.5, fillColor=MUTED))
    d.add(String(width * 0.3, top - height - 14, "30", fontSize=7.5, fillColor=MUTED, textAnchor="middle"))
    d.add(String(width * 0.6, top - height - 14, "60", fontSize=7.5, fillColor=MUTED, textAnchor="middle"))
    d.add(String(width, top - height - 14, "100", fontSize=7.5, fillColor=MUTED, textAnchor="end"))

    return d


def _page_decorations(canvas, doc, patient_name):
    canvas.saveState()
    # left sidebar accent strip
    canvas.setFillColor(PRIMARY)
    canvas.rect(0, 0, SIDEBAR_W, PAGE_H, fill=1, stroke=0)

    # footer
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(18 * mm, 10 * mm, f"GlucoGuard AI \u00b7 Generated report for {patient_name}")
    canvas.drawRightString(PAGE_W - 18 * mm, 10 * mm, f"Page {doc.page}")
    canvas.setFont("Helvetica-Bold", 7.5)
    canvas.setFillColor(PRIMARY_DARK)
    canvas.drawCentredString(PAGE_W / 2, 10 * mm, "Developed by Taufeeq Ahmad \u00b7 \u00a9 2026 All Rights Reserved")
    canvas.restoreState()


def generate_pdf(patient: dict, result: dict) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        topMargin=16 * mm,
        bottomMargin=20 * mm,
        leftMargin=20 * mm,
        rightMargin=18 * mm,
    )

    styles = getSampleStyleSheet()
    brand_style = ParagraphStyle(
        "Brand", parent=styles["Title"], textColor=PRIMARY_DARK, fontSize=22, spaceAfter=1, fontName="Helvetica-Bold"
    )
    subtitle_style = ParagraphStyle("Subtitle", parent=styles["Normal"], textColor=MUTED, fontSize=10)
    section_style = ParagraphStyle(
        "Section", parent=styles["Heading2"], textColor=PRIMARY_DARK, fontSize=12.5,
        spaceBefore=16, spaceAfter=8, fontName="Helvetica-Bold"
    )
    body_style = ParagraphStyle("Body", parent=styles["Normal"], fontSize=10.3, leading=15, textColor=DARK)
    risk_title_style = ParagraphStyle(
        "RiskTitle", parent=styles["Normal"], fontSize=17, alignment=TA_CENTER,
        textColor=colors.white, fontName="Helvetica-Bold"
    )
    risk_sub_style = ParagraphStyle(
        "RiskSub", parent=styles["Normal"], fontSize=9.5, alignment=TA_CENTER, textColor=colors.white
    )

    elements = []

    # ---- Header ----
    header_data = [[
        Paragraph("&#9679;&nbsp; GlucoGuard AI", brand_style),
        Paragraph(f"Report ID<br/><b>GG-{patient.get('record_id', '----')}</b>",
                  ParagraphStyle("RID", parent=subtitle_style, alignment=TA_LEFT, fontSize=9)),
    ]]
    header_table = Table(header_data, colWidths=[130 * mm, 42 * mm])
    header_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (1, 0), (1, 0), "RIGHT"),
    ]))
    elements.append(header_table)
    elements.append(Paragraph("AI-Based Diabetes Risk Screening Report", subtitle_style))
    elements.append(Spacer(1, 8))
    elements.append(HRFlowable(width="100%", color=PRIMARY, thickness=1.4))
    elements.append(Spacer(1, 12))

    # ---- Patient info ----
    info_data = [
        ["Patient Name", patient["patient_name"], "Report Date", datetime.now().strftime("%d %b %Y, %I:%M %p")],
        ["Age", f"{int(patient['age'])} yrs", "Gender", patient["gender"]],
        ["Model Used", result["model_used"], "Risk Category", result["risk_label"]],
    ]
    info_table = Table(info_data, colWidths=[32 * mm, 58 * mm, 32 * mm, 58 * mm])
    info_table.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("TEXTCOLOR", (0, 0), (0, -1), MUTED),
        ("TEXTCOLOR", (2, 0), (2, -1), MUTED),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica-Bold"),
        ("FONTNAME", (3, 0), (3, -1), "Helvetica-Bold"),
        ("TEXTCOLOR", (1, 0), (1, 0), DARK),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, LIGHT_BORDER),
    ]))
    elements.append(info_table)
    elements.append(Spacer(1, 16))

    # ---- Risk banner + meter ----
    risk_banner = Table(
        [[Paragraph(f"{result['risk_label']}", risk_title_style)],
         [Paragraph(f"{result['risk_percent']}% predicted probability &nbsp;\u00b7&nbsp; Health Score {result['health_score']}/100", risk_sub_style)]],
        colWidths=[173 * mm],
    )
    risk_banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(result["risk_color"])),
        ("TOPPADDING", (0, 0), (0, 0), 10),
        ("BOTTOMPADDING", (0, 0), (0, 0), 2),
        ("TOPPADDING", (0, 1), (0, 1), 0),
        ("BOTTOMPADDING", (0, 1), (0, 1), 10),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    elements.append(risk_banner)
    elements.append(Spacer(1, 12))

    meter = build_risk_meter(result["risk_percent"], width=477, height=18)
    elements.append(meter)
    elements.append(Spacer(1, 6))

    # ---- Clinical parameters ----
    elements.append(Paragraph("Clinical Parameters Entered", section_style))
    bmi_cat, bmi_color = bmi_category(float(patient["bmi"]))
    param_data = [
        ["Parameter", "Value", "Parameter", "Value"],
        ["BMI", f"{patient['bmi']}  ({bmi_cat})", "HbA1c Level", f"{patient['hba1c']} %"],
        ["Blood Glucose", f"{patient['glucose']} mg/dL", "Hypertension", "Yes" if patient["hypertension"] else "No"],
        ["Heart Disease", "Yes" if patient["heart_disease"] else "No", "Smoking History", patient["smoking_history"].title()],
    ]
    param_table = Table(param_data, colWidths=[38 * mm, 52 * mm, 38 * mm, 52 * mm])
    param_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 1), (2, -1), "Helvetica-Bold"),
        ("TEXTCOLOR", (0, 1), (0, -1), MUTED),
        ("TEXTCOLOR", (2, 1), (2, -1), MUTED),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("GRID", (0, 0), (-1, -1), 0.4, LIGHT_BORDER),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    elements.append(param_table)

    # ---- Recommendations ----
    elements.append(Paragraph("Personalized Recommendations", section_style))
    rec_rows = []
    for tip in result["recommendations"]:
        rec_rows.append([Paragraph(f"\u2022&nbsp;&nbsp;{tip}", body_style)])
    rec_table = Table(rec_rows, colWidths=[173 * mm])
    rec_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("LINEBELOW", (0, 0), (-1, -2), 0.6, colors.white),
        ("ROUNDEDCORNERS", [4, 4, 4, 4]),
    ]))
    elements.append(rec_table)

    elements.append(Spacer(1, 18))
    elements.append(HRFlowable(width="100%", color=LIGHT_BORDER, thickness=0.8))
    disclaimer_style = ParagraphStyle("Disclaimer", parent=styles["Normal"], fontSize=8, textColor=MUTED, spaceBefore=8, leading=11)
    elements.append(Paragraph(
        "<b>Disclaimer:</b> GlucoGuard AI is an academic machine-learning screening tool trained on a public "
        "Kaggle dataset. It does NOT replace professional medical diagnosis. Please consult a licensed "
        "physician for confirmatory testing and treatment.",
        disclaimer_style,
    ))

    doc.build(
        elements,
        onFirstPage=lambda c, d: _page_decorations(c, d, patient["patient_name"]),
        onLaterPages=lambda c, d: _page_decorations(c, d, patient["patient_name"]),
    )
    buffer.seek(0)
    return buffer.read()
