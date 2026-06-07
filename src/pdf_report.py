from pathlib import Path
from datetime import datetime
from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)


BASE_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = BASE_DIR / "reports"


def make_table(data, col_widths, header=True):
    table = Table(data, colWidths=col_widths)

    style = [
        ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#d1d5db")),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("ROWBACKGROUNDS", (0, 1 if header else 0), (-1, -1), [
            colors.white,
            colors.HexColor("#f8fafc")
        ]),
    ]

    if header:
        style.extend([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#111827")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ])

    table.setStyle(TableStyle(style))
    return table


def generate_pdf_bytes(
    domain,
    input_values,
    probability,
    risk_level,
    decision_output,
    recommendation,
    scenario_df,
    metrics
):
    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=34,
        leftMargin=34,
        topMargin=34,
        bottomMargin=34
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "NexaTitle",
        parent=styles["Title"],
        fontSize=24,
        leading=30,
        textColor=colors.white,
        alignment=1,
        spaceAfter=4
    )

    subtitle_style = ParagraphStyle(
        "NexaSubtitle",
        parent=styles["Normal"],
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#dbeafe"),
        alignment=1,
        spaceAfter=10
    )

    heading_style = ParagraphStyle(
        "NexaHeading",
        parent=styles["Heading2"],
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#111827"),
        spaceBefore=15,
        spaceAfter=8
    )

    normal_style = ParagraphStyle(
        "NexaNormal",
        parent=styles["Normal"],
        fontSize=10,
        leading=15,
        textColor=colors.HexColor("#374151")
    )

    note_style = ParagraphStyle(
        "NexaNote",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#6b7280")
    )

    story = []
    report_time = datetime.now().strftime("%d-%m-%Y %I:%M %p")

    header_box = Table(
        [[
            Paragraph("NexaDecide Prediction Report", title_style),
            Paragraph(
                "AI Decision Intelligence Platform<br/>Simulate. Predict. Decide.",
                subtitle_style
            )
        ]],
        colWidths=[3.7 * inch, 3.0 * inch]
    )

    header_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#0f172a")),
        ("BOX", (0, 0), (-1, -1), 1.2, colors.HexColor("#00e5ff")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 14),
        ("RIGHTPADDING", (0, 0), (-1, -1), 14),
        ("TOPPADDING", (0, 0), (-1, -1), 18),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 18),
    ]))

    story.append(header_box)
    story.append(Spacer(1, 14))

    summary_data = [
        ["Generated On", report_time],
        ["Domain", domain],
        ["Predicted Probability", f"{probability:.2f}%"],
        ["Risk Level", risk_level],
        ["Predicted Output", decision_output],
    ]

    story.append(Paragraph("Executive Summary", heading_style))
    story.append(make_table(summary_data, [2.2 * inch, 4.7 * inch], header=False))

    story.append(Paragraph("Input Parameters", heading_style))
    input_table_data = [["Parameter", "Value"]]

    for key, value in input_values.items():
        input_table_data.append([str(key), str(value)])

    story.append(make_table(input_table_data, [3.0 * inch, 3.9 * inch]))

    story.append(Paragraph("Prediction Insight", heading_style))

    insight_data = [
        ["Output Type", "Value"],
        ["Predicted Probability", f"{probability:.2f}%"],
        ["Risk Level", risk_level],
        ["Predicted Output", decision_output],
    ]

    story.append(make_table(insight_data, [3.0 * inch, 3.9 * inch]))

    story.append(Paragraph("Recommendation", heading_style))

    rec_table = Table(
        [[Paragraph(recommendation, normal_style)]],
        colWidths=[6.9 * inch]
    )

    rec_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eff6ff")),
        ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#93c5fd")),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
    ]))

    story.append(rec_table)

    story.append(Paragraph("Scenario Comparison", heading_style))

    scenario_table_data = [["Scenario", "Probability"]]

    for _, row in scenario_df.iterrows():
        scenario_table_data.append([
            str(row["Scenario"]),
            f"{row['Probability']:.2f}%"
        ])

    story.append(make_table(scenario_table_data, [3.45 * inch, 3.45 * inch]))

    story.append(Paragraph("Model Performance Metrics", heading_style))

    metrics_data = [
        ["Metric", "Value"],
        ["Accuracy", str(metrics["accuracy"])],
        ["Precision", str(metrics["precision"])],
        ["Recall", str(metrics["recall"])],
        ["F1 Score", str(metrics["f1_score"])],
    ]

    story.append(make_table(metrics_data, [3.45 * inch, 3.45 * inch]))

    story.append(Spacer(1, 14))
    story.append(Paragraph(
        "Prototype Note: This PDF is generated by the NexaDecide prototype. "
        "Historical analytics charts are based on stored dataset records. "
        "Scenario comparison values are dynamic and depend on the user-entered inputs. "
        "This report is intended for academic and project demonstration purposes.",
        note_style
    ))

    doc.build(story)

    pdf_data = buffer.getvalue()
    buffer.close()

    return pdf_data


def generate_report_file_name(domain):
    safe_domain = domain.replace(" ", "_").replace("/", "_")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"NexaDecide_{safe_domain}_Report_{timestamp}.pdf"


def save_pdf_report(pdf_bytes, file_name):
    REPORTS_DIR.mkdir(exist_ok=True)

    file_path = REPORTS_DIR / file_name

    with open(file_path, "wb") as file:
        file.write(pdf_bytes)

    return file_path


def generate_and_save_pdf_report(
    domain,
    input_values,
    probability,
    risk_level,
    decision_output,
    recommendation,
    scenario_df,
    metrics
):
    pdf_bytes = generate_pdf_bytes(
        domain=domain,
        input_values=input_values,
        probability=probability,
        risk_level=risk_level,
        decision_output=decision_output,
        recommendation=recommendation,
        scenario_df=scenario_df,
        metrics=metrics
    )

    file_name = generate_report_file_name(domain)
    file_path = save_pdf_report(pdf_bytes, file_name)

    return {
        "pdf_bytes": pdf_bytes,
        "file_name": file_name,
        "file_path": file_path
    }


def read_pdf_file(file_path):
    file_path = Path(file_path)

    if not file_path.exists():
        return None

    with open(file_path, "rb") as file:
        return file.read()