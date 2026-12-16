import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def generate_sample_corpus(output_dir: Path) -> list[Path]:
    """Generate two realistic multimodal sample PDFs (tables, charts, and scanned OCR page)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    q3_pdf = output_dir / "Acme_Q3_2026_Financial_Performance.pdf"
    q4_pdf = output_dir / "Acme_Q4_2026_Strategic_Outlook_Scanned.pdf"

    _build_q3_report(q3_pdf)
    _build_q4_report(q4_pdf)
    return [q3_pdf, q4_pdf]


def _make_q3_revenue_chart() -> io.BytesIO:
    quarters = ["Q4 2025", "Q1 2026", "Q2 2026", "Q3 2026"]
    cloud = [62, 71, 84, 96]
    ai_api = [24, 31, 42, 58]
    support = [28, 29, 31, 33]

    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=160)
    x = range(len(quarters))
    width = 0.25
    ax.bar([i - width for i in x], cloud, width=width, label="Cloud Platform ($M)", color="#2563eb")
    ax.bar(x, ai_api, width=width, label="AI Inference API ($M)", color="#0d9488")
    ax.bar([i + width for i in x], support, width=width, label="Enterprise Support ($M)", color="#64748b")

    ax.set_title("Quarterly Segment Revenue ($M) — Q4 2025 to Q3 2026", fontsize=11, fontweight="bold")
    ax.set_xticks(list(x))
    ax.set_xticklabels(quarters)
    ax.set_ylabel("Revenue ($ Millions)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=8)
    for bars in ax.containers:
        ax.bar_label(bars, fontsize=7, padding=2)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="PNG")
    plt.close(fig)
    buf.seek(0)
    return buf


def _make_q4_margin_chart() -> io.BytesIO:
    regions = ["North America", "EMEA", "APAC"]
    q3_margin = [71.5, 66.0, 62.4]
    q4_target = [74.0, 69.2, 65.5]

    fig, ax = plt.subplots(figsize=(6.2, 3.0), dpi=160)
    x = range(len(regions))
    width = 0.32
    b1 = ax.bar([i - width / 2 for i in x], q3_margin, width=width, label="Q3 Actual (%)", color="#475569")
    b2 = ax.bar([i + width / 2 for i in x], q4_target, width=width, label="Q4 Target (%)", color="#4f46e5")

    ax.set_title("Regional Gross Margin Trajectory (%): Q3 Actual vs Q4 Target", fontsize=10.5, fontweight="bold")
    ax.set_xticks(list(x))
    ax.set_xticklabels(regions)
    ax.set_ylim(50, 82)
    ax.set_ylabel("Gross Margin (%)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=8)
    ax.bar_label(b1, fmt="%.1f%%", fontsize=7.5, padding=2)
    ax.bar_label(b2, fmt="%.1f%%", fontsize=7.5, padding=2)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="PNG")
    plt.close(fig)
    buf.seek(0)
    return buf


def _make_scanned_memo_image() -> io.BytesIO:
    """Create a realistic raster-only scanned operational memo image for OCR verification."""
    width, height = 1400, 1750
    img = Image.new("RGB", (width, height), color=(247, 246, 240))
    draw = ImageDraw.Draw(img)

    try:
        title_font = ImageFont.truetype("arial.ttf", 34)
        heading_font = ImageFont.truetype("arial.ttf", 26)
        body_font = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        title_font = ImageFont.load_default()
        heading_font = ImageFont.load_default()
        body_font = ImageFont.load_default()

    draw.rectangle([(60, 60), (width - 60, height - 60)], outline=(70, 75, 85), width=3)
    draw.rectangle([(width - 370, 90), (width - 95, 165)], outline=(180, 40, 40), width=3)
    draw.text((width - 348, 112), "SCANNED MEMO", fill=(180, 40, 40), font=heading_font)

    lines = [
        ("ACME CLOUD SYSTEMS — INTERNAL OPERATIONS DIRECTIVE", title_font, 110),
        ("Document Reference: OPS-2026-Q4-019 | Classification: Internal", body_font, 165),
        ("Date: October 14, 2026 | Author: VP Infrastructure & Security", body_font, 202),
        ("1. Q4 GPU Cluster Expansion Budget", heading_font, 285),
        (
            "Approved capital allocation for Q4 2026 GPU inference clusters is $48.0 million, "
            "targeting 1,200 additional H200 accelerators across US-East and Frankfurt regions.",
            body_font,
            335,
        ),
        (
            "Expected unit inference cost reduction is 22% per million tokens once Phase 2 racks "
            "enter production on November 18, 2026.",
            body_font,
            410,
        ),
        ("2. Enterprise Pricing & SLA Commitments", heading_font, 505),
        (
            "Dedicated tenant SLA increases from 99.95% to 99.99% uptime starting December 1, 2026. "
            "Batch embedding endpoints receive a 15% volume discount above 500M tokens per month.",
            body_font,
            555,
        ),
        ("3. Security Compliance & Audit Schedule", heading_font, 660),
        (
            "SOC 2 Type II surveillance audit concludes November 25, 2026 with zero critical findings. "
            "ISO 27001 recertification for EMEA sovereign cloud zones completes December 12, 2026.",
            body_font,
            710,
        ),
        ("4. Primary Operational Risk Watchlist", heading_font, 815),
        (
            "Lead times for liquid-cooling manifolds remain 7 to 9 weeks; secondary supplier "
            "contract with Nordic Thermal Systems mitigates single-vendor dependency.",
            body_font,
            865,
        ),
    ]

    for text, font, y in lines:
        # Wrap long lines cleanly on the raster image
        words = text.split()
        cur = ""
        cur_y = y
        for word in words:
            candidate = f"{cur} {word}".strip()
            if len(candidate) > 74:
                draw.text((100, cur_y), cur, fill=(25, 28, 34), font=font)
                cur = word
                cur_y += 34
            else:
                cur = candidate
        if cur:
            draw.text((100, cur_y), cur, fill=(25, 28, 34), font=font)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def _build_q3_report(path: Path) -> None:
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=18, spaceAfter=10, textColor=colors.HexColor("#0f172a"))
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=13, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#1e293b"))
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=10.5, leading=15, spaceAfter=8)

    doc = SimpleDocTemplate(str(path), pagesize=letter, topMargin=0.7 * inch, bottomMargin=0.7 * inch)
    story = [
        Paragraph("Acme Cloud Systems — Q3 2026 Financial & Operational Report", h1),
        Paragraph("Executive Summary", h2),
        Paragraph(
            "In Q3 2026, Acme Cloud Systems delivered total revenue of $205.0 million, representing 34.0% "
            "year-over-year (YoY) growth compared to $153.0 million in Q3 2025. Non-GAAP operating margin "
            "expanded to 21.4%, driven by strong enterprise adoption of the AI Inference API and higher "
            "utilization across multi-tenant GPU clusters.",
            body,
        ),
        Paragraph(
            "Net Dollar Retention (NDR) reached 124%, while total enterprise customers spending over "
            "$100,000 ARR grew to 482 (up from 365 a year earlier). Free cash flow in Q3 2026 totaled "
            "$38.6 million (18.8% FCF margin). Headcount stood at 1,140 full-time employees at quarter end.",
            body,
        ),
        Paragraph("Key Q3 2026 Milestones", h2),
        Paragraph(
            "1. Launched Qdrant-backed hybrid retrieval connectors for enterprise knowledge bases, reducing "
            "customer RAG onboarding time by 45%.\n"
            "2. Signed a 3-year $18.5 million strategic expansion with Meridian Health Group.\n"
            "3. Maintained 99.96% platform availability across US-East, US-West, and EU-Central regions.",
            body,
        ),
        PageBreak(),
        Paragraph("Segment Performance Breakdown & Revenue Trajectory", h1),
        Paragraph(
            "Table 1 summarizes Q3 2026 revenue, YoY growth, gross margin, and Annual Recurring Revenue "
            "(ARR) across Acme Cloud Systems' four operating segments.",
            body,
        ),
    ]

    table_data = [
        ["Segment", "Q3 2026 Revenue ($M)", "YoY Growth", "Gross Margin", "Ending ARR ($M)"],
        ["Cloud Platform", "$96.0M", "+35.2%", "73.5%", "$388.0M"],
        ["AI Inference API", "$58.0M", "+68.4%", "64.2%", "$236.0M"],
        ["Enterprise Support", "$33.0M", "+14.8%", "79.0%", "$134.0M"],
        ["Professional Services", "$18.0M", "+9.1%", "41.5%", "$22.0M"],
        ["Total Consolidated", "$205.0M", "+34.0%", "69.1%", "$780.0M"],
    ]
    tbl = Table(table_data, colWidths=[1.7 * inch, 1.35 * inch, 1.0 * inch, 1.05 * inch, 1.25 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -2), [colors.white, colors.HexColor("#f8fafc")]),
                ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#e2e8f0")),
                ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
                ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 0.22 * inch))
    story.append(Paragraph("Figure 1: Quarterly Segment Revenue Progression ($M)", h2))
    chart_buf = _make_q3_revenue_chart()
    story.append(RLImage(chart_buf, width=6.2 * inch, height=3.1 * inch))
    story.append(PageBreak())

    story.extend(
        [
            Paragraph("Capital Expenditures, Risks, and Regional Performance", h1),
            Paragraph("Capital Allocation & Infrastructure", h2),
            Paragraph(
                "Q3 2026 capital expenditures totaled $31.2 million, focused primarily on NVMe storage "
                "clusters and regional edge caching nodes. R&D investment represented 24.5% of revenue "
                "($50.2 million), prioritizing multi-agent workflow reliability and low-latency OCR pipelines.",
                body,
            ),
            Paragraph("Regional Revenue Mix & Risk Factors", h2),
            Paragraph(
                "North America accounted for 61% of Q3 revenue ($125.1 million) with a 71.5% gross margin. "
                "EMEA generated 25% ($51.2 million, 66.0% gross margin), and APAC contributed 14% ($28.7 million, "
                "62.4% gross margin). Primary risk factors include GPU supply allocation bottlenecks, "
                "foreign exchange volatility in EUR/USD, and rising enterprise data-residency requirements.",
                body,
            ),
        ]
    )
    doc.build(story)


def _build_q4_report(path: Path) -> None:
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=18, spaceAfter=10, textColor=colors.HexColor("#0f172a"))
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=13, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#1e293b"))
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=10.5, leading=15, spaceAfter=8)

    doc = SimpleDocTemplate(str(path), pagesize=letter, topMargin=0.7 * inch, bottomMargin=0.7 * inch)
    story = [
        Paragraph("Acme Cloud Systems — Q4 2026 Strategic Outlook & Operational Plan", h1),
        Paragraph("Q4 2026 Financial Guidance", h2),
        Paragraph(
            "For Q4 2026, management guides total consolidated revenue between $224.0 million and "
            "$230.0 million (midpoint $227.0 million, representing +36.5% YoY growth). Non-GAAP operating "
            "margin is projected at 22.8%, while ending ARR is forecasted to surpass $860.0 million.",
            body,
        ),
        Paragraph("Q4 Segment Revenue Targets", h2),
    ]

    table_data = [
        ["Segment", "Q4 2026 Target ($M)", "Projected YoY Growth", "Target Gross Margin", "Primary Catalyst"],
        ["Cloud Platform", "$103.5M", "+36.0%", "74.5%", "Multi-region replication"],
        ["AI Inference API", "$71.0M", "+74.2%", "67.5%", "H200 cluster rollout"],
        ["Enterprise Support", "$34.5M", "+15.5%", "79.5%", "99.99% SLA tier upgrades"],
        ["Professional Services", "$18.0M", "+6.0%", "42.0%", "Custom agentic workflows"],
        ["Total Guidance Midpoint", "$227.0M", "+36.5%", "70.8%", "Enterprise AI adoption"],
    ]
    tbl = Table(table_data, colWidths=[1.5 * inch, 1.2 * inch, 1.1 * inch, 1.1 * inch, 1.65 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#312e81")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.0),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -2), [colors.white, colors.HexColor("#f8fafc")]),
                ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#e0e7ff")),
                ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
                ("PADDING", (0, 0), (-1, -1), 5.5),
            ]
        )
    )
    story.append(tbl)
    story.append(PageBreak())

    # Page 2: Raster scanned memo embedded as full-page image (requires OCR)
    scanned_buf = _make_scanned_memo_image()
    story.append(RLImage(scanned_buf, width=6.8 * inch, height=8.5 * inch))
    story.append(PageBreak())

    # Page 3: Regional margin chart + regional outlook table
    story.extend(
        [
            Paragraph("Regional Margin Expansion & Sovereign Cloud Rollout", h1),
            Paragraph(
                "Gross margin expansion in Q4 2026 relies on higher H200 utilization and localized "
                "sovereign cloud deployments across EMEA and APAC. Figure 1 compares Q3 actual regional "
                "margins against Q4 targets.",
                body,
            ),
            RLImage(_make_q4_margin_chart(), width=6.1 * inch, height=2.95 * inch),
            Spacer(1, 0.2 * inch),
            Paragraph(
                "Headcount is expected to expand modestly to 1,210 employees (+70 net additions in AI "
                "security engineering and solutions architecture). Planned Q4 free cash flow margin is "
                "20.2% (~$45.9 million) despite elevated $48.0 million GPU cluster CapEx.",
                body,
            ),
        ]
    )
    doc.build(story)
