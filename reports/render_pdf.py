"""Render reports/report_spec.json to PDF with layout that actually wraps.

The generic spec renderer draws table cells as bare strings, which overflow a
narrow column instead of wrapping. Prose-heavy tables need Paragraph cells and
explicit column widths, so this renderer does that and keeps the same spec file
that build_report.py produces.

    uv run python reports/render_pdf.py reports/report_spec.json -o reports/cib-credit-rating.pdf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

INK = colors.HexColor("#1f2d3d")
ACCENT = colors.HexColor("#2f6f9f")
MUTED = colors.HexColor("#5b6b7c")
RULE = colors.HexColor("#d8dee6")
BAND = colors.HexColor("#f2f5f8")

MARGIN_X = 22 * mm
MARGIN_Y = 20 * mm
CONTENT_W = A4[0] - 2 * MARGIN_X


def styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "TitleX",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=25,
            leading=30,
            textColor=INK,
            alignment=TA_LEFT,
            spaceAfter=6,
        ),
        "subtitle": ParagraphStyle(
            "SubX",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=12.5,
            leading=17,
            textColor=MUTED,
            spaceAfter=18,
        ),
        "h1": ParagraphStyle(
            "H1X",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=16.5,
            leading=20,
            textColor=INK,
            spaceBefore=8,
            spaceAfter=8,
        ),
        "h2": ParagraphStyle(
            "H2X",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=15,
            textColor=ACCENT,
            spaceBefore=12,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "BodyX",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.9,
            leading=14.6,
            textColor=INK,
            alignment=TA_JUSTIFY,
            spaceAfter=7,
        ),
        "cell": ParagraphStyle(
            "CellX",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.3,
            leading=10.8,
            textColor=INK,
        ),
        "cell_head": ParagraphStyle(
            "CellHX",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.3,
            leading=10.8,
            textColor=colors.white,
        ),
        "caption": ParagraphStyle(
            "CapX",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.2,
            leading=11,
            textColor=MUTED,
            spaceBefore=3,
            spaceAfter=10,
        ),
    }


def _cell(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text, style)


def _table_widths(rows: list[list[str]]) -> list[float]:
    """Sensible default widths: a short label column, then the text column."""
    ncols = max(len(r) for r in rows)
    if ncols == 1:
        return [CONTENT_W]
    if ncols == 2:
        return [CONTENT_W * 0.30, CONTENT_W * 0.70]
    # Metric tables: first column slightly wider for model names.
    first = CONTENT_W * 0.22
    rest = (CONTENT_W - first) / (ncols - 1)
    return [first] + [rest] * (ncols - 1)


def build_table(element: dict, st: dict[str, ParagraphStyle]) -> Table | None:
    rows = element.get("rows", [])
    if not rows:
        return None
    header = element.get("header", True)
    widths = element.get("_widths") or _table_widths(rows)

    data = []
    for r_idx, row in enumerate(rows):
        style = st["cell_head"] if (header and r_idx == 0) else st["cell"]
        data.append([_cell(str(c), style) for c in row])

    table = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
    ]
    if header:
        commands += [
            ("BACKGROUND", (0, 0), (-1, 0), INK),
            ("BACKGROUND", (0, 1), (-1, -1), colors.white),
        ]
        if len(rows) > 2:
            for i in range(2, len(rows), 2):
                commands.append(("BACKGROUND", (0, i), (-1, i), BAND))
    table.setStyle(TableStyle(commands))
    return table


def render(spec: dict, out_path: Path) -> int:
    st = styles()
    story: list[object] = []

    def footer(canvas, doc) -> None:
        canvas.saveState()
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.5)
        canvas.line(MARGIN_X, MARGIN_Y - 6, A4[0] - MARGIN_X, MARGIN_Y - 6)
        canvas.setFont("Helvetica", 7.6)
        canvas.setFillColor(MUTED)
        canvas.drawString(MARGIN_X, MARGIN_Y - 15, spec.get("title", ""))
        canvas.drawRightString(A4[0] - MARGIN_X, MARGIN_Y - 15, f"page {doc.page}")
        canvas.restoreState()

    frame = Frame(
        MARGIN_X,
        MARGIN_Y,
        CONTENT_W,
        A4[1] - 2 * MARGIN_Y,
        id="body",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    doc = BaseDocTemplate(
        str(out_path),
        pagesize=A4,
        pageTemplates=[PageTemplate(id="main", frames=[frame], onPage=footer)],
        title=spec.get("title", ""),
        author=spec.get("author", ""),
        subject="CIB credit risk baseline",
        creator="cib-credit-rating",
    )

    on_cover = True
    for el in spec.get("elements", []):
        etype = el.get("type")
        if etype == "heading":
            level = int(el.get("level", 1))
            text = el.get("text", "")
            if level == 1:
                story.append(Spacer(1, 6))
                if on_cover:
                    story.append(Paragraph(text, st["title"]))
                else:
                    story.append(Paragraph(text, st["h1"]))
            else:
                story.append(Paragraph(text, st["h2"]))
        elif etype == "paragraph":
            text = el.get("text", "")
            style = st["subtitle"] if on_cover else st["body"]
            story.append(Paragraph(text, style))
        elif etype == "table":
            table = build_table(el, st)
            if table is not None:
                story.append(KeepTogether([table]))
                story.append(Spacer(1, 9))
        elif etype == "image":
            path = Path(el["path"])
            if path.exists():
                width = min(float(el.get("width", CONTENT_W)), CONTENT_W)
                img = Image(str(path))
                ratio = img.imageHeight / img.imageWidth
                img.drawWidth = width
                img.drawHeight = width * ratio
                img.hAlign = "CENTER"
                block: list[object] = [Spacer(1, 4), img]
                caption = el.get("caption")
                if caption:
                    block.append(Paragraph(caption, st["caption"]))
                # Keep the figure and its caption on the same page.
                story.append(KeepTogether(block))
        elif etype == "pagebreak":
            story.append(PageBreak())
            on_cover = False

    doc.build(story)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("spec", type=Path)
    ap.add_argument("-o", "--out", type=Path, required=True)
    args = ap.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    return render(spec, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
