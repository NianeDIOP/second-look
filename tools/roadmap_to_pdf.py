"""
Render FEUILLE_DE_ROUTE.md to a PDF.

Only handles the small Markdown subset used in that file: headings, quotes,
bullet lists, checkboxes, horizontal rules, simple tables, **bold**, *italic*
and `code`.

Usage:
    python tools/roadmap_to_pdf.py [input.md] [output.pdf]
"""

import re
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (HRFlowable, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "FEUILLE_DE_ROUTE.md"
DST = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "FEUILLE_DE_ROUTE.pdf"

# Arial covers French accents and most punctuation; Segoe UI Symbol is only
# used for the checkbox glyphs.
FONTS = Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("Body", FONTS / "arial.ttf"))
pdfmetrics.registerFont(TTFont("Body-Bold", FONTS / "arialbd.ttf"))
pdfmetrics.registerFont(TTFont("Body-Italic", FONTS / "ariali.ttf"))
pdfmetrics.registerFont(TTFont("Sym", FONTS / "seguisym.ttf"))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic")

ACCENT = colors.HexColor("#1f5f8b")
GREY = colors.HexColor("#555555")

base = dict(fontName="Body", fontSize=10, leading=14, alignment=TA_LEFT)
STYLES = {
    "h1": ParagraphStyle("h1", **{**base, "fontName": "Body-Bold", "fontSize": 20, "leading": 25,
                                  "textColor": ACCENT, "spaceAfter": 8}),
    "h2": ParagraphStyle("h2", **{**base, "fontName": "Body-Bold", "fontSize": 13.5, "leading": 18,
                                  "textColor": ACCENT, "spaceBefore": 12, "spaceAfter": 4}),
    "h3": ParagraphStyle("h3", **{**base, "fontName": "Body-Bold", "fontSize": 11.5, "leading": 15,
                                  "spaceBefore": 10, "spaceAfter": 4}),
    "body": ParagraphStyle("body", **{**base, "spaceAfter": 4}),
    "quote": ParagraphStyle("quote", **{**base, "textColor": GREY, "leftIndent": 10,
                                        "borderPadding": (4, 6, 4, 6), "backColor": colors.HexColor("#eef4f8"),
                                        "spaceBefore": 4, "spaceAfter": 8}),
    "bullet": ParagraphStyle("bullet", **{**base, "leftIndent": 18, "firstLineIndent": -12, "spaceAfter": 2}),
    "cell": ParagraphStyle("cell", **{**base, "fontSize": 9, "leading": 12}),
}


def inline(text):
    """Markdown inline markup -> ReportLab mini-HTML."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"`([^`]+)`", r'<font name="Courier" size="9">\1</font>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", text)
    # glyphs Arial lacks
    text = text.replace("✅", '<font name="Sym" color="#2e7d32">✔</font>')
    text = text.replace("ʳᵉ", "re")
    return text


def table_flowable(rows):
    data = [[Paragraph(inline(c.strip()), STYLES["cell"]) for c in r] for r in rows]
    # width follows the text: square root of the longest cell, so long prose
    # columns get room without crushing short ones; 17 cm in total
    need = [max(3.4, max(len(r[i].strip()) for r in rows) ** 0.5) for i in range(len(rows[0]))]
    t = Table(data, repeatRows=1, hAlign="LEFT", colWidths=[17 * cm * n / sum(need) for n in need])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbe8f1")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9fb6c6")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def build_story(lines):
    story, table = [], []
    for raw in lines + [""]:
        line = raw.rstrip()

        # flush a pending table as soon as the block ends
        if table and not line.startswith("|"):
            story += [Spacer(1, 4), table_flowable(table), Spacer(1, 6)]
            table = []

        if not line.strip():
            continue
        if line.startswith("|"):
            cells = line.strip("|").split("|")
            if not all(set(c.strip()) <= set("-: ") for c in cells):  # skip the |---| row
                table.append(cells)
        elif line.startswith("### "):
            story.append(Paragraph(inline(line[4:]), STYLES["h3"]))
        elif line.startswith("## "):
            story.append(Paragraph(inline(line[3:]), STYLES["h2"]))
        elif line.startswith("# "):
            story.append(Paragraph(inline(line[2:]), STYLES["h1"]))
        elif line.startswith(">"):
            story.append(Paragraph(inline(line.lstrip("> ")), STYLES["quote"]))
        elif line.strip() == "---":
            story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#c5d3dd"),
                                    spaceBefore=6, spaceAfter=6))
        elif re.match(r"- \[( |x)\] ", line):
            done = line[3] == "x"
            box = "☑" if done else "☐"
            story.append(Paragraph(f'<font name="Sym">{box}</font>&nbsp;&nbsp;{inline(line[6:])}', STYLES["bullet"]))
        elif re.match(r"\d+\. ", line):
            num, text = line.split(". ", 1)
            story.append(Paragraph(f"{num}.&nbsp;&nbsp;{inline(text)}", STYLES["bullet"]))
        elif line.startswith("- "):
            story.append(Paragraph(f"•&nbsp;&nbsp;{inline(line[2:])}", STYLES["bullet"]))
        else:
            story.append(Paragraph(inline(line), STYLES["body"]))
    return story


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Body", 8)
    canvas.setFillColor(GREY)
    canvas.drawString(2 * cm, 1.2 * cm, "PetFinder.my – AI Fur Good")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"page {doc.page}")
    canvas.restoreState()


def main():
    lines = SRC.read_text(encoding="utf-8").splitlines()
    doc = SimpleDocTemplate(str(DST), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=2 * cm,
                            title=lines[0].lstrip("# "))
    doc.build(build_story(lines), onFirstPage=footer, onLaterPages=footer)
    print(f"written {DST}")


if __name__ == "__main__":
    main()
