"""PDF report generation (ReportLab)."""
import io

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from ml.advice import DISCLAIMER

NAVY, TEAL = colors.HexColor("#1b2145"), colors.HexColor("#2bb5a0")
STATUS = {"ok": colors.HexColor("#2bb5a0"), "warn": colors.HexColor("#d9902f"), "risk": colors.HexColor("#d4503f")}
TONE = {"good": colors.HexColor("#2bb5a0"), "warn": colors.HexColor("#7c6cf0"), "risk": colors.HexColor("#d4503f")}


def build_pdf(rec, user, inputs, insights, probs, votes) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm, title="Pdoctor Sleep Report")
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=NAVY, fontSize=22, alignment=0, spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=NAVY, fontSize=13, spaceBefore=12, spaceAfter=5)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13.5)
    small = ParagraphStyle("s", parent=body, fontSize=8, textColor=colors.HexColor("#666a80"), leading=11)
    info = insights["info"]

    def table(data, widths, header=True):
        t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
        style = [("FONTSIZE", (0, 0), (-1, -1), 9), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                 ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f6fb")]),
                 ("LINEBELOW", (0, 0), (-1, -1), .25, colors.HexColor("#dde1ee")),
                 ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
        if header:
            style += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                      ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
        t.setStyle(TableStyle(style))
        return t

    s = [Paragraph("Pdoctor - Sleep Disorder Report", h1),
         Paragraph(f"Prepared for <b>{user['full_name']}</b> &nbsp;|&nbsp; {rec['created_at']} UTC &nbsp;|&nbsp; Report #{rec['id']}", small),
         Spacer(1, 8)]

    banner = Table([[Paragraph(f"<font color='white' size=15><b>{info['title']}</b></font><br/>"
                               f"<font color='white' size=9>Confidence {rec['confidence'] * 100:.1f}% &nbsp;|&nbsp; Model: {rec['model']}</font>", body)]],
                   colWidths=[174 * mm])
    banner.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), TONE[info["tone"]]),
                                ("LEFTPADDING", (0, 0), (-1, -1), 12), ("TOPPADDING", (0, 0), (-1, -1), 10),
                                ("BOTTOMPADDING", (0, 0), (-1, -1), 10)]))
    s += [banner, Spacer(1, 6), Paragraph(info["summary"], body)]

    s.append(Paragraph("Class probabilities", h2))
    s.append(table([["Class", "Probability"]] + [[k, f"{v * 100:.1f}%"] for k, v in sorted(probs.items(), key=lambda kv: -kv[1])],
                   [90 * mm, 84 * mm]))

    s.append(Paragraph("Submitted details", h2))
    items = list(inputs.items())
    rows = [[items[i][0], str(items[i][1]), items[i + 1][0] if i + 1 < len(items) else "", str(items[i + 1][1]) if i + 1 < len(items) else ""]
            for i in range(0, len(items), 2)]
    s.append(table(rows, [45 * mm, 42 * mm, 45 * mm, 42 * mm], header=False))

    s.append(Paragraph("Health indicator review", h2))
    frows = [["Indicator", "Value", "Status", "Comment"]]
    for f in insights["factors"]:
        frows.append([f["label"], f["value"], f["status"].upper(), Paragraph(f["note"], body)])
    ft = table(frows, [38 * mm, 26 * mm, 20 * mm, 90 * mm])
    for i, f in enumerate(insights["factors"], start=1):
        ft.setStyle(TableStyle([("TEXTCOLOR", (2, i), (2, i), STATUS[f["status"]]), ("FONTNAME", (2, i), (2, i), "Helvetica-Bold")]))
    s.append(ft)

    s.append(Paragraph("Model consensus", h2))
    s.append(table([["Model", "Prediction", "Confidence"]] + [[n, v["label"], f"{v['confidence'] * 100:.0f}%"] for n, v in votes.items()],
                   [70 * mm, 60 * mm, 44 * mm]))

    s.append(Paragraph("Recommendations", h2))
    for t in insights["tips"]:
        s.append(Paragraph(f"&bull; {t}", body))
    s += [Spacer(1, 14), Paragraph(f"<b>Disclaimer.</b> {DISCLAIMER}", small)]
    doc.build(s)
    return buf.getvalue()
