"""
Generate sample invoice PDFs for testing FinDoc AI.
Run: python generate_sample_invoices.py
Requires: pip install reportlab
"""

from pathlib import Path

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_RIGHT, TA_CENTER
except ImportError:
    print("Install reportlab first: pip install reportlab")
    raise

OUT_DIR = Path("data/documents")
OUT_DIR.mkdir(parents=True, exist_ok=True)

styles = getSampleStyleSheet()
title_style = ParagraphStyle("title", parent=styles["Heading1"], fontSize=20, textColor=colors.HexColor("#1a3a5c"))
header_style = ParagraphStyle("header", parent=styles["Normal"], fontSize=9, textColor=colors.grey)
right_style = ParagraphStyle("right", parent=styles["Normal"], alignment=TA_RIGHT)


def make_invoice(filename, vendor, vendor_address, invoice_no, date, due_date, client, items, notes=""):
    doc = SimpleDocTemplate(str(OUT_DIR / filename), pagesize=A4, rightMargin=20*mm, leftMargin=20*mm, topMargin=20*mm, bottomMargin=20*mm)
    story = []

    story.append(Paragraph(f"INVOICE", title_style))
    story.append(Spacer(1, 4*mm))

    meta = [
        ["From:", vendor, "Invoice #:", invoice_no],
        ["", vendor_address, "Date:", date],
        ["To:", client, "Due Date:", due_date],
    ]
    t = Table(meta, colWidths=[25*mm, 85*mm, 30*mm, 40*mm])
    t.setStyle(TableStyle([
        ("FONTNAME", (0,0), (-1,-1), "Helvetica"),
        ("FONTSIZE", (0,0), (-1,-1), 9),
        ("FONTNAME", (0,0), (0,-1), "Helvetica-Bold"),
        ("FONTNAME", (2,0), (2,-1), "Helvetica-Bold"),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("TOPPADDING", (0,0), (-1,-1), 2),
    ]))
    story.append(t)
    story.append(Spacer(1, 8*mm))

    # Items table
    item_data = [["#", "Description", "Qty", "Unit Price", "Total"]]
    subtotal = 0
    for i, item in enumerate(items, 1):
        desc, qty, unit = item
        total = qty * unit
        subtotal += total
        item_data.append([str(i), desc, str(qty), f"€{unit:,.2f}", f"€{total:,.2f}"])

    vat = subtotal * 0.24
    grand_total = subtotal + vat
    item_data.append(["", "", "", "Subtotal:", f"€{subtotal:,.2f}"])
    item_data.append(["", "", "", "VAT (24%):", f"€{vat:,.2f}"])
    item_data.append(["", "", "", "TOTAL:", f"€{grand_total:,.2f}"])

    col_widths = [12*mm, 90*mm, 15*mm, 28*mm, 28*mm]
    t2 = Table(item_data, colWidths=col_widths)
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#1a3a5c")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE", (0,0), (-1,-1), 9),
        ("ALIGN", (2,0), (-1,-1), "RIGHT"),
        ("ROWBACKGROUNDS", (0,1), (-1, len(items)), [colors.white, colors.HexColor("#f5f7fa")]),
        ("LINEBELOW", (0,0), (-1,0), 1, colors.HexColor("#1a3a5c")),
        ("FONTNAME", (3, len(items)+1), (-1,-1), "Helvetica-Bold"),
        ("LINEABOVE", (3, len(items)+1), (-1, len(items)+1), 0.5, colors.grey),
        ("BACKGROUND", (3,-1), (-1,-1), colors.HexColor("#e8f0fe")),
        ("TOPPADDING", (0,0), (-1,-1), 3),
        ("BOTTOMPADDING", (0,0), (-1,-1), 3),
    ]))
    story.append(t2)

    if notes:
        story.append(Spacer(1, 6*mm))
        story.append(Paragraph(f"<b>Notes:</b> {notes}", styles["Normal"]))

    story.append(Spacer(1, 8*mm))
    story.append(Paragraph("Payment Terms: Net 30 days. Bank transfer to IBAN: GR16 0110 1250 0000 0001 2300 695", header_style))

    doc.build(story)
    print(f"Created: {filename}")


# Invoice 1 - TechCorp
make_invoice(
    "TechCorp_Invoice_03.pdf",
    vendor="TechCorp Solutions S.A.",
    vendor_address="123 Tech Street, Athens 10563",
    invoice_no="TC-2024-003",
    date="2024-01-15",
    due_date="2024-02-14",
    client="Acme Enterprises Ltd.",
    items=[
        ("Software Development Services", 10, 80.00),
        ("UI/UX Design", 5, 70.00),
        ("Cloud Hosting (monthly)", 1, 800.00),
        ("Technical Support", 8, 45.00),
    ],
    notes="Cloud Hosting includes 99.9% SLA guarantee.",
)

# Invoice 2 - Acme Corp
make_invoice(
    "AcmeCorp_Invoice_A2024001.pdf",
    vendor="Acme Corp Hellas",
    vendor_address="45 Commerce Ave, Thessaloniki 54625",
    invoice_no="A-2024-001",
    date="2024-02-01",
    due_date="2024-03-02",
    client="Beta Innovations SA",
    items=[
        ("Annual Software License", 1, 2500.00),
        ("Training Sessions (5 days)", 5, 350.00),
        ("Integration Module", 1, 1200.00),
        ("Priority Support Package", 1, 580.65),
    ],
)

# Invoice 3 - simple receipt style
make_invoice(
    "OfficeSupplies_Receipt_Feb2024.pdf",
    vendor="Office World Greece",
    vendor_address="78 Ermou Street, Athens 10563",
    invoice_no="REC-2024-0892",
    date="2024-02-12",
    due_date="2024-02-12",
    client="Acme Enterprises Ltd.",
    items=[
        ("A4 Paper Reams (box of 5)", 4, 28.50),
        ("Printer Ink Cartridges (set)", 2, 45.00),
        ("Stapler Heavy Duty", 1, 22.00),
        ("Notebooks (pack of 10)", 3, 15.00),
        ("USB Drives 32GB (pack)", 2, 19.99),
    ],
    notes="Paid by company credit card on delivery.",
)

print("\nAll sample invoices created in data/documents/")
print("Upload them to FinDoc AI to test the system.")
