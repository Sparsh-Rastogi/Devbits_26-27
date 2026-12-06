"""Topic 5 - Step 3: PDF Parsing Gotchas (Tables & Layout).

Builds a tiny 1-page sample PDF in memory containing a 2-column pricing table,
then extracts it with `pypdf` in `plain` vs `layout` mode so you can compare!

Run:
  python rag/code/topic_05/03_pdf_parsing_gotchas.py
"""

import io
from pypdf import PdfReader


def make_sample_pdf_bytes():
    """Create a valid minimal 1-page PDF containing a small table."""
    content_stream = (
        "BT\n"
        "/F1 12 Tf\n"
        "50 750 Td (Northstar Cloud Pricing Table) Tj\n"
        "0 -25 Td (Tier) Tj 180 0 Td (Monthly Cost) Tj 160 0 Td (Rate Limit) Tj\n"
        "-340 -20 Td (Free) Tj 180 0 Td ($0) Tj 160 0 Td (30 req/min) Tj\n"
        "-340 -20 Td (Pro) Tj 180 0 Td ($49) Tj 160 0 Td (500 req/min) Tj\n"
        "ET\n"
    ).encode("latin-1")

    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n",
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        f"5 0 obj << /Length {len(content_stream)} >>\nstream\n".encode("latin-1")
        + content_stream
        + b"endstream\nendobj\n",
    ]

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = []
    for obj in objs:
        offsets.append(buf.tell())
        buf.write(obj)

    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets:
        buf.write(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.write(
        f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return buf.getvalue()


pdf_bytes = make_sample_pdf_bytes()
reader = PdfReader(io.BytesIO(pdf_bytes))
page = reader.pages[0]

print("=== Default pypdf extract_text() ===")
print(page.extract_text())

print("\n=== Layout mode extract_text(extraction_mode='layout') ===")
print(page.extract_text(extraction_mode="layout"))
