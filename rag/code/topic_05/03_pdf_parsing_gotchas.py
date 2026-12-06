"""Topic 5 - Step 3: PDF Parsing Gotchas (Tables & Layout).

By default, builds a tiny 1-page sample PDF in memory so you can see how `pypdf`
extracts a table in `plain` vs `layout` mode.

You can also parse any PDF you add to the repo via `parse_user_pdf()` or `--pdf`:
  python rag/code/topic_05/03_pdf_parsing_gotchas.py
  python rag/code/topic_05/03_pdf_parsing_gotchas.py --pdf path/to/your.pdf
"""

import argparse
import io
from pathlib import Path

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


def parse_user_pdf(pdf_path, extraction_mode="plain"):
    """Load a user-supplied PDF from disk and return extracted text per page."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    reader = PdfReader(path)
    pages = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text(extraction_mode=extraction_mode) or ""
        pages.append((page_num, text))
    return pages


parser = argparse.ArgumentParser(description="Inspect pypdf plain vs. layout text extraction.")
#For custom pdf print... add path in default="./rag/code/topic_05/file_name.pdf"
parser.add_argument("--pdf", default=None, help="Optional path to your own PDF file.") 
args = parser.parse_args()
print(args)
if args.pdf:
    for mode in ("plain", "layout"):
        pages = parse_user_pdf(args.pdf, extraction_mode=mode)
        print(f"\n=== {args.pdf} ({len(pages)} page(s), mode='{mode}') ===")
        for page_num, text in pages:
            print(f"\n--- Page {page_num} ---")
            print(text)
else:
    reader = PdfReader(io.BytesIO(make_sample_pdf_bytes()))
    page = reader.pages[0]

    print("=== Default pypdf extract_text() ===")
    print(page.extract_text())

    print("\n=== Layout mode extract_text(extraction_mode='layout') ===")
    print(page.extract_text(extraction_mode="layout"))
