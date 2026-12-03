"""Print per-page text length, image count and first line, for eyeball verification."""

import pdfplumber

with pdfplumber.open("reports/cib-credit-rating.pdf") as pdf:
    for i, page in enumerate(pdf.pages, 1):
        text = (page.extract_text() or "").strip()
        first = text.splitlines()[0] if text else "(no text)"
        print(f"p{i:2d} | {len(text):5d} chars | {len(page.images)} img | {first[:78]}")
