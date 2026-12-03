"""Layout check: no ink outside the printable area, no empty pages.

Renders every page and measures the bounding box of non-white pixels. A cell
that failed to wrap shows up immediately as ink past the right margin.
"""

from __future__ import annotations

import sys

import pypdfium2 as pdfium

PDF = sys.argv[1] if len(sys.argv) > 1 else "reports/cib-credit-rating.pdf"
DPI = 100
MARGIN_PT = 22 * 72 / 25.4  # 22 mm in points

doc = pdfium.PdfDocument(PDF)
scale = DPI / 72
problems = 0

for index in range(len(doc)):
    page = doc[index]
    width_pt, height_pt = page.get_size()
    bitmap = page.render(scale=scale)
    image = bitmap.to_pil().convert("L")
    inverted = image.point(lambda v: 0 if v > 245 else 255)
    bbox = inverted.getbbox()
    if bbox is None:
        print(f"page {index + 1:2d}: EMPTY")
        problems += 1
        continue
    left, top, right, bottom = bbox
    right_pt = right / scale
    left_pt = left / scale
    bottom_pt = (image.height - bottom) / scale
    over_right = right_pt - (width_pt - MARGIN_PT)
    over_left = MARGIN_PT - left_pt
    flag = ""
    if over_right > 2 or over_left > 2:
        flag = "  <== OUTSIDE MARGIN"
        problems += 1
    print(
        f"page {index + 1:2d}: ink x {left_pt:6.1f}-{right_pt:6.1f} of {width_pt:6.1f}"
        f"  (margin {MARGIN_PT:.0f})  footer_y {bottom_pt:5.1f}{flag}"
    )

print(f"\n{problems} problem page(s)")
sys.exit(1 if problems else 0)
