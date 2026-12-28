"""Build the README figure from the offline demo (simulated edit, no AI model).

Three panels: the original poster, what the simulated model changed, and what
changed after PixelFence. In the two diff panels, green marks changed pixels
inside the authorized box and red marks changed pixels outside it.

    python examples/make_readme_figure.py docs/demo.png
"""

import sys
from pathlib import Path

import numpy as np
from make_demo import PRICE_BOX, _font, poster, simulated_edit
from PIL import Image, ImageDraw

from pixelfence.core import masks
from pixelfence.core.verification import diff_image, verify
from pixelfence.editor import lock_arrays

GAP, PAD, CAPTION = 16, 16, 58
INK, MUTED = (25, 25, 25), (102, 102, 102)


def main(out_path: str) -> None:
    original = np.asarray(poster("$49"))
    candidate = simulated_edit()
    mask = masks.from_bbox(original.shape[:2], PRICE_BOX)
    locked, _patch = lock_arrays(original, candidate, mask, match_color=True, min_change=16)

    raw_report = verify(original, candidate, mask).to_dict()
    locked_report = verify(original, locked, mask).to_dict()
    panels = [
        (original, "1. Original", "Asked for: change $49 to $29."),
        (
            diff_image(original, candidate, mask),
            "2. Simulated model edit",
            f"{raw_report['outside_mask_changed_pixels']:,} pixels changed outside the box (red).",
        ),
        (
            diff_image(original, locked, mask),
            "3. After PixelFence",
            f"{locked_report['outside_mask_changed_pixels']} pixels changed outside the box.",
        ),
    ]

    h, w = original.shape[:2]
    sheet = Image.new("RGB", (PAD * 2 + w * 3 + GAP * 2, PAD * 2 + h + CAPTION), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for i, (array, title, note) in enumerate(panels):
        x = PAD + i * (w + GAP)
        sheet.paste(Image.fromarray(array[..., :3]), (x, PAD))
        draw.text((x, PAD + h + 10), title, font=_font(20), fill=INK)
        draw.text((x, PAD + h + 36), note, font=_font(15), fill=MUTED)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, optimize=True)
    print(f"wrote {out} ({sheet.width}x{sheet.height})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "docs/demo.png")
