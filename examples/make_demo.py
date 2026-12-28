"""Build a small offline demo: a poster, and a simulated sloppy "model edit".

The simulated edit changes the price as asked, but also shifts colours and
adds noise across the whole image, the way an unconstrained image model does.
No AI model is involved; this only produces inputs for the CLI.

    python examples/make_demo.py demo_out
    pixelfence lock demo_out/poster.png demo_out/model_output.png \
        --bbox 60,250,330,340 -o demo_out/locked.png \
        --patch demo_out/edit.pfpatch --diff demo_out/locked_diff.png
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PRICE_BOX = (60, 250, 330, 340)


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def poster(price: str) -> Image.Image:
    img = Image.new("RGB", (640, 400), (247, 241, 227))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 640, 70), fill=(34, 49, 63))
    draw.text((30, 18), "SUMMER SALE", font=_font(34), fill=(255, 255, 255))
    draw.text((60, 110), "Glass water bottle", font=_font(30), fill=(34, 49, 63))
    draw.text((60, 160), "750 ml, leak-proof lid", font=_font(20), fill=(90, 90, 90))
    draw.text((70, 255), price, font=_font(70), fill=(192, 57, 43))
    draw.rounded_rectangle((430, 100, 540, 350), radius=30, fill=(41, 128, 185))
    draw.rectangle((462, 70, 508, 105), fill=(52, 73, 94))
    draw.ellipse((560, 300, 610, 350), fill=(39, 174, 96))
    return img


def simulated_edit() -> np.ndarray:
    """The poster with the price changed, plus side effects across the image."""
    edited = np.asarray(poster("$29")).astype(np.int16)
    rng = np.random.default_rng(0)
    edited += rng.integers(-3, 4, edited.shape)          # noise everywhere
    edited[..., 2] += 6                                  # global colour drift
    edited[280:360, 550:620] = (247, 241, 227)           # the green dot vanishes
    return np.clip(edited, 0, 255).astype(np.uint8)


def main(out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    poster("$49").save(out / "poster.png")
    Image.fromarray(simulated_edit()).save(out / "model_output.png")
    print(f"wrote {out / 'poster.png'} and {out / 'model_output.png'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "demo_out")
