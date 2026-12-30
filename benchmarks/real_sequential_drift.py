"""Sequential-edit drift benchmark with a REAL image model.

Question: when several small text edits are applied one after another by a
real image-editing model, how far do the pixels nobody asked to change move
away from the original, with and without PixelFence?

Two chains start from the same synthetic poster and receive the same requests:

- unconstrained: each model output is fed straight into the next edit
- fenced: each model output goes through PixelFence first, and the fenced
  result is fed into the next edit

Both chains use the same model, settings and seed. Drift is measured over the
pixels outside every requested edit box. An OCR engine then reads each edited
region in both chains, so the comparison also shows whether the edits landed.

This needs the model on this machine (see the README, "Using an image model
directly") and takes a few minutes per edit. Model outputs are cached in
``--work``, so an interrupted run resumes.

    python benchmarks/real_sequential_drift.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pixelfence.checks.text import check_text
from pixelfence.core import masks
from pixelfence.providers.base import Candidate
from pixelfence.providers.pipeline import generate_and_lock

SIZE = (1280, 800)  # width, height: the size the model returns, so nothing is resized
SEED = 0
ATTEMPTS = 2  # fenced chain only: one retry if the edit is cut off or reads wrong
LOCK_OPTIONS = {"match_color": True, "min_change": 24}
CLEAR_CHANGE = 24  # a pixel "clearly changed" if any channel moved by more than this

KEEP = "Keep everything else exactly the same."
# The requested edits, in order. box is x0, y0, x1, y1. "new" is the changed
# word OCR must find in the box afterwards, and "old" the one it must not.
EDITS = [
    {"name": "price", "box": (40, 350, 400, 520), "old": "$49", "new": "$39",
     "instruction": f'Change the price from "$49" to "$39". {KEEP}'},
    {"name": "title", "box": (40, 130, 800, 250), "old": "Glass", "new": "Steel",
     "instruction": f'Change the text "Glass water bottle" to "Steel water bottle". {KEEP}'},
    {"name": "badge", "box": (1030, 10, 1230, 80), "old": "NEW", "new": "SALE",
     "instruction": f'Change the word "NEW" in the orange badge to "SALE". {KEEP}'},
    {"name": "button", "box": (50, 600, 370, 700), "old": "Buy", "new": "Order",
     "instruction": f'Change the button text from "Buy now" to "Order now". {KEEP}'},
    {"name": "footer", "box": (40, 735, 560, 795), "old": "$25", "new": "$30",
     "instruction": f'Change "Free shipping over $25" to "Free shipping over $30". {KEEP}'},
    {"name": "capacity", "box": (40, 260, 460, 330), "old": "750", "new": "500",
     "instruction": f'Change the text "750 ml capacity" to "500 ml capacity". {KEEP}'},
]
# Text no edit asks to change. OCR reads it at the end in both chains.
BYSTANDERS = [
    {"name": "brand", "box": (40, 10, 300, 85), "text": "AQUA"},
    {"name": "fine print", "box": (40, 530, 700, 590), "text": "Dishwasher safe. Two year warranty."},
]


def base_image() -> np.ndarray:
    """A synthetic product poster drawn with Pillow's built-in font."""
    img = Image.new("RGB", SIZE, (247, 244, 238))
    d = ImageDraw.Draw(img)

    def text(xy, value, size, fill):
        d.text(xy, value, font=ImageFont.load_default(size), fill=fill)

    d.rectangle((0, 0, 1280, 90), fill=(28, 42, 58))
    text((60, 22), "AQUA", 44, (255, 255, 255))
    d.rounded_rectangle((1050, 22, 1210, 68), radius=10, fill=(244, 114, 48))
    text((1090, 28), "NEW", 32, (255, 255, 255))
    text((60, 150), "Glass water bottle", 72, (25, 25, 25))
    text((60, 272), "750 ml capacity", 40, (90, 90, 90))
    text((60, 370), "$49", 120, (20, 110, 90))
    text((60, 545), "Dishwasher safe. Two year warranty.", 28, (110, 110, 110))
    d.rounded_rectangle((60, 612, 360, 688), radius=14, fill=(20, 110, 90))
    text((132, 628), "Buy now", 40, (255, 255, 255))
    d.rectangle((0, 730, 1280, 800), fill=(228, 224, 216))
    text((60, 748), "Free shipping over $25", 30, (70, 70, 70))
    # The product: a bottle with a cap and a label band.
    d.rounded_rectangle((930, 150, 1010, 210), radius=8, fill=(60, 70, 80))
    d.rounded_rectangle((880, 200, 1060, 660), radius=40, fill=(120, 175, 205))
    d.rectangle((880, 380, 1060, 470), fill=(245, 245, 245))
    d.ellipse((905, 240, 935, 340), fill=(170, 210, 230))
    return np.asarray(img, dtype=np.uint8)


class CachingProvider:
    """Stores each model output on disk, keyed by input image, request and seed."""

    def __init__(self, factory, work: Path):
        self._factory = factory
        self._inner = None
        self.work = Path(work)
        self.seed = SEED
        self.name = "cached"
        self.calls: list[dict] = []

    def edit(self, image: np.ndarray, instruction: str, mask=None) -> Candidate:
        image = np.ascontiguousarray(image)
        digest = hashlib.sha256()
        digest.update(repr(image.shape).encode())
        digest.update(image.tobytes())
        digest.update(instruction.encode())
        digest.update(str(self.seed).encode())
        stem = self.work / digest.hexdigest()[:20]
        png, meta = stem.with_suffix(".png"), stem.with_suffix(".json")
        if png.exists() and meta.exists():
            info = json.loads(meta.read_text(encoding="utf-8"))
            self.calls.append({"cached": True, **info["details"]})
            return Candidate(
                image=np.asarray(Image.open(png).convert("RGB"), dtype=np.uint8),
                provider=info["provider"], model=info["model"], details=info["details"],
            )
        if self._inner is None:
            self._inner = self._factory()
        self._inner.seed = self.seed
        out = self._inner.edit(image, instruction, mask)
        self.work.mkdir(parents=True, exist_ok=True)
        Image.fromarray(out.image).save(png)
        meta.write_text(
            json.dumps({"provider": out.provider, "model": out.model, "details": out.details}),
            encoding="utf-8",
        )
        self.calls.append({"cached": False, **out.details})
        return out


def _measure(original: np.ndarray, current: np.ndarray, untouched: np.ndarray) -> dict:
    diff = np.abs(current.astype(np.int16) - original.astype(np.int16))[untouched]
    worst = diff.max(axis=-1)
    return {
        "mean_abs_error": round(float(diff.mean()), 4),
        "max_abs_error": int(diff.max()),
        "changed_percent": round(100.0 * float((worst > 0).mean()), 4),
        "clearly_changed_percent": round(100.0 * float((worst > CLEAR_CHANGE).mean()), 4),
    }


def _read(image, box, expected, reader, absent=None) -> dict:
    if reader is None:
        return {"status": "not_checked"}
    report = check_text(image, masks.from_bbox(image.shape[:2], box), expected, reader, absent=absent)
    return {"status": report["status"], "read": report["read"]}


def _holding(image, edits, reader) -> dict:
    """Which of the edits made so far still read as requested."""
    checks = {e["name"]: _read(image, e["box"], e["new"], reader, e["old"]) for e in edits}
    return {
        "passed": sum(c["status"] == "passed" for c in checks.values()),
        "of": len(checks),
        "regions": checks,
    }


def run(provider, reader=None, *, original=None, edits=EDITS, bystanders=BYSTANDERS,
        attempts: int = ATTEMPTS, keep_images: bool = False) -> dict:
    original = base_image() if original is None else original
    shape = original.shape[:2]
    untouched = ~masks.union(*[masks.from_bbox(shape, e["box"]) for e in edits])

    raw, fenced = original.copy(), original.copy()
    steps = [{
        "edits_applied": 0,
        "unconstrained": _measure(original, raw, untouched),
        "fenced": _measure(original, fenced, untouched),
    }]
    for count, edit in enumerate(edits, start=1):
        mask = masks.from_bbox(shape, edit["box"])

        provider.seed = SEED
        candidate = provider.edit(raw, edit["instruction"], None).image
        if candidate.shape != raw.shape:
            raise SystemExit(
                f"the model returned {candidate.shape[1]}x{candidate.shape[0]}, not the "
                "input size; this benchmark does not resize"
            )
        raw = candidate

        provider.seed = SEED
        result, _candidate = generate_and_lock(
            fenced, edit["instruction"], mask, provider,
            attempts=attempts,
            expect_text=edit["new"] if reader is not None else None,
            expect_absent=edit["old"] if reader is not None else None,
            text_reader=reader,
            **LOCK_OPTIONS,
        )
        fenced = result.image
        report = result.report
        tried = report.get("attempts", {})
        steps.append({
            "edits_applied": count,
            "edit": edit["name"],
            "unconstrained": {
                **_measure(original, raw, untouched),
                "edits_reading_as_requested": _holding(raw, edits[:count], reader),
            },
            "fenced": {
                **_measure(original, fenced, untouched),
                "edits_reading_as_requested": _holding(fenced, edits[:count], reader),
                "outside_mask_changed_pixels": report["outside_mask_changed_pixels"],
                "spill": report["spill"]["status"],
                "semantic_verification": report["semantic_verification"],
                "attempts_used": len(tried.get("tried", [])) or 1,
                "attempt_chosen": tried.get("chosen", 1),
            },
        })

    out = {
        "benchmark": "real_sequential_drift",
        "settings": {
            "seed": SEED,
            "image_size": [shape[1], shape[0]],
            "fenced_attempts_allowed": attempts,
            "lock_options": LOCK_OPTIONS,
            "clear_change_threshold": CLEAR_CHANGE,
        },
        "measured_over": "pixels outside all requested edit boxes",
        "untouched_pixels": int(untouched.sum()),
        "edits": [{k: e[k] for k in ("name", "box", "instruction", "new")} for e in edits],
        "steps": steps,
        "bystander_text": {
            b["name"]: {
                "expected": b["text"],
                "unconstrained": _read(raw, b["box"], b["text"], reader),
                "fenced": _read(fenced, b["box"], b["text"], reader),
            }
            for b in bystanders
        },
    }
    if keep_images:
        out["_images"] = {"original": original, "unconstrained": raw, "fenced": fenced}
    return out


def figure(original, raw, fenced, untouched_note: str) -> Image.Image:
    """Top row: the three images. Bottom row: what moved, amplified."""
    w, h, pad, head = 640, 400, 16, 34
    sheet = Image.new("RGB", (3 * w + 4 * pad, 2 * (h + head) + 3 * pad), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(20)

    def amplified(image):
        diff = np.abs(image.astype(np.int16) - original.astype(np.int16)).max(axis=-1)
        level = np.clip(diff * 8, 0, 255).astype(np.uint8)
        return np.dstack([level, level // 4, level // 4])

    rows = [
        [("Original", original), ("Unconstrained chain", raw), ("With PixelFence", fenced)],
        [("", None), ("Difference from original, 8x", amplified(raw)),
         ("Difference from original, 8x", amplified(fenced))],
    ]
    for r, row in enumerate(rows):
        for c, (label, image) in enumerate(row):
            x, y = pad + c * (w + pad), pad + r * (h + head + pad)
            if image is None:
                d.multiline_text((x, y + head), untouched_note, font=font, fill=(60, 60, 60), spacing=8)
                continue
            d.text((x, y + 4), label, font=font, fill=(25, 25, 25))
            panel = Image.fromarray(image).resize((w, h), Image.Resampling.LANCZOS)
            sheet.paste(panel, (x, y + head))
    return sheet


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", type=Path, default=root / "benchmarks/results/real_sequential_drift.json")
    parser.add_argument("--chart", type=Path, default=root / "docs/real_sequential_drift.svg")
    parser.add_argument("--figure", type=Path, default=root / "docs/real_sequential_drift.png")
    parser.add_argument("--work", type=Path, default=root / "demo_out/real_bench")
    parser.add_argument("--edits", type=int, default=len(EDITS))
    args = parser.parse_args()

    from pixelfence.checks.text import get_reader
    from pixelfence.providers.base import get_provider

    provider = CachingProvider(lambda: get_provider("qwen-local", seed=SEED), args.work)
    reader = get_reader("rapidocr")
    results = run(provider, reader, edits=EDITS[: args.edits], keep_images=True)
    images = results.pop("_images")

    fresh = [c for c in provider.calls if not c["cached"]]
    seconds = [c["seconds_encode"] + c["seconds_load"] + c["seconds_denoise"] for c in provider.calls]
    first = provider.calls[0]
    results["model"] = {
        "name": "Qwen-Image-Edit-2511, Q4_K_M GGUF, Lightning 4-step LoRA, run locally",
        "steps": first.get("steps"),
        "model_calls": len(provider.calls),
        "mean_seconds_per_call": round(sum(seconds) / len(seconds), 1),
        "ocr_engine": getattr(reader, "name", "rapidocr"),
    }

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sequential_drift import chart_svg

    n = len(results["steps"]) - 1
    args.work.mkdir(parents=True, exist_ok=True)
    for name, image in images.items():
        Image.fromarray(image).save(args.work / f"final_{name}.png")
    for target, text in (
        (args.json, json.dumps(results, indent=2) + "\n"),
        (args.chart, chart_svg(results, label="Real-model benchmark",
                               source="Qwen-Image-Edit-2511 run locally")),
    ):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
    last = results["steps"][-1]
    note = (
        f"After {n} sequential edits.\n\nBright = pixels that differ\nfrom the original.\n\n"
        "With PixelFence only the\nrequested boxes differ."
    )
    figure(images["original"], images["unconstrained"], images["fenced"], note).save(args.figure)

    print(f"{len(provider.calls)} model calls ({len(fresh)} run now, the rest from cache)")
    print(f"after {n} edits, pixels outside all edit boxes:")
    for name in ("unconstrained", "fenced"):
        m = last[name]
        held = m["edits_reading_as_requested"]
        print(
            f"  {name:<14} mean error {m['mean_abs_error']:.2f}  max {m['max_abs_error']}  "
            f"changed {m['changed_percent']:.1f}%  clearly {m['clearly_changed_percent']:.2f}%  "
            f"edits reading right {held['passed']}/{held['of']}"
        )
    print(f"wrote {args.json}, {args.chart} and {args.figure}")


if __name__ == "__main__":
    main()
