"""Sequential-edit drift benchmark, with a SIMULATED image model.

Question: when ten small edits are applied one after another, how far do the
pixels nobody asked to change move away from the original?

No AI model is used. `simulated_model` stands in for one: it makes the
requested local change, and also adds faint noise and a slight colour drift to
the whole image, which is the failure PixelFence exists for. The size of that
side effect (NOISE, DRIFT) is an assumption chosen for this script, not a
measurement of any real model. The numbers therefore show how the two
pipelines behave, not how bad any real model is.

Two chains start from the same image and receive the same ten requests:

- unconstrained: each model output is fed straight into the next edit
- fenced: each model output goes through pixelfence.lock_arrays first

    python benchmarks/sequential_drift.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pixelfence.core import masks
from pixelfence.editor import lock_arrays

SIZE = (384, 512)  # height, width
NOISE = 2  # per edit, each channel moves by a random integer in [-NOISE, NOISE]
DRIFT = (1, 0, -1)  # per edit, added to the red, green and blue channels
SEED = 0

# Ten requested edits: (box as x0, y0, x1, y1, fill colour).
EDITS = [
    ((24, 24, 88, 72), (220, 60, 50)),
    ((130, 30, 200, 80), (40, 120, 220)),
    ((250, 20, 310, 76), (250, 200, 40)),
    ((370, 34, 440, 90), (30, 170, 110)),
    ((40, 150, 110, 210), (150, 80, 200)),
    ((180, 140, 260, 200), (240, 130, 30)),
    ((330, 150, 400, 220), (20, 40, 60)),
    ((60, 280, 140, 350), (245, 245, 245)),
    ((220, 270, 300, 340), (200, 40, 120)),
    ((380, 280, 470, 350), (60, 200, 210)),
]


def base_image() -> np.ndarray:
    """A synthetic scene: two gradients and a few flat shapes."""
    h, w = SIZE
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.empty((h, w, 3), dtype=np.uint8)
    img[..., 0] = 60 + (xx * 120) // w
    img[..., 1] = 90 + (yy * 100) // h
    img[..., 2] = 140 - (xx * 60) // w
    img[100:130, :] = (235, 225, 200)
    img[230:260, 100:420] = (40, 50, 70)
    return img


def simulated_model(image: np.ndarray, box, colour, rng) -> np.ndarray:
    """Stand-in for an image model: does the edit, and disturbs everything else."""
    x0, y0, x1, y1 = box
    out = image.astype(np.int16)
    out[y0:y1, x0:x1] = colour
    out += rng.integers(-NOISE, NOISE + 1, out.shape)
    out += np.array(DRIFT, dtype=np.int16)
    return np.clip(out, 0, 255).astype(np.uint8)


def _measure(original: np.ndarray, current: np.ndarray, untouched: np.ndarray) -> dict:
    diff = np.abs(current.astype(np.int16) - original.astype(np.int16))[untouched]
    changed = diff.max(axis=-1) > 0
    return {
        "mean_abs_error": round(float(diff.mean()), 4),
        "max_abs_error": int(diff.max()),
        "changed_percent": round(100.0 * float(changed.mean()), 4),
    }


def run(edits=EDITS, seed: int = SEED) -> dict:
    original = base_image()
    shape = original.shape[:2]
    # Pixels outside every requested box: nobody asked for these to change.
    untouched = ~masks.union(*[masks.from_bbox(shape, box) for box, _ in edits])

    raw = original.copy()
    fenced = original.copy()
    rng_raw = np.random.default_rng(seed)
    rng_fenced = np.random.default_rng(seed)
    steps = [
        {
            "edits_applied": 0,
            "unconstrained": _measure(original, raw, untouched),
            "fenced": _measure(original, fenced, untouched),
        }
    ]
    for count, (box, colour) in enumerate(edits, start=1):
        raw = simulated_model(raw, box, colour, rng_raw)
        candidate = simulated_model(fenced, box, colour, rng_fenced)
        fenced, _patch = lock_arrays(fenced, candidate, masks.from_bbox(shape, box))
        steps.append(
            {
                "edits_applied": count,
                "unconstrained": _measure(original, raw, untouched),
                "fenced": _measure(original, fenced, untouched),
            }
        )
    return {
        "benchmark": "sequential_drift",
        "model": "simulated (no AI model was run)",
        "assumptions": {
            "noise_per_edit": NOISE,
            "drift_per_edit_rgb": list(DRIFT),
            "seed": seed,
            "image_size": [shape[1], shape[0]],
        },
        "measured_over": "pixels outside all requested edit boxes",
        "untouched_pixels": int(untouched.sum()),
        "steps": steps,
    }


# --- chart -----------------------------------------------------------------

_INK, _MUTED, _GRID, _AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
_RAW, _FENCED = "#257de0", "#f47230"
_FONT = 'font-family="system-ui, -apple-system, Segoe UI, sans-serif"'


def chart_svg(results: dict, label: str = "Simulated benchmark", source: str = "Simulated model") -> str:
    steps = results["steps"]
    raw = [s["unconstrained"]["mean_abs_error"] for s in steps]
    fenced = [s["fenced"]["mean_abs_error"] for s in steps]
    n = len(steps) - 1
    w, h = 760, 420
    left, right, top, bottom = 56, 200, 96, 56
    pw, ph = w - left - right, h - top - bottom
    y_max = max(5, int(np.ceil(max(raw) / 5.0)) * 5)

    def px(i):
        return left + pw * i / n

    def py(v):
        return top + ph * (1 - v / y_max)

    def path(values):
        return " ".join(
            f"{'M' if i == 0 else 'L'}{px(i):.1f},{py(v):.1f}" for i, v in enumerate(values)
        )

    out = [
        (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" '
        f'height="{h}" role="img" aria-label="{label}: mean error of pixels '
        f"nobody asked to change, after each of {n} sequential edits. Unconstrained chain "
        f'reaches {raw[-1]:.1f} levels; with PixelFence it stays at {fenced[-1]:.0f}.">'),
        f'<rect width="{w}" height="{h}" rx="8" fill="#ffffff"/>',
        (f'<text x="{left}" y="34" {_FONT} font-size="17" font-weight="600" fill="{_INK}">'
        "Drift in pixels nobody asked to change</text>"),
        (f'<text x="{left}" y="56" {_FONT} font-size="13" fill="{_MUTED}">'
        f"{source}, {n} sequential edits. Mean error versus the original, "
        "in levels (0 to 255).</text>"),
    ]
    for tick in range(0, y_max + 1, 5):
        y = py(tick)
        colour = _AXIS if tick == 0 else _GRID
        out.append(
            f'<line x1="{left}" x2="{left + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="{colour}"/>'
        )
        out.append(
            f'<text x="{left - 10}" y="{y + 4:.1f}" {_FONT} font-size="12" fill="{_MUTED}" '
            f'text-anchor="end">{tick}</text>'
        )
    for i in range(0, n + 1, 2 if n > 6 else 1):
        out.append(
            f'<text x="{px(i):.1f}" y="{top + ph + 20}" {_FONT} font-size="12" fill="{_MUTED}" '
            f'text-anchor="middle">{i}</text>'
        )
    out.append(
        f'<text x="{left + pw / 2:.1f}" y="{h - 14}" {_FONT} font-size="12" fill="{_MUTED}" '
        'text-anchor="middle">Edits applied</text>'
    )
    for values, colour, name in ((raw, _RAW, "Unconstrained"), (fenced, _FENCED, "With PixelFence")):
        out.append(
            f'<path d="{path(values)}" fill="none" stroke="{colour}" stroke-width="2" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
        )
        x, y = px(n), py(values[-1])
        out.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{colour}" stroke="#ffffff" '
            'stroke-width="2"/>'
        )
        label_y = y + 4 if values[-1] > 0 else y - 6
        out.append(
            f'<text x="{x + 12:.1f}" y="{label_y:.1f}" {_FONT} font-size="13" fill="{_INK}">'
            f'<tspan font-weight="600">{values[-1]:.1f}</tspan> {name}</text>'
        )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", type=Path, default=root / "benchmarks/results/sequential_drift.json")
    parser.add_argument("--chart", type=Path, default=root / "docs/sequential_drift.svg")
    args = parser.parse_args()

    results = run()
    for target, text in ((args.json, json.dumps(results, indent=2) + "\n"), (args.chart, chart_svg(results))):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
    last = results["steps"][-1]
    print("SIMULATED model, no AI was run.")
    print(f"after {last['edits_applied']} edits, pixels outside all edit boxes:")
    for name in ("unconstrained", "fenced"):
        m = last[name]
        print(
            f"  {name:<14} mean error {m['mean_abs_error']:.2f}  max {m['max_abs_error']}  "
            f"changed {m['changed_percent']:.1f}%"
        )
    print(f"wrote {args.json} and {args.chart}")


if __name__ == "__main__":
    main()
