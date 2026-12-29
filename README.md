# PixelFence

**A deterministic image editing layer for probabilistic AI agents.**

AI edits your images. PixelFence makes sure it only edits what you asked for.

![Three panels: the original poster, a simulated model edit that changed 227,680 pixels outside the requested box, and the PixelFence result with 0 pixels changed outside it](docs/demo.png)

*An offline demo with a simulated edit; no AI model was run. Red marks pixels
that changed outside the requested box, green marks changes inside it. Most of
the red is noise of a few levels, too faint to see but enough to add up over
repeated edits.*

Ask an image model to change one thing and it often changes other things too.
PixelFence takes the model's output, keeps it inside a region you authorize,
restores every other pixel from the original, and gives you a report proving
it. It works with an edit from any tool, and ships as an MCP server so an
agent can fence its own edits.

> Status: early, and not yet on PyPI. There is no AI in this package: it does
> not generate edits or find regions for you.

## Quick start

```bash
git clone <this repository>
cd pixelfence
pip install -e ".[mcp]"

python examples/make_demo.py demo_out
pixelfence lock demo_out/poster.png demo_out/model_output.png \
    --bbox 60,250,330,340 --match-color --min-change 16 -o demo_out/locked.png
pixelfence verify demo_out/poster.png demo_out/locked.png --bbox 60,250,330,340
```

## The guarantee

Given an original image `I`, a candidate edit `G` and a boolean mask `M`, the
output `O` satisfies, for every pixel `p`:

```
O[p] = G[p]   if M[p]
O[p] = I[p]   otherwise
```

This is enforced by direct integer array assignment and re-checked at run time
before any result is returned. It applies to the normalised 8-bit RGB/RGBA
array described in [`core/image.py`](src/pixelfence/core/image.py): EXIF
orientation applied, no colour management, lossless PNG output.

Pixel preservation is not semantic correctness. PixelFence proves what did not
change. Whether the edit you wanted actually happened is a separate question:
the report says `semantic_verification: "not_verified"` unless you ask for the
one check that exists, an OCR check for text edits (see below).

## Python

```python
from pixelfence import lock_edit

result = lock_edit("poster.png", "model_output.png", "mask.png")

result.save("corrected.png")
result.save_diff("diff.png")
result.save_patch("edit.pfpatch")
print(result.report)
```

## CLI

```bash
pixelfence lock poster.png model_output.png --mask mask.png -o corrected.png --patch edit.pfpatch
pixelfence verify poster.png corrected.png --mask mask.png
pixelfence diff poster.png corrected.png -o diff.png
pixelfence undo corrected.png edit.pfpatch -o restored.png
pixelfence inspect edit.pfpatch
```

`--bbox x0,y0,x1,y1` can be used instead of, or together with, `--mask`.
`verify` exits with code 1 if any pixel outside the mask differs.

## MCP server

Lets an AI agent fence its own image edits. It needs the `mcp` extra, as in
the quick start.

Claude Code, from your project folder:

```bash
claude mcp add pixelfence -- pixelfence mcp
```

Claude Desktop and other clients that take a JSON config:

```json
{
  "mcpServers": {
    "pixelfence": {
      "command": "pixelfence",
      "args": ["mcp", "--allow", "/absolute/path/to/your/images"]
    }
  }
}
```

| Tool | What it does |
|---|---|
| `register_image` | Bring an image in from a file path or base64 and get an `image_id`. |
| `get_image` | Look at an image; `crop` zooms in, `grid` draws labelled coordinate lines. |
| `preview_edit_mask` | Show a region tinted on the image before editing. |
| `lock_image_edit` | Keep a candidate edit inside a region; restore everything else exactly. |
| `verify_image_edit` | Count which pixels differ and whether any are outside a region. |
| `get_image_diff` | Picture of the changes: green inside the region, red outside. |
| `undo_image_edit` | Revert a locked edit. |
| `export_image` | Write an image to a `.png` path in an allowed directory. |

Regions are boxes (`[x0, y0, x1, y1]`, far edges exclusive), polygons, a
black-and-white mask image, or any mix; `protected_boxes` are always excluded.
Every tool returns JSON, and tools with something to show also return labelled
preview images (at most 1024 px on the long side). `lock_image_edit` returns
the result, a close-up of the region and a diff. The full-resolution result is
the PNG at `result_path`, or at `output_path` if you give one.

### Seams

A locked edit can be exact and still look pasted in, if the candidate's colours
drifted. Every lock reports a `seam` estimate (`low`, `medium` or `high`) and
`warnings` saying what to try. `match_color` (`--match-color` on the CLI)
measures the drift just outside the region and removes it inside, and
`feather` blends the edge. `min_change` (`--min-change`) keeps only the pixels
the candidate changed by more than a threshold and restores the rest of the
region from the original, which removes the faint noise a model adds around
the real edit. All three only touch pixels inside the region. The seam
estimate is a heuristic about appearance, separate from the pixel guarantee.

`min_change` is a trade-off: set too high, it drops subtle parts of a real
edit, such as a soft shadow or a slight colour change.

What to know before relying on it:

- **File access.** The server only reads images from the directories given
  with `--allow` (default: the directory it was started in) and never fetches
  URLs. Registered images and patches are kept in `~/.pixelfence/workspace`
  (change with `--workspace`). Your original files are never modified.
- **Chat apps.** An MCP server cannot see images attached to a chat or made by
  the host's built-in image generator unless the host saves them to disk or
  passes them as base64. This works best in agents with file access, such as
  Claude Code.
- **It does not intercept anything.** The agent has to call these tools.
- Only the stdio transport is implemented. It has been tested with the MCP
  Python SDK's client, not yet inside every host listed above.

## Spill: when the region is too small

The fence is safe by construction, but the region can be wrong. If the new
text is wider than the old, the edit is cut at the region's edge and you get
half of it. Every lock therefore also reports `spill`, computed from what the
candidate changed outside the region:

- `cut_off`: a clear change continues across the region's edge.
- `detached`: a clear change somewhere else. It was discarded. It might belong
  to the edit (a shadow, a reflection) or be the model misbehaving.

Each one is listed under `dependencies` with its box and the reason. PixelFence
then proposes a larger region and **never applies it**. Accepting it is a
second, explicit lock:

```bash
pixelfence lock original.png candidate.png -o out.png --bbox 60,250,130,340 \
    --proposed-mask proposal.png          # spill.status: "cut_off"
pixelfence lock original.png candidate.png -o out.png --mask proposal.png
```

Spill detection compares pixels. It ignores uniform colour drift and specks,
and it does not know what a change means, so look at the proposal before
accepting it.

## Checking a text edit

The fence proves *where* an edit landed, not *what* it says. For text edits
you can state what the region should read, and an OCR engine reads the fenced
result:

```bash
pip install "pixelfence[ocr]"
pixelfence lock original.png candidate.png -o out.png --bbox 60,250,330,340 \
    --expect-text "$39" --expect-absent "$49"
```

The report's `semantic_verification` becomes `text_verified` if the expected
text was read in the region, `text_mismatch` if it was not (exit code 3; the
image is still written), and stays `not_verified` if nothing could be read.
With `pixelfence edit --attempts N`, a mismatch triggers another attempt.

This checks characters only: whitespace is ignored, case is not. It says
nothing about font, colour or layout, and OCR engines misread things. The
default engine is [RapidOCR](https://github.com/RapidAI/RapidOCR) (Apache
2.0), which runs locally on the CPU.

## Using an image model directly

`pixelfence edit` asks a model for the edit and fences its output in one step:

```bash
pixelfence edit poster.png -i "Change the price from $49 to $39" \
    --provider qwen-local --bbox 60,250,330,340 \
    --resize-candidate --match-color --min-change 24 -o out.png
```

`--attempts N` asks the model again, with the next seed, when its edit is cut
off by the region, and keeps the attempt with the least cut off.

One provider ships: `qwen-local`, which runs
[Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)
(Apache 2.0) on your own GPU. It needs `pip install "pixelfence[qwen]"` on top
of a CUDA build of PyTorch, and about 31 GB of model files that PixelFence
will not download for you. Fetch them yourself with `huggingface_hub`:

| Repository | Files |
|---|---|
| `Qwen/Qwen-Image-Edit-2511` | `model_index.json`, `scheduler/`, `tokenizer/`, `processor/`, `vae/`, `text_encoder/`, `transformer/config.json` |
| `unsloth/Qwen-Image-Edit-2511-GGUF` | `qwen-image-edit-2511-Q4_K_M.gguf` |
| `lightx2v/Qwen-Image-Edit-2511-Lightning` | `Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors` |

It has been run on exactly one machine (Windows, RTX 4070 Laptop with 8 GB,
32 GB RAM), where an edit took about 110 seconds. The model redraws the whole
image at about one megapixel, so `--resize-candidate` is usually needed and
`--match-color --min-change` usually helps.

## Patches

A `.pfpatch` file records one edit: the authorized mask, the pixels that
actually changed, and their values before and after. It is a ZIP of JSON and
raw bytes (documented in [`core/patch.py`](src/pixelfence/core/patch.py)),
never pickle. A patch only applies to the exact image it was made from and
reverts to it bit for bit.

## Benchmark: sequential edits

![Line chart from a simulated benchmark: after 10 sequential edits the unconstrained chain's untouched pixels are off by a mean of 7.9 levels; with PixelFence the error stays at 0](docs/sequential_drift.svg)

Ten small edits are applied one after another, and the chart tracks the pixels
that no edit asked to change.

| After 10 edits, pixels outside every edit box | Mean error (0 to 255) | Largest error | Pixels changed |
|---|---|---|---|
| Unconstrained: each output feeds the next edit | 7.88 | 28 | 100% |
| With PixelFence | 0 | 0 | 0% |

Read this for what it is:

- **The model is simulated.** [`benchmarks/sequential_drift.py`](benchmarks/sequential_drift.py)
  stands in for an image model with a function that makes the requested change
  and adds noise of up to 2 levels and a colour drift of 1 level per edit. Those
  sizes are assumptions, not measurements of any real model, so the 7.88 says
  nothing about how much a particular model drifts.
- **The zero is by construction.** It is the guarantee above, shown over a
  chain of edits. It would be zero for any model.
- No benchmark against real image models has been run yet.

Reproduce it with `python benchmarks/sequential_drift.py`; the numbers are in
[`benchmarks/results/sequential_drift.json`](benchmarks/results/sequential_drift.json).

## Known limitations

- Images must already be the same size and aligned. Nothing is resized.
- A hard mask edge can leave a visible seam if the candidate's colours drifted.
  `--match-color` removes a uniform drift and `--feather` softens the edge, but
  neither fixes lighting gradients, noise or texture differences.
- Edits with side effects outside the region (an object's shadow or reflection)
  are cut off at the region edge. Spill detection reports this and proposes a
  larger region, but it is a pixel heuristic and can miss faint changes.
- Only text edits can be checked against what was asked for, and only by OCR.
  Nothing checks any other kind of edit.
- CMYK, 16-bit greyscale, float and multi-frame images are rejected.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

All tests run offline, on CPU, with no API keys. See
[CONTRIBUTING.md](CONTRIBUTING.md) for how to set up and what a change needs.

## License

[Apache 2.0](LICENSE).
