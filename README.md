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

> Status: early, and not yet on PyPI. The core (fence, verify, undo) uses no AI
> and needs no model. Everything that uses a model is optional, runs locally,
> and is reported as an estimate or opinion, never as proof.

## What it does today

| You want | PixelFence gives you | How sure it is |
|---|---|---|
| Nothing outside my region changes | The fence: the model's output inside the region, the original everywhere else | Exact. Checked pixel by pixel on every run |
| Undo an edit | A reversible patch file | Exact |
| Know if the edit was cut off or leaked elsewhere | Spill detection, with a proposed larger region that is never applied for you | Pixel heuristic |
| Know if a text edit says the right thing | An OCR check of the region | Reads characters, not appearance |
| Not draw the region myself | `--auto-region`: a vision model suggests the box | A suggestion; it can pick the wrong thing |
| A region shaped like the object, not a rectangle | `--shape object`: a segmentation model outlines it | An estimate; only ever narrows your region |
| Know if a non-text edit was made | `--judge`: a vision model's opinion | Weak evidence; it tends to agree |
| A better result when the first try fails | `--attempts`: asks the model again and keeps the best | Uses the checks above |
| Use it from an agent | An MCP server with the fence, verify, diff and undo tools | Same guarantee |

What the evidence is, so far: with a real local model (Qwen-Image-Edit), six
edits in a row on a synthetic poster left 22% of the untouched area clearly
changed when the model ran alone, and 0 pixels changed with the fence. On six
edits of four small photographs, no pixel outside the region changed, and four
of the six results look clean with object-shaped regions. That is one model,
one seed and small images: enough to show the idea works, not enough to call
it robust. Details and limits are in the sections below.

## Quick start

```bash
git clone https://github.com/akeenkarkare/pixelfence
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
the report says `semantic_verification: "not_verified"` unless you ask for a
check: an OCR check for text edits, or a vision model's opinion for anything
else (both below). Only the OCR check is ever reported as verified.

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
measures the drift just outside the region and removes it inside (pixels there
that clearly changed are treated as edits, not drift, and left out), and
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
(For edits that are not text, see `--judge` below.)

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

## Finding the region and judging the result

With the `qwen-local` files installed, a vision model can do two more jobs. It
is the Qwen2.5-VL model that already ships inside Qwen-Image-Edit as its text
encoder, so there is nothing extra to fetch.

**Suggest the region.** Instead of giving a box, let the model read the
instruction and propose one:

```bash
pixelfence locate poster.png -i "Change the price from $49 to $39" --preview box.png
pixelfence edit poster.png -i "Make the bottle red" --provider qwen-local \
    --auto-region --judge --match-color --min-change 24 -o out.png
```

The box is the model's, padded a little, and the report records it under
`auto_region` so you can see where the region came from. It is a suggestion:
check `--preview` when it matters. If the edit turns out to be bigger than the
box, spill detection says so, as with any region.

**Give an opinion on the edit.** `--judge` (on `edit` and `lock`) shows the
model the original and the fenced result and asks whether the instruction was
carried out. The answer is stored as `model_judgement`, and
`semantic_verification` becomes `model_judged_correct` or
`model_judged_incorrect` (exit code 3). With `--attempts N`, an edit judged
incorrect is tried again. This is an opinion, not verification: vision models
miss details and tend to agree. An OCR text check, when you ask for one, takes
priority over it.

**Whole-image requests.** "Make it warmer" has no region. `--auto-region`
recognises such requests and stops (exit code 4) rather than inventing a box.
If that is what you want, say so with `--whole-image`, and list anything that
must survive with `--keep-bbox x0,y0,x1,y1`:

```bash
pixelfence edit poster.png -i "Make the whole image warmer" --provider qwen-local \
    --whole-image --keep-bbox 40,350,400,520 -o out.png
```

Kept boxes are restored exactly, which means they will look pasted in if the
model changed everything around them. With no kept boxes nothing is protected
and the fence only gives you a reversible patch.

What has been tried, all on one synthetic poster with the 4-bit model:

- Region suggestion picked the right element for 9 of 11 local instructions. It
  found nothing for "add a straw to the bottle" and picked the title instead of
  the bottle's label for "make the bottle label say AQUA". Two whole-image
  requests were both recognised.
- The judge answered correctly on 16 of 16 cases built from the benchmark
  images: 6 edits that were made, 6 that were not, 4 where a different edit was
  asked for than the one shown.
- Three end-to-end edits ran (a price change, "make the bottle red", and a
  whole-image warm-up with two kept boxes). In the last one the model redrew
  the scene as a sunset photograph with a different bottle, and the judge still
  said yes. Treat a yes as weak evidence.

These helpers are in the CLI and the Python API (`pixelfence.vision`), not in
the MCP server: an MCP host is usually a vision model itself and can do both
jobs with the tools it already has. Each use loads the model (about 6 GB of
video memory, 30 to 40 seconds), so an `edit --auto-region --judge` takes about
three minutes on the test machine.

## Object-shaped regions

A rectangle around an object also covers what sits next to it. Image models
often change those neighbours too (asked to make a cup blue, one also painted
the saucer blue), and the fenced result then shows a blue rectangle on a red
saucer. `--shape object` narrows each box to the outline of the object in it:

    pixelfence edit photo.png -i "Make the coffee cup blue" --provider qwen-local \
        --bbox 160,10,425,315 --shape object --resize-candidate -o out.png

It works with `--bbox` and `--auto-region`, on both `edit` and `lock`.
`--shape-grow` (default 3) widens the outline by a few pixels, and
`--region-out` writes the region that was used. The report gains a `shape`
entry with how much of each box was kept.

The outline comes from a local Segment Anything 2.1 model
(`facebook/sam2.1-hiera-small`, Apache 2.0, about 184 MB) that runs on the CPU
in about a second. PixelFence never downloads it; fetch it once yourself:

    pip install "pixelfence[segment]"
    hf download facebook/sam2.1-hiera-small config.json preprocessor_config.json processor_config.json model.safetensors

Shaping only ever removes pixels from the region you gave. Anything the model
outlines outside your box is discarded, and if it finds no object in a box the
command stops with exit code 4 and writes nothing, rather than falling back to
the rectangle.

**What has been tried.** Six edits by the local Qwen model on four small
photographs, one seed, judged by eye. With rectangles, three looked clean, one
nearly clean and two showed an obvious pasted rectangle. With object shapes
from the same model outputs, four look clean, one leaves a faint smudge where
a removed spoon was, and one is still visibly wrong: asked to remove a model
shuttle, the model also removed the table under it, so the fenced result has a
notch in the table where the shuttle's base was. No outline can fix an edit
the model got wrong. In all twelve results no pixel outside the region
changed. Every photo came back from the model at a different size and needed
`--resize-candidate`.

Asking again helped in that last case. Run with `--attempts 3`, the model's
first and third tries were cut off at the region's edge by about 12,700 pixels
each and the second by 528; PixelFence kept the second, in which the shuttle
is gone and the table is intact. That is one example, not a rate.

## Patches

A `.pfpatch` file records one edit: the authorized mask, the pixels that
actually changed, and their values before and after. It is a ZIP of JSON and
raw bytes (documented in [`core/patch.py`](src/pixelfence/core/patch.py)),
never pickle. A patch only applies to the exact image it was made from and
reverts to it bit for bit.

## Benchmark: sequential edits

### With a real model

![Top row: the original poster, the unconstrained chain after six edits covered in coloured artifacts, and the PixelFence chain looking clean. Bottom row: difference maps; the unconstrained one is bright almost everywhere, the PixelFence one only inside the six edited boxes](docs/real_sequential_drift.png)

Six small text edits ("change $49 to $39", "change NEW to SALE", ...) are applied
one after another to a synthetic poster by Qwen-Image-Edit-2511 running locally.
One chain feeds each model output straight into the next edit. The other fences
each output first. Same model, same settings, same seed.

![Line chart: mean error of pixels nobody asked to change, after each of 6 sequential edits by Qwen-Image-Edit-2511. The unconstrained chain reaches 24.6 levels; with PixelFence it stays at 0](docs/real_sequential_drift.svg)

| Pixels outside every edit box, versus the original | After 1 edit | After 3 | After 6 |
|---|---|---|---|
| Unconstrained: mean error (0 to 255) | 1.15 | 10.99 | 24.59 |
| Unconstrained: pixels off by more than 24 levels | 0.1% | 10.1% | 22.0% |
| With PixelFence: mean error | 0 | 0 | 0 |
| With PixelFence: pixels changed | 0 | 0 | 0 |

In both chains OCR read all six edits as requested at every step, and still
read the two lines of text that no edit touched. So the model did what it was
asked each time; the damage in the unconstrained chain is everything else.

Read this for what it is:

- **One model, one configuration, one image, one seed.** The model is a 4-bit
  quantised build with a 4-step distillation LoRA, which is what fits an 8 GB
  GPU. The full-precision model at 40 steps may well drift less, and other
  models will differ. This was not tested.
- **Feeding outputs back in is the worst case.** After one edit the drift is
  hard to see (mean error 1.15). It compounds because each edit starts from the
  last one's output.
- **The zero is by construction.** It is the guarantee above and would be zero
  for any model.
- **The fenced edits were locked with `match_color` and `min_change=24`**, the
  settings that hide the box edge on a flat poster. A photograph may need
  different ones.
- **The retry never fired.** Every fenced edit passed its text check on the
  first attempt, so this run says nothing about retries.
- **The poster is synthetic** (flat colours, one clean font), which is easy for
  both the model and the OCR check.

Reproduce it with `python benchmarks/real_sequential_drift.py` (needs the
`qwen` and `ocr` extras and the model files; 12 model calls, about 107 seconds
each on an RTX 4070 laptop GPU). The numbers are in
[`benchmarks/results/real_sequential_drift.json`](benchmarks/results/real_sequential_drift.json).

### With a simulated model

![Line chart from a simulated benchmark: after 10 sequential edits the unconstrained chain's untouched pixels are off by a mean of 7.9 levels; with PixelFence the error stays at 0](docs/sequential_drift.svg)

[`benchmarks/sequential_drift.py`](benchmarks/sequential_drift.py) runs the same
comparison with no AI model, so it works anywhere and in CI. A function stands
in for the model: it makes the requested change and adds noise of up to 2
levels and a colour drift of 1 level per edit. Those sizes are assumptions, not
measurements, so its numbers (mean error 7.88 after 10 edits against 0 with
PixelFence) show how the two pipelines behave and nothing about a real model.

## Known limitations

- Images must already be the same size and aligned. Nothing is resized.
- A hard mask edge can leave a visible seam if the candidate's colours drifted.
  `--match-color` removes a uniform drift and `--feather` softens the edge, but
  neither fixes lighting gradients, noise or texture differences.
- Edits with side effects outside the region (an object's shadow or reflection)
  are cut off at the region edge. Spill detection reports this and proposes a
  larger region, but it is a pixel heuristic and can miss faint changes.
- Only text edits can be verified against what was asked for, and only by OCR.
  For other edits there is a vision model's opinion (`--judge`), which is not
  verification and has only been tried on one synthetic poster.
- Object-shaped regions depend on a segmentation model's outline, which can
  miss part of an object or include a neighbour. Tested on six photo edits only.
- Region suggestion (`--auto-region`) returns one box. It does not handle
  requests that need several separate regions, and it can pick the wrong thing.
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
