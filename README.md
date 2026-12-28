# PixelFence

**A deterministic image editing layer for probabilistic AI agents.**

AI edits your images. PixelFence makes sure it only edits what you asked for.

> Status: deterministic core plus an MCP server. There is no AI in this package
> yet: it does not generate edits or find regions for you. It takes an edit
> made by any tool or model, keeps it inside a region you authorize, and proves
> that nothing else changed.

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
change; it does not yet check that the edit you wanted actually happened, and
reports `semantic_verification: "not_verified"` to say so.

## Install

```bash
pip install -e ".[dev]"
```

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

Lets an AI agent lock its own image edits. Install the extra:

```bash
pip install -e ".[mcp]"
```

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

## Patches

A `.pfpatch` file records one edit: the authorized mask, the pixels that
actually changed, and their values before and after. It is a ZIP of JSON and
raw bytes (documented in [`core/patch.py`](src/pixelfence/core/patch.py)),
never pickle. A patch only applies to the exact image it was made from and
reverts to it bit for bit.

## Known limitations

- Images must already be the same size and aligned. Nothing is resized.
- A hard mask edge can leave a visible seam if the candidate's colours drifted.
  `--match-color` removes a uniform drift and `--feather` softens the edge, but
  neither fixes lighting gradients, noise or texture differences.
- Edits with side effects outside the region (an object's shadow or reflection)
  are cut off at the region edge.
- CMYK, 16-bit greyscale, float and multi-frame images are rejected.

## Tests

```bash
pytest
```

All tests run offline, on CPU, with no API keys.
