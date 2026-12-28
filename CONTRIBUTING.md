# Contributing to PixelFence

Thanks for looking. Bug reports, test cases and small focused changes are all
welcome.

## Set up

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

Python 3.10 or newer. The whole test suite runs offline, on CPU, with no API
keys, and should stay that way.

## What a change needs

- **Tests.** New behaviour comes with a test; a bug fix comes with a test that
  fails without the fix.
- **`pytest` and `ruff check .` both pass.**
- **The guarantee holds.** Nothing may change a pixel outside the authorized
  region, and nothing may widen that region without the caller asking. Checks
  that protect this are explicit `if ... raise`, never `assert`.
- **Reject, don't guess.** Mismatched sizes, invalid masks and unsupported
  image modes raise an error. Nothing is silently resized or converted.
- **Honest reports.** A report field says only what was actually checked.
  Appearance estimates, such as the seam risk, stay separate from the pixel
  guarantee and are labelled as heuristics.
- **No new required dependencies** without discussion. The core needs only
  NumPy and Pillow.

## Where things live

| Path | What it holds |
|---|---|
| `src/pixelfence/core/` | Image loading, masks, the compositor, verification, patches, seam tools |
| `src/pixelfence/editor.py` | `lock_edit` and `lock_arrays`, the Python entry points |
| `src/pixelfence/workspace.py`, `service.py` | File access rules and the operations the MCP server exposes |
| `src/pixelfence/integrations/mcp_server.py` | The MCP tools |
| `src/pixelfence/cli.py` | The command line |
| `benchmarks/`, `examples/` | The simulated benchmark and the offline demo |

## Benchmarks and claims

Results in the README must come from a script in this repository that anyone
can re-run. Say plainly when a model is simulated, and do not claim results for
real models that have not been measured.

## Security

File access is limited to allowed directories, patch files are validated on
load, and nothing is unpickled. If you find a way around any of that, please
report it privately to the maintainer rather than in a public issue.
