"""Command-line interface for PixelFence."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import typer

from .checks import get_reader, verify_text
from .core import masks as mask_ops
from .core.errors import PixelFenceError
from .core.image import load_image, save_png
from .core.patch import ImagePatch
from .core.verification import diff_image
from .core.verification import verify as verify_images
from .editor import lock_edit
from .providers import available_providers, generate_and_lock, get_provider
from .vision import find_region, get_segmenter, get_vision_model, record_judgement, shape_region

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="PixelFence: change exactly what was asked for, preserve everything else.",
)


def _fail(message: object) -> typer.Exit:
    typer.secho(f"error: {message}", fg=typer.colors.RED, err=True)
    return typer.Exit(2)


def _parse_bbox(text: str) -> tuple:
    parts = text.split(",")
    try:
        if len(parts) != 4:
            raise ValueError
        return tuple(int(p) for p in parts)
    except ValueError:
        raise _fail(f"--bbox must be x0,y0,x1,y1 (four integers), got {text!r}") from None


def _build_mask(
    shape: tuple, mask: Path | None, bbox: list[str] | None, threshold: int | None
) -> np.ndarray | None:
    parts = []
    if mask is not None:
        parts.append(mask_ops.load_mask(mask, shape=shape, threshold=threshold))
    for text in bbox or []:
        parts.append(mask_ops.from_bbox(shape, _parse_bbox(text)))
    return mask_ops.union(*parts) if parts else None


MaskOption = typer.Option(None, "--mask", "-m", help="Mask image: white is editable, black is locked.")
BboxOption = typer.Option(None, "--bbox", help="Editable rectangle x0,y0,x1,y1. Repeatable.")
ThresholdOption = typer.Option(
    None, "--mask-threshold", help="Binarise a greyscale mask: pixels >= this value are editable."
)


ExpectTextOption = typer.Option(
    None,
    "--expect-text",
    help="Text the edited region should read afterwards. Checked by OCR; exit code 3 if it does not.",
)
ExpectAbsentOption = typer.Option(
    None, "--expect-absent", help="Text that must no longer be read in the region (with --expect-text)."
)
OcrOption = typer.Option("rapidocr", "--ocr", help="OCR engine for --expect-text.")


VisionOption = typer.Option(
    "qwen-local", "--vision", help="Vision model for --auto-region, --judge and `locate`."
)


def _judge_exit(report: dict) -> None:
    """Exit 3 when a requested model judgement said the edit was not made."""
    opinion = report.get("model_judgement")
    if opinion is not None and opinion["verdict"] == "no":
        typer.secho(
            f"the vision model judged the edit incorrect: {opinion['reason'] or 'no reason given'}",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(3)


def _text_exit(report: dict) -> None:
    """Exit 3 when a requested text check did not pass. Outputs are already written."""
    check = report.get("text_check")
    if check is not None and check["status"] != "passed":
        typer.secho(
            f"text check {check['status']}: expected {check['expected']!r}, "
            f"read {check['read']!r}",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(3)


ProposedMaskOption = typer.Option(
    None,
    "--proposed-mask",
    help="Write the region PixelFence would suggest if the edit was cut off (a mask PNG). "
    "It is not used unless you lock again with it as --mask.",
)


ShapeOption = typer.Option(
    "box",
    "--shape",
    help="'box' uses each rectangle as given. 'object' narrows each --bbox (or the "
    "--auto-region box) to a segmentation model's outline of the object inside it.",
)
ShapeGrowOption = typer.Option(
    3, "--shape-grow", help="With --shape object: widen the outline by this many pixels (inside the box)."
)
SegmenterOption = typer.Option("sam2-local", "--segmenter", help="Model for --shape object.")
RegionOutOption = typer.Option(
    None, "--region-out", help="Write the region that was actually used as a mask PNG."
)


def _shaped(image: np.ndarray, boxes: list[tuple], grow: int, segmenter: str) -> tuple:
    """Narrow boxes to object outlines. Exit 4, writing nothing, if no object is found."""
    region, info = shape_region(image, boxes, get_segmenter(segmenter), grow=grow)
    if region is None:
        typer.echo(json.dumps({"shape": info}, indent=2))
        typer.secho(
            "no object outline was found in at least one box; nothing was written. "
            "Adjust the box or use --shape box",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(4)
    return region, info


def _check_shape(shape: str, mask: Path | None, has_boxes: bool) -> bool:
    if shape not in ("box", "object"):
        raise _fail(f"--shape must be 'box' or 'object', got {shape!r}")
    if shape == "object" and (mask is not None or not has_boxes):
        raise _fail("--shape object works on --bbox or --auto-region boxes, not on --mask")
    return shape == "object"


def _save_region(region: np.ndarray, path: Path | None) -> None:
    if path is not None:
        save_png(np.repeat((region.astype(np.uint8) * 255)[..., None], 3, axis=2), path)


@app.command()
def lock(
    original: Path = typer.Argument(..., help="The untouched source image."),
    candidate: Path = typer.Argument(..., help="An edited version from any tool or model."),
    output: Path = typer.Option(..., "--output", "-o", help="Where to write the locked PNG."),
    mask: Path | None = MaskOption,
    bbox: list[str] | None = BboxOption,
    protect: Path | None = typer.Option(None, "--protect", help="Mask of pixels that must never change."),
    mask_threshold: int | None = ThresholdOption,
    feather: int = typer.Option(0, "--feather", help="Blend width in pixels, inside the mask only."),
    match_color: bool = typer.Option(
        False, "--match-color", help="Remove the candidate's colour drift before locking."
    ),
    min_change: int = typer.Option(
        0,
        "--min-change",
        help="Keep only pixels changed by more than this many levels (0-254); removes grain.",
    ),
    patch: Path | None = typer.Option(None, "--patch", help="Write a reversible .pfpatch file."),
    diff: Path | None = typer.Option(None, "--diff", help="Write a visual diff PNG."),
    proposed_mask: Path | None = ProposedMaskOption,
    expect_text: str | None = ExpectTextOption,
    expect_absent: str | None = ExpectAbsentOption,
    ocr: str = OcrOption,
    instruction: str = typer.Option("", "--instruction", help="Free-text note stored in the patch."),
    judge: bool = typer.Option(
        False,
        "--judge",
        help="Ask a vision model whether --instruction was carried out. An opinion, not "
        "verification; exit code 3 if it says no.",
    ),
    vision: str = VisionOption,
    shape: str = ShapeOption,
    shape_grow: int = ShapeGrowOption,
    segmenter: str = SegmenterOption,
    region_out: Path | None = RegionOutOption,
) -> None:
    """Keep CANDIDATE inside the mask and ORIGINAL everywhere else."""
    try:
        source = load_image(original)
        region = _build_mask(source.shape, mask, bbox, mask_threshold)
        if region is None:
            raise _fail("give at least one --mask or --bbox")
        if expect_absent is not None and expect_text is None:
            raise _fail("--expect-absent needs --expect-text")
        if judge and not instruction.strip():
            raise _fail("--judge needs --instruction (what the edit was meant to do)")
        shaping = None
        if _check_shape(shape, mask, bool(bbox)):
            region, shaping = _shaped(
                source, [_parse_bbox(t) for t in bbox], shape_grow, segmenter
            )
        reader = get_reader(ocr) if expect_text is not None else None
        protected = None
        if protect is not None:
            protected = mask_ops.load_mask(protect, shape=source.shape, threshold=mask_threshold)
        result = lock_edit(
            source,
            candidate,
            region,
            protected=protected,
            feather=feather,
            match_color=match_color,
            min_change=min_change,
            instruction=instruction,
        )
        if reader is not None:
            verify_text(result, expect_text, reader, absent=expect_absent)
        if judge:
            record_judgement(result, instruction, get_vision_model(vision))
        if shaping is not None:
            result.patch.verification["shape"] = shaping
        result.save(output)
        _save_region(region, region_out)
        if patch is not None:
            result.save_patch(patch)
        if diff is not None:
            result.save_diff(diff)
        if proposed_mask is not None:
            result.save_proposed_mask(proposed_mask)
    except (PixelFenceError, FileNotFoundError) as exc:
        raise _fail(exc) from None
    typer.echo(json.dumps(result.report, indent=2))
    _text_exit(result.report)
    _judge_exit(result.report)


@app.command()
def verify(
    original: Path = typer.Argument(..., help="The untouched source image."),
    edited: Path = typer.Argument(..., help="The image to check against it."),
    mask: Path | None = MaskOption,
    bbox: list[str] | None = BboxOption,
    mask_threshold: int | None = ThresholdOption,
) -> None:
    """Report exactly which pixels differ. Exits 1 if any lie outside the mask."""
    try:
        source = load_image(original)
        region = _build_mask(source.shape, mask, bbox, mask_threshold)
        report = verify_images(source, load_image(edited), region)
    except (PixelFenceError, FileNotFoundError) as exc:
        raise _fail(exc) from None
    typer.echo(report.to_json())
    if report.status == "failed":
        raise typer.Exit(1)


@app.command()
def diff(
    original: Path = typer.Argument(..., help="The untouched source image."),
    edited: Path = typer.Argument(..., help="The image to compare with it."),
    output: Path = typer.Option(Path("diff.png"), "--output", "-o", help="Where to write the diff PNG."),
    mask: Path | None = MaskOption,
    bbox: list[str] | None = BboxOption,
    mask_threshold: int | None = ThresholdOption,
    min_difference: int = typer.Option(
        0, "--min-difference", help="Only highlight pixels that differ by more than this (0-254)."
    ),
) -> None:
    """Write a visual diff: changes in green, changes outside the mask in red."""
    try:
        source = load_image(original)
        target = load_image(edited)
        region = _build_mask(source.shape, mask, bbox, mask_threshold)
        save_png(diff_image(source, target, region, min_difference=min_difference), output)
        report = verify_images(source, target, region)
    except (PixelFenceError, FileNotFoundError) as exc:
        raise _fail(exc) from None
    typer.echo(
        f"{report.total_changed_pixels} of {report.total_pixels} pixels changed "
        f"({report.changed_pixels_percent}%). Diff written to {output}"
    )


@app.command()
def undo(
    edited: Path = typer.Argument(..., help="The edited image the patch produced."),
    patch: Path = typer.Argument(..., help="The .pfpatch file for that edit."),
    output: Path = typer.Option(..., "--output", "-o", help="Where to write the restored PNG."),
) -> None:
    """Revert a patch, restoring the image it was made from bit for bit."""
    try:
        restored = ImagePatch.load(patch).revert(load_image(edited))
        save_png(restored, output)
    except (PixelFenceError, FileNotFoundError) as exc:
        raise _fail(exc) from None
    typer.echo(f"Restored original written to {output}")


@app.command()
def apply(
    original: Path = typer.Argument(..., help="The exact source image the patch was made from."),
    patch: Path = typer.Argument(..., help="The .pfpatch file to apply."),
    output: Path = typer.Option(..., "--output", "-o", help="Where to write the edited PNG."),
) -> None:
    """Re-apply a patch to its source image."""
    try:
        edited = ImagePatch.load(patch).apply(load_image(original))
        save_png(edited, output)
    except (PixelFenceError, FileNotFoundError) as exc:
        raise _fail(exc) from None
    typer.echo(f"Edited image written to {output}")


@app.command()
def inspect(patch: Path = typer.Argument(..., help="A .pfpatch file.")) -> None:
    """Print a patch's metadata and verification report."""
    try:
        loaded = ImagePatch.load(patch)
    except (PixelFenceError, FileNotFoundError) as exc:
        raise _fail(exc) from None
    typer.echo(json.dumps(loaded.summary(), indent=2))


def _provider_options(pairs: list[str] | None) -> dict:
    options: dict = {}
    for pair in pairs or []:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise _fail(f"--option must be key=value, got {pair!r}")
        try:
            options[key] = json.loads(value)
        except ValueError:
            options[key] = value
    return options


@app.command()
def edit(
    original: Path = typer.Argument(..., help="The image to edit."),
    instruction: str = typer.Option(..., "--instruction", "-i", help="What to change."),
    output: Path = typer.Option(..., "--output", "-o", help="Where to write the fenced PNG."),
    provider: str = typer.Option(..., "--provider", help="Image model to use."),
    mask: Path | None = MaskOption,
    bbox: list[str] | None = BboxOption,
    mask_threshold: int | None = ThresholdOption,
    option: list[str] | None = typer.Option(
        None, "--option", help="Provider setting as key=value. Repeatable."
    ),
    resize_candidate: bool = typer.Option(
        False,
        "--resize-candidate",
        help="If the model returns another size, scale its output back to the original size.",
    ),
    candidate_out: Path | None = typer.Option(
        None, "--candidate-out", help="Also save the model's raw output."
    ),
    feather: int = typer.Option(0, "--feather", help="Blend this many pixels inside the edge."),
    match_color: bool = typer.Option(False, "--match-color", help="Remove uniform colour drift."),
    min_change: int = typer.Option(0, "--min-change", help="Keep only pixels changed by more."),
    patch: Path | None = typer.Option(None, "--patch", help="Write a reversible .pfpatch."),
    diff_out: Path | None = typer.Option(None, "--diff", help="Write a visual diff PNG."),
    proposed_mask: Path | None = ProposedMaskOption,
    expect_text: str | None = ExpectTextOption,
    expect_absent: str | None = ExpectAbsentOption,
    ocr: str = OcrOption,
    attempts: int = typer.Option(
        1,
        "--attempts",
        help="Ask the model again (up to this many times) if the region cuts its edit off "
        "or a requested check (--expect-text, --judge) does not pass.",
    ),
    auto_region: bool = typer.Option(
        False,
        "--auto-region",
        help="Let a vision model suggest the region from the instruction (instead of "
        "--mask/--bbox). The suggestion is recorded in the report.",
    ),
    whole_image: bool = typer.Option(
        False,
        "--whole-image",
        help="The request applies to the whole image: every pixel may change except "
        "--keep-bbox areas.",
    ),
    keep_bbox: list[str] | None = typer.Option(
        None, "--keep-bbox", help="With --whole-image: rectangle x0,y0,x1,y1 that must not change. Repeatable."
    ),
    judge: bool = typer.Option(
        False,
        "--judge",
        help="Ask a vision model whether the instruction was carried out. An opinion, not "
        "verification; exit code 3 if it says no.",
    ),
    vision: str = VisionOption,
    shape: str = ShapeOption,
    shape_grow: int = ShapeGrowOption,
    segmenter: str = SegmenterOption,
    region_out: Path | None = RegionOutOption,
) -> None:
    """Have an image model make an edit, then keep it inside the region."""
    try:
        image = load_image(original)
        region = _build_mask(image.shape, mask, bbox, mask_threshold)
        if sum([region is not None, auto_region, whole_image]) > 1:
            raise _fail("use only one of --mask/--bbox, --auto-region and --whole-image")
        if keep_bbox and not whole_image:
            raise _fail("--keep-bbox needs --whole-image")
        if expect_absent is not None and expect_text is None:
            raise _fail("--expect-absent needs --expect-text")
        looker = get_vision_model(vision) if (auto_region or judge) else None
        found = None
        if whole_image:
            region = np.ones(image.shape[:2], dtype=bool)
            for text in keep_bbox or []:
                region &= ~mask_ops.from_bbox(image.shape, _parse_bbox(text))
        elif auto_region:
            found = find_region(image, instruction, looker)
            if found["scope"] != "region":
                typer.echo(json.dumps({"auto_region": found}, indent=2))
                hint = (
                    "it reads as a change to the whole image, which a region cannot fence. "
                    "Use --whole-image (with --keep-bbox for anything that must stay)"
                    if found["scope"] == "whole_image"
                    else "give the region yourself with --bbox or --mask"
                )
                typer.secho(f"no region was suggested: {hint}", fg=typer.colors.RED, err=True)
                raise typer.Exit(4)
            region = mask_ops.from_bbox(image.shape, tuple(found["box"]))
        if region is None:
            raise _fail("give the editable region with --mask, --bbox, --auto-region or --whole-image")
        shaping = None
        if _check_shape(shape, mask, bool(bbox) or found is not None):
            boxes = [tuple(found["box"])] if found is not None else [_parse_bbox(t) for t in bbox]
            region, shaping = _shaped(image, boxes, shape_grow, segmenter)
        reader = get_reader(ocr) if expect_text is not None else None
        model = get_provider(provider, **_provider_options(option))
        result, candidate = generate_and_lock(
            image,
            instruction,
            region,
            model,
            resize_candidate=resize_candidate,
            feather=feather,
            match_color=match_color,
            min_change=min_change,
            attempts=attempts,
            expect_text=expect_text,
            expect_absent=expect_absent,
            text_reader=reader,
            judge_model=looker if judge else None,
        )
        if found is not None:
            result.patch.verification["auto_region"] = found
        if shaping is not None:
            result.patch.verification["shape"] = shaping
        _save_region(region, region_out)
        if whole_image:
            kept = int((~region).sum())
            result.patch.verification["whole_image"] = {
                "kept_pixels": kept,
                "note": (
                    "The whole image was open to change"
                    + (" except the --keep-bbox areas." if kept else
                       ", so nothing was protected. The patch still makes it reversible.")
                ),
            }
        result.save(output)
        if proposed_mask is not None:
            result.save_proposed_mask(proposed_mask)
        if candidate_out is not None:
            save_png(candidate, candidate_out)
        if patch is not None:
            result.save_patch(patch)
        if diff_out is not None:
            result.save_diff(diff_out)
    except PixelFenceError as exc:
        raise _fail(exc) from exc
    report = dict(result.report)
    report["raw_candidate"] = verify_images(image, candidate, region).to_dict()
    typer.echo(json.dumps(report, indent=2))
    _text_exit(report)
    _judge_exit(report)


@app.command()
def locate(
    image: Path = typer.Argument(..., help="The image to look at."),
    instruction: str = typer.Option(..., "--instruction", "-i", help="The edit you want."),
    vision: str = VisionOption,
    margin: int | None = typer.Option(
        None, "--margin", help="Pixels added around the model's box. Default: 8 plus 10% of its short side."
    ),
    preview: Path | None = typer.Option(
        None, "--preview", help="Write the image with the suggested box drawn on it."
    ),
) -> None:
    """Suggest the region an edit needs. Exit code 4 if no box is suggested."""
    try:
        source = load_image(image)
        found = find_region(source, instruction, get_vision_model(vision), margin=margin)
        if preview is not None and found["scope"] == "region":
            from PIL import Image, ImageDraw

            picture = Image.fromarray(source[..., :3], "RGB")
            x0, y0, x1, y1 = found["box"]
            draw = ImageDraw.Draw(picture)
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=(255, 0, 255), width=3)
            save_png(np.asarray(picture), preview)
    except (PixelFenceError, FileNotFoundError) as exc:
        raise _fail(exc) from None
    typer.echo(json.dumps(found, indent=2))
    if found["scope"] != "region":
        raise typer.Exit(4)


@app.command()
def providers() -> None:
    """List the image models `edit` can use."""
    for name in available_providers():
        typer.echo(name)


@app.command("mcp")
def mcp_command(
    workspace: Path | None = typer.Option(
        None,
        "--workspace",
        envvar="PIXELFENCE_WORKSPACE",
        help="Where registered images and patches are stored. Default: ~/.pixelfence/workspace",
    ),
    allow: list[Path] | None = typer.Option(
        None,
        "--allow",
        help="Directory images may be read from. Repeatable. Default: the current directory.",
    ),
) -> None:
    """Run the PixelFence MCP server over stdio, for AI agents."""
    try:
        from .integrations.mcp_server import run_server
    except ImportError:
        raise _fail('the MCP server needs an extra: pip install "pixelfence[mcp]"') from None
    from .workspace import Workspace, default_workspace_dir

    allowed = list(allow) if allow else []
    if not allowed:
        extra = os.environ.get("PIXELFENCE_ALLOWED_DIRS", "")
        allowed = [Path(p) for p in extra.split(os.pathsep) if p]
    if not allowed:
        here = Path.cwd().resolve()
        if here != Path(here.anchor):  # never allow a whole drive by default
            allowed = [here]
    run_server(Workspace(workspace or default_workspace_dir(), allowed))


if __name__ == "__main__":
    app()
