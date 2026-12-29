"""The editing engine behind every server interface.

The MCP server (and later the REST API) are thin wrappers over
:class:`PixelFenceService`, so the logic lives in one place. Each method takes
ids and plain values and returns a JSON-compatible dict, plus an image array
where there is something to look at.
"""

from __future__ import annotations

import base64
import binascii
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .checks.text import check_text, get_reader, semantic_status
from .core import masks as mask_ops
from .core.errors import ImageFormatError, InvalidMaskError
from .core.image import save_png
from .core.seam import SUBSTANTIAL_DIFF
from .core.verification import changed_regions, diff_image, mask_overlay, verify
from .editor import lock_arrays
from .workspace import Workspace, image_id_for


def _bbox(mask: np.ndarray) -> list[int] | None:
    """Bounding box ``[x0, y0, x1, y1]`` of a mask, or ``None`` if it is empty."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _discarded_detail(original: np.ndarray, candidate: np.ndarray, mask: np.ndarray) -> dict:
    """What the candidate changed outside the region, all of which was thrown away.

    Separates faint drift from real damage: ``substantial_regions`` are the
    areas where the candidate differed clearly from the original.
    """
    diff = np.abs(candidate.astype(np.int16) - original.astype(np.int16)).max(axis=-1)
    outside = ~mask
    changed = (diff > 0) & outside
    pixels = int(np.count_nonzero(changed))
    substantial = (diff > SUBSTANTIAL_DIFF) & outside
    return {
        "pixels": pixels,
        "percent_of_image": round(100.0 * pixels / mask.size, 4),
        "mean_abs_diff": round(float(diff[changed].mean()), 2) if pixels else 0.0,
        "max_abs_diff": int(diff[outside].max()) if outside.any() else 0,
        "substantial_pixels": int(np.count_nonzero(substantial)),
        "substantial_regions": [list(box) for box in changed_regions(substantial)[:5]],
    }


@dataclass(frozen=True)
class Region:
    """How a caller describes where an edit is allowed.

    The editable region is the union of every box, polygon and mask image
    given, minus every protected box.
    """

    boxes: Sequence[Sequence[int]] | None = None
    polygons: Sequence[Sequence[Sequence[float]]] | None = None
    mask_image_id: str | None = None
    protected_boxes: Sequence[Sequence[int]] | None = None
    mask_threshold: int | None = None

    def is_empty(self) -> bool:
        return not (self.boxes or self.polygons or self.mask_image_id)


class PixelFenceService:
    def __init__(self, workspace: Workspace) -> None:
        self.workspace = workspace

    # -- helpers ------------------------------------------------------------

    def _describe(self, image_id: str, array: np.ndarray) -> dict:
        h, w, c = array.shape
        return {
            "image_id": image_id,
            "width": w,
            "height": h,
            "channels": c,
            "path": str(self.workspace.image_path(image_id)),
        }

    def build_mask(self, shape: Sequence[int], region: Region) -> np.ndarray | None:
        """Resolve a :class:`Region` to a boolean mask, or ``None`` if empty."""
        parts = []
        for box in region.boxes or []:
            parts.append(mask_ops.from_bbox(shape, tuple(box)))
        for polygon in region.polygons or []:
            try:
                points = [(float(x), float(y)) for x, y in polygon]
            except (TypeError, ValueError):
                raise InvalidMaskError("each polygon must be a list of [x, y] points") from None
            parts.append(mask_ops.from_polygon(shape, points))
        if region.mask_image_id:
            mask_array = self.workspace.get(region.mask_image_id)
            mask = mask_ops.from_image_array(mask_array, threshold=region.mask_threshold)
            parts.append(mask_ops.as_mask(mask, shape))
        if not parts:
            return None
        mask = mask_ops.union(*parts)
        for box in region.protected_boxes or []:
            mask = mask_ops.subtract(mask, mask_ops.from_bbox(shape, tuple(box)))
        return mask

    def _require_mask(self, shape: Sequence[int], region: Region) -> np.ndarray:
        mask = self.build_mask(shape, region)
        if mask is None:
            raise InvalidMaskError(
                "no editable region given: pass boxes, polygons or mask_image_id"
            )
        return mask

    # -- operations ---------------------------------------------------------

    def register_image(self, path: str | None = None, data_base64: str | None = None) -> dict:
        """Bring an image into the workspace from a file path or base64 data."""
        if (path is None) == (data_base64 is None):
            raise ImageFormatError("give exactly one of path or data_base64")
        if path is not None:
            image_id = self.workspace.register_path(path)
        else:
            if len(data_base64) > self.workspace.max_file_bytes * 4 // 3 + 4:
                raise ImageFormatError("image data is over the size limit")
            try:
                data = base64.b64decode(data_base64, validate=True)
            except (binascii.Error, ValueError):
                raise ImageFormatError("data_base64 is not valid base64") from None
            image_id = self.workspace.register_bytes(data)
        return self._describe(image_id, self.workspace.get(image_id))

    def get_image(self, image_id: str) -> tuple[dict, np.ndarray]:
        array = self.workspace.get(image_id)
        return self._describe(image_id, array), array

    def preview_mask(self, image_id: str, region: Region) -> tuple[dict, np.ndarray]:
        """Show where an edit would be allowed, without editing anything."""
        array = self.workspace.get(image_id)
        mask = self._require_mask(array.shape, region)
        editable = int(np.count_nonzero(mask))
        info = {
            "image_id": image_id,
            "editable_pixels": editable,
            "editable_percent": round(100.0 * editable / mask.size, 4),
            "region_bbox": _bbox(mask),
        }
        return info, mask_overlay(array, mask)

    def lock_edit(
        self,
        original_image_id: str,
        candidate_image_id: str,
        region: Region,
        *,
        feather: int = 0,
        match_color: bool = False,
        min_change: int = 0,
        instruction: str = "",
        method: str = "external",
        output_path: str | None = None,
        expect_text: str | None = None,
        expect_absent: str | None = None,
        text_reader: object | None = None,
    ) -> tuple[dict, np.ndarray, np.ndarray]:
        """Keep the candidate inside the region and the original elsewhere.

        Returns ``(info, locked_image, diff_image)``. With ``output_path`` the
        result is also written there (a new ``.png`` in an allowed directory).
        """
        target = None
        if output_path is not None:
            target = self.workspace.resolve_output(output_path)  # fail before doing work
        original = self.workspace.get(original_image_id)
        candidate = self.workspace.get(candidate_image_id)
        mask = self._require_mask(original.shape, region)
        locked, patch = lock_arrays(
            original,
            candidate,
            mask,
            feather=feather,
            match_color=match_color,
            min_change=min_change,
            instruction=instruction,
            method=method,
        )
        text_warning = []
        if expect_text is not None:
            if text_reader is None:
                text_reader = get_reader()
            check = check_text(locked, mask, expect_text, text_reader, absent=expect_absent)
            patch.verification["text_check"] = check
            patch.verification["semantic_verification"] = semantic_status(check)
            if check["status"] != "passed":
                text_warning = [
                    (f"Text check {check['status']}: expected {check['expected']!r} in the "
                    f"edited region but OCR read {check['read']!r}. The image was still "
                    "written; treat the edit as not confirmed.")
                ]
        result_id = self.workspace.put(locked)
        edit_id = self.workspace.save_patch(patch)
        if target is not None:
            save_png(locked, target)
        discarded = _discarded_detail(original, candidate, mask)
        seam_info = patch.verification["seam"]
        spill_info = patch.verification["spill"]
        info = {
            "edit_id": edit_id,
            "original_image_id": original_image_id,
            "result_image_id": result_id,
            "result_path": str(target or self.workspace.image_path(result_id)),
            "patch_path": str(self.workspace.patch_path(edit_id)),
            "region_bbox": _bbox(mask),
            "warnings": list(seam_info["advice"])
            # Changes away from the region are the normal case being fenced out,
            # so only a cut-off edit is worth a warning.
            + ([spill_info["advice"]] if spill_info["status"] == "cut_off" else [])
            + text_warning,
            "spill": spill_info,
            "proposed_boxes": [
                d["box"] for d in spill_info["dependencies"] if d["in_proposal"]
            ],
            "discarded_candidate_changes": discarded["pixels"],
            "discarded_candidate_detail": discarded,
            "report": patch.verification,
        }
        return info, locked, diff_image(original, locked, mask)

    def export_image(self, image_id: str, path: str, *, overwrite: bool = False) -> dict:
        """Write a stored image to a path in an allowed directory."""
        target = self.workspace.export(image_id, path, overwrite=overwrite)
        return {"image_id": image_id, "path": str(target)}

    def verify_edit(self, original_image_id: str, edited_image_id: str, region: Region) -> dict:
        """Report what differs between two images, and whether it stayed in the region."""
        original = self.workspace.get(original_image_id)
        edited = self.workspace.get(edited_image_id)
        mask = self.build_mask(original.shape, region)
        return verify(original, edited, mask).to_dict()

    def diff(
        self,
        original_image_id: str,
        edited_image_id: str,
        region: Region,
        *,
        min_difference: int = 0,
    ) -> tuple[dict, np.ndarray]:
        """Report and picture of what differs between two images.

        The report is exact. ``min_difference`` only thins out the picture.
        ``substantial_regions`` lists where the images clearly differ, so the
        real changes can be found even when faint drift covers everything.
        """
        original = self.workspace.get(original_image_id)
        edited = self.workspace.get(edited_image_id)
        mask = self.build_mask(original.shape, region)
        picture = diff_image(original, edited, mask, min_difference=min_difference)
        delta = np.abs(edited.astype(np.int16) - original.astype(np.int16)).max(axis=-1)
        substantial = delta > SUBSTANTIAL_DIFF
        info = verify(original, edited, mask).to_dict()
        info["substantial_threshold"] = SUBSTANTIAL_DIFF
        info["substantial_pixels"] = int(np.count_nonzero(substantial))
        info["substantial_regions"] = [list(box) for box in changed_regions(substantial)[:10]]
        info["picture_min_difference"] = int(min_difference)
        return info, picture

    def undo(self, edit_id: str) -> tuple[dict, np.ndarray]:
        """Revert an edit, returning the image it was made from."""
        patch = self.workspace.load_patch(edit_id)
        edited = self.workspace.get(image_id_for(patch.result_hash))
        restored = patch.revert(edited)
        restored_id = self.workspace.put(restored)
        info = {
            "edit_id": edit_id,
            "restored_image_id": restored_id,
            "restored_path": str(self.workspace.image_path(restored_id)),
            "restored_pixels": patch.changed_pixels,
        }
        return info, restored
