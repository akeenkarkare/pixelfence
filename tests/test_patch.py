import io
import json
import pickle
import zipfile

import numpy as np
import pytest
from hypothesis import given

from pixelfence import (
    ImagePatch,
    PatchFormatError,
    PreservationError,
    SourceMismatchError,
    apply_patches,
    composite,
    create_patch,
    revert_patches,
)
from pixelfence import masks as M
from strategies import edit_cases


def _roundtrip(patch):
    buffer = io.BytesIO()
    patch.save(buffer)
    buffer.seek(0)
    return ImagePatch.load(buffer)


def _example():
    rng = np.random.default_rng(7)
    original = rng.integers(0, 256, (16, 20, 3), dtype=np.uint8)
    candidate = rng.integers(0, 256, (16, 20, 3), dtype=np.uint8)
    mask = M.from_bbox(original.shape, (3, 2, 11, 9))
    result = composite(original, candidate, mask)
    return original, result, mask


@given(edit_cases())
def test_apply_and_revert_are_exact_inverses(case):
    original, candidate, mask = case
    result = composite(original, candidate, mask)
    patch = create_patch(original, result, mask, instruction="test")
    assert np.array_equal(patch.apply(original), result)
    assert np.array_equal(patch.revert(result), original)
    assert patch.verification["reversible"] == "passed"
    assert patch.verification["outside_mask_changed_pixels"] == 0
    assert not np.any(patch.changed_mask & ~mask)


@given(edit_cases())
def test_save_and_load_round_trip(case):
    original, candidate, mask = case
    result = composite(original, candidate, mask)
    patch = create_patch(original, result, mask, instruction="héllo", provider={"name": "mock"})
    loaded = _roundtrip(patch)
    assert loaded.summary() == patch.summary()
    assert np.array_equal(loaded.authorized_mask, patch.authorized_mask)
    assert np.array_equal(loaded.changed_mask, patch.changed_mask)
    assert np.array_equal(loaded.apply(original), result)
    assert np.array_equal(loaded.revert(result), original)


def test_patch_refuses_the_wrong_image():
    original, result, mask = _example()
    patch = create_patch(original, result, mask)
    other = original.copy()
    other[0, 0, 0] ^= 1
    with pytest.raises(SourceMismatchError):
        patch.apply(other)
    with pytest.raises(SourceMismatchError):
        patch.revert(original)
    with pytest.raises(SourceMismatchError):
        patch.apply(np.zeros((4, 4, 3), dtype=np.uint8))


def test_create_patch_refuses_changes_outside_the_mask():
    original, result, mask = _example()
    tampered = result.copy()
    tampered[15, 19, 1] ^= 255
    with pytest.raises(PreservationError):
        create_patch(original, tampered, mask)


def test_sequential_edits_and_multi_step_undo():
    rng = np.random.default_rng(3)
    original = rng.integers(0, 256, (24, 24, 4), dtype=np.uint8)
    untouched = M.from_bbox(original.shape, (0, 0, 24, 4))
    current, patches = original, []
    for step in range(12):
        x, y = int(rng.integers(0, 16)), int(rng.integers(4, 16))
        mask = M.from_bbox(original.shape, (x, y, x + 8, y + 8))
        candidate = rng.integers(0, 256, original.shape, dtype=np.uint8)
        edited = composite(current, candidate, mask)
        patches.append(create_patch(current, edited, mask, instruction=f"edit {step}"))
        current = edited
    # Zero drift in a region no edit was ever authorized to touch.
    assert np.array_equal(current[untouched], original[untouched])
    assert np.array_equal(apply_patches(original, patches), current)
    assert np.array_equal(revert_patches(current, patches), original)
    # Undo just the last three.
    partial = revert_patches(current, patches[-3:])
    assert np.array_equal(partial, apply_patches(original, patches[:-3]))
    # Patches cannot be undone out of order.
    with pytest.raises(SourceMismatchError):
        patches[0].revert(current)


def test_load_rejects_non_patch_files(tmp_path):
    not_zip = tmp_path / "a.pfpatch"
    not_zip.write_bytes(pickle.dumps({"hello": "world"}))
    with pytest.raises(PatchFormatError):
        ImagePatch.load(not_zip)

    wrong_zip = tmp_path / "b.pfpatch"
    with zipfile.ZipFile(wrong_zip, "w") as archive:
        archive.writestr("manifest.json", json.dumps({"format": "something-else"}))
    with pytest.raises(PatchFormatError):
        ImagePatch.load(wrong_zip)


def _rewrite(patch, edit_manifest=None, edit_payload=None):
    buffer = io.BytesIO()
    patch.save(buffer)
    out = io.BytesIO()
    with zipfile.ZipFile(buffer) as src, zipfile.ZipFile(out, "w") as dst:
        for name in src.namelist():
            data = src.read(name)
            if name == "manifest.json" and edit_manifest:
                manifest = json.loads(data)
                edit_manifest(manifest)
                data = json.dumps(manifest).encode()
            elif edit_payload and name == edit_payload:
                data = bytes([data[0] ^ 0xFF]) + data[1:]
            dst.writestr(name, data)
    out.seek(0)
    return out


def test_load_rejects_tampered_or_unsupported_patches():
    original, result, mask = _example()
    patch = create_patch(original, result, mask)

    with pytest.raises(PatchFormatError, match="integrity"):
        ImagePatch.load(_rewrite(patch, edit_payload="replacement_values.bin"))
    with pytest.raises(PatchFormatError, match="version"):
        ImagePatch.load(_rewrite(patch, lambda m: m.update(format_version=99)))
    with pytest.raises(PatchFormatError, match="wrong size"):
        ImagePatch.load(_rewrite(patch, lambda m: m.update(height=m["height"] * 2)))
    with pytest.raises(PatchFormatError, match="dimensions"):
        ImagePatch.load(_rewrite(patch, lambda m: m.update(width=10**9)))

    # A patch whose recorded hashes were altered loads, but will not apply.
    forged = ImagePatch.load(_rewrite(patch, lambda m: m.update(result_hash="sha256:00")))
    with pytest.raises(PatchFormatError):
        forged.apply(original)
