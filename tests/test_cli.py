import json

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from pixelfence import ImagePatch, load_image, lock_edit, save_png
from pixelfence.cli import app

runner = CliRunner()


@pytest.fixture
def files(tmp_path):
    rng = np.random.default_rng(11)
    original = rng.integers(0, 256, (32, 40, 3), dtype=np.uint8)
    candidate = rng.integers(0, 256, (32, 40, 3), dtype=np.uint8)  # changes everything
    mask = np.zeros((32, 40), dtype=np.uint8)
    mask[8:20, 10:30] = 255
    save_png(original, tmp_path / "original.png")
    save_png(candidate, tmp_path / "candidate.png")
    Image.fromarray(mask).save(tmp_path / "mask.png")
    return tmp_path


def _run(*args):
    return runner.invoke(app, [str(a) for a in args])


def test_lock_verify_and_undo(files):
    out, patch, diff = files / "out.png", files / "edit.pfpatch", files / "diff.png"
    result = _run(
        "lock", files / "original.png", files / "candidate.png",
        "--mask", files / "mask.png", "-o", out, "--patch", patch, "--diff", diff,
        "--instruction", "replace the middle",
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["status"] == "success"
    assert report["outside_mask_changed_pixels"] == 0
    assert report["reversible"] == "passed"
    assert report["semantic_verification"] == "not_verified"

    original, locked = load_image(files / "original.png"), load_image(out)
    assert np.array_equal(locked[:8], original[:8])
    assert np.array_equal(locked[8:20, 10:30], load_image(files / "candidate.png")[8:20, 10:30])
    assert diff.exists()
    assert ImagePatch.load(patch).instruction == "replace the middle"

    # The raw candidate fails verification against the mask; the locked one passes.
    bad = _run("verify", files / "original.png", files / "candidate.png", "--mask", files / "mask.png")
    assert bad.exit_code == 1
    assert json.loads(bad.stdout)["status"] == "failed"
    good = _run("verify", files / "original.png", out, "--mask", files / "mask.png")
    assert good.exit_code == 0

    restored = files / "restored.png"
    assert _run("undo", out, patch, "-o", restored).exit_code == 0
    assert np.array_equal(load_image(restored), original)

    reapplied = files / "reapplied.png"
    assert _run("apply", files / "original.png", patch, "-o", reapplied).exit_code == 0
    assert np.array_equal(load_image(reapplied), locked)

    info = _run("inspect", patch)
    assert info.exit_code == 0 and json.loads(info.stdout)["format"] == "pixelfence-patch"


def test_bbox_mask_and_diff_command(files):
    out = files / "out.png"
    result = _run("lock", files / "original.png", files / "candidate.png", "--bbox", "0,0,5,5", "-o", out)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["authorized_pixels"] == 25
    diff = _run("diff", files / "original.png", out, "-o", files / "d.png")
    assert diff.exit_code == 0 and (files / "d.png").exists()


def test_errors_exit_with_code_2(files):
    assert _run("lock", files / "original.png", files / "candidate.png", "-o", files / "o.png").exit_code == 2
    assert _run(
        "lock", files / "original.png", files / "candidate.png", "--bbox", "1,2,3", "-o", files / "o.png"
    ).exit_code == 2
    save_png(np.zeros((5, 5, 3), dtype=np.uint8), files / "small.png")
    mismatch = _run(
        "lock", files / "original.png", files / "small.png", "--mask", files / "mask.png", "-o", files / "o.png"
    )
    assert mismatch.exit_code == 2
    assert not (files / "o.png").exists()
    assert _run("undo", files / "original.png", files / "missing.pfpatch", "-o", files / "o.png").exit_code == 2
    # Undo against the wrong image is refused.
    result = lock_edit(files / "original.png", files / "candidate.png", files / "mask.png")
    result.save_patch(files / "e.pfpatch")
    assert _run("undo", files / "original.png", files / "e.pfpatch", "-o", files / "o.png").exit_code == 2


def test_sdk_result_object(files):
    result = lock_edit(files / "original.png", files / "candidate.png", files / "mask.png", feather=2)
    assert result.report["status"] == "success"
    result.save(files / "sdk.png")
    result.save_diff(files / "sdk_diff.png")
    result.save_patch(files / "sdk.pfpatch")
    assert np.array_equal(load_image(files / "sdk.png"), result.image)
    restored = ImagePatch.load(files / "sdk.pfpatch").revert(result.image)
    assert np.array_equal(restored, result.original)
