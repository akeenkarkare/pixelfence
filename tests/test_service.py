import base64
import io
import os

import numpy as np
import pytest
from PIL import Image

from pixelfence import ImageFormatError, InvalidMaskError, load_image, save_png
from pixelfence.core.errors import AccessDeniedError, NotFoundError
from pixelfence.service import PixelFenceService, Region
from pixelfence.workspace import Workspace


@pytest.fixture
def env(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    rng = np.random.default_rng(5)
    original = rng.integers(0, 256, (30, 40, 3), dtype=np.uint8)
    candidate = rng.integers(0, 256, (30, 40, 3), dtype=np.uint8)
    save_png(original, project / "original.png")
    save_png(candidate, project / "candidate.png")
    service = PixelFenceService(Workspace(tmp_path / "ws", [project]))
    return service, project, tmp_path, original, candidate


def _register(service, project):
    a = service.register_image(path=str(project / "original.png"))["image_id"]
    b = service.register_image(path=str(project / "candidate.png"))["image_id"]
    return a, b


def test_register_from_path_and_base64_give_the_same_id(env):
    service, project, _, original, _ = env
    info = service.register_image(path=str(project / "original.png"))
    assert (info["width"], info["height"], info["channels"]) == (40, 30, 3)
    assert np.array_equal(load_image(info["path"]), original)
    encoded = base64.b64encode((project / "original.png").read_bytes()).decode()
    assert service.register_image(data_base64=encoded)["image_id"] == info["image_id"]
    # The source file is untouched.
    assert np.array_equal(load_image(project / "original.png"), original)


def test_paths_outside_allowed_directories_are_refused(env):
    service, project, tmp_path, original, _ = env
    outside = tmp_path / "secret.png"
    save_png(original, outside)
    with pytest.raises(AccessDeniedError):
        service.register_image(path=str(outside))
    with pytest.raises(AccessDeniedError):
        service.register_image(path=str(project / ".." / "secret.png"))
    with pytest.raises(AccessDeniedError):
        service.register_image(path="original.png")
    with pytest.raises(AccessDeniedError):
        service.register_image(path="https://example.com/a.png")
    with pytest.raises(AccessDeniedError):
        service.register_image(path="file:///etc/passwd")
    with pytest.raises(NotFoundError):
        service.register_image(path=str(project / "missing.png"))


def test_symlinks_cannot_escape(env):
    service, project, tmp_path, original, _ = env
    outside = tmp_path / "secret.png"
    save_png(original, outside)
    link = project / "link.png"
    try:
        os.symlink(outside, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")
    with pytest.raises(AccessDeniedError):
        service.register_image(path=str(link))


def test_size_limits_and_bad_data(tmp_path):
    project = tmp_path / "p"
    project.mkdir()
    save_png(np.zeros((50, 50, 3), dtype=np.uint8), project / "big.png")
    small_files = PixelFenceService(Workspace(tmp_path / "a", [project], max_file_bytes=10))
    with pytest.raises(ImageFormatError):
        small_files.register_image(path=str(project / "big.png"))
    few_pixels = PixelFenceService(Workspace(tmp_path / "b", [project], max_pixels=100))
    with pytest.raises(ImageFormatError):
        few_pixels.register_image(path=str(project / "big.png"))
    service = PixelFenceService(Workspace(tmp_path / "c", [project]))
    with pytest.raises(ImageFormatError):
        service.register_image(data_base64="not base64 !!")
    with pytest.raises(ImageFormatError):
        service.register_image(data_base64=base64.b64encode(b"junk").decode())
    with pytest.raises(ImageFormatError):
        service.register_image()
    with pytest.raises(ImageFormatError):
        service.register_image(path="x", data_base64="y")


@pytest.mark.parametrize("bad", ["../../etc/passwd", "img_../x", "img_ZZZZZZZZZZZZZZZZ", "", "img_0000000000000000"])
def test_ids_cannot_be_used_for_traversal(env, bad):
    service, *_ = env
    with pytest.raises(NotFoundError):
        service.get_image(bad)
    with pytest.raises(NotFoundError):
        service.undo(bad)


def test_lock_verify_diff_and_undo(env):
    service, project, _, original, candidate = env
    a, b = _register(service, project)
    region = Region(boxes=[[5, 5, 20, 15]])

    assert service.verify_edit(a, b, region)["status"] == "failed"

    info, locked, diff = service.lock_edit(a, b, region, instruction="swap the middle")
    assert info["report"]["status"] == "success"
    assert info["report"]["outside_mask_changed_pixels"] == 0
    assert info["report"]["reversible"] == "passed"
    assert info["discarded_candidate_changes"] > 0
    assert np.array_equal(locked[5:15, 5:20], candidate[5:15, 5:20])
    outside = np.ones((30, 40), dtype=bool)
    outside[5:15, 5:20] = False
    assert np.array_equal(locked[outside], original[outside])
    assert np.array_equal(load_image(info["result_path"]), locked)
    assert diff.shape == (30, 40, 3)

    result_id = info["result_image_id"]
    assert service.verify_edit(a, result_id, region)["status"] == "success"
    assert service.verify_edit(a, result_id, Region())["status"] == "not_verified"
    report, picture = service.diff(a, result_id, region)
    assert report["total_changed_pixels"] == info["report"]["total_changed_pixels"]
    assert picture.shape == (30, 40, 3)

    undone, restored = service.undo(info["edit_id"])
    assert undone["restored_image_id"] == a
    assert np.array_equal(restored, original)


def test_sequential_edits_never_drift_outside_their_regions(env):
    service, project, _, original, _ = env
    current = service.register_image(path=str(project / "original.png"))["image_id"]
    rng = np.random.default_rng(1)
    edits = []
    for _ in range(10):
        noise = rng.integers(0, 256, original.shape, dtype=np.uint8)
        buffer = io.BytesIO()
        Image.fromarray(noise).save(buffer, format="PNG")
        cand = service.register_image(data_base64=base64.b64encode(buffer.getvalue()).decode())
        x, y = int(rng.integers(0, 30)), int(rng.integers(10, 20))
        info, _, _ = service.lock_edit(current, cand["image_id"], Region(boxes=[[x, y, x + 10, y + 10]]))
        edits.append(info["edit_id"])
        current = info["result_image_id"]
    final = service.get_image(current)[1]
    assert np.array_equal(final[:10], original[:10])  # rows no edit was allowed to touch
    for edit_id in reversed(edits):
        current = service.undo(edit_id)[0]["restored_image_id"]
    assert np.array_equal(service.get_image(current)[1], original)


def test_regions(env):
    service, project, _, original, _ = env
    a, b = _register(service, project)
    with pytest.raises(InvalidMaskError):
        service.lock_edit(a, b, Region())
    with pytest.raises(InvalidMaskError):
        service.lock_edit(a, b, Region(boxes=[[0, 0, 500, 500]]))
    with pytest.raises(InvalidMaskError):
        service.lock_edit(a, b, Region(polygons=[[[0, 0], [1]]]))

    info, overlay = service.preview_mask(
        a, Region(boxes=[[0, 0, 10, 10]], protected_boxes=[[0, 0, 5, 10]])
    )
    assert info["editable_pixels"] == 50
    assert np.array_equal(overlay[20, 30], original[20, 30])
    assert not np.array_equal(overlay[2, 7], original[2, 7])

    mask = np.zeros((30, 40), dtype=np.uint8)
    mask[10:20, 10:20] = 255
    save_png(np.repeat(mask[..., None], 3, axis=2), project / "mask.png")
    mask_id = service.register_image(path=str(project / "mask.png"))["image_id"]
    info, _, _ = service.lock_edit(a, b, Region(mask_image_id=mask_id))
    assert info["report"]["authorized_pixels"] == 100
    # A photo is not a mask.
    with pytest.raises(InvalidMaskError):
        service.lock_edit(a, b, Region(mask_image_id=b))
