import asyncio
import base64
import io
import json

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("mcp")

from mcp import Client

from pixelfence import load_image, save_png
from pixelfence.integrations.mcp_server import PREVIEW_MAX_SIDE, build_server
from pixelfence.workspace import Workspace

EXPECTED_TOOLS = {
    "register_image",
    "get_image",
    "preview_edit_mask",
    "lock_image_edit",
    "verify_image_edit",
    "get_image_diff",
    "undo_image_edit",
    "export_image",
}


@pytest.fixture
def setup(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    rng = np.random.default_rng(9)
    original = rng.integers(0, 256, (30, 40, 3), dtype=np.uint8)
    candidate = rng.integers(0, 256, (30, 40, 3), dtype=np.uint8)
    save_png(original, project / "original.png")
    save_png(candidate, project / "candidate.png")
    server = build_server(Workspace(tmp_path / "ws", [project]))
    return server, project, tmp_path, original, candidate


def _run(server, scenario):
    async def main():
        async with Client(server) as client:
            return await scenario(client)

    return asyncio.run(main())


def _info(result):
    assert not result.is_error, result.content
    info = json.loads(result.content[0].text)
    assert result.structured_content == info
    return info


def _images(result):
    out = []
    for block in result.content:
        if block.type == "image":
            assert block.mime_type == "image/png"
            out.append(np.array(Image.open(io.BytesIO(base64.b64decode(block.data)))))
    return out


def test_tools_are_listed_with_schemas(setup):
    server = setup[0]

    async def scenario(client):
        return await client.list_tools()

    tools = {tool.name: tool for tool in _run(server, scenario).tools}
    assert set(tools) == EXPECTED_TOOLS
    lock = tools["lock_image_edit"]
    assert set(lock.input_schema["required"]) == {"original_image_id", "candidate_image_id"}
    assert "boxes" in lock.input_schema["properties"]
    assert all(tool.description for tool in tools.values())
    assert tools["verify_image_edit"].annotations.read_only_hint is True


def test_full_flow_over_mcp(setup):
    server, project, _, original, candidate = setup

    async def scenario(client):
        a = _info(await client.call_tool("register_image", {"path": str(project / "original.png")}))
        b = _info(await client.call_tool("register_image", {"path": str(project / "candidate.png")}))
        ids = {"original_image_id": a["image_id"], "candidate_image_id": b["image_id"]}
        boxes = [[5, 5, 20, 15]]

        preview = await client.call_tool("preview_edit_mask", {"image_id": a["image_id"], "boxes": boxes})
        assert _info(preview)["editable_pixels"] == 150
        assert len(_images(preview)) == 1

        locked = await client.call_tool(
            "lock_image_edit", {**ids, "boxes": boxes, "instruction": "swap the middle"}
        )
        info = _info(locked)
        pictures = _images(locked)

        check = _info(
            await client.call_tool(
                "verify_image_edit",
                {
                    "original_image_id": a["image_id"],
                    "edited_image_id": info["result_image_id"],
                    "boxes": boxes,
                },
            )
        )
        raw = _info(
            await client.call_tool(
                "verify_image_edit",
                {"original_image_id": a["image_id"], "edited_image_id": b["image_id"], "boxes": boxes},
            )
        )
        diff = await client.call_tool(
            "get_image_diff",
            {"original_image_id": a["image_id"], "edited_image_id": info["result_image_id"]},
        )
        undone = await client.call_tool("undo_image_edit", {"edit_id": info["edit_id"]})
        return a, info, pictures, check, raw, _images(diff), _info(undone), _images(undone)

    a, info, pictures, check, raw, diff_pictures, undone, undone_pictures = _run(server, scenario)

    assert info["report"]["status"] == "success"
    assert info["report"]["outside_mask_changed_pixels"] == 0
    assert info["report"]["semantic_verification"] == "not_verified"
    assert info["discarded_candidate_changes"] > 0
    assert check["status"] == "success" and raw["status"] == "failed"

    locked = load_image(info["result_path"])
    assert np.array_equal(locked[5:15, 5:20], candidate[5:15, 5:20])
    assert np.array_equal(locked[15:], original[15:])
    assert len(pictures) == 3 and np.array_equal(pictures[0], locked)  # small image: exact preview
    assert len(diff_pictures) == 1

    assert undone["restored_image_id"] == a["image_id"]
    assert np.array_equal(undone_pictures[0], original)


def test_errors_are_reported_to_the_agent_not_raised(setup):
    server, project, tmp_path, original, _ = setup
    save_png(original, tmp_path / "secret.png")

    async def scenario(client):
        outside = await client.call_tool("register_image", {"path": str(tmp_path / "secret.png")})
        unknown = await client.call_tool("get_image", {"image_id": "img_0000000000000000"})
        a = _info(await client.call_tool("register_image", {"path": str(project / "original.png")}))
        no_region = await client.call_tool(
            "lock_image_edit",
            {"original_image_id": a["image_id"], "candidate_image_id": a["image_id"]},
        )
        return outside, unknown, no_region

    outside, unknown, no_region = _run(server, scenario)
    assert outside.is_error and "outside the allowed directories" in outside.content[0].text
    assert unknown.is_error and "unknown image id" in unknown.content[0].text
    assert no_region.is_error and "no editable region" in no_region.content[0].text


def test_large_images_are_previewed_small_but_stored_in_full(setup):
    server, project, *_ = setup
    big = np.zeros((300, 2000, 3), dtype=np.uint8)
    big[:, ::2] = 255
    save_png(big, project / "big.png")

    async def scenario(client):
        info = _info(await client.call_tool("register_image", {"path": str(project / "big.png")}))
        return info, await client.call_tool("get_image", {"image_id": info["image_id"]})

    info, shown = _run(server, scenario)
    (preview,) = _images(shown)
    assert max(preview.shape[:2]) == PREVIEW_MAX_SIDE
    assert np.array_equal(load_image(info["path"]), big)


def _labels(result):
    return [b.text for b in result.content[1:] if b.type == "text"]


def test_descriptions_explain_what_the_trial_found_unclear(setup):
    server, project, *_ = setup

    async def scenario(client):
        return await client.list_tools()

    tools = {tool.name: tool.description for tool in _run(server, scenario).tools}
    assert str(project) in tools["register_image"]
    assert str(project) in tools["export_image"]
    for name in ("lock_image_edit", "preview_edit_mask", "verify_image_edit", "get_image_diff"):
        assert "exclusive" in tools[name] and "mask_threshold" in tools[name]
    assert "match_color" in tools["lock_image_edit"] and "feather" in tools["lock_image_edit"]
    assert "grid" in tools["get_image"] and "crop" in tools["get_image"]


def test_zoom_grid_labels_seam_warning_and_output_path(setup):
    server, project, tmp_path, *_ = setup
    original = np.full((60, 80, 3), (240, 230, 220), dtype=np.uint8)
    original[25:35, 30:50] = (200, 40, 40)
    candidate = original.astype(np.int16)
    candidate[25:35, 30:50] = (40, 40, 200)
    candidate[..., 2] += 6            # colour drift everywhere
    candidate[50:58, 5:15] = 0        # unrelated damage far from the edit
    save_png(original, project / "o.png")
    save_png(np.clip(candidate, 0, 255).astype(np.uint8), project / "c.png")
    out = project / "final.png"

    async def scenario(client):
        a = _info(await client.call_tool("register_image", {"path": str(project / "o.png")}))
        b = _info(await client.call_tool("register_image", {"path": str(project / "c.png")}))
        ids = {"original_image_id": a["image_id"], "candidate_image_id": b["image_id"]}
        boxes = [[20, 15, 60, 45]]
        zoomed = await client.call_tool(
            "get_image", {"image_id": a["image_id"], "crop": [20, 15, 60, 45], "grid": 10}
        )
        plain = await client.call_tool("lock_image_edit", {**ids, "boxes": boxes})
        fixed = await client.call_tool(
            "lock_image_edit",
            {**ids, "boxes": boxes, "match_color": True, "feather": 3, "output_path": str(out)},
        )
        again = await client.call_tool(
            "lock_image_edit", {**ids, "boxes": boxes, "output_path": str(out)}
        )
        escaped = await client.call_tool(
            "export_image", {"image_id": a["image_id"], "path": str(tmp_path / "escape.png")}
        )
        exported = await client.call_tool(
            "export_image", {"image_id": a["image_id"], "path": str(project / "copy.png")}
        )
        no_region_diff = await client.call_tool(
            "get_image_diff", {"original_image_id": a["image_id"], "edited_image_id": b["image_id"]}
        )
        minimal = await client.call_tool(
            "lock_image_edit", {**ids, "boxes": boxes, "match_color": True, "min_change": 16}
        )
        before = _info(
            await client.call_tool(
                "get_image_diff",
                {
                    "original_image_id": a["image_id"],
                    "edited_image_id": b["image_id"],
                    "min_difference": 24,
                },
            )
        )
        # What the candidate clearly changed is findable before any lock.
        assert before["substantial_threshold"] == 24 and before["picture_min_difference"] == 24
        assert sorted(before["substantial_regions"]) == [[5, 50, 15, 58], [30, 25, 50, 35]]
        assert before["total_changed_pixels"] == 60 * 80  # the report stays exact
        minimal_info = _info(minimal)
        assert minimal_info["report"]["min_change"] == 16
        # Only the redrawn blob changes; the drifted background is restored exactly.
        assert minimal_info["report"]["total_changed_pixels"] == 20 * 10
        return zoomed, plain, fixed, again, escaped, exported, no_region_diff

    zoomed, plain, fixed, again, escaped, exported, no_region_diff = _run(server, scenario)

    view = _info(zoomed)["view"]
    assert view["shown_region"] == [20, 15, 60, 45] and view["scale"] > 1 and view["grid"] == 10
    assert "grid lines every 10 px" in _labels(zoomed)[0]

    info = _info(plain)
    assert info["report"]["status"] == "success"
    assert info["report"]["seam"]["risk"] == "high"
    assert any("match_color" in w for w in info["warnings"])
    detail = info["discarded_candidate_detail"]
    assert detail["pixels"] == info["discarded_candidate_changes"] > 0
    assert detail["substantial_regions"] == [[5, 50, 15, 58]]
    labels = _labels(plain)
    assert len(labels) == 3 and len(_images(plain)) == 3
    assert labels[0].startswith("Image 1: The locked result")
    assert "Close-up" in labels[1] and "Diff" in labels[2]

    fixed_info = _info(fixed)
    assert fixed_info["warnings"] == []
    assert fixed_info["report"]["seam"]["risk"] == "low"
    assert fixed_info["report"]["color_offset_removed"] == [0, 0, 6]
    assert fixed_info["report"]["outside_mask_changed_pixels"] == 0
    assert fixed_info["result_path"] == str(out)
    locked = load_image(out)
    assert np.array_equal(locked[50:58, 5:15], original[50:58, 5:15])  # damage discarded
    assert tuple(locked[30, 40]) == (40, 40, 200 - 0)  # the edit, with the drift removed

    assert again.is_error and "already exists" in again.content[0].text
    assert escaped.is_error and "outside the directories" in escaped.content[0].text
    assert np.array_equal(load_image(_info(exported)["path"]), original)
    assert "no region given" in _labels(no_region_diff)[0]
