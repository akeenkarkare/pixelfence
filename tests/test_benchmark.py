"""The benchmark script is part of what the README claims, so keep it running."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "benchmarks" / "sequential_drift.py"


def _load():
    spec = importlib.util.spec_from_file_location("sequential_drift", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fenced_chain_never_drifts_and_unconstrained_chain_does():
    bench = _load()
    results = bench.run(edits=bench.EDITS[:4])
    assert results["model"].startswith("simulated")
    assert len(results["steps"]) == 5
    for step in results["steps"]:
        assert step["fenced"]["max_abs_error"] == 0
        assert step["fenced"]["changed_percent"] == 0
    assert results["steps"][-1]["unconstrained"]["mean_abs_error"] > 1


def test_chart_is_labelled_simulated():
    bench = _load()
    svg = bench.chart_svg(bench.run(edits=bench.EDITS[:3]))
    assert svg.startswith("<svg") and "Simulated model" in svg


REAL_SCRIPT = SCRIPT.with_name("real_sequential_drift.py")


def _load_real():
    spec = importlib.util.spec_from_file_location("real_sequential_drift", REAL_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _DriftingModel:
    """Test double, not a model: nudges every pixel and ignores the request."""

    name = "test-double"
    seed = 0

    def edit(self, image, instruction, mask=None):
        from pixelfence.providers.base import Candidate

        return Candidate(image=image + 3, provider=self.name, model="none", details={})


def test_real_benchmark_harness_measures_both_chains(tmp_path):
    import numpy as np

    bench = _load_real()
    original = np.full((60, 80, 3), 100, dtype=np.uint8)
    edits = [
        {"name": "a", "box": (5, 5, 25, 25), "old": "x", "new": "y", "instruction": "one"},
        {"name": "b", "box": (40, 30, 70, 50), "old": "x", "new": "y", "instruction": "two"},
    ]
    provider = bench.CachingProvider(_DriftingModel, tmp_path)
    results = bench.run(provider, None, original=original, edits=edits, bystanders=[])
    assert [s["edits_applied"] for s in results["steps"]] == [0, 1, 2]
    for step in results["steps"]:
        assert step["fenced"]["max_abs_error"] == 0
    assert results["steps"][-1]["unconstrained"]["mean_abs_error"] == 6
    # No OCR engine was given, so nothing may be reported as read.
    held = results["steps"][-1]["fenced"]["edits_reading_as_requested"]
    assert held["passed"] == 0
    assert results["steps"][-1]["fenced"]["semantic_verification"] == "not_verified"

    # A second run is served from the cache without calling the model.
    again = bench.CachingProvider(lambda: (_ for _ in ()).throw(AssertionError), tmp_path)
    bench.run(again, None, original=original, edits=edits, bystanders=[])
    assert all(call["cached"] for call in again.calls)
