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
