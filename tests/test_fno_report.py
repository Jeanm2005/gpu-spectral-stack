"""tools/fno_report.py (Task 3.8): comparing training runs read back from MLflow."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_tool():
    spec = importlib.util.spec_from_file_location("fno_report", ROOT / "tools" / "fno_report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_report_compares_runs_from_mlflow(tmp_path):
    pytest.importorskip("mlflow")
    from spectral.fno.tracking import MlflowTracker

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    runs = {
        ("torch", "fp32"): ([0.30, 0.20, 0.25], [10.0, 8.0, 8.0], [500.0, 600.0, 610.0]),
        ("spectral", "bf16"): ([0.31, 0.21, 0.22], [6.0, 5.0, 5.0], [900.0, 1000.0, 1010.0]),
    }
    for (backend, precision), (test, seconds, rate) in runs.items():
        tracker = MlflowTracker("fno", uri)
        params = {"model.backend": backend, "train.precision": precision}
        tracker.start(f"fno-{backend}-{precision}", params)
        for step, (t, s, r) in enumerate(zip(test, seconds, rate, strict=True)):
            metrics = {"test_rel_l2": t, "epoch_seconds": s, "train_samples_per_s": r}
            tracker.log_metrics(metrics, step=step)
        tracker.finish()

    tool = load_tool()
    rows = {r["run_name"]: r for r in tool.collect(uri, "fno", prefix="fno-")}
    base, fast = rows["fno-torch-fp32"], rows["fno-spectral-bf16"]
    assert (base["best_test_rel_l2"], base["final_test_rel_l2"]) == (0.20, 0.25)
    assert (base["epoch_s"], base["samples_per_s"], base["epochs"]) == (8.0, 600.0, 3)
    assert fast["precision"] == "bf16" and fast["peak_memory_mb"] is None
    assert tool.collect(uri, "fno", "fno-", min_epochs=4) == []
    table = tool.to_markdown(list(rows.values()))
    assert "| fno-spectral-bf16 | spectral | bf16 | 0.2100 | 1000 | 1.67x |" in table
    out = tmp_path / "runs.csv"
    assert tool.main(["--uri", uri, "--prefix", "fno-", "--out", str(out)]) == 0
    assert out.read_text().splitlines()[0].startswith("run_name,backend,precision")
