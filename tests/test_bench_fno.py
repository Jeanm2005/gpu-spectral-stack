"""bench/bench_fno.py (Task 3.5): a tiny CPU run writes one row per operation and backend, so
the script cannot rot between GPU runs."""

import importlib.util
from pathlib import Path

from spectral.benchmark import read_results

SCRIPT = Path(__file__).resolve().parents[1] / "bench" / "bench_fno.py"


def load_script():
    spec = importlib.util.spec_from_file_location("bench_fno", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cpu_smoke_run_writes_every_row(tmp_path):
    bench = load_script()
    out = tmp_path / "bench_fno.csv"
    argv = ["--device", "cpu", "--batch", "2", "--width", "4", "--n", "16", "--modes", "4"]
    argv += ["--layers", "2", "--backends", "torch,torch_manual", "--out", str(out)]
    assert bench.main(argv) == 0
    rows = read_results(out)
    expected = {
        (op, backend, 16, 2)
        for op in ("conv_fwd", "conv_fwd_bwd", "fno_step", "fno_step_bf16")
        for backend in ("torch", "torch_manual")
    }
    assert set(rows) == expected
    assert all(ms > 0 for ms in rows.values())
    assert "shape: batch 2, width 4, 16 x 16 grid" in out.read_text()
