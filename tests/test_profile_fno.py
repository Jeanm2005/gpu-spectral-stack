"""tools/profile_fno.py (Task 3.6): the operator categories, and a CPU smoke run."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_tool(name: str = "profile_fno"):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("spectral::rfft2_modes", "fft (ours)"),
        ("spectral::mode_mix_grad_weight", "mode mixing"),
        ("aten::_fft_r2c", "fft (torch.fft)"),
        ("aten::bmm", "mode mixing"),
        ("aten::cudnn_convolution", "1x1 conv"),
        ("aten::convolution_backward", "1x1 conv"),
        ("aten::gelu_backward", "activation"),
        ("aten::_foreach_mul_", "optimizer"),
        ("aten::copy_", "copies and casts"),
        ("aten::linalg_vector_norm", "loss and reductions"),
        ("aten::add_", "elementwise"),
        ("aten::something_new", "other"),
    ],
)
def test_operators_fall_into_categories(name, expected):
    assert load_tool("profile_fno").category(name) == expected


def test_profile_cpu_smoke_run(tmp_path):
    tool = load_tool("profile_fno")
    out = tmp_path / "profile.csv"
    argv = ["--device", "cpu", "--backend", "torch_manual", "--batch", "2", "--width", "4"]
    argv += ["--n", "16", "--modes", "4", "--layers", "2", "--steps", "2", "--warmup", "1"]
    assert tool.main([*argv, "--out", str(out)]) == 0
    lines = [line for line in out.read_text().splitlines() if not line.startswith("#")]
    assert lines[0] == "category,ms_per_step,percent"
    rows = {line.split(",")[0]: float(line.split(",")[2]) for line in lines[1:]}
    assert "1x1 conv" in rows
    assert abs(sum(rows.values()) - 100.0) < 0.5
