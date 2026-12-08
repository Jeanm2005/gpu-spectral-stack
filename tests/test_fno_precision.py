"""bfloat16 mixed precision (Task 3.6): the spectral convolutions stay in float32 under autocast,
and a bf16 training run works end to end. CPU, except one GPU check of our kernels."""

import math

import pytest
import torch

from spectral.flow.generate import DatasetConfig
from spectral.flow.store import write_dataset
from spectral.fno.config import Config
from spectral.fno.model import FNO2d, SpectralConv2d, relative_l2
from spectral.fno.tracking import JsonTracker
from spectral.fno.train import autocast, cpu_bf16_backward, train


def test_spectral_convolution_runs_in_float32_under_autocast():
    layer = SpectralConv2d(4, 4, 3, 3)
    x = torch.randn(2, 4, 16, 16).to(torch.bfloat16)
    with autocast("bf16", torch.device("cpu")):
        y = layer(x)
    assert y.dtype == torch.float32


def test_model_under_bf16_autocast_gives_finite_gradients():
    torch.manual_seed(0)
    model = FNO2d(3, 1, modes=4, width=8, layers=2, projection=16)
    frames, nu, target = torch.randn(4, 3, 16, 16), torch.randn(4), torch.randn(4, 1, 16, 16)
    with cpu_bf16_backward("bf16", torch.device("cpu")):
        with autocast("bf16", torch.device("cpu")):
            prediction = model(frames, nu)
        assert prediction.dtype == torch.bfloat16  # the projection convolutions ran in bf16
        relative_l2(prediction.float(), target).mean().backward()
    for name, p in model.named_parameters():
        assert p.grad.dtype == p.dtype, name  # optimizer state stays in full precision
        grad = torch.view_as_real(p.grad) if p.grad.is_complex() else p.grad
        assert torch.isfinite(grad).all(), name


def test_fp32_autocast_changes_nothing():
    torch.manual_seed(0)
    model = FNO2d(3, 1, modes=4, width=8, layers=2, projection=16)
    frames, nu = torch.randn(2, 3, 16, 16), torch.randn(2)
    with autocast("fp32", torch.device("cpu")):
        a = model(frames, nu)
    torch.testing.assert_close(a, model(frames, nu), rtol=0, atol=0)


def test_unknown_precision_is_rejected():
    with pytest.raises(ValueError, match="unknown precision"):
        autocast("fp16", torch.device("cpu"))


def test_a_bf16_training_run_finishes(tmp_path):
    data = DatasetConfig(
        n=16,
        dt=0.01,
        record_every=2,
        frames=8,
        num_samples=6,
        batch_size=6,
        viscosity_min=1e-2,
        viscosity_max=2e-2,
        backend="numpy",
    )
    write_dataset(tmp_path / "flow.zarr", data, samples_per_shard=3)
    config = Config.from_dict(
        {
            "run_name": "bf16",
            "data": {"path": str(tmp_path / "flow.zarr"), "inputs": 3, "test_samples": 2},
            "model": {"modes": 4, "width": 8, "layers": 2, "projection": 16},
            "train": {"epochs": 2, "batch_size": 4, "device": "cpu", "precision": "bf16"},
            "tracking": {"backend": "json", "uri": str(tmp_path / "runs")},
            "checkpoint": {"dir": str(tmp_path / "ckpt")},
        }
    )
    config.data.num_workers = 0
    result = train(config, JsonTracker(tmp_path / "runs"))
    assert math.isfinite(result["best_test_rel_l2"])


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["torch", "spectral"])
def test_bf16_step_on_the_gpu_tracks_fp32(backend):
    torch.manual_seed(0)
    model = FNO2d(10, 1, modes=12, width=16, layers=4, projection=32, backend=backend).cuda()
    frames = torch.randn(8, 10, 64, 64, device="cuda")
    nu, target = torch.randn(8, device="cuda"), torch.randn(8, 1, 64, 64, device="cuda")
    losses = {}
    for precision in ("fp32", "bf16"):
        with autocast(precision, torch.device("cuda")):
            prediction = model(frames, nu)
        losses[precision] = float(relative_l2(prediction.float(), target).mean())
    assert math.isfinite(losses["bf16"])
    assert abs(losses["bf16"] - losses["fp32"]) < 2e-2 * losses["fp32"]  # bf16 has 8 bits
