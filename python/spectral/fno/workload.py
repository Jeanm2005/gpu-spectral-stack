"""The FNO operations that the benchmark and the profiler time (Tasks 3.5 and 3.6).

    ops = workload("spectral", batch=32, width=32, n=128, modes=12, layers=4, device="cuda")
    ops["fno_step"]()

Each entry is a no-argument function that enqueues one operation's work:

    conv_fwd        one SpectralConv2d forward pass, no autograd
    conv_fwd_bwd    forward and backward, the input also needing a gradient as it does
                    inside the network
    fno_step        a whole training step of the baseline FNO on synthetic data already in
                    device memory: forward, relative L2 loss, backward, AdamW
    fno_step_bf16   the same under bfloat16 autocast (train.precision=bf16)

With no data loader involved, the training steps' rates are the ceiling for training throughput.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from .model import FNO2d, SpectralConv2d, relative_l2
from .train import autocast, cpu_bf16_backward


def workload(
    backend: str, *, batch: int, width: int, n: int, modes: int, layers: int, device: str
) -> dict[str, Callable[[], None]]:
    torch.manual_seed(0)
    dev = torch.device(device)
    layer = SpectralConv2d(width, width, modes, modes, backend).to(dev)
    x = torch.randn(batch, width, n, n, device=dev, requires_grad=True)
    grad = torch.randn(batch, width, n, n, device=dev)

    @torch.no_grad()
    def conv_fwd():
        layer(x)

    def conv_fwd_bwd():
        layer(x).backward(grad)

    model = FNO2d(10, 1, modes=modes, width=width, layers=layers, backend=backend).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    frames = torch.randn(batch, 10, n, n, device=dev)
    nu = torch.randn(batch, device=dev)
    target = torch.randn(batch, 1, n, n, device=dev)

    def fno_step(precision: str = "fp32"):
        with cpu_bf16_backward(precision, dev):
            with autocast(precision, dev):
                prediction = model(frames, nu)
            loss = relative_l2(prediction.float(), target).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
        optimizer.step()

    return {
        "conv_fwd": conv_fwd,
        "conv_fwd_bwd": conv_fwd_bwd,
        "fno_step": fno_step,
        "fno_step_bf16": lambda: fno_step("bf16"),
    }
