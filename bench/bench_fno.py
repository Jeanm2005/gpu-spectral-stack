"""Times the FNO's spectral convolution and a full training step for every backend (Task 3.5):
PyTorch's torch.fft with autograd, torch.fft with our hand-derived backward, and our CUDA kernels
with each FFT implementation. The Stockham implementations compute only the kept modes inside
the kernel (pruned transforms); naive computes the full transform and gathers.

    python bench/bench_fno.py --out docs/results/bench_fno.csv

Rows (CSV columns as in spectral_bench; impl is the backend, n the grid side):

    conv_fwd       one SpectralConv2d forward pass, no autograd
    conv_fwd_bwd   forward and backward, with the input also needing a gradient as it does
                   inside the network
    fno_step       a whole training step of the baseline FNO on synthetic data in GPU memory:
                   forward, relative L2 loss, backward, AdamW. With no data loader involved, its
                   samples per second is the ceiling for training throughput

Measure on the charger with the GPU clock locked (docs/results/README.md).
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path

import torch

from spectral.benchmark import Result, Timing, format_csv, time_cuda
from spectral.fno.model import FNO2d, SpectralConv2d, relative_l2


def default_backends(device: str) -> list[str]:
    backends = ["torch", "torch_manual"]
    if device == "cuda":
        from spectral import FFT_IMPLS

        backends += [f"spectral:{impl}" for impl in FFT_IMPLS]
    return backends


def time_cpu(fn: Callable[[], object], *, warmup: int = 1, rounds: int = 3, iters: int = 2):
    """time_cuda's protocol with a wall clock, so the script also runs (slowly) on the CPU."""
    for _ in range(warmup):
        fn()
    per_call = []
    for _ in range(rounds):
        began = time.perf_counter()
        for _ in range(iters):
            fn()
        per_call.append((time.perf_counter() - began) * 1e3 / iters)
    return Timing(statistics.median(per_call), min(per_call), max(per_call))


def cases(
    backend: str, *, batch: int, width: int, n: int, modes: int, layers: int, device: str
) -> dict[str, Callable[[], None]]:
    """The three timed operations for one backend, each a no-argument function."""
    torch.manual_seed(0)
    layer = SpectralConv2d(width, width, modes, modes, backend).to(device)
    x = torch.randn(batch, width, n, n, device=device, requires_grad=True)
    grad = torch.randn(batch, width, n, n, device=device)

    @torch.no_grad()
    def conv_fwd():
        layer(x)

    def conv_fwd_bwd():
        layer(x).backward(grad)

    model = FNO2d(10, 1, modes=modes, width=width, layers=layers, backend=backend).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    frames = torch.randn(batch, 10, n, n, device=device)
    nu = torch.randn(batch, device=device)
    target = torch.randn(batch, 1, n, n, device=device)

    def fno_step():
        loss = relative_l2(model(frames, nu), target).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    return {"conv_fwd": conv_fwd, "conv_fwd_bwd": conv_fwd_bwd, "fno_step": fno_step}


def run(
    backends: list[str], *, batch: int, width: int, n: int, modes: int, layers: int, device: str
) -> list[Result]:
    timer = time_cuda if device == "cuda" else time_cpu
    results = []
    for backend in backends:
        for op, fn in cases(
            backend, batch=batch, width=width, n=n, modes=modes, layers=layers, device=device
        ).items():
            timing = timer(fn)
            results.append(Result(op, backend, n, batch, timing, 0.0, 0.0))
            rate = batch / timing.median_ms * 1e3
            print(
                f"{op:<13} {backend:<26} {timing.median_ms:9.3f} ms  {rate:10.0f} samples/s",
                file=sys.stderr,
            )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--backends", help="comma-separated (default: every backend)")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--n", type=int, default=128, help="grid side")
    parser.add_argument("--modes", type=int, default=12)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, help="CSV file (default: standard output)")
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("no CUDA GPU: pass --device cpu for a (slow) smoke run")

    backends = args.backends.split(",") if args.backends else default_backends(args.device)
    shape = dict(batch=args.batch, width=args.width, n=args.n, modes=args.modes)
    results = run(backends, layers=args.layers, device=args.device, **shape)

    device_name = torch.cuda.get_device_name() if args.device == "cuda" else "cpu"
    comments = [
        f"device: {device_name}",
        f"torch {torch.__version__}, CUDA {torch.version.cuda}",
        f"shape: batch {args.batch}, width {args.width}, {args.n} x {args.n} grid, "
        f"{args.modes} modes, {args.layers} layers",
        "timing: CUDA events, 3 warm-up calls, median of 5 rounds of 20; time_ms is per call"
        if args.device == "cuda"
        else "timing: wall clock, 1 warm-up call, median of 3 rounds of 2; time_ms is per call",
        "gflops and gbps are not computed for these rows (0)",
    ]
    text = format_csv(results, comments)
    if args.out:
        args.out.write_text(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
