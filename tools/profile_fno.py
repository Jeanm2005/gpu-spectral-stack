"""Where the time of an FNO training step goes (Task 3.6): runs one operation of
spectral.fno.workload under the PyTorch profiler and sums each operator's own (self) GPU time into
categories, so the categories add up to the step's whole GPU time and nothing is counted twice.

    python tools/profile_fno.py --backend spectral --out docs/results/profile_fno.csv
    python tools/profile_fno.py --backend torch --op fno_step_bf16 --trace out/fno_trace.json

Categories, by operator name:

    fft (ours)            our extension's operators (spectral::...)
    fft (torch.fft)       torch.fft's operators (aten::_fft_...): cuFFT on the GPU
    mode mixing           the einsum's batched matrix products (bmm, mm)
    1x1 conv              the lift, pointwise, and projection convolutions, both directions
    activation            GELU, both directions
    optimizer             AdamW's fused multi-tensor updates (_foreach_...)
    copies and casts      copies, dtype casts, concatenation, zero-fill, and the slicing that
                          cuts and pads spectra
    loss and reductions   norms, sums, means
    elementwise           the remaining add / mul / div kernels
    other                 anything not matched above (listed in the top-operators table)

The CSV has one row per category (ms per step, percent); --top prints the most expensive
operators to stderr. --trace writes a Chrome trace (open it in chrome://tracing or Perfetto).
Measure on the charger with the GPU clock locked (docs/results/README.md).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

from spectral.fno.workload import workload

CATEGORIES: list[tuple[str, re.Pattern]] = [
    ("mode mixing", re.compile(r"^spectral::mode_mix|^aten::(bmm|mm|matmul|einsum)$")),
    ("fft (ours)", re.compile(r"^spectral::")),
    ("fft (torch.fft)", re.compile(r"_fft_")),
    ("1x1 conv", re.compile(r"conv")),
    ("activation", re.compile(r"gelu")),
    ("optimizer", re.compile(r"_foreach_|adam", re.IGNORECASE)),
    (
        "copies and casts",
        re.compile(
            r"^aten::(copy_|_to_copy|to|clone|contiguous|cat|zeros|zero_|fill_|new_zeros|"
            r"index|index_put_|slice_scatter|select_scatter|empty_like|resolve_conj|conj)"
        ),
    ),
    ("loss and reductions", re.compile(r"norm|^aten::(sum|mean|clamp_min|max|min)")),
    ("elementwise", re.compile(r"^aten::(add|mul|div|sub|neg|reciprocal|sqrt|rsub)_?$")),
]


def category(name: str) -> str:
    for label, pattern in CATEGORIES:
        if pattern.search(name):
            return label
    return "other"


def self_time_us(event, device: str) -> float:
    """An operator's own time in microseconds: on the GPU for CUDA runs, on the CPU otherwise.
    The attribute names changed across PyTorch versions."""
    if device == "cuda":
        for attr in ("self_device_time_total", "self_cuda_time_total"):
            if hasattr(event, attr):
                return float(getattr(event, attr))
        raise RuntimeError("this PyTorch's profiler reports no device time")
    return float(event.self_cpu_time_total)


def profile_op(fn, *, steps: int, warmup: int, device: str, trace: Path | None):
    for _ in range(warmup):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device == "cuda" else [])
    with profile(activities=activities) as prof:
        for _ in range(steps):
            fn()
        if device == "cuda":
            torch.cuda.synchronize()
    if trace is not None:
        trace.parent.mkdir(parents=True, exist_ok=True)
        prof.export_chrome_trace(str(trace))
    # key_averages() lists every CUDA kernel as an entry of its own as well as crediting its time
    # to the operator that launched it, so summing all entries counts each kernel twice. Only
    # the operators (CPU-side entries) are summed: their self device time covers every kernel.
    return [
        (e.key, self_time_us(e, device) / 1e3 / steps)
        for e in prof.key_averages()
        if e.device_type == DeviceType.CPU
    ]


def summarize(ops: list[tuple[str, float]]) -> list[tuple[str, float, float]]:
    """(category, ms per step, percent), largest first; categories with no time left out."""
    totals: dict[str, float] = {}
    for name, ms in ops:
        totals[category(name)] = totals.get(category(name), 0.0) + ms
    grand = sum(totals.values()) or 1.0
    rows = [(label, ms, 100.0 * ms / grand) for label, ms in totals.items() if ms > 0]
    return sorted(rows, key=lambda r: -r[1])


def format_csv(rows, comments) -> str:
    lines = [f"# {c}" for c in comments] + ["category,ms_per_step,percent"]
    lines += [f"{label},{ms:.4f},{pct:.1f}" for label, ms, pct in rows]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--backend", default="spectral")
    parser.add_argument("--op", default="fno_step", help="an operation of fno.workload")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--n", type=int, default=128, help="grid side")
    parser.add_argument("--modes", type=int, default=12)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--steps", type=int, default=10, help="profiled steps")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--top", type=int, default=20, help="operators to list on stderr")
    parser.add_argument("--trace", type=Path, help="write a Chrome trace here")
    parser.add_argument("--out", type=Path, help="CSV file (default: standard output)")
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("no CUDA GPU: pass --device cpu for a (slow) smoke run")

    shape = dict(batch=args.batch, width=args.width, n=args.n, modes=args.modes)
    ops = workload(args.backend, layers=args.layers, device=args.device, **shape)
    if args.op not in ops:
        parser.error(f"unknown --op {args.op!r}; choose from {sorted(ops)}")
    measured = profile_op(
        ops[args.op], steps=args.steps, warmup=args.warmup, device=args.device, trace=args.trace
    )

    rows = summarize(measured)
    total = sum(ms for _, ms, _ in rows)
    print(
        f"{args.op} on {args.backend}: {total:.3f} ms of {args.device} time per step",
        file=sys.stderr,
    )
    for label, ms, pct in rows:
        print(f"  {label:<20} {ms:9.3f} ms  {pct:5.1f} %", file=sys.stderr)
    print(f"top {args.top} operators (ms per step, self time):", file=sys.stderr)
    for name, ms in sorted(measured, key=lambda r: -r[1])[: args.top]:
        print(f"  {ms:9.3f}  {category(name):<20} {name}", file=sys.stderr)

    device_name = torch.cuda.get_device_name() if args.device == "cuda" else "cpu"
    comments = [
        f"device: {device_name}",
        f"torch {torch.__version__}, CUDA {torch.version.cuda}",
        f"operation: {args.op}, backend {args.backend}",
        f"shape: batch {args.batch}, width {args.width}, {args.n} x {args.n} grid, "
        f"{args.modes} modes, {args.layers} layers",
        f"self {args.device} time per step, averaged over {args.steps} profiled steps "
        f"after {args.warmup} warm-up steps; the profiler adds a little overhead",
    ]
    text = format_csv(rows, comments)
    if args.out:
        args.out.write_text(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
