"""The spectral convolution of an FNO layer, and its backends (Tasks 3.3, 3.4, and 3.6).

    y = irfft2_from_modes( einsum(rfft2_truncated(x), W) )

x: (B, C_in, n1, n2) real; W: (C_in, C_out, 2 m1, m2) complex, in the truncated layout of
spectral.reference.rfft2_truncate; y: (B, C_out, n1, n2) real.

Backends, by name (get_backend):

    torch               torch.fft, with PyTorch's autograd differentiating through it (the
                        reference every other backend is tested against)
    torch_manual        torch.fft, with the hand-derived backward below
    spectral            our CUDA kernels (spectral.rfft2_truncated, spectral.irfft2_from_modes)
                        with the hand-derived backward, on the default FFT implementation
    spectral:<impl>     the same on one named implementation, e.g. spectral:naive
    fused, fused:<impl> the same transforms, with the per-mode products (forward and both
                        gradients) on our mode-mixing kernel instead of torch.einsum (Task 3.6)

The backward (SpectralConv2dFunction). Write T for the truncated forward transform and T+ for its
inverse, N = n1 n2, and w[j] for the weight of column j: 1 for column 0 and for the Nyquist
column n2 / 2, 2 for every other column (each of those stands for itself and its mirror image).
With PyTorch's convention for complex gradients (g = dL/dRe + i dL/dIm), the adjoints are

    T+ (complex -> real):   g_modes = (w / N) * T(g_y)
    T  (real -> complex):   g_x     = N * T+(g_modes / w)

so the backward pass is the same two transforms as the forward pass, in the other order. The
mode mixing Y = sum_i X_i W_io is complex-linear in each factor, so g_X = sum_o g_Y conj(W) and
g_W = sum_b conj(X) g_Y. Only the truncated modes X (2 m1 x m2 per channel) are saved for the
backward pass, not the full input.

The weights assume that the inverse keeps only the Hermitian part of columns 0 and n2 / 2, as our
kernels and NumPy do. The torch backends enforce that explicitly (hermitian_columns), because
cuFFT does not define what it does with a non-Hermitian column.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

DEFAULT_IMPL = "stockham_r4"

SpectralConv = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


# --- the reference: torch.fft with autograd -------------------------------------------------


def torch_rfft2_truncated(x: torch.Tensor, m1: int, m2: int) -> torch.Tensor:
    n1 = x.shape[-2]
    x_ft = torch.fft.rfft2(x)
    return torch.cat([x_ft[..., :m1, :m2], x_ft[..., n1 - m1 :, :m2]], dim=-2)


def torch_irfft2_from_modes(modes: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    n1, n2 = shape
    m1, m2 = modes.shape[-2] // 2, modes.shape[-1]
    full = modes.new_zeros(*modes.shape[:-2], n1, n2 // 2 + 1)
    full[..., :m1, :m2] = modes[..., :m1, :]
    full[..., n1 - m1 :, :m2] = modes[..., m1:, :]
    return torch.fft.irfft2(hermitian_columns(full, n2), s=(n1, n2))


def hermitian_columns(full: torch.Tensor, n2: int) -> torch.Tensor:
    """Replaces column 0 and the Nyquist column n2 / 2 of a half spectrum (..., n1, n2 // 2 + 1)
    by their Hermitian parts, (c[k] + conj(c[-k])) / 2.

    A real signal's spectrum has c[-k] = conj(c[k]) in those two columns, but mixed modes do not.
    What irfft2 does with the rest is up to the FFT library: pocketfft (PyTorch on the CPU),
    NumPy, and our kernels keep the Hermitian part, while cuFFT (PyTorch on the GPU) leaves it
    undefined, and its answer changes with the transform size. Taking the Hermitian part first
    gives every library the same input, and the same output.
    """
    n1 = full.shape[-2]
    mirror = (-torch.arange(n1, device=full.device)) % n1
    out = full.clone()
    for j in {0, n2 // 2}:
        column = full[..., :, j]
        out[..., :, j] = 0.5 * (column + column[..., mirror].conj())
    return out


def spectral_conv2d_torch(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """The reference spectral convolution: torch.fft, differentiated by autograd."""
    n1, n2 = x.shape[-2:]
    m1, m2 = weight.shape[-2] // 2, weight.shape[-1]
    modes = torch_rfft2_truncated(x, m1, m2)
    mixed = torch.einsum("bixy,ioxy->boxy", modes, weight)
    return torch_irfft2_from_modes(mixed, (n1, n2))


# --- the hand-derived backward --------------------------------------------------------------


@dataclass(frozen=True)
class Transforms:
    """The truncated forward transform and its inverse, as SpectralConv2dFunction uses them."""

    forward: Callable[[torch.Tensor, int, int], torch.Tensor]  # (..., n1, n2) -> (..., 2m1, m2)
    inverse: Callable[[torch.Tensor, tuple[int, int]], torch.Tensor]  # the reverse
    name: str


TORCH_TRANSFORMS = Transforms(torch_rfft2_truncated, torch_irfft2_from_modes, "torch")


def column_weights(m2: int, n2: int, like: torch.Tensor) -> torch.Tensor:
    """w[j] for the kept columns 0 .. m2-1: 1 for column 0 and the Nyquist column n2 / 2,
    2 for the rest. Real, on like's device, in like's real precision."""
    w = torch.full((m2,), 2.0, dtype=like.real.dtype, device=like.device)
    w[0] = 1.0
    if n2 % 2 == 0 and n2 // 2 < m2:
        w[n2 // 2] = 1.0
    return w


@dataclass(frozen=True)
class Mixing:
    """The per-mode complex products of the layer and of its backward pass (Task 3.6).

    forward(modes, weight)                  sum_i modes[b, i] weight[i, o]
    grad_input(grad, weight)                sum_o grad[b, o] conj(weight[i, o])
    grad_weight(modes, grad, col_scale)     col_scale * sum_b conj(modes[b, i]) grad[b, o]

    col_scale is a float vector over the kept columns (m2,).
    """

    forward: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    grad_input: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    grad_weight: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
    name: str


EINSUM_MIXING = Mixing(
    lambda modes, weight: torch.einsum("bixy,ioxy->boxy", modes, weight),
    lambda grad, weight: torch.einsum("boxy,ioxy->bixy", grad, weight.conj()),
    lambda modes, grad, col_scale: torch.einsum("bixy,boxy->ioxy", modes.conj(), grad) * col_scale,
    "einsum",
)


class SpectralConv2dFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, transforms: Transforms, mixing: Mixing):
        n1, n2 = x.shape[-2:]
        m1, m2 = weight.shape[-2] // 2, weight.shape[-1]
        modes = transforms.forward(x, m1, m2)
        mixed = mixing.forward(modes, weight)
        ctx.save_for_backward(modes, weight)
        ctx.transforms, ctx.mixing, ctx.shape = transforms, mixing, (n1, n2)
        return transforms.inverse(mixed.contiguous(), (n1, n2))

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        modes, weight = ctx.saved_tensors
        transforms, mixing, (n1, n2) = ctx.transforms, ctx.mixing, ctx.shape
        m1, m2 = weight.shape[-2] // 2, weight.shape[-1]

        # The adjoint of the inverse transform is g_mixed = (w / N) * T(g_y). The scale goes into
        # the weight gradient's product; in the input gradient it cancels against the adjoint of
        # the forward transform, g_x = N * T+(g_modes / w), leaving g_x = T+(T(g_y) conj(W)).
        grad_t = transforms.forward(grad_y.contiguous(), m1, m2)

        grad_x = grad_weight = None
        if ctx.needs_input_grad[1]:
            col_scale = column_weights(m2, n2, modes) / (n1 * n2)
            grad_weight = mixing.grad_weight(modes, grad_t, col_scale)
        if ctx.needs_input_grad[0]:
            grad_x = transforms.inverse(mixing.grad_input(grad_t, weight).contiguous(), (n1, n2))
        return grad_x, grad_weight, None, None


def spectral_conv2d_manual(
    x: torch.Tensor,
    weight: torch.Tensor,
    transforms: Transforms = TORCH_TRANSFORMS,
    mixing: Mixing = EINSUM_MIXING,
) -> torch.Tensor:
    return SpectralConv2dFunction.apply(x, weight, transforms, mixing)


# --- our CUDA kernels -----------------------------------------------------------------------


def spectral_transforms(impl: str = DEFAULT_IMPL) -> Transforms:
    """The truncated transforms on our kernels (Phase 1, Task 1.7). The Stockham implementations
    compute only the kept modes inside the kernel; the others gather them from a full transform.
    They take float32 / complex64 tensors on a CUDA device."""
    from .. import ops  # the compiled extension: loaded only when this backend is used

    if impl not in ops.FFT_IMPLS:
        raise ValueError(f"unknown FFT implementation {impl!r}; available: {ops.FFT_IMPLS}")

    def forward(x: torch.Tensor, m1: int, m2: int) -> torch.Tensor:
        _check_cuda_float32(x)
        return ops.rfft2_truncated(x.contiguous(), m1, m2, impl=impl)

    def inverse(modes: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
        return ops.irfft2_from_modes(modes.contiguous(), shape, impl=impl)

    return Transforms(forward, inverse, impl)


def fused_mixing() -> Mixing:
    """The products on our kernel (csrc/ops/mode_mix.cu), straight in the truncated layout:
    no permutes or copies around them, and the weight gradient's scale applied in the kernel."""
    from .. import ops

    return Mixing(
        ops.mode_mix,
        ops.mode_mix_grad_input,
        lambda modes, grad, col_scale: ops.mode_mix_grad_weight(
            modes, grad, col_scale.float().contiguous()
        ),
        "fused",
    )


def _check_cuda_float32(x: torch.Tensor) -> None:
    if not x.is_cuda or x.dtype != torch.float32:
        raise ValueError(
            f"the spectral backends take float32 CUDA tensors, got {x.dtype} on {x.device}; "
            "use the torch backend elsewhere"
        )


# --- backends by name -----------------------------------------------------------------------


def get_backend(name: str) -> SpectralConv:
    """The spectral convolution for a backend name (see the module docstring)."""
    if name == "torch":
        return spectral_conv2d_torch
    if name == "torch_manual":
        return spectral_conv2d_manual
    kind, _, impl = name.partition(":")
    if kind in ("spectral", "fused"):
        transforms = spectral_transforms(impl or DEFAULT_IMPL)
        mixing = fused_mixing() if kind == "fused" else EINSUM_MIXING
        return lambda x, weight: spectral_conv2d_manual(x, weight, transforms, mixing)
    raise ValueError(
        f"unknown backend {name!r}; available: torch, torch_manual, spectral, spectral:<impl>, "
        "fused, fused:<impl>"
    )
