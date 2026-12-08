"""The spectral convolution's hand-derived backward (Task 3.4): gradcheck in float64 on the CPU
with torch.fft transforms, then our CUDA kernels against PyTorch's autograd on the GPU."""

import pytest
import torch

from spectral.fno.model import FNO2d, relative_l2
from spectral.fno.spectral_conv import (
    column_weights,
    get_backend,
    spectral_conv2d_manual,
    spectral_conv2d_torch,
    torch_irfft2_from_modes,
)

# (n1, n2, m1, m2): a typical band, every row (2 m1 = n1), every column (m2 = n2 / 2 + 1, which
# includes the Nyquist column), both at once, and a non-square grid.
SHAPES = [(16, 16, 3, 4), (8, 16, 4, 3), (16, 8, 2, 5), (8, 8, 4, 5), (16, 32, 5, 9)]


def random_inputs(n1, n2, m1, m2, *, b=2, c_in=3, c_out=2, dtype=torch.float64, device="cpu"):
    g = torch.Generator().manual_seed(n1 * 1000 + n2 * 10 + m1 + m2)
    x = torch.randn(b, c_in, n1, n2, generator=g, dtype=dtype)
    cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64
    w = torch.randn(c_in, c_out, 2 * m1, m2, generator=g, dtype=cdtype)
    return x.to(device).requires_grad_(), w.to(device).requires_grad_()


def test_column_weights():
    x = torch.zeros(1)
    assert column_weights(4, 16, x).tolist() == [1, 2, 2, 2]
    assert column_weights(5, 8, x).tolist() == [1, 2, 2, 2, 1]  # column 4 is Nyquist for n2 = 8


@pytest.mark.parametrize(("n1", "n2", "m1", "m2"), SHAPES)
def test_hand_derived_backward_passes_gradcheck(n1, n2, m1, m2):
    x, w = random_inputs(n1, n2, m1, m2)
    assert torch.autograd.gradcheck(spectral_conv2d_manual, (x, w), eps=1e-6, atol=1e-8)


@pytest.mark.parametrize(("n1", "n2", "m1", "m2"), SHAPES)
def test_hand_derived_backward_matches_autograd(n1, n2, m1, m2):
    x, w = random_inputs(n1, n2, m1, m2)
    g = torch.randn(2, 2, n1, n2, dtype=torch.float64)
    y_ref = spectral_conv2d_torch(x, w)
    ref = torch.autograd.grad(y_ref, (x, w), g)
    y = spectral_conv2d_manual(x, w)
    got = torch.autograd.grad(y, (x, w), g)
    torch.testing.assert_close(y, y_ref, rtol=0, atol=1e-12)
    for a, b in zip(got, ref, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-10)


def test_only_the_requested_gradient_is_computed():
    x, w = random_inputs(16, 16, 3, 4)
    (gw,) = torch.autograd.grad(spectral_conv2d_manual(x.detach(), w).sum(), (w,))
    (gw_ref,) = torch.autograd.grad(spectral_conv2d_torch(x.detach(), w).sum(), (w,))
    torch.testing.assert_close(gw, gw_ref, rtol=0, atol=1e-10)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize(("n1", "n2", "m1", "m2"), [(64, 64, 12, 12), (128, 128, 12, 12)])
def test_reference_inverse_drops_the_anti_hermitian_part(device, n1, n2, m1, m2):
    # Modes whose column 0 is anti-Hermitian (c[-k] = -conj(c[k])) and zero elsewhere invert to
    # exactly zero once the Hermitian part is taken, whichever FFT library runs underneath. On
    # the GPU, cuFFT alone would return a size-dependent answer here.
    g = torch.Generator().manual_seed(1)
    full = torch.zeros(2, n1, n2 // 2 + 1, dtype=torch.complex128)
    full[:, :, 0] = torch.randn(2, n1, generator=g, dtype=torch.complex128)
    full[:, m1 : n1 - m1 + 1, 0] = 0  # only |k| < m1, so every kept row's mirror is kept too
    mirror = (-torch.arange(n1)) % n1
    full[:, :, 0] = 0.5 * (full[:, :, 0] - full[:, mirror, 0].conj())
    modes = torch.cat([full[:, :m1, :m2], full[:, n1 - m1 :, :m2]], dim=-2).to(device)
    y = torch_irfft2_from_modes(modes, (n1, n2))
    assert float(y.abs().max()) < 1e-12


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match="unknown backend"):
        get_backend("cufft")


def to_double(model: torch.nn.Module) -> torch.nn.Module:
    """float64 / complex128 parameters. Module.double() leaves complex parameters alone, and
    Module.to(torch.float64) would drop their imaginary parts."""
    for p in model.parameters():
        p.data = p.data.to(torch.complex128 if p.is_complex() else torch.float64)
    return model


def test_models_with_the_two_torch_backends_agree():
    torch.manual_seed(0)
    a = to_double(FNO2d(3, 1, modes=4, width=8, layers=2, projection=16, backend="torch"))
    b = to_double(FNO2d(3, 1, modes=4, width=8, layers=2, projection=16, backend="torch_manual"))
    b.load_state_dict(a.state_dict())
    frames, nu, target = torch.randn(4, 3, 16, 16), torch.randn(4), torch.randn(4, 1, 16, 16)
    frames, nu, target = frames.double(), nu.double(), target.double()
    for model in (a, b):
        relative_l2(model(frames, nu), target).mean().backward()
    for (name, pa), pb in zip(a.named_parameters(), b.parameters(), strict=True):
        torch.testing.assert_close(pa.grad, pb.grad, rtol=1e-9, atol=1e-12, msg=name)


# --- our kernels, on the GPU -----------------------------------------------------------------


def relative_error(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).detach().norm() / b.detach().norm())


@pytest.mark.gpu
@pytest.mark.parametrize(
    "backend",
    [
        "spectral",
        "spectral:naive",
        "spectral:stockham_r2",
        "spectral:stockham_r4",
        "spectral:stockham_r8",
        "fused",
        "fused:naive",
        "fused:stockham_r8",
    ],
)
@pytest.mark.parametrize(("n1", "n2", "m1", "m2"), [(64, 64, 12, 12), (128, 128, 12, 12), *SHAPES])
def test_our_kernels_match_autograd(backend, n1, n2, m1, m2):
    conv = get_backend(backend)
    x, w = random_inputs(n1, n2, m1, m2, b=4, c_in=8, c_out=8, dtype=torch.float32, device="cuda")
    g = torch.randn(4, 8, n1, n2, device="cuda")
    y_ref = spectral_conv2d_torch(x, w)
    ref = torch.autograd.grad(y_ref, (x, w), g)
    y = conv(x, w)
    got = torch.autograd.grad(y, (x, w), g)
    assert relative_error(y, y_ref) < 1e-5
    for a, b in zip(got, ref, strict=True):
        assert relative_error(a, b) < 1e-5


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["spectral", "fused"])
def test_spectral_backend_rejects_cpu_and_float64_inputs(backend):
    conv = get_backend(backend)
    x, w = random_inputs(16, 16, 3, 4)
    with pytest.raises(ValueError, match="float32 CUDA"):
        conv(x, w)
    with pytest.raises(ValueError, match="float32 CUDA"):
        conv(x.cuda(), w.cuda())


@pytest.mark.gpu
def test_unknown_fft_implementation_is_rejected():
    with pytest.raises(ValueError, match="unknown FFT implementation"):
        get_backend("spectral:radix3")


@pytest.mark.gpu
def test_a_training_step_matches_the_torch_backend():
    torch.manual_seed(0)
    kwargs = dict(modes=12, width=16, layers=4, projection=32)
    a = FNO2d(10, 1, backend="torch", **kwargs).cuda()
    b = FNO2d(10, 1, backend="spectral", **kwargs).cuda()
    b.load_state_dict(a.state_dict())
    frames = torch.randn(8, 10, 64, 64, device="cuda")
    nu, target = torch.randn(8, device="cuda"), torch.randn(8, 1, 64, 64, device="cuda")
    losses = []
    for model in (a, b):
        loss = relative_l2(model(frames, nu), target).mean()
        loss.backward()
        losses.append(float(loss))
    assert abs(losses[0] - losses[1]) < 1e-5 * abs(losses[0])
    for (name, pa), pb in zip(a.named_parameters(), b.parameters(), strict=True):
        assert relative_error(pb.grad, pa.grad) < 1e-4, name
