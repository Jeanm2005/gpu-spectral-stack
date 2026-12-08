"""The per-mode complex products of the spectral convolution (Task 3.6, csrc/ops/mode_mix.cu)
against torch.einsum, on shapes that fill the kernel's 4 x 4 output tiles and shapes that don't."""

import pytest
import torch

pytestmark = pytest.mark.gpu

# (batch, c_in, c_out, 2 m1, m2): the baseline layer, then ragged tiles, one of everything, and
# more channels than the grid's y dimension covers in one pass.
SHAPES = [
    (32, 32, 32, 24, 12),
    (3, 5, 7, 6, 5),
    (1, 1, 1, 2, 1),
    (5, 9, 2, 10, 3),
    (2, 64, 48, 4, 2),
]


def inputs(b, ci, co, m, k):
    g = torch.Generator().manual_seed(b * 1000 + ci * 100 + co * 10 + m + k)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.complex64, generator=g).cuda()

    scale = torch.rand(k, generator=g).cuda()
    return rand(b, ci, m, k), rand(ci, co, m, k), rand(b, co, m, k), scale


def close(a, b):
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5 * float(b.abs().max()))


@pytest.mark.parametrize("shape", SHAPES)
def test_products_match_einsum(shape):
    from spectral import mode_mix, mode_mix_grad_input, mode_mix_grad_weight

    x, w, gy, scale = inputs(*shape)
    close(mode_mix(x, w), torch.einsum("bixy,ioxy->boxy", x, w))
    close(mode_mix_grad_input(gy, w), torch.einsum("boxy,ioxy->bixy", gy, w.conj()))
    close(mode_mix_grad_input(gy, w, scale), torch.einsum("boxy,ioxy->bixy", gy, w.conj()) * scale)
    close(mode_mix_grad_weight(x, gy), torch.einsum("bixy,boxy->ioxy", x.conj(), gy))
    close(mode_mix_grad_weight(x, gy, scale), torch.einsum("bixy,boxy->ioxy", x.conj(), gy) * scale)


def test_non_contiguous_inputs_are_handled():
    from spectral import mode_mix

    x, w, _, _ = inputs(4, 6, 6, 8, 4)
    xt = x.transpose(0, 1).contiguous().transpose(0, 1)  # same values, other strides
    close(mode_mix(xt, w), torch.einsum("bixy,ioxy->boxy", x, w))


def test_bad_arguments_are_rejected():
    from spectral import mode_mix, mode_mix_grad_input, mode_mix_grad_weight

    x, w, gy, scale = inputs(2, 3, 4, 6, 5)
    with pytest.raises(RuntimeError, match="channels"):
        mode_mix(x, w[:2])
    with pytest.raises(RuntimeError, match="mode dimensions"):
        mode_mix(x, w[..., :4])
    with pytest.raises(RuntimeError, match="complex64"):
        mode_mix(x.to(torch.complex128), w)
    with pytest.raises(RuntimeError, match="col_scale"):
        mode_mix_grad_input(gy, w, scale[:4])
    with pytest.raises(RuntimeError, match="col_scale"):
        mode_mix_grad_weight(x, gy, scale.double())
    with pytest.raises(RuntimeError, match="CPU"):
        mode_mix(x.cpu(), w.cpu())
