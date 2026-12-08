# The spectral convolution and its gradient

What `SpectralConv2dFunction` (python/spectral/fno/spectral_conv.py) computes, why its backward
pass is the same two transforms as its forward pass, and what the fused mode-mixing kernel
(csrc/ops/mode_mix.cu) changes. Tasks 3.4 and 3.6.

## Forward

For a real input `x` of shape `(B, C_in, n1, n2)` and complex weights `W` of shape
`(C_in, C_out, 2 m1, m2)`:

```
X = T(x)                          truncated rfft2: (B, C_in, 2 m1, m2)
Y[b,o] = sum_i X[b,i] W[i,o]      per kept mode: a C_in x C_out complex matrix product
y = T+(Y)                         inverse from the kept modes, every other mode zero
```

Write `N = n1 n2`, `θ = 2π (k j1 / n1 + l j2 / n2)` for mode `(k, l)` and grid point
`(j1, j2)`. The kept rows are `k = 0 .. m1-1` and `n1-m1 .. n1-1` (non-negative and negative
frequencies), the kept columns `l = 0 .. m2-1`.

```
T(x)[k,l]  = sum_j x[j] exp(-iθ)
T+(Y)[j]   = (1/N) sum_{k,l} w_l Re( Y[k,l] exp(iθ) )
```

`T+` is `irfft2` written out. Only half the spectrum is stored: each column `l` between `0`
and `n2/2` stands for itself and its mirror `-l`, which is why it counts twice (`w_l = 2`).
Column 0 and the Nyquist column `n2/2` have no separate mirror (`w_l = 1`). In those two
columns only the Hermitian part of `Y` contributes, so their anti-Hermitian part is dropped.
Our kernels, NumPy, and pocketfft all do this. cuFFT leaves those columns undefined, so the
torch backends take the Hermitian part explicitly (`hermitian_columns`).

## Backward

PyTorch's convention for a real loss `L` of complex `z` is `g_z = ∂L/∂Re z + i ∂L/∂Im z`,
so `dL = Re( Σ conj(g_z) dz )`.

**The inverse transform.** `y[j]` is real-linear in `Y[k,l]`, with
`∂y[j]/∂Re Y = (w_l/N) cos θ` and `∂y[j]/∂Im Y = -(w_l/N) sin θ`. Then

```
g_Y[k,l] = (w_l / N) sum_j g_y[j] (cos θ - i sin θ) = (w_l / N) T(g_y)[k,l]
```

**The forward transform.** `dX[k,l]/dx[j] = exp(-iθ)`, so

```
g_x[j] = sum_{k,l} Re( conj(g_X[k,l]) exp(-iθ) ) = sum_{k,l} Re( g_X[k,l] exp(iθ) )
       = N T+(g_X / w)[j]
```

**The mode mixing.** `Y = X W` is holomorphic in each factor, so the gradients are the
conjugate-transpose products:

```
g_X[b,i] = sum_o g_Y[b,o] conj(W[i,o])
g_W[i,o] = sum_b conj(X[b,i]) g_Y[b,o]
```

**Together.** Substituting `g_Y = (w/N) T(g_y)`:

```
g_W = (w / N) sum_b conj(X) T(g_y)
g_x = N T+( (w/N) sum_o T(g_y) conj(W) / w ) = T+( sum_o T(g_y) conj(W) )
```

So the backward pass needs one truncated forward transform of `g_y`, two per-mode products, and
one inverse transform. These are the forward pass's operations in the other order. In the input
gradient the scale factors cancel exactly. In the weight gradient only a per-column scale
`w_l / N` remains. Only the truncated modes `X` (`2 m1 m2` values per channel) are saved for the
backward pass, not the input `x`.

One property of the layout: row `n1 - m1` (frequency `-m1`) is kept but its partner `+m1` is
not. In column 0, a real field cannot hold that mode alone, so `T+` keeps half of it (the
Hermitian part pairs it with a zero). The derivation above holds as written, because `T+` is
still the same real-linear map. The tests confirm this.

## How it is checked

- `gradcheck` in float64 on the CPU with the torch.fft transforms, on shapes that keep every row,
  every column (Nyquist included), and non-square grids (tests/test_fno_spectral_conv.py).
- On the GPU, each of our FFT implementations and the fused mixing are compared with PyTorch's
  own autograd through torch.fft (relative error below 1e-5 in float32).
- The three mixing products against `torch.einsum`, including shapes that leave the kernel's
  tiles partly empty (tests/test_mode_mix.py).

## The fused mode mixing (Task 3.6)

With `torch.einsum` each product permutes its operands into a batched-GEMM layout, multiplies
over 288 matrices of size 32 x 32 (the baseline layer: 2 m1 m2 = 24 x 12 modes, width 32), and
permutes back. The backward pass then multiplies `w/N` and divides by `w` in separate elementwise
passes. The kernel computes all three products in the `(…, 2 m1, m2)` layout itself:
- Consecutive threads take consecutive modes, the unit-stride dimension, so every load is
  coalesced.
- Each thread accumulates a 4 x 4 tile of one mode's output matrix.
- Conjugation and the per-column scale are applied in registers.
- In the input gradient, the scale cancels and is not applied at all.

Select it with `model.backend=fused` (or `fused:<impl>`). It uses the same FFTs as `spectral`
and only replaces the mixing.

**What it gained.** It gained little: it makes the spectral convolution faster and the
training step barely so. These numbers were measured with the clock locked at 1200 MHz, on the
baseline shape (batch 32, width 32, 128 x 128 grid, 12 modes), from docs/results/bench_fno.csv
and docs/results/profile_fno_*.csv.

| | `spectral:stockham_r4` (einsum) | `fused:stockham_r4` | change |
|---|---:|---:|---:|
| one product, forward (µs) | 73 | 48 | -34 % |
| one product, weight gradient (µs) | 86 | 46 | -47 % |
| spectral convolution, forward (ms) | 0.600 | 0.546 | -9 % |
| spectral convolution, forward + backward (ms) | 2.048 | 1.720 | -16 % |
| training step, fp32 (ms) | 36.49 | 35.30 | -3.3 % |
| training step, bf16 (ms) | 31.75 | 30.63 | -3.5 % |

The products themselves are not where the time went. In the operator profile, cuBLAS's batched
GEMM inside `einsum` spends less time multiplying than this kernel does: 0.40 against 0.62 ms per
training step over the twelve products. The gain comes from what `einsum` does around the
multiply: it permutes into and out of the GEMM layout, and the backward pass adds separate
scaling passes. Together, mixing and copies fall from 1.13 to 0.77 ms per step.

The training step is dominated by everything else. In the fused profile:
- the 1x1 convolutions take 48 % of the GPU time
- elementwise adds 17 %
- GELU 15 %
- our FFTs 12 %
- the mode mixing under 2 %

Fusing the mixing could never move the step much. A faster kernel, such as one on Tensor Cores
(the optional Task 3.7), would not change that either. The next step's time is in the 1x1
convolutions and the elementwise work around them.
