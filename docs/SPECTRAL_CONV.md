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

**What it gained.** It gained little.
- Per product, the kernel takes about half of `einsum`'s time: roughly 23 µs against 40–57 µs
  on the baseline shape. For the products, permutes, and scaling passes together, one layer's
  forward and backward pass save about 60 µs.
- Next to the transforms that is small, and the whole spectral convolution changes by a few
  percent.
- In a full training step (four layers, the 1x1 convolutions, GELU, AdamW) the change is about
  1 %.

The mixing is a few MB of memory traffic and well under a GFLOP. Before fusion it was already a
minor share of the step, so fusing it cannot move the total much. These first numbers come from
an unlocked clock on battery, so they are a rough comparison. The locked-clock rows
(`fused:stockham_r4` in docs/results/bench_fno.csv and the operator profile from
tools/profile_fno.py) are the measurements to quote.
