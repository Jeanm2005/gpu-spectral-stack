# From radio to a learned operator, on FFTs written from scratch

This is the story of the project: what was built, what got faster, and what did not, with the
numbers behind each claim. The figures come from the CSVs in [results/](results/README.md) and
the Nsight Compute reports in [profiles/](profiles/), measured on an RTX 5080 Laptop GPU with
CUDA 13.4 and the core clock locked at 1200 MHz.

The thread through it is one operation, the FFT. It started in radio signal processing, became
the engine of a fluid solver, and ended inside a neural network layer. From the solver on,
every stage runs on FFT kernels written from scratch in this repository.

## 1. Radio: where the FFT came from

[gpu-rf-pipeline](https://github.com/Jeanm2005/gpu-rf-pipeline) processes recorded radio data on
the GPU: spectra, FIR filtering, cross-correlation, a channelizer, direction finding. There, the
FFT was cuFFT, and it mattered: computed as FFTs with a conjugate multiply in between,
cross-correlation ran about 900x faster than the time-domain kernel.

That raised the question this project started from: how close to cuFFT can a hand-written FFT
get, and is there anything cuFFT cannot do that a real workload needs? This repository's
`spectral.rf` closes the loop: the framed spectrum and overlap-save FIR filtering run on either
cuFFT or the kernels below.

## 2. FFT kernels: matching cuFFT in 1D

Five implementations stay selectable by name, so each optimization is measured against the one
before it (`spectral.FFT_IMPLS`):

| Name | What changed | Speed vs cuFFT, 1D complex |
|---|---|---:|
| `naive` | bit reversal, then one launch per radix-2 stage | 7-50 % |
| `stockham_r2` | all stages in shared memory, one launch | 81-104 % |
| `stockham_r4` | radix 4: half the stages | 97-103 % |
| `stockham_r8` | radix 8 with a mixed-radix last stage | 93-103 % |
| `stockham_r8_table` | twiddles from a table instead of `sincospif` | 78-103 % |

The jump is from `naive` to Stockham. The naive kernel reads and writes all of its data once per
stage plus a bit-reversal gather: 3.2 GB for 2^24 points. Stockham moves 247 MB, the same as a
plain copy, and from radix 4 on it runs within 13 % of that copy (Nsight Compute,
[PROFILING.md](PROFILING.md)). At that point the FFT is memory-bound. cuFFT is bound by the
same limit, which is why the two are level.

**What did not speed up: the twiddle table.** Replacing `sincospif` with a table lookup should
save instructions. Against `stockham_r8` it was 6 % slower at 4096 points and about 28 % slower
at 1024 and 2048. The profile says why: stage s reads table entries at a stride that differs per
thread, so a warp's loads spread over 14.6 sectors per request instead of 8. The instructions it
saved were never the bottleneck; the SM was at 49 % with them.

Real transforms (`rfft`, `irfft`) use the n/2-point complex trick with the combine step fused
into the kernels' loads and stores. They run at 92-104 % of cuFFT's speed in the benchmark.

## 3. Where cuFFT stays ahead: 2D

In 2D the picture changes. Our real-to-complex 2D transform runs at 93-103 % of cuFFT's speed
up to 128 x 128, then falls to 64-71 % at 1024 and above.

**Why: the column pass.** The row pass is a batch of 1D transforms on contiguous rows, as fast
as cuFFT's. The column pass reads strided data. At 1024 points per column a block holds two
columns, so a warp reads 16-byte runs from 16 different rows: 20 sectors per request instead of
8. It moves the same bytes as the row pass and takes twice as long: 495 µs against 243 µs, where
cuFFT's column pass takes 316 µs. Transposing first makes every kernel coalesced but costs two
extra full passes, and it only wins from 2048 points per side.

cuFFT avoids this by loading many columns per warp and transposing through shared memory as it
goes. The equivalent change for us, more columns per block in `StridedIo`, is first on the list
of next steps in [PROFILING.md](PROFILING.md). It was not done. The FNO never needs a full 2D
transform, so the time went to the transform it does need.

**Also not done:** every Stockham kernel shows about 4.5 M shared-memory bank conflicts on its
stores per launch. They cost nothing visible while the kernels wait on DRAM, so they were left
alone.

## 4. The transform cuFFT cannot do: pruned

An FNO layer keeps only the lowest m1 x m2 Fourier modes and throws the rest away. A
pseudo-spectral solver with the 2/3 dealiasing rule does the same. cuFFT can only compute the full
transform, after which you gather the modes you want.

Our pruned transforms (`rfft2_truncated`, `irfft2_from_modes`) compute only what is kept. The
row pass writes only m2 outputs per row; the column pass runs over only those m2 columns. At
256 x 256 keeping 32 x 32 modes, the transform moves 90 MB instead of about 220 MB and runs
2.1x faster than cuFFT's full transform plus a gather.

This is the one place the project beats cuFFT by a wide margin. It does so not with a better FFT
but with less work.

## 5. Physics: a solver that generates the training data

`spectral.flow` simulates 2D turbulence: incompressible Navier-Stokes in vorticity form with
Kolmogorov forcing, stepped pseudo-spectrally ([DATA.md](DATA.md)). A float64 NumPy reference
solver checks the GPU solver, and both are checked against exact solutions (Taylor-Green,
laminar Kolmogorov flow) and the energy and enstrophy budgets.

With the 2/3 rule, the solver is exactly the pruned workload. Simulating a batch of 256
trajectories at 128²:

| FFT | Layout | Trajectory-steps/s | vs cuFFT, full |
|---|---|---:|---:|
| cuFFT | full | 50,600 | 1.00x |
| cuFFT | pruned (full transform + gather) | 58,000 | 1.15x |
| `stockham_r8` | full | 62,000 | 1.23x |
| `stockham_r8` | pruned | 108,700 | **2.15x** |

The 1024-trajectory dataset takes 31 s of simulation. It is stored as sharded Zarr with a
checked metadata schema, validated (non-finite values, instability, under-resolution), and
versioned with DVC.

A data pipeline that a training loop cannot consume fast enough is wasted. The streaming loader
was profiled before any model existed: reading in the main process leaves the GPU idle 90 % of
the time, and four worker processes with pinned memory and a CUDA prefetcher bring that down
to 4.5 % once the GPU has 10 ms or more of work per batch. A training step of the FNO takes
33-68 ms per batch, so the loader is never what it waits on.

## 6. The learned operator

The FNO takes 10 frames of vorticity and predicts the next. Its spectral convolution transforms
to Fourier space, mixes the channels of each kept mode with a learned complex matrix, and
transforms back.

**The gradient, by hand.** The layer is a custom `torch.autograd.Function` on our kernels, so
its backward pass had to be derived ([SPECTRAL_CONV.md](SPECTRAL_CONV.md)). Write T for the
truncated forward transform, T+ for the real-linear map back, X = T(x) for the kept input modes,
N for the number of grid points, and w for the column weights of the real transform (1 for
column 0 and the Nyquist column, 2 for the others, which stand for a conjugate pair):

```
g_W = (w / N) sum_b conj(X) T(g_y)
g_x = T+( sum_o T(g_y) conj(W) )
```

The backward pass is the forward pass's operations in the other order: one truncated transform,
two per-mode products, one inverse. The scale factors cancel exactly in the input gradient. Only
the truncated modes are saved for the backward pass, not the input. It is checked with
`gradcheck` in float64 and against PyTorch's own autograd through `torch.fft` on the GPU.

**Training results.** Six 50-epoch runs on the same data and seed
([fno_runs.csv](results/fno_runs.csv)):

| Backend | Precision | Best test rel. L2 | Samples/s | Speedup | Peak MB |
|---|---|---:|---:|---:|---:|
| torch (`torch.fft` + einsum) | fp32 | 0.0616 | 473 | 1.00x | 1498 |
| torch | bf16 | 0.0617 | 509 | 1.07x | 1260 |
| spectral (our pruned FFTs + einsum) | fp32 | 0.0616 | 813 | 1.72x | 1499 |
| spectral | bf16 | 0.0617 | 923 | 1.95x | 1004 |
| fused (our FFTs + a mixing kernel) | fp32 | 0.0616 | 854 | 1.80x | 1435 |
| fused | bf16 | 0.0618 | 973 | 2.05x | 939 |

All six reach the same accuracy, so the custom backward pass is correct in practice as well as
in the tests. The pruned transforms are worth 1.72x on end-to-end training. bf16 adds 14 % on
our backends and cuts their peak memory by a third, at no cost in accuracy.

## 7. What did not speed up, and why

**The fused mode-mixing kernel.** The obvious next step after the FFTs was the per-mode product
in between. With `torch.einsum`, each product permutes into a batched-GEMM layout, multiplies,
and permutes back, and the backward pass adds separate scaling passes. A CUDA kernel computes
all three products (forward, weight gradient, input gradient) in the native layout, with
conjugation and scaling in registers.

It works where it applies: the forward product is 34 % faster, the weight gradient 47 %, the
whole spectral convolution 16 %. The training step gained 3.3 %, and end-to-end training 5 %.

Two reasons:
- **cuBLAS multiplies faster than the kernel does.** Over a step's twelve products, cuBLAS spends
  0.40 ms multiplying against the kernel's 0.62 ms. The gain came only from skipping the
  permutes and the extra passes around the multiply (1.13 ms down to 0.77 ms).
- **The mixing was never the step's time.** In the fused profile, the 1x1 convolutions take 48 %
  of the GPU time, elementwise adds 17 %, GELU 15 %, our FFTs 12 %, and the mode mixing under
  2 %.

The same profile rules out the planned Tensor Core version of the mixing (Task 3.7): a faster
kernel for 2 % of the step cannot move the step. It was not built.

**bf16 on the torch backend.** bf16 sped up training 14 % on our backends but only 8 % on the
torch one. In absolute terms the saving is the same everywhere: 4.6-4.8 ms per batch of 32 on
all three backends. The spectral convolution runs in fp32 on every backend, so bf16 only speeds
up the layers around it, and those are identical. The torch step is longer, so the same saving
is a smaller share of it.

**The 2D FFT itself.** As section 3 showed, a full 2D transform still runs at 64-71 % of
cuFFT's speed at large sizes. The project won by not needing one.

**An unexplained shift.** When the FNO benchmark was re-run for the fused kernel, every row came
out about 25 % slower than at the Task 3.5 commit, including rows whose code had not changed. Clocks and temperatures read normal. The comparisons above are all from the same
session, so they hold relative to each other, but the cause is not known.

## 8. What the time would go to next

Ranked by where the profiles say the time is:

1. **The 1x1 convolutions and elementwise work** (about 80 % of a training step). Fusing the
   pointwise layer with its bias, residual add, and GELU is the largest lever left, and it has
   nothing to do with FFTs.
2. **Column coalescing in the 2D FFT**, to close the gap to cuFFT on full transforms.
3. **Shared-memory bank conflicts** in the Stockham stores, which will matter once a kernel
   stops being memory-bound.

The lesson that runs through all three phases: the profile decides. The FFT rewrite paid off
where it removed work cuFFT is forced to do. The fused kernel paid off only as far as the share
of the step it touched, under 2 %. That profile was taken after the kernel was written; taken
first, it would have pointed at the 1x1 convolutions instead.
