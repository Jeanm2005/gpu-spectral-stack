#pragma once

// Per-mode complex matrix products of the FNO spectral convolution (Task 3.6), computed in the
// truncated mode layout itself, with no permutes or copies around them.
//
// Every tensor here is a stack of matrices indexed by a mode p in [0, modes), with p the fastest
// (contiguous) dimension: x is (batch, c_in, modes), w is (c_in, c_out, modes), y and grad_y
// are (batch, c_out, modes). In the FNO layer modes = 2 m1 * m2, and the scale of mode p is
// col_scale[p % m2] (the kept column of that mode), or 1 when col_scale is null.
//
//   mix_forward      y[b,o,p]      = sum_i x[b,i,p] w[i,o,p]
//   mix_grad_input   grad_x[b,i,p] = scale[p] * sum_o grad_y[b,o,p] conj(w[i,o,p])
//   mix_grad_weight  grad_w[i,o,p] = scale[p] * sum_b conj(x[b,i,p]) grad_y[b,o,p]
//
// The scales let the backward pass fold in the transforms' adjoint weights (w_j / N and 1 / N)
// instead of running separate elementwise passes. Accumulation is in float32.

#include "common/types.hpp"

#include <cuda_runtime.h>

namespace spectral {

struct MixShape {
    int batch;
    int c_in;
    int c_out;
    int modes;  // matrices per tensor: 2 m1 * m2
    int cols;   // m2: mode p is in kept column p % cols (for col_scale)
};

void mix_forward(const cf32* x, const cf32* w, cf32* y, MixShape s, cudaStream_t stream);

void mix_grad_input(const cf32* grad_y, const cf32* w, cf32* grad_x, const float* col_scale,
                    MixShape s, cudaStream_t stream);

void mix_grad_weight(const cf32* x, const cf32* grad_y, cf32* grad_w, const float* col_scale,
                     MixShape s, cudaStream_t stream);

}  // namespace spectral
