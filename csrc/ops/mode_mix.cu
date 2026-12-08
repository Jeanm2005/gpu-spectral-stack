#include "ops/mode_mix.hpp"

#include "common/check.hpp"

#include <algorithm>
#include <stdexcept>

namespace spectral {
namespace {

// One kernel for all three products: for every mode p,
//
//   c[r, col] = scale[p] * sum_k op(a[r, k]) op(b[k, col])
//
// where op conjugates when asked and each operand is addressed by two strides, with the mode
// index p as the unit-stride dimension. Threads along x take consecutive modes, so every load
// and store is coalesced across a warp; each thread then computes a TR x TC tile of one mode's
// output matrix, reusing each loaded a element TC times and each b element TR times. The
// operands of the FNO layer are a few MB, so the repeated reads of a tile row hit L2.
template <int TR, int TC, bool ConjA, bool ConjB>
__global__ void __launch_bounds__(256)
    contract_kernel(const cf32* __restrict__ a, long long a_r, long long a_k,
                    const cf32* __restrict__ b, long long b_k, long long b_c,
                    cf32* __restrict__ c, long long c_r, long long c_c, int rows, int cols_out,
                    int depth, int modes, int kept_cols, const float* __restrict__ col_scale)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= modes) {
        return;
    }
    const int tiles_c = (cols_out + TC - 1) / TC;
    const int tiles = ((rows + TR - 1) / TR) * tiles_c;
    const float scale = col_scale != nullptr ? col_scale[p % kept_cols] : 1.0f;

    for (int tile = blockIdx.y * blockDim.y + threadIdx.y; tile < tiles;
         tile += gridDim.y * blockDim.y) {
        const int r0 = (tile / tiles_c) * TR;
        const int c0 = (tile % tiles_c) * TC;

        float acc_re[TR][TC] = {};
        float acc_im[TR][TC] = {};
        for (int k = 0; k < depth; ++k) {
            cf32 av[TR];
            cf32 bv[TC];
#pragma unroll
            for (int t = 0; t < TR; ++t) {
                const int r = r0 + t;
                av[t] = r < rows ? a[r * a_r + k * a_k + p] : cf32{0.0f, 0.0f};
                if (ConjA) {
                    av[t].im = -av[t].im;
                }
            }
#pragma unroll
            for (int t = 0; t < TC; ++t) {
                const int col = c0 + t;
                bv[t] = col < cols_out ? b[k * b_k + col * b_c + p] : cf32{0.0f, 0.0f};
                if (ConjB) {
                    bv[t].im = -bv[t].im;
                }
            }
#pragma unroll
            for (int i = 0; i < TR; ++i) {
#pragma unroll
                for (int j = 0; j < TC; ++j) {
                    acc_re[i][j] = fmaf(av[i].re, bv[j].re, acc_re[i][j]);
                    acc_re[i][j] = fmaf(-av[i].im, bv[j].im, acc_re[i][j]);
                    acc_im[i][j] = fmaf(av[i].re, bv[j].im, acc_im[i][j]);
                    acc_im[i][j] = fmaf(av[i].im, bv[j].re, acc_im[i][j]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < TR; ++i) {
#pragma unroll
            for (int j = 0; j < TC; ++j) {
                const int r = r0 + i;
                const int col = c0 + j;
                if (r < rows && col < cols_out) {
                    c[r * c_r + col * c_c + p] = cf32{scale * acc_re[i][j], scale * acc_im[i][j]};
                }
            }
        }
    }
}

constexpr int kTile = 4;
constexpr int kModesPerBlock = 32;  // blockDim.x: one warp of consecutive modes
constexpr int kTilesPerBlock = 8;   // blockDim.y

void check_shape(const MixShape& s)
{
    if (s.batch <= 0 || s.c_in <= 0 || s.c_out <= 0 || s.modes <= 0 || s.cols <= 0 ||
        s.modes % s.cols != 0) {
        throw std::invalid_argument("mode mixing: every size must be positive and modes a "
                                    "multiple of cols");
    }
}

template <bool ConjA, bool ConjB>
void launch(const cf32* a, long long a_r, long long a_k, const cf32* b, long long b_k,
            long long b_c, cf32* c, long long c_r, long long c_c, int rows, int cols_out,
            int depth, const MixShape& s, const float* col_scale, cudaStream_t stream)
{
    const int tiles = ((rows + kTile - 1) / kTile) * ((cols_out + kTile - 1) / kTile);
    const dim3 block(kModesPerBlock, kTilesPerBlock);
    const dim3 grid((s.modes + kModesPerBlock - 1) / kModesPerBlock,
                    std::min((tiles + kTilesPerBlock - 1) / kTilesPerBlock, 65535));
    contract_kernel<kTile, kTile, ConjA, ConjB><<<grid, block, 0, stream>>>(
        a, a_r, a_k, b, b_k, b_c, c, c_r, c_c, rows, cols_out, depth, s.modes, s.cols, col_scale);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void mix_forward(const cf32* x, const cf32* w, cf32* y, MixShape s, cudaStream_t stream)
{
    check_shape(s);
    const long long P = s.modes;
    // rows b, columns o, depth i: a = x[b, i], b = w[i, o], c = y[b, o].
    launch<false, false>(x, s.c_in * P, P, w, s.c_out * P, P, y, s.c_out * P, P, s.batch,
                         s.c_out, s.c_in, s, nullptr, stream);
}

void mix_grad_input(const cf32* grad_y, const cf32* w, cf32* grad_x, const float* col_scale,
                    MixShape s, cudaStream_t stream)
{
    check_shape(s);
    const long long P = s.modes;
    // rows b, columns i, depth o: a = grad_y[b, o], b = conj(w[i, o]), c = grad_x[b, i].
    launch<false, true>(grad_y, s.c_out * P, P, w, P, s.c_out * P, grad_x, s.c_in * P, P,
                        s.batch, s.c_in, s.c_out, s, col_scale, stream);
}

void mix_grad_weight(const cf32* x, const cf32* grad_y, cf32* grad_w, const float* col_scale,
                     MixShape s, cudaStream_t stream)
{
    check_shape(s);
    const long long P = s.modes;
    // rows i, columns o, depth b: a = conj(x[b, i]), b = grad_y[b, o], c = grad_w[i, o].
    launch<true, false>(x, P, s.c_in * P, grad_y, s.c_out * P, P, grad_w, s.c_out * P, P,
                        s.c_in, s.c_out, s.batch, s, col_scale, stream);
}

}  // namespace spectral
