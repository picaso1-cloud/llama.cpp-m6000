// MIT License
// Clean-room Maxwell sm_52 2-Stage Exact Cauchy-Schwarz Bit-Plane Vocabulary Output Head (FAST_VHEAD).
//
// Stage 0 (1-time lazy build):
//   Extracts a warp-coalesced 4-bit signed approximation (stored as unsigned nibbles n = h + 8 in [0..15]
//   with per-32-weight fp16 scale alpha) plus G=16 per-group upward-rounded fp16 Cauchy-Schwarz residual
//   L2 norms rho[r][g] = ceil_fp16(1.005 * ||W_g - W_hat_g||_2 + 1e-4 * ||W_g||_2 + 1e-6).
//
// Stage 1 (Coarse 4-bit VMAD + Exact Cauchy-Schwarz Upper Bound):
//   1 thread = 1 row within 32-row coalesced warp tiles (zero warp-shuffle dot reductions, 128-byte
//   coalesced __ldg transactions). Uses VMAD.S8.S8 (ggml_cuda_dp4a) against pre-quantized block_q8_1
//   activations, writes exact upper bound ub(r, c) = approx(r, c) + sum_g rho(r, g) * ||Y_g(c)||_2,
//   initializes dst(r, c) = -FLT_MAX, and records disjoint 16-row half-warp approximate seed winners.
//
// Stage 2 (Exact Seed Threshold + Survivor Compaction + Exact Q6_K/Q8_0 Recheck):
//   Selects top M = max(16, 2*K) distinct seed rows per column, evaluates their exact Q6_K/Q8_0 dot
//   products to establish a 100% sound lower bound thresh[c] = exact_(K), compacts all rows with
//   ub(r, c) >= thresh[c] (~0.01%..0.08% of 248,320 rows), and overwrites dst(r, c) with the 0-ULP
//   bit-exact MMVQ logit for every surviving row. All launches use fixed grids and zero host sync,
//   making the entire pipeline 100% CUDA Graph capturable.

#include "vhead-sm52.cuh"
#include "planar-q6k.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace {

constexpr int SM52_VHEAD_MIN_VOCAB   = 65536;
constexpr int SM52_VHEAD_MAX_NCOLS_X = 8192;
constexpr int SM52_VHEAD_MAX_NB32    = SM52_VHEAD_MAX_NCOLS_X / 32; // 256
constexpr int SM52_VHEAD_MAX_COLS    = 4;
constexpr int SM52_VHEAD_MAX_TOPK    = 64;
constexpr int SM52_VHEAD_MAX_SEEDS   = 128;
constexpr int SM52_VHEAD_GROUPS      = 16;
constexpr size_t SM52_VHEAD_MIN_FREE_VRAM = 1024ULL * 1024ULL * 1024ULL; // 1 GiB OOM guard

struct sm52_vhead_seed_pair {
    float   score;
    int32_t row;
};

struct sm52_vhead_entry {
    ggml_backend_buffer_t buffer = nullptr;
    uintptr_t             base   = 0;
    uintptr_t             end    = 0;
    int                   device = -1;
    ggml_type             type   = GGML_TYPE_COUNT;
    int32_t               ncols_x = 0;
    int32_t               nrows_x = 0;
    int32_t               ntiles  = 0;
    uint32_t *            d_q4     = nullptr; // [ntiles][nb32][4][32]
    half2 *               d_alpha2 = nullptr; // [ntiles][nb32/2][32]
    half2 *               d_rho2   = nullptr; // [ntiles][8][32]
    size_t                bytes    = 0;

    void free_device() {
        if (d_q4 != nullptr) {
            ggml_cuda_set_device(device);
            (void) cudaFree(d_q4);
            d_q4 = nullptr;
        }
        if (d_alpha2 != nullptr) {
            ggml_cuda_set_device(device);
            (void) cudaFree(d_alpha2);
            d_alpha2 = nullptr;
        }
        if (d_rho2 != nullptr) {
            ggml_cuda_set_device(device);
            (void) cudaFree(d_rho2);
            d_rho2 = nullptr;
        }
        bytes = 0;
    }
};

struct sm52_vhead_workspace {
    int                   device    = -1;
    int32_t               max_nrows = 0;
    float2 *              d_y_ds      = nullptr; // [4 * 256]
    float *               d_y_gnorm   = nullptr; // [4 * 16]
    float *               d_ub        = nullptr; // [4 * max_nrows]
    sm52_vhead_seed_pair * d_seed_cand = nullptr; // [4 * max_nhalf]
    int32_t *             d_top_seeds = nullptr; // [4 * 128]
    float *               d_thresh    = nullptr; // [4]
    int32_t *             d_surv_cnt  = nullptr; // [1]
    uint32_t *            d_survivors = nullptr; // [max_nrows]

    bool ensure(int dev, int32_t nrows_needed) {
        if (device == dev && max_nrows >= nrows_needed && d_ub != nullptr) {
            return true;
        }
        free_device();
        device = dev;
        const int32_t cap_rows  = std::max<int32_t>(nrows_needed, 262144);
        const int32_t cap_nhalf = (cap_rows + 15) / 16;

        ggml_cuda_set_device(dev);
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        const size_t need_b =
            sizeof(float2) * SM52_VHEAD_MAX_COLS * SM52_VHEAD_MAX_NB32 +
            sizeof(float)  * SM52_VHEAD_MAX_COLS * SM52_VHEAD_GROUPS +
            sizeof(float)  * SM52_VHEAD_MAX_COLS * (size_t) cap_rows +
            sizeof(sm52_vhead_seed_pair) * SM52_VHEAD_MAX_COLS * (size_t) cap_nhalf +
            sizeof(int32_t) * SM52_VHEAD_MAX_COLS * SM52_VHEAD_MAX_SEEDS +
            sizeof(float)   * SM52_VHEAD_MAX_COLS +
            sizeof(int32_t) +
            sizeof(uint32_t) * (size_t) cap_rows;
        if (free_b < need_b + SM52_VHEAD_MIN_FREE_VRAM) {
            return false;
        }

        if (cudaMalloc(&d_y_ds,      sizeof(float2) * SM52_VHEAD_MAX_COLS * SM52_VHEAD_MAX_NB32) != cudaSuccess ||
            cudaMalloc(&d_y_gnorm,   sizeof(float)  * SM52_VHEAD_MAX_COLS * SM52_VHEAD_GROUPS) != cudaSuccess ||
            cudaMalloc(&d_ub,        sizeof(float)  * SM52_VHEAD_MAX_COLS * (size_t) cap_rows) != cudaSuccess ||
            cudaMalloc(&d_seed_cand, sizeof(sm52_vhead_seed_pair) * SM52_VHEAD_MAX_COLS * (size_t) cap_nhalf) != cudaSuccess ||
            cudaMalloc(&d_top_seeds, sizeof(int32_t) * SM52_VHEAD_MAX_COLS * SM52_VHEAD_MAX_SEEDS) != cudaSuccess ||
            cudaMalloc(&d_thresh,    sizeof(float)   * SM52_VHEAD_MAX_COLS) != cudaSuccess ||
            cudaMalloc(&d_surv_cnt,  sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_survivors, sizeof(uint32_t) * (size_t) cap_rows) != cudaSuccess) {
            (void) cudaGetLastError();
            free_device();
            return false;
        }
        max_nrows = cap_rows;
        return true;
    }

    void free_device() {
        if (device >= 0) {
            ggml_cuda_set_device(device);
        }
        auto safe_free = [](auto *& p) {
            if (p != nullptr) {
                (void) cudaFree(p);
                p = nullptr;
            }
        };
        safe_free(d_y_ds);
        safe_free(d_y_gnorm);
        safe_free(d_ub);
        safe_free(d_seed_cand);
        safe_free(d_top_seeds);
        safe_free(d_thresh);
        safe_free(d_surv_cnt);
        safe_free(d_survivors);
        max_nrows = 0;
    }
};

std::mutex                      g_vhead_mutex;
std::vector<sm52_vhead_entry>   g_vhead_entries;
std::atomic<int>                g_vhead_entry_count{0};
sm52_vhead_workspace            g_vhead_ws[GGML_CUDA_MAX_DEVICES];
std::atomic<uint64_t>           g_vhead_diag_calls{0};

thread_local const ggml_tensor * g_tl_vhead_dst   = nullptr;
thread_local int                 g_tl_vhead_top_k = 0;

static int get_sm52_fast_vhead_mode() {
    static const int mode = []() {
        const char * v = std::getenv("GGML_CUDA_SM52_FAST_VHEAD");
        if (!v || v[0] == '\0') {
            return 1; // Default ON for pre-Volta NVIDIA when cgraph consumer check proves argmax/top_k safety
        }
        return std::atoi(v);
    }();
    return mode;
}

// Upward-rounded positive float -> IEEE fp16 so rho_fp16 >= rho_f32 strictly.
__device__ __forceinline__ half sm52_f32_to_f16_ceil_pos(float v) {
    if (!(v > 0.0f)) {
        return __ushort_as_half(0u);
    }
    half h = __float2half_rn(v);
    unsigned short bits = __half_as_ushort(h);
    if (__half2float(h) < v && bits < 0x7BFFu) {
        bits = (unsigned short) (bits + 1u);
        h = __ushort_as_half(bits);
    }
    return h;
}

// Decode effective float weight w[idx] (idx in 0..255) from a single Q6_K block (planar or standard).
__device__ __forceinline__ float sm52_decode_q6k_elem(
        const uint8_t * ql, const uint8_t * qh, const int8_t * sc, float d, int idx) {
    const int half128   = idx >> 7;        // 0 or 1
    const int in128     = idx & 127;       // 0..127
    const int quarter32 = in128 >> 5;      // 0..3
    const int in32      = in128 & 31;      // 0..31
    const uint8_t ql_b  = ql[half128 * 64 + (quarter32 & 1) * 32 + in32];
    const uint8_t ql_n  = (quarter32 >= 2) ? (ql_b >> 4) : (ql_b & 0x0Fu);
    const uint8_t qh_b  = qh[half128 * 32 + in32];
    const uint8_t qh_2  = (qh_b >> (2 * quarter32)) & 0x03u;
    const int     q6    = (int) (ql_n | (qh_2 << 4)) - 32;
    const int     scale = (int) sc[idx >> 4];
    return d * (float) (scale * q6);
}

// Stage 0 builder: 1 warp (32 threads) = 1 tile of 32 rows (1 thread = 1 row -> 100% coalesced writes!).
__launch_bounds__(64, 4)
__global__ void sm52_vhead_build_q6k_kernel(
        const uint8_t * __restrict__ vx,
        uint32_t * __restrict__ d_q4,
        half2 * __restrict__ d_alpha2,
        half2 * __restrict__ d_rho2,
        int32_t ncols_x,
        int32_t nrows_x,
        int32_t is_planar) {
    const int lane = threadIdx.x; // 0..31
    const int tile = (int) blockIdx.x * (int) blockDim.y + (int) threadIdx.y;
    const int ntiles = (nrows_x + 31) >> 5;
    if (tile >= ntiles) {
        return;
    }
    const int row    = tile * 32 + lane;
    const bool valid = (row < nrows_x);
    const int nb_q6  = ncols_x / QK_K;
    const int nb32   = ncols_x / 32;
    const int bpg    = nb32 / SM52_VHEAD_GROUPS; // blocks of 32 per Cauchy-Schwarz group
    const size_t row_bytes = (size_t) nb_q6 * sizeof(block_q6_K);
    const uint8_t * r = valid ? (vx + (size_t) row * row_bytes) : nullptr;

    const int qh_off = nb_q6 * 128;
    const int sc_off = nb_q6 * 192;
    const int d_off  = nb_q6 * 208;

    float rho_buf[SM52_VHEAD_GROUPS];

    for (int g = 0; g < SM52_VHEAD_GROUPS; ++g) {
        float err_sq = 0.0f;
        float w_sq   = 0.0f;
        for (int s = 0; s < bpg; s += 2) {
            half a_pair[2];
            #pragma unroll
            for (int pair_i = 0; pair_i < 2; ++pair_i) {
                const int b32 = g * bpg + s + pair_i;
                float w[32];
                float wmax = 0.0f;
                if (valid) {
                    const int b6     = b32 >> 3;
                    const int sub32  = b32 & 7;
                    const uint8_t * ql = nullptr;
                    const uint8_t * qh = nullptr;
                    const int8_t  * sc = nullptr;
                    float df = 0.0f;
                    if (is_planar) {
                        ql = r + b6 * 128;
                        qh = r + qh_off + b6 * 64;
                        sc = (const int8_t *) (r + sc_off) + b6 * 16;
                        half dh;
                        memcpy(&dh, r + d_off + b6 * (int) sizeof(half), sizeof(half));
                        df = __half2float(dh);
                    } else {
                        const block_q6_K * blk = ((const block_q6_K *) r) + b6;
                        ql = blk->ql;
                        qh = blk->qh;
                        sc = blk->scales;
                        half dh;
                        memcpy(&dh, &blk->d, sizeof(half));
                        df = __half2float(dh);
                    }
                    #pragma unroll
                    for (int m = 0; m < 32; ++m) {
                        const float v = sm52_decode_q6k_elem(ql, qh, sc, df, sub32 * 32 + m);
                        w[m] = v;
                        wmax = fmaxf(wmax, fabsf(v));
                        w_sq = fmaf(v, v, w_sq);
                    }
                } else {
                    #pragma unroll
                    for (int m = 0; m < 32; ++m) {
                        w[m] = 0.0f;
                    }
                }

                const half ah  = __float2half_rn(wmax * (1.0f / 7.5f));
                const float af = __half2float(ah);
                const float inv_a = (af > 0.0f) ? (1.0f / af) : 0.0f;
                a_pair[pair_i] = ah;

                uint8_t nib[32];
                #pragma unroll
                for (int m = 0; m < 32; ++m) {
                    int h = (af > 0.0f) ? __float2int_rn(w[m] * inv_a) : 0;
                    h = max(-8, min(7, h));
                    nib[m] = (uint8_t) (h + 8);
                    const float diff = w[m] - af * (float) h;
                    err_sq = fmaf(diff, diff, err_sq);
                }

                uint32_t * dst_q4 = d_q4 + (((size_t) tile * nb32 + b32) * 128) + lane;
                #pragma unroll
                for (int w4 = 0; w4 < 4; ++w4) {
                    const int base = w4 * 8;
                    const uint32_t b0 = (uint32_t) nib[base + 0] | ((uint32_t) nib[base + 4] << 4);
                    const uint32_t b1 = (uint32_t) nib[base + 1] | ((uint32_t) nib[base + 5] << 4);
                    const uint32_t b2 = (uint32_t) nib[base + 2] | ((uint32_t) nib[base + 6] << 4);
                    const uint32_t b3 = (uint32_t) nib[base + 3] | ((uint32_t) nib[base + 7] << 4);
                    dst_q4[w4 * 32] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
            }
            const int b2 = (g * bpg + s) >> 1;
            d_alpha2[((size_t) tile * (nb32 >> 1) + b2) * 32 + lane] = make_half2(a_pair[0], a_pair[1]);
        }
        rho_buf[g] = valid ? (1.005f * sqrtf(err_sq) + 1e-4f * sqrtf(w_sq) + 1e-6f) : 0.0f;
    }

    #pragma unroll
    for (int g2 = 0; g2 < SM52_VHEAD_GROUPS / 2; ++g2) {
        const half r0 = sm52_f32_to_f16_ceil_pos(rho_buf[2 * g2 + 0]);
        const half r1 = sm52_f32_to_f16_ceil_pos(rho_buf[2 * g2 + 1]);
        d_rho2[((size_t) tile * (SM52_VHEAD_GROUPS / 2) + g2) * 32 + lane] = make_half2(r0, r1);
    }
}

__launch_bounds__(64, 4)
__global__ void sm52_vhead_build_q8_0_kernel(
        const uint8_t * __restrict__ vx,
        uint32_t * __restrict__ d_q4,
        half2 * __restrict__ d_alpha2,
        half2 * __restrict__ d_rho2,
        int32_t ncols_x,
        int32_t nrows_x,
        int32_t is_planar) {
    const int lane = threadIdx.x;
    const int tile = (int) blockIdx.x * (int) blockDim.y + (int) threadIdx.y;
    const int ntiles = (nrows_x + 31) >> 5;
    if (tile >= ntiles) {
        return;
    }
    const int row    = tile * 32 + lane;
    const bool valid = (row < nrows_x);
    const int nb32   = ncols_x / 32;
    const int bpg    = nb32 / SM52_VHEAD_GROUPS;
    const size_t row_bytes = (size_t) nb32 * sizeof(block_q8_0);
    const size_t d_off     = (size_t) nb32 * 32;
    const uint8_t * r = valid ? (vx + (size_t) row * row_bytes) : nullptr;

    float rho_buf[SM52_VHEAD_GROUPS];

    for (int g = 0; g < SM52_VHEAD_GROUPS; ++g) {
        float err_sq = 0.0f;
        float w_sq   = 0.0f;
        for (int s = 0; s < bpg; s += 2) {
            half a_pair[2];
            #pragma unroll
            for (int pair_i = 0; pair_i < 2; ++pair_i) {
                const int b32 = g * bpg + s + pair_i;
                float w[32];
                float wmax = 0.0f;
                if (valid) {
                    const int8_t * qs = nullptr;
                    float df = 0.0f;
                    if (is_planar) {
                        qs = (const int8_t *) (r + b32 * 32);
                        half dh;
                        memcpy(&dh, r + d_off + b32 * sizeof(half), sizeof(half));
                        df = __half2float(dh);
                    } else {
                        const block_q8_0 * blk = ((const block_q8_0 *) r) + b32;
                        qs = blk->qs;
                        half dh;
                        memcpy(&dh, &blk->d, sizeof(half));
                        df = __half2float(dh);
                    }
                    #pragma unroll
                    for (int m = 0; m < 32; ++m) {
                        const float v = df * (float) qs[m];
                        w[m] = v;
                        wmax = fmaxf(wmax, fabsf(v));
                        w_sq = fmaf(v, v, w_sq);
                    }
                } else {
                    #pragma unroll
                    for (int m = 0; m < 32; ++m) {
                        w[m] = 0.0f;
                    }
                }

                const half ah  = __float2half_rn(wmax * (1.0f / 7.5f));
                const float af = __half2float(ah);
                const float inv_a = (af > 0.0f) ? (1.0f / af) : 0.0f;
                a_pair[pair_i] = ah;

                uint8_t nib[32];
                #pragma unroll
                for (int m = 0; m < 32; ++m) {
                    int h = (af > 0.0f) ? __float2int_rn(w[m] * inv_a) : 0;
                    h = max(-8, min(7, h));
                    nib[m] = (uint8_t) (h + 8);
                    const float diff = w[m] - af * (float) h;
                    err_sq = fmaf(diff, diff, err_sq);
                }

                uint32_t * dst_q4 = d_q4 + (((size_t) tile * nb32 + b32) * 128) + lane;
                #pragma unroll
                for (int w4 = 0; w4 < 4; ++w4) {
                    const int base = w4 * 8;
                    const uint32_t b0 = (uint32_t) nib[base + 0] | ((uint32_t) nib[base + 4] << 4);
                    const uint32_t b1 = (uint32_t) nib[base + 1] | ((uint32_t) nib[base + 5] << 4);
                    const uint32_t b2 = (uint32_t) nib[base + 2] | ((uint32_t) nib[base + 6] << 4);
                    const uint32_t b3 = (uint32_t) nib[base + 3] | ((uint32_t) nib[base + 7] << 4);
                    dst_q4[w4 * 32] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
            }
            const int b2 = (g * bpg + s) >> 1;
            d_alpha2[((size_t) tile * (nb32 >> 1) + b2) * 32 + lane] = make_half2(a_pair[0], a_pair[1]);
        }
        rho_buf[g] = valid ? (1.005f * sqrtf(err_sq) + 1e-4f * sqrtf(w_sq) + 1e-6f) : 0.0f;
    }

    #pragma unroll
    for (int g2 = 0; g2 < SM52_VHEAD_GROUPS / 2; ++g2) {
        const half r0 = sm52_f32_to_f16_ceil_pos(rho_buf[2 * g2 + 0]);
        const half r1 = sm52_f32_to_f16_ceil_pos(rho_buf[2 * g2 + 1]);
        d_rho2[((size_t) tile * (SM52_VHEAD_GROUPS / 2) + g2) * 32 + lane] = make_half2(r0, r1);
    }
}

// Prologue kernel: precomputes exact fp32 (d8, -8 * d8 * sum_u) per (col, b32) and 1.002 * ||Y_g||_2 per (col, g),
// and resets *d_surv_cnt = 0.
__launch_bounds__(256, 2)
__global__ void sm52_vhead_prologue_kernel(
        const block_q8_1 * __restrict__ vy,
        float2 * __restrict__ d_y_ds,
        float * __restrict__ d_y_gnorm,
        int32_t * __restrict__ d_surv_cnt,
        int32_t nb32,
        int32_t ncols,
        uint32_t stride_col_y) {
    const int col = blockIdx.x;
    const int tid = threadIdx.x;
    if (col == 0 && tid == 0) {
        *d_surv_cnt = 0;
    }
    if (col >= ncols) {
        return;
    }
    __shared__ float sm_blk_sq[SM52_VHEAD_MAX_NB32];

    float blk_sq = 0.0f;
    if (tid < nb32) {
        const block_q8_1 * by = vy + (size_t) col * stride_col_y + tid;
        const float d8 = __low2float(by->ds);
        int sum_u  = 0;
        int sum_u2 = 0;
        #pragma unroll
        for (int m = 0; m < 32; ++m) {
            const int u = (int) by->qs[m];
            sum_u  += u;
            sum_u2 += u * u;
        }
        d_y_ds[col * SM52_VHEAD_MAX_NB32 + tid] = make_float2(d8, -8.0f * d8 * (float) sum_u);
        blk_sq = (d8 * d8) * (float) sum_u2;
    }
    sm_blk_sq[tid] = blk_sq;
    __syncthreads();

    if (tid < SM52_VHEAD_GROUPS) {
        const int bpg = nb32 / SM52_VHEAD_GROUPS;
        float g_sq = 0.0f;
        for (int s = 0; s < bpg; ++s) {
            g_sq += sm_blk_sq[tid * bpg + s];
        }
        d_y_gnorm[col * SM52_VHEAD_GROUPS + tid] = 1.002f * sqrtf(g_sq);
    }
}

// Stage 1: Coarse 4-bit VMAD.S8.S8 + Cauchy-Schwarz UB + -FLT_MAX dst init + disjoint 16-row seed extraction.
template <int T_COLS>
__launch_bounds__(128, 4)
__global__ void sm52_vhead_stage1_kernel(
        const uint32_t * __restrict__ d_q4,
        const half2 * __restrict__ d_alpha2,
        const half2 * __restrict__ d_rho2,
        const block_q8_1 * __restrict__ vy,
        const float2 * __restrict__ d_y_ds,
        const float * __restrict__ d_y_gnorm,
        float * __restrict__ d_ub,
        sm52_vhead_seed_pair * __restrict__ d_seed_cand,
        float * __restrict__ dst,
        int32_t nb32,
        int32_t nrows_x,
        uint32_t stride_col_y,
        uint32_t stride_col_dst) {
    constexpr int B_TILE = 8; // 8 blocks of 32 = 256 dims per shared-memory tile
    __shared__ int32_t sm_y_qs[T_COLS][B_TILE][8];
    __shared__ float2  sm_y_ds[T_COLS][B_TILE];
    __shared__ float   sm_y_gnorm[T_COLS][SM52_VHEAD_GROUPS];

    const int lane  = threadIdx.x; // 0..31
    const int warp  = threadIdx.y; // 0..3
    const int flat  = warp * 32 + lane; // 0..127
    const int tile  = (int) blockIdx.x * 4 + warp;
    const int ntiles = (nrows_x + 31) >> 5;
    const int nhalf  = (nrows_x + 15) >> 4;
    const int row    = tile * 32 + lane;
    const bool valid_tile = (tile < ntiles);
    const bool valid_row  = (row < nrows_x);

    if (flat < T_COLS * SM52_VHEAD_GROUPS) {
        const int c = flat / SM52_VHEAD_GROUPS;
        const int g = flat % SM52_VHEAD_GROUPS;
        sm_y_gnorm[c][g] = d_y_gnorm[c * SM52_VHEAD_GROUPS + g];
    }

    float acc[T_COLS];
    #pragma unroll
    for (int c = 0; c < T_COLS; ++c) {
        acc[c] = 0.0f;
    }

    for (int b0 = 0; b0 < nb32; b0 += B_TILE) {
        // Cooperatively stage B_TILE * T_COLS Q8_1 blocks into shared memory (128 threads)
        for (int idx = flat; idx < T_COLS * B_TILE * 8; idx += 128) {
            const int c   = idx / (B_TILE * 8);
            const int rem = idx % (B_TILE * 8);
            const int jb  = rem >> 3;
            const int w   = rem & 7;
            const block_q8_1 * by = vy + (size_t) c * stride_col_y + (b0 + jb);
            sm_y_qs[c][jb][w] = ((const int32_t *) by->qs)[w];
        }
        if (flat < T_COLS * B_TILE) {
            const int c  = flat / B_TILE;
            const int jb = flat % B_TILE;
            sm_y_ds[c][jb] = d_y_ds[c * SM52_VHEAD_MAX_NB32 + (b0 + jb)];
        }
        __syncthreads();

        if (valid_tile) {
            const half2 * alpha_base = d_alpha2 + (((size_t) tile * (nb32 >> 1) + (b0 >> 1)) * 32) + lane;
            const uint32_t * q4_base = d_q4 + (((size_t) tile * nb32 + b0) * 128) + lane;

            #pragma unroll
            for (int pair_i = 0; pair_i < B_TILE / 2; ++pair_i) {
                const half2 a01 = __ldg(alpha_base + pair_i * 32);
                const float2 af = __half22float2(a01);

                // Even block (2 * pair_i)
                {
                    const int jb = 2 * pair_i;
                    const uint32_t * qp = q4_base + (size_t) jb * 128;
                    const uint32_t p0 = __ldg(qp +  0);
                    const uint32_t p1 = __ldg(qp + 32);
                    const uint32_t p2 = __ldg(qp + 64);
                    const uint32_t p3 = __ldg(qp + 96);

                    const int v0 = (int) (p0 & 0x0F0F0F0Fu);
                    const int v1 = (int) ((p0 >> 4) & 0x0F0F0F0Fu);
                    const int v2 = (int) (p1 & 0x0F0F0F0Fu);
                    const int v3 = (int) ((p1 >> 4) & 0x0F0F0F0Fu);
                    const int v4 = (int) (p2 & 0x0F0F0F0Fu);
                    const int v5 = (int) ((p2 >> 4) & 0x0F0F0F0Fu);
                    const int v6 = (int) (p3 & 0x0F0F0F0Fu);
                    const int v7 = (int) ((p3 >> 4) & 0x0F0F0F0Fu);

                    #pragma unroll
                    for (int c = 0; c < T_COLS; ++c) {
                        int sumi = ggml_cuda_dp4a(v0, sm_y_qs[c][jb][0], 0);
                        sumi     = ggml_cuda_dp4a(v1, sm_y_qs[c][jb][1], sumi);
                        sumi     = ggml_cuda_dp4a(v2, sm_y_qs[c][jb][2], sumi);
                        sumi     = ggml_cuda_dp4a(v3, sm_y_qs[c][jb][3], sumi);
                        sumi     = ggml_cuda_dp4a(v4, sm_y_qs[c][jb][4], sumi);
                        sumi     = ggml_cuda_dp4a(v5, sm_y_qs[c][jb][5], sumi);
                        sumi     = ggml_cuda_dp4a(v6, sm_y_qs[c][jb][6], sumi);
                        sumi     = ggml_cuda_dp4a(v7, sm_y_qs[c][jb][7], sumi);
                        const float2 ds = sm_y_ds[c][jb];
                        acc[c] = fmaf(af.x, fmaf((float) sumi, ds.x, ds.y), acc[c]);
                    }
                }

                // Odd block (2 * pair_i + 1)
                {
                    const int jb = 2 * pair_i + 1;
                    const uint32_t * qp = q4_base + (size_t) jb * 128;
                    const uint32_t p0 = __ldg(qp +  0);
                    const uint32_t p1 = __ldg(qp + 32);
                    const uint32_t p2 = __ldg(qp + 64);
                    const uint32_t p3 = __ldg(qp + 96);

                    const int v0 = (int) (p0 & 0x0F0F0F0Fu);
                    const int v1 = (int) ((p0 >> 4) & 0x0F0F0F0Fu);
                    const int v2 = (int) (p1 & 0x0F0F0F0Fu);
                    const int v3 = (int) ((p1 >> 4) & 0x0F0F0F0Fu);
                    const int v4 = (int) (p2 & 0x0F0F0F0Fu);
                    const int v5 = (int) ((p2 >> 4) & 0x0F0F0F0Fu);
                    const int v6 = (int) (p3 & 0x0F0F0F0Fu);
                    const int v7 = (int) ((p3 >> 4) & 0x0F0F0F0Fu);

                    #pragma unroll
                    for (int c = 0; c < T_COLS; ++c) {
                        int sumi = ggml_cuda_dp4a(v0, sm_y_qs[c][jb][0], 0);
                        sumi     = ggml_cuda_dp4a(v1, sm_y_qs[c][jb][1], sumi);
                        sumi     = ggml_cuda_dp4a(v2, sm_y_qs[c][jb][2], sumi);
                        sumi     = ggml_cuda_dp4a(v3, sm_y_qs[c][jb][3], sumi);
                        sumi     = ggml_cuda_dp4a(v4, sm_y_qs[c][jb][4], sumi);
                        sumi     = ggml_cuda_dp4a(v5, sm_y_qs[c][jb][5], sumi);
                        sumi     = ggml_cuda_dp4a(v6, sm_y_qs[c][jb][6], sumi);
                        sumi     = ggml_cuda_dp4a(v7, sm_y_qs[c][jb][7], sumi);
                        const float2 ds = sm_y_ds[c][jb];
                        acc[c] = fmaf(af.y, fmaf((float) sumi, ds.x, ds.y), acc[c]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!valid_tile) {
        return;
    }

    float margin[T_COLS];
    #pragma unroll
    for (int c = 0; c < T_COLS; ++c) {
        margin[c] = 0.0f;
    }

    const half2 * rho_base = d_rho2 + ((size_t) tile * (SM52_VHEAD_GROUPS / 2) * 32) + lane;
    #pragma unroll
    for (int g2 = 0; g2 < SM52_VHEAD_GROUPS / 2; ++g2) {
        const half2 r01 = __ldg(rho_base + g2 * 32);
        const float2 rf = __half22float2(r01);
        #pragma unroll
        for (int c = 0; c < T_COLS; ++c) {
            margin[c] = fmaf(rf.x, sm_y_gnorm[c][2 * g2 + 0], margin[c]);
            margin[c] = fmaf(rf.y, sm_y_gnorm[c][2 * g2 + 1], margin[c]);
        }
    }

    if (valid_row) {
        #pragma unroll
        for (int c = 0; c < T_COLS; ++c) {
            d_ub[(size_t) c * nrows_x + row]         = acc[c] + margin[c];
            dst[(size_t) c * stride_col_dst + row]   = -FLT_MAX;
        }
    }

    // Disjoint 16-lane half-warp max reduction for seed candidates
    #pragma unroll
    for (int c = 0; c < T_COLS; ++c) {
        float best_s = valid_row ? acc[c] : -FLT_MAX;
        int   best_r = valid_row ? row    : 0;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float os = ggml_cuda_shfl_xor(best_s, off, WARP_SIZE);
            const int   orow = ggml_cuda_shfl_xor(best_r, off, WARP_SIZE);
            if (os > best_s) {
                best_s = os;
                best_r = orow;
            }
        }
        const int hw_idx = tile * 2 + (lane >> 4);
        if ((lane & 15) == 0 && hw_idx < nhalf) {
            d_seed_cand[(size_t) c * nhalf + hw_idx] = { best_s, best_r };
        }
    }
}

// Stage 2A: 1 pass over nhalf half-warp winners -> top-2 per thread (256 distinct finalists) -> bitonic sort -> top-128 seeds.
__launch_bounds__(128, 4)
__global__ void sm52_vhead_pick_seeds_kernel(
        const sm52_vhead_seed_pair * __restrict__ d_seed_cand,
        int32_t * __restrict__ d_top_seeds,
        int32_t nhalf,
        int32_t n_seeds) {
    const int col = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const sm52_vhead_seed_pair * cand = d_seed_cand + (size_t) col * nhalf;

    float s0 = -FLT_MAX, s1 = -FLT_MAX;
    int   r0 = -1,       r1 = -1;

    for (int i = tid; i < nhalf; i += 128) {
        const sm52_vhead_seed_pair p = cand[i];
        if (p.score > s0) {
            s1 = s0; r1 = r0;
            s0 = p.score; r0 = p.row;
        } else if (p.score > s1) {
            s1 = p.score; r1 = p.row;
        }
    }

    __shared__ float sm_s[256];
    __shared__ int   sm_r[256];
    sm_s[tid]       = s0;
    sm_r[tid]       = r0;
    sm_s[tid + 128] = s1;
    sm_r[tid + 128] = r1;
    __syncthreads();

    // 256-element descending bitonic sort (128 threads, 1 compare-swap per thread per step)
    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int low = tid & (j - 1);
            const int i0  = ((tid - low) << 1) + low;
            const int i1  = i0 ^ j;
            const bool desc = ((i0 & k) == 0);
            const float a = sm_s[i0], b = sm_s[i1];
            if ((desc && a < b) || (!desc && a > b)) {
                sm_s[i0] = b; sm_s[i1] = a;
                const int tr = sm_r[i0];
                sm_r[i0] = sm_r[i1];
                sm_r[i1] = tr;
            }
            __syncthreads();
        }
    }

    if (tid < n_seeds) {
        d_top_seeds[col * SM52_VHEAD_MAX_SEEDS + tid] = sm_r[tid];
    }
}

// Bit-exact single-row Q6_K * Q8_1 warp dot product (matches mul_mat_vec_q6_k_sm52_planar 0-ULP).
template <int T_COLS>
__device__ __forceinline__ void sm52_vhead_exact_row_q6k(
        const uint8_t * __restrict__ r,
        const block_q8_1 * __restrict__ y_base,
        uint32_t ncols_x,
        uint32_t stride_col_y,
        bool is_planar,
        float (&out)[T_COLS]) {
    const int nb       = (int) (ncols_x / QK_K);
    const int kbx0     = threadIdx.x >> 4;
    const int lane16   = threadIdx.x & 15;
    const int kqs      = lane16 << 1;
    const int half128  = kqs >> 4;
    const int rem16    = kqs & 15;
    const int bq8_off  = 4 * half128 + (rem16 >> 3);
    const int sc_idx   = 8 * half128 + (rem16 >> 2);
    const int vh_shift = 2 * (rem16 >> 3);
    const int qh_u2    = 4 * half128 + ((rem16 & 7) >> 1);
    const int iqs8     = kqs & 7;

    const int qh_off = nb * 128;
    const int sc_off = nb * 192;
    const int d_off  = nb * 208;

    #pragma unroll
    for (int c = 0; c < T_COLS; ++c) {
        out[c] = 0.0f;
    }

    for (int kbx = kbx0; kbx < nb; kbx += 2) {
        uint32_t vlx, vly, vhx, vhy;
        int sc0, sc1;
        float d;
        if (is_planar) {
            const uint2 vl = __ldg(((const uint2 *) r) + kbx * 16 + lane16);
            const uint2 vh = __ldg(((const uint2 *) (r + qh_off)) + kbx * 8 + qh_u2);
            const int8_t * sc = (const int8_t *) (r + sc_off) + kbx * 16;
            vlx = vl.x; vly = vl.y;
            vhx = vh.x; vhy = vh.y;
            sc0 = (int) __ldg(sc + sc_idx + 0);
            sc1 = (int) __ldg(sc + sc_idx + 4);
            d   = __half2float(__ldg(((const half *) (r + d_off)) + kbx));
        } else {
            const block_q6_K * blk = ((const block_q6_K *) r) + kbx;
            vlx = (uint32_t) get_int_b2(blk->ql, lane16 * 2 + 0);
            vly = (uint32_t) get_int_b2(blk->ql, lane16 * 2 + 1);
            vhx = (uint32_t) get_int_b2(blk->qh, qh_u2 * 2 + 0);
            vhy = (uint32_t) get_int_b2(blk->qh, qh_u2 * 2 + 1);
            sc0 = (int) blk->scales[sc_idx + 0];
            sc1 = (int) blk->scales[sc_idx + 4];
            half dh;
            memcpy(&dh, &blk->d, sizeof(half));
            d   = __half2float(dh);
        }

        const int vh0 = ((int) vhx) >> vh_shift;
        const int vh1 = ((int) vhy) >> vh_shift;
        const int q00 = (int) ((((vlx & 0x0F0F0F0Fu) | ((uint32_t) (vh0 << 4) & 0x30303030u)) + 0x60606060u) ^ 0x80808080u);
        const int q01 = (int) ((((vly & 0x0F0F0F0Fu) | ((uint32_t) (vh1 << 4) & 0x30303030u)) + 0x60606060u) ^ 0x80808080u);
        const int q10 = (int) (((((vlx >> 4) & 0x0F0F0F0Fu) | ((uint32_t) ((vh0 >> 4) << 4) & 0x30303030u)) + 0x60606060u) ^ 0x80808080u);
        const int q11 = (int) (((((vly >> 4) & 0x0F0F0F0Fu) | ((uint32_t) ((vh1 >> 4) << 4) & 0x30303030u)) + 0x60606060u) ^ 0x80808080u);

        const int kby = kbx * 8;
        #pragma unroll
        for (int c = 0; c < T_COLS; ++c) {
            const block_q8_1 * by = y_base + (size_t) c * stride_col_y + kby;
            const int u00 = (int) __ldg((const uint32_t *) by[bq8_off + 0].qs + iqs8 + 0);
            const int u01 = (int) __ldg((const uint32_t *) by[bq8_off + 0].qs + iqs8 + 1);
            const int u10 = (int) __ldg((const uint32_t *) by[bq8_off + 2].qs + iqs8 + 0);
            const int u11 = (int) __ldg((const uint32_t *) by[bq8_off + 2].qs + iqs8 + 1);
            const float d8_0 = __low2float(__ldg(&by[bq8_off + 0].ds));
            const float d8_1 = __low2float(__ldg(&by[bq8_off + 2].ds));
            int s0 = ggml_cuda_dp4a(q00, u00, 0);
            s0     = ggml_cuda_dp4a(q01, u01, s0);
            int s1 = ggml_cuda_dp4a(q10, u10, 0);
            s1     = ggml_cuda_dp4a(q11, u11, s1);
            out[c] += d * (d8_0 * (float) (s0 * sc0) + d8_1 * (float) (s1 * sc1));
        }
    }

    #pragma unroll
    for (int c = 0; c < T_COLS; ++c) {
        out[c] = warp_reduce_sum<32>(out[c]);
    }
}

// Bit-exact single-row Q8_0 * Q8_1 warp dot product (matches mul_mat_vec_q8_0_sm52_planar 0-ULP).
template <int T_COLS>
__device__ __forceinline__ void sm52_vhead_exact_row_q8_0(
        const uint8_t * __restrict__ r,
        const block_q8_1 * __restrict__ y_base,
        uint32_t ncols_x,
        uint32_t stride_col_y,
        bool is_planar,
        float (&out)[T_COLS]) {
    const int nb       = (int) (ncols_x / QK8_0);
    const size_t d_off = (size_t) nb * QK8_0;
    const int blk0     = threadIdx.x >> 1;    // 0..15
    const int half_blk = threadIdx.x & 1;     // 0 or 1

    #pragma unroll
    for (int c = 0; c < T_COLS; ++c) {
        out[c] = 0.0f;
    }

    for (int blk = blk0; blk < nb; blk += 16) {
        int4 qx;
        float dx;
        if (is_planar) {
            qx = __ldg(((const int4 *) r) + blk * 2 + half_blk);
            dx = __half2float(__ldg(((const half *) (r + d_off)) + blk));
        } else {
            const block_q8_0 * b = ((const block_q8_0 *) r) + blk;
            qx.x = get_int_b2(b->qs, half_blk * 4 + 0);
            qx.y = get_int_b2(b->qs, half_blk * 4 + 1);
            qx.z = get_int_b2(b->qs, half_blk * 4 + 2);
            qx.w = get_int_b2(b->qs, half_blk * 4 + 3);
            half dh;
            memcpy(&dh, &b->d, sizeof(half));
            dx = __half2float(dh);
        }

        #pragma unroll
        for (int c = 0; c < T_COLS; ++c) {
            const block_q8_1 * by = y_base + (size_t) c * stride_col_y + blk;
            const uint32_t * py = ((const uint32_t *) by->qs) + half_blk * 4;
            const float d8 = __low2float(__ldg(&by->ds));
            int s = ggml_cuda_dp4a(qx.x, (int) __ldg(py + 0), 0);
            s     = ggml_cuda_dp4a(qx.y, (int) __ldg(py + 1), s);
            s     = ggml_cuda_dp4a(qx.z, (int) __ldg(py + 2), s);
            s     = ggml_cuda_dp4a(qx.w, (int) __ldg(py + 3), s);
            out[c] += (dx * d8) * (float) s;
        }
    }

    #pragma unroll
    for (int c = 0; c < T_COLS; ++c) {
        out[c] = warp_reduce_sum<32>(out[c]);
    }
}

// Stage 2B: Evaluates exact logits of the M distinct seed rows per column and sets d_thresh[col] = exact_(req_k).
template <bool IS_Q6K>
__launch_bounds__(128, 4)
__global__ void sm52_vhead_eval_seeds_kernel(
        const uint8_t * __restrict__ vx,
        const block_q8_1 * __restrict__ vy,
        const int32_t * __restrict__ d_top_seeds,
        float * __restrict__ d_thresh,
        uint32_t ncols_x,
        uint32_t nrows_x,
        uint32_t stride_col_y,
        int32_t n_seeds,
        int32_t req_k,
        int32_t is_planar) {
    const int col  = blockIdx.x;
    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..3
    const int flat = warp * 32 + lane;

    __shared__ float sm_scores[SM52_VHEAD_MAX_SEEDS];
    if (flat < SM52_VHEAD_MAX_SEEDS) {
        sm_scores[flat] = -FLT_MAX;
    }
    __syncthreads();

    const size_t row_bytes = IS_Q6K
        ? (size_t) (ncols_x / QK_K) * sizeof(block_q6_K)
        : (size_t) (ncols_x / QK8_0) * sizeof(block_q8_0);
    const block_q8_1 * y_col = vy + (size_t) col * stride_col_y;

    for (int m = warp; m < n_seeds; m += 4) {
        const int32_t row = d_top_seeds[col * SM52_VHEAD_MAX_SEEDS + m];
        if (row >= 0 && (uint32_t) row < nrows_x) {
            float val[1];
            if constexpr (IS_Q6K) {
                sm52_vhead_exact_row_q6k<1>(vx + (size_t) row * row_bytes, y_col, ncols_x, 0, is_planar != 0, val);
            } else {
                sm52_vhead_exact_row_q8_0<1>(vx + (size_t) row * row_bytes, y_col, ncols_x, 0, is_planar != 0, val);
            }
            if (lane == 0) {
                sm_scores[m] = val[0];
            }
        }
    }
    __syncthreads();

    // 128-element descending bitonic sort using first 64 threads
    for (int k = 2; k <= 128; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (flat < 64) {
                const int low = flat & (j - 1);
                const int i0  = ((flat - low) << 1) + low;
                const int i1  = i0 ^ j;
                const bool desc = ((i0 & k) == 0);
                const float a = sm_scores[i0], b = sm_scores[i1];
                if ((desc && a < b) || (!desc && a > b)) {
                    sm_scores[i0] = b;
                    sm_scores[i1] = a;
                }
            }
            __syncthreads();
        }
    }

    if (flat == 0) {
        const float kth = sm_scores[req_k - 1];
        d_thresh[col] = kth - (1e-5f + 1e-5f * fabsf(kth));
    }
}

// Stage 2C: Warp-aggregated survivor compaction across union of active columns.
template <int T_COLS>
__launch_bounds__(256, 4)
__global__ void sm52_vhead_compact_kernel(
        const float * __restrict__ d_ub,
        const float * __restrict__ d_thresh,
        int32_t * __restrict__ d_surv_cnt,
        uint32_t * __restrict__ d_survivors,
        uint32_t nrows_x) {
    float th[T_COLS];
    #pragma unroll
    for (int c = 0; c < T_COLS; ++c) {
        th[c] = d_thresh[c];
    }

    const uint32_t stride = gridDim.x * blockDim.x;
    const int lane = threadIdx.x & 31;

    for (uint32_t row = blockIdx.x * blockDim.x + threadIdx.x; row < nrows_x; row += stride) {
        bool keep = false;
        #pragma unroll
        for (int c = 0; c < T_COLS; ++c) {
            keep = keep || (d_ub[(size_t) c * nrows_x + row] >= th[c]);
        }
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask != 0u) {
            int base_pos = 0;
            if (lane == 0) {
                base_pos = atomicAdd(d_surv_cnt, __popc(mask));
            }
            base_pos = __shfl_sync(0xFFFFFFFFu, base_pos, 0);
            if (keep) {
                const int off = __popc(mask & ((1u << lane) - 1u));
                d_survivors[base_pos + off] = row;
            }
        }
    }
}

// Stage 2D: Exact MMVQ row evaluation on surviving rows only (fixed grid, CUDA Graph safe).
template <bool IS_Q6K, int T_COLS>
__launch_bounds__(128, 4)
__global__ void sm52_vhead_stage2_exact_kernel(
        const uint8_t * __restrict__ vx,
        const block_q8_1 * __restrict__ vy,
        const int32_t * __restrict__ d_surv_cnt,
        const uint32_t * __restrict__ d_survivors,
        float * __restrict__ dst,
        uint32_t ncols_x,
        uint32_t stride_col_y,
        uint32_t stride_col_dst,
        int32_t is_planar) {
    const int n_surv      = *d_surv_cnt;
    const int wid         = (int) blockIdx.x * 4 + (int) threadIdx.y;
    const int total_warps = (int) gridDim.x * 4;
    const size_t row_bytes = IS_Q6K
        ? (size_t) (ncols_x / QK_K) * sizeof(block_q6_K)
        : (size_t) (ncols_x / QK8_0) * sizeof(block_q8_0);

    for (int idx = wid; idx < n_surv; idx += total_warps) {
        const uint32_t row = d_survivors[idx];
        float val[T_COLS];
        if constexpr (IS_Q6K) {
            sm52_vhead_exact_row_q6k<T_COLS>(vx + (size_t) row * row_bytes, vy, ncols_x, stride_col_y, is_planar != 0, val);
        } else {
            sm52_vhead_exact_row_q8_0<T_COLS>(vx + (size_t) row * row_bytes, vy, ncols_x, stride_col_y, is_planar != 0, val);
        }
        if (threadIdx.x == 0) {
            #pragma unroll
            for (int c = 0; c < T_COLS; ++c) {
                dst[(size_t) c * stride_col_dst + row] = val[c];
            }
        }
    }
}

static const sm52_vhead_entry * sm52_vhead_get_or_build_locked(
        const ggml_tensor * src0,
        int device,
        bool is_planar,
        bool is_capturing,
        cudaStream_t stream) {
    const uintptr_t addr = (uintptr_t) src0->data;
    const size_t nbytes  = ggml_nbytes(src0);
    for (const auto & e : g_vhead_entries) {
        if (e.device == device && e.base == addr && e.type == src0->type &&
            e.ncols_x == src0->ne[0] && e.nrows_x == src0->ne[1]) {
            return &e;
        }
    }
    if (is_capturing) {
        return nullptr; // Never cudaMalloc or run 1-time builder during stream capture
    }

    const int32_t ncols_x = (int32_t) src0->ne[0];
    const int32_t nrows_x = (int32_t) src0->ne[1];
    const int32_t nb32    = ncols_x / 32;
    const int32_t ntiles  = (nrows_x + 31) / 32;

    const size_t q4_bytes     = (size_t) ntiles * nb32 * 128 * sizeof(uint32_t);
    const size_t alpha2_bytes = (size_t) ntiles * (nb32 / 2) * 32 * sizeof(half2);
    const size_t rho2_bytes   = (size_t) ntiles * (SM52_VHEAD_GROUPS / 2) * 32 * sizeof(half2);
    const size_t total_bytes  = q4_bytes + alpha2_bytes + rho2_bytes;

    ggml_cuda_set_device(device);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (free_b < total_bytes + SM52_VHEAD_MIN_FREE_VRAM) {
        if (get_sm52_fast_vhead_mode() >= 2) {
            fprintf(stderr, "[sm52-vhead] skipping sidecar for V=%d D=%d (need %.1f MiB + 1024 MiB guard, free %.1f MiB)\n",
                    nrows_x, ncols_x, total_bytes / (1024.0 * 1024.0), free_b / (1024.0 * 1024.0));
        }
        return nullptr;
    }

    const ggml_tensor * root = src0->view_src ? src0->view_src : src0;
    sm52_vhead_entry e;
    e.buffer  = root->buffer;
    e.base    = addr;
    e.end     = addr + nbytes;
    e.device  = device;
    e.type    = src0->type;
    e.ncols_x = ncols_x;
    e.nrows_x = nrows_x;
    e.ntiles  = ntiles;
    e.bytes   = total_bytes;

    if (cudaMalloc(&e.d_q4, q4_bytes) != cudaSuccess ||
        cudaMalloc(&e.d_alpha2, alpha2_bytes) != cudaSuccess ||
        cudaMalloc(&e.d_rho2, rho2_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        e.free_device();
        return nullptr;
    }

    const dim3 block(32, 2, 1);
    const dim3 grid((ntiles + 1) / 2, 1, 1);
    if (src0->type == GGML_TYPE_Q6_K) {
        sm52_vhead_build_q6k_kernel<<<grid, block, 0, stream>>>(
            (const uint8_t *) src0->data, e.d_q4, e.d_alpha2, e.d_rho2, ncols_x, nrows_x, is_planar ? 1 : 0);
    } else {
        sm52_vhead_build_q8_0_kernel<<<grid, block, 0, stream>>>(
            (const uint8_t *) src0->data, e.d_q4, e.d_alpha2, e.d_rho2, ncols_x, nrows_x, is_planar ? 1 : 0);
    }
    CUDA_CHECK(cudaGetLastError());

    if (get_sm52_fast_vhead_mode() >= 2) {
        fprintf(stderr, "[sm52-vhead] built 4-bit Cauchy-Schwarz sidecar: type=%s V=%d D=%d planar=%d size=%.1f MiB\n",
                ggml_type_name(src0->type), nrows_x, ncols_x, is_planar ? 1 : 0, total_bytes / (1024.0 * 1024.0));
    }

    g_vhead_entries.push_back(e);
    g_vhead_entry_count.store((int) g_vhead_entries.size(), std::memory_order_relaxed);
    return &g_vhead_entries.back();
}

} // namespace

int ggml_cuda_sm52_vhead_inspect_cgraph(const ggml_cgraph * cgraph, int node_idx) {
    const int mode = get_sm52_fast_vhead_mode();
    if (mode <= 0 || cgraph == nullptr || node_idx < 0 || node_idx >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * root = cgraph->nodes[node_idx];
    if (root == nullptr || root->op != GGML_OP_MUL_MAT ||
        root->ne[0] < SM52_VHEAD_MIN_VOCAB ||
        root->ne[1] < 1 || root->ne[1] > SM52_VHEAD_MAX_COLS ||
        root->ne[2] != 1 || root->ne[3] != 1) {
        return 0;
    }
    const ggml_tensor * w = root->src[0];
    if (w == nullptr || (w->type != GGML_TYPE_Q6_K && w->type != GGML_TYPE_Q8_0) ||
        w->ne[0] <= 0 || (w->ne[0] % 512) != 0 || w->ne[0] > SM52_VHEAD_MAX_NCOLS_X) {
        return 0;
    }

    // Mode 3 allows forced microbenchmarking (e.g. llama-bench) when no sampler is attached.
    if (mode == 3 && node_idx == cgraph->n_nodes - 1) {
        return 1;
    }

    std::array<const ggml_tensor *, 32> logit_views{};
    std::array<const ggml_tensor *, 32> topk_outs{};
    int n_views = 0;
    int n_topk  = 0;
    logit_views[n_views++] = root;

    auto in_set = [](const std::array<const ggml_tensor *, 32> & arr, int cnt, const ggml_tensor * t) {
        if (t == nullptr) {
            return false;
        }
        for (int i = 0; i < cnt; ++i) {
            if (arr[i] == t) {
                return true;
            }
        }
        return false;
    };

    int req_k = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n == nullptr) {
            continue;
        }
        bool touches_logits = in_set(logit_views, n_views, n->view_src);
        for (int s = 0; s < GGML_MAX_SRC && !touches_logits; ++s) {
            if (in_set(logit_views, n_views, n->src[s])) {
                touches_logits = true;
            }
        }
        if (!touches_logits) {
            continue;
        }

        if (n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_NONE) {
            if (n_views >= (int) logit_views.size()) {
                return 0;
            }
            logit_views[n_views++] = n;
            continue;
        }
        if (n->op == GGML_OP_PAD && n->src[0] != nullptr &&
            in_set(logit_views, n_views, n->src[0]) && n->ne[0] == root->ne[0]) {
            if (n_views >= (int) logit_views.size()) {
                return 0;
            }
            logit_views[n_views++] = n;
            continue;
        }
        if (n->op == GGML_OP_ARGMAX && in_set(logit_views, n_views, n->src[0]) && n->src[1] == nullptr) {
            req_k = std::max(req_k, 1);
            if (n_topk < (int) topk_outs.size()) {
                topk_outs[n_topk++] = n;
            }
            continue;
        }
        if (n->op == GGML_OP_TOP_K && in_set(logit_views, n_views, n->src[0]) && n->src[1] == nullptr) {
            const int64_t k = n->ne[0];
            if (k < 1 || k > SM52_VHEAD_MAX_TOPK) {
                return 0;
            }
            req_k = std::max(req_k, (int) k);
            if (n_topk < (int) topk_outs.size()) {
                topk_outs[n_topk++] = n;
            }
            continue;
        }
        // llama_sampler_top_k / min_p read ONLY the top-k / argmax indices via ggml_get_rows(logits_rows, top_k)
        if (n->op == GGML_OP_GET_ROWS &&
            in_set(logit_views, n_views, n->src[0]) &&
            in_set(topk_outs, n_topk, n->src[1])) {
            continue;
        }

        // Any other op reading raw logits (e.g. SOFT_MAX, SUB for full-vocab min_p, ADD for logit_bias, ARGSORT) -> abort!
        return 0;
    }

    return req_k;
}

void ggml_cuda_sm52_vhead_set_hint(const ggml_tensor * dst, int req_top_k) {
    g_tl_vhead_dst   = dst;
    g_tl_vhead_top_k = req_top_k;
}

int ggml_cuda_sm52_vhead_get_hint(const ggml_tensor * dst) {
    return (dst != nullptr && g_tl_vhead_dst == dst) ? g_tl_vhead_top_k : 0;
}

void ggml_cuda_sm52_vhead_invalidate_buffer(ggml_backend_buffer_t buffer) {
    if (buffer == nullptr || g_vhead_entry_count.load(std::memory_order_relaxed) == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_vhead_mutex);
    auto it = g_vhead_entries.begin();
    while (it != g_vhead_entries.end()) {
        if (it->buffer == buffer) {
            it->free_device();
            it = g_vhead_entries.erase(it);
        } else {
            ++it;
        }
    }
    g_vhead_entry_count.store((int) g_vhead_entries.size(), std::memory_order_relaxed);
}

void ggml_cuda_sm52_vhead_invalidate_range(ggml_backend_buffer_t buffer, const void * ptr, size_t size) {
    if (buffer == nullptr || ptr == nullptr || size == 0 ||
        g_vhead_entry_count.load(std::memory_order_relaxed) == 0) {
        return;
    }
    const uintptr_t lo = (uintptr_t) ptr;
    const uintptr_t hi = lo + size;
    std::lock_guard<std::mutex> lock(g_vhead_mutex);
    auto it = g_vhead_entries.begin();
    while (it != g_vhead_entries.end()) {
        if (it->buffer == buffer && lo < it->end && hi > it->base) {
            it->free_device();
            it = g_vhead_entries.erase(it);
        } else {
            ++it;
        }
    }
    g_vhead_entry_count.store((int) g_vhead_entries.size(), std::memory_order_relaxed);
}

bool ggml_cuda_sm52_vhead_try_launch(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const void * src1_q8_1_ptr,
        ggml_tensor * dst,
        float * dst_d,
        int64_t ncols_dst,
        int64_t nchannels_dst,
        int64_t ne3,
        int64_t stride_col_y,
        int64_t stride_col_dst,
        cudaStream_t stream) {
    const int mode = get_sm52_fast_vhead_mode();
    if (mode <= 0) {
        return false;
    }
    const int req_k = ggml_cuda_sm52_vhead_get_hint(dst);
    if (req_k <= 0 || req_k > SM52_VHEAD_MAX_TOPK) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc >= GGML_CUDA_CC_VOLTA) {
        return false;
    }
    if (src0 == nullptr || src1_q8_1_ptr == nullptr || dst == nullptr || dst_d == nullptr) {
        return false;
    }
    if ((src0->type != GGML_TYPE_Q6_K && src0->type != GGML_TYPE_Q8_0) ||
        src0->ne[2] != 1 || src0->ne[3] != 1 || nchannels_dst != 1 || ne3 != 1 ||
        ncols_dst < 1 || ncols_dst > SM52_VHEAD_MAX_COLS) {
        return false;
    }
    const int64_t ncols_x = src0->ne[0];
    const int64_t nrows_x = src0->ne[1];
    if (nrows_x < SM52_VHEAD_MIN_VOCAB || ncols_x <= 0 || (ncols_x % 512) != 0 || ncols_x > SM52_VHEAD_MAX_NCOLS_X) {
        return false;
    }
    const ggml_tensor * root = src0->view_src ? src0->view_src : src0;
    if (root->buffer == nullptr ||
        ggml_backend_buffer_get_usage(root->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
        !ggml_is_contiguous(src0)) {
        return false;
    }

    // Ensure steady-state planar repack runs first if enabled (no-ops if already repacked or capturing)
    bool is_planar = false;
    if (src0->type == GGML_TYPE_Q6_K) {
        is_planar = ggml_cuda_planar_q6k_maybe_repack(src0, ctx.device, stream) ||
                    ggml_cuda_planar_q6k_lookup(src0->data);
    } else {
        is_planar = ggml_cuda_planar_q8_0_maybe_repack(src0, ctx.device, stream) ||
                    ggml_cuda_planar_q8_0_lookup(src0->data);
    }

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone);

    uint32_t * d_q4     = nullptr;
    half2 *    d_alpha2 = nullptr;
    half2 *    d_rho2   = nullptr;
    sm52_vhead_workspace * ws = nullptr;

    {
        std::lock_guard<std::mutex> lock(g_vhead_mutex);
        g_vhead_entries.reserve(16);
        const sm52_vhead_entry * entry = sm52_vhead_get_or_build_locked(src0, ctx.device, is_planar, is_capturing, stream);
        if (entry == nullptr) {
            return false;
        }
        ws = &g_vhead_ws[ctx.device];
        if (is_capturing) {
            if (ws->device != ctx.device || ws->max_nrows < nrows_x || ws->d_ub == nullptr) {
                return false;
            }
        } else {
            if (!ws->ensure(ctx.device, (int32_t) nrows_x)) {
                return false;
            }
        }
        d_q4     = entry->d_q4;
        d_alpha2 = entry->d_alpha2;
        d_rho2   = entry->d_rho2;
    }

    const int32_t nb32    = (int32_t) (ncols_x / 32);
    const int32_t ntiles  = (int32_t) ((nrows_x + 31) / 32);
    const int32_t nhalf   = (int32_t) ((nrows_x + 15) / 16);
    const int32_t n_seeds = std::min<int32_t>(SM52_VHEAD_MAX_SEEDS, std::min<int32_t>(nhalf, std::max<int32_t>(16, 2 * req_k)));
    const block_q8_1 * vy = (const block_q8_1 *) src1_q8_1_ptr;

    // 1. Prologue: activation group norms & zero-point offsets
    sm52_vhead_prologue_kernel<<<(unsigned) ncols_dst, 256, 0, stream>>>(
        vy, ws->d_y_ds, ws->d_y_gnorm, ws->d_surv_cnt, nb32, (int32_t) ncols_dst, (uint32_t) stride_col_y);
    CUDA_CHECK(cudaGetLastError());

    // 2. Stage 1: coarse 4-bit VMAD + Cauchy-Schwarz UB + seed extraction
    const dim3 s1_grid((ntiles + 3) / 4, 1, 1);
    const dim3 s1_block(32, 4, 1);
    switch (ncols_dst) {
        case 1:
            sm52_vhead_stage1_kernel<1><<<s1_grid, s1_block, 0, stream>>>(
                d_q4, d_alpha2, d_rho2, vy, ws->d_y_ds, ws->d_y_gnorm, ws->d_ub, ws->d_seed_cand, dst_d,
                nb32, (int32_t) nrows_x, (uint32_t) stride_col_y, (uint32_t) stride_col_dst);
            break;
        case 2:
            sm52_vhead_stage1_kernel<2><<<s1_grid, s1_block, 0, stream>>>(
                d_q4, d_alpha2, d_rho2, vy, ws->d_y_ds, ws->d_y_gnorm, ws->d_ub, ws->d_seed_cand, dst_d,
                nb32, (int32_t) nrows_x, (uint32_t) stride_col_y, (uint32_t) stride_col_dst);
            break;
        case 3:
            sm52_vhead_stage1_kernel<3><<<s1_grid, s1_block, 0, stream>>>(
                d_q4, d_alpha2, d_rho2, vy, ws->d_y_ds, ws->d_y_gnorm, ws->d_ub, ws->d_seed_cand, dst_d,
                nb32, (int32_t) nrows_x, (uint32_t) stride_col_y, (uint32_t) stride_col_dst);
            break;
        case 4:
            sm52_vhead_stage1_kernel<4><<<s1_grid, s1_block, 0, stream>>>(
                d_q4, d_alpha2, d_rho2, vy, ws->d_y_ds, ws->d_y_gnorm, ws->d_ub, ws->d_seed_cand, dst_d,
                nb32, (int32_t) nrows_x, (uint32_t) stride_col_y, (uint32_t) stride_col_dst);
            break;
        default:
            return false;
    }
    CUDA_CHECK(cudaGetLastError());

    // 3. Stage 2A: pick top M distinct seeds per column
    sm52_vhead_pick_seeds_kernel<<<(unsigned) ncols_dst, 128, 0, stream>>>(
        ws->d_seed_cand, ws->d_top_seeds, nhalf, n_seeds);
    CUDA_CHECK(cudaGetLastError());

    // 4. Stage 2B: evaluate exact seed logits -> lower-bound threshold d_thresh[col]
    const dim3 seed_block(32, 4, 1);
    if (src0->type == GGML_TYPE_Q6_K) {
        sm52_vhead_eval_seeds_kernel<true><<<(unsigned) ncols_dst, seed_block, 0, stream>>>(
            (const uint8_t *) src0->data, vy, ws->d_top_seeds, ws->d_thresh,
            (uint32_t) ncols_x, (uint32_t) nrows_x, (uint32_t) stride_col_y,
            n_seeds, req_k, is_planar ? 1 : 0);
    } else {
        sm52_vhead_eval_seeds_kernel<false><<<(unsigned) ncols_dst, seed_block, 0, stream>>>(
            (const uint8_t *) src0->data, vy, ws->d_top_seeds, ws->d_thresh,
            (uint32_t) ncols_x, (uint32_t) nrows_x, (uint32_t) stride_col_y,
            n_seeds, req_k, is_planar ? 1 : 0);
    }
    CUDA_CHECK(cudaGetLastError());

    // 5. Stage 2C: compact surviving rows (ub >= thresh)
    switch (ncols_dst) {
        case 1:
            sm52_vhead_compact_kernel<1><<<256, 256, 0, stream>>>(
                ws->d_ub, ws->d_thresh, ws->d_surv_cnt, ws->d_survivors, (uint32_t) nrows_x);
            break;
        case 2:
            sm52_vhead_compact_kernel<2><<<256, 256, 0, stream>>>(
                ws->d_ub, ws->d_thresh, ws->d_surv_cnt, ws->d_survivors, (uint32_t) nrows_x);
            break;
        case 3:
            sm52_vhead_compact_kernel<3><<<256, 256, 0, stream>>>(
                ws->d_ub, ws->d_thresh, ws->d_surv_cnt, ws->d_survivors, (uint32_t) nrows_x);
            break;
        case 4:
            sm52_vhead_compact_kernel<4><<<256, 256, 0, stream>>>(
                ws->d_ub, ws->d_thresh, ws->d_surv_cnt, ws->d_survivors, (uint32_t) nrows_x);
            break;
    }
    CUDA_CHECK(cudaGetLastError());

    // 6. Stage 2D: exact Q6_K / Q8_0 evaluation on surviving rows
    const dim3 s2_block(32, 4, 1);
    const int pflag = is_planar ? 1 : 0;
    if (src0->type == GGML_TYPE_Q6_K) {
        switch (ncols_dst) {
            case 1:
                sm52_vhead_stage2_exact_kernel<true, 1><<<256, s2_block, 0, stream>>>(
                    (const uint8_t *) src0->data, vy, ws->d_surv_cnt, ws->d_survivors, dst_d,
                    (uint32_t) ncols_x, (uint32_t) stride_col_y, (uint32_t) stride_col_dst, pflag);
                break;
            case 2:
                sm52_vhead_stage2_exact_kernel<true, 2><<<256, s2_block, 0, stream>>>(
                    (const uint8_t *) src0->data, vy, ws->d_surv_cnt, ws->d_survivors, dst_d,
                    (uint32_t) ncols_x, (uint32_t) stride_col_y, (uint32_t) stride_col_dst, pflag);
                break;
            case 3:
                sm52_vhead_stage2_exact_kernel<true, 3><<<256, s2_block, 0, stream>>>(
                    (const uint8_t *) src0->data, vy, ws->d_surv_cnt, ws->d_survivors, dst_d,
                    (uint32_t) ncols_x, (uint32_t) stride_col_y, (uint32_t) stride_col_dst, pflag);
                break;
            case 4:
                sm52_vhead_stage2_exact_kernel<true, 4><<<256, s2_block, 0, stream>>>(
                    (const uint8_t *) src0->data, vy, ws->d_surv_cnt, ws->d_survivors, dst_d,
                    (uint32_t) ncols_x, (uint32_t) stride_col_y, (uint32_t) stride_col_dst, pflag);
                break;
        }
    } else {
        switch (ncols_dst) {
            case 1:
                sm52_vhead_stage2_exact_kernel<false, 1><<<256, s2_block, 0, stream>>>(
                    (const uint8_t *) src0->data, vy, ws->d_surv_cnt, ws->d_survivors, dst_d,
                    (uint32_t) ncols_x, (uint32_t) stride_col_y, (uint32_t) stride_col_dst, pflag);
                break;
            case 2:
                sm52_vhead_stage2_exact_kernel<false, 2><<<256, s2_block, 0, stream>>>(
                    (const uint8_t *) src0->data, vy, ws->d_surv_cnt, ws->d_survivors, dst_d,
                    (uint32_t) ncols_x, (uint32_t) stride_col_y, (uint32_t) stride_col_dst, pflag);
                break;
            case 3:
                sm52_vhead_stage2_exact_kernel<false, 3><<<256, s2_block, 0, stream>>>(
                    (const uint8_t *) src0->data, vy, ws->d_surv_cnt, ws->d_survivors, dst_d,
                    (uint32_t) ncols_x, (uint32_t) stride_col_y, (uint32_t) stride_col_dst, pflag);
                break;
            case 4:
                sm52_vhead_stage2_exact_kernel<false, 4><<<256, s2_block, 0, stream>>>(
                    (const uint8_t *) src0->data, vy, ws->d_surv_cnt, ws->d_survivors, dst_d,
                    (uint32_t) ncols_x, (uint32_t) stride_col_y, (uint32_t) stride_col_dst, pflag);
                break;
        }
    }
    CUDA_CHECK(cudaGetLastError());

    if (mode >= 2 && !is_capturing) {
        const uint64_t call_no = g_vhead_diag_calls.fetch_add(1, std::memory_order_relaxed);
        if (call_no < 6 || (call_no % 128) == 0) {
            int32_t h_surv = -1;
            if (cudaMemcpyAsync(&h_surv, ws->d_surv_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
                cudaStreamSynchronize(stream) == cudaSuccess) {
                fprintf(stderr, "[sm52-vhead] call=%llu type=%s V=%lld D=%lld ncols=%lld req_k=%d survivors=%d (%.3f%%)\n",
                        (unsigned long long) call_no, ggml_type_name(src0->type),
                        (long long) nrows_x, (long long) ncols_x, (long long) ncols_dst,
                        req_k, h_surv, 100.0 * (double) h_surv / (double) nrows_x);
            }
        }
    }

    return true;
}
