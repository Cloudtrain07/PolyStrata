// src/poly/npu_xdna_bridge.cu - HIP kernels bridging FP16 activations <-> XDNA 2 BFP16/BF16 zero-copy BOs.
#if defined(STRATA_POLY_HIP_F16_WMMA) && defined(__linux__)

#include "npu_xdna_linear.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::poly {

namespace {

// Round-to-nearest-even (conv_even) encoder for 8 floats -> 9-byte bfp16ebs8 block [exp, m0..m7].
__device__ __forceinline__ void encode_bfp8_conv_even(const float v[8], uint8_t out9[9]) {
    uint32_t max_exp = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t b = __float_as_uint(v[i]);
        const uint32_t e = (b >> 23) & 0xFFu;
        if (e > max_exp) max_exp = e;
    }
    if (max_exp == 0u || max_exp >= 254u) {
        out9[0] = static_cast<uint8_t>(max_exp >= 254u ? 254u : 0u);
#pragma unroll
        for (int i = 0; i < 8; ++i) out9[1 + i] = 0u;
        return;
    }
    const int inv_exp = 260 - static_cast<int>(max_exp);
    float inv_scale = (inv_exp >= 1 && inv_exp <= 254)
        ? __uint_as_float(static_cast<uint32_t>(inv_exp) << 23)
        : ldexpf(1.0f, 133 - static_cast<int>(max_exp));

    int q[8];
    bool carry = false;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qi = static_cast<int>(rintf(v[i] * inv_scale));
        if (qi > 127) carry = true;
        q[i] = qi;
    }
    if (carry) {
        ++max_exp;
        inv_scale *= 0.5f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int qi = static_cast<int>(rintf(v[i] * inv_scale));
            if (qi > 127) qi = 127;
            if (qi < -128) qi = -128;
            q[i] = qi;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (q[i] < -128) q[i] = -128;
        }
    }
    out9[0] = static_cast<uint8_t>(max_exp);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out9[1 + i] = static_cast<uint8_t>(static_cast<int8_t>(q[i]));
    }
}

// Packs FP16 X[m_real, K] (stride x_stride_h halves, starting at k_off) into universal K=2048, M=2048
// zero-pop_seek 16-row paired breuse bfp16ebs8 layout:
//   [r:8][i:4][kt:16][yp:4][subX:16][subY2:2][row8:8][9 bytes]
// Grid: (2048), Block: (256) = 32 blocks of 8 threads each.
__global__ __launch_bounds__(256)
void hip_npu_pack_a_f16_k2048_kernel(const __half* __restrict__ x_f16,
                                     uint8_t* __restrict__ dst_bfp,
                                     int m_real, int x_stride_h, int k_off, int k_valid) {
    const int blk_in_tg = static_cast<int>(threadIdx.x) >> 3;
    const int row8      = static_cast<int>(threadIdx.x) & 7;
    const int blk_idx   = static_cast<int>(blockIdx.x) * 32 + blk_in_tg;

    int rem = blk_idx;
    const int subY2 = rem & 1;  rem >>= 1;
    const int subX  = rem & 15; rem >>= 4;
    const int yp    = rem & 3;  rem >>= 2;
    const int kt    = rem & 15; rem >>= 4;
    const int i     = rem & 3;  rem >>= 2;
    const int r     = rem;

    const int row = ((r * 4 + i) * 4 + yp) * 16 + subY2 * 8 + row8;
    const int col = kt * 128 + subX * 8;

    float v[8];
    if (row < m_real && col < k_valid) {
        const __half* src = x_f16 + static_cast<size_t>(row) * static_cast<size_t>(x_stride_h) +
                            static_cast<size_t>(k_off + col);
        const uint4 raw = *reinterpret_cast<const uint4*>(src);
        const float2 f0 = __half22float2(__builtin_bit_cast(__half2, raw.x));
        const float2 f1 = __half22float2(__builtin_bit_cast(__half2, raw.y));
        const float2 f2 = __half22float2(__builtin_bit_cast(__half2, raw.z));
        const float2 f3 = __half22float2(__builtin_bit_cast(__half2, raw.w));
        v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
        v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
    } else {
#pragma unroll
        for (int t = 0; t < 8; ++t) v[t] = 0.0f;
    }

    uint8_t out9[9];
    encode_bfp8_conv_even(v, out9);

    __shared__ __attribute__((aligned(16))) uint8_t smem[32 * 72];
    uint8_t* slot = smem + blk_in_tg * 72 + row8 * 9;
#pragma unroll
    for (int b = 0; b < 9; ++b) slot[b] = out9[b];
    __syncthreads();

    uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst_bfp + static_cast<size_t>(blockIdx.x) * 32u * 72u);
    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(smem);
    for (int idx = static_cast<int>(threadIdx.x); idx < 32 * 18; idx += 256) {
        dst32[idx] = src32[idx];
    }
}

// Coalesced LDS-staged unpack of breuse tiled bfloat16 output C -> row-major FP32 dst[m_real, ldy].
__global__ __launch_bounds__(256)
void hip_npu_unpack_c_bf16_to_f32_kernel(const uint16_t* __restrict__ c0,
                                         float* __restrict__ dst,
                                         int m_real, int n_cols, int64_t ldy, int col_off) {
    const int n_tiles_n = n_cols >> 6;
    const int blk_n     = static_cast<int>(blockIdx.x) % n_tiles_n;
    const int blk_m16   = static_cast<int>(blockIdx.x) / n_tiles_n;
    const int blk_m64   = blk_m16 >> 2;
    const int sub_y2    = blk_m16 & 3;

    const size_t tile64_base = (static_cast<size_t>(blk_n) * 32u + static_cast<size_t>(blk_m64)) << 12;
    const size_t strip_base  = tile64_base + static_cast<size_t>(sub_y2 * 2) * 512u;

    const uint2 v0 = reinterpret_cast<const uint2*>(c0 + strip_base)[threadIdx.x];
    const float f0 = __uint_as_float((v0.x & 0xFFFFu) << 16);
    const float f1 = __uint_as_float(v0.x & 0xFFFF0000u);
    const float f2 = __uint_as_float((v0.y & 0xFFFFu) << 16);
    const float f3 = __uint_as_float(v0.y & 0xFFFF0000u);

    const int blk     = static_cast<int>(threadIdx.x) >> 4;
    const int y_loc   = blk >> 3;
    const int x8      = blk & 7;
    const int in_blk4 = static_cast<int>(threadIdx.x) & 15;
    const int row8    = in_blk4 >> 1;
    const int col4    = in_blk4 & 1;

    __shared__ float smem[16][64 + 4];
    const int lr = y_loc * 8 + row8;
    const int lc = x8 * 8 + col4 * 4;
    smem[lr][lc + 0] = f0;
    smem[lr][lc + 1] = f1;
    smem[lr][lc + 2] = f2;
    smem[lr][lc + 3] = f3;
    __syncthreads();

    const int wr = static_cast<int>(threadIdx.x) >> 4;
    const int wc = (static_cast<int>(threadIdx.x) & 15) * 4;
    const int gr = blk_m16 * 16 + wr;
    if (gr < m_real) {
        const float4 out4 = make_float4(smem[wr][wc], smem[wr][wc + 1], smem[wr][wc + 2], smem[wr][wc + 3]);
        *reinterpret_cast<float4*>(
            dst + static_cast<size_t>(gr) * static_cast<size_t>(ldy) + static_cast<size_t>(col_off + blk_n * 64 + wc)) =
            out4;
    }
}

}  // namespace

void hip_npu_pack_a_f16(const void* x_f16, void* dst_bfp, int m_real, int x_stride_h,
                        int k_off, int k_valid, void* stream) {
    hipLaunchKernelGGL(hip_npu_pack_a_f16_k2048_kernel, dim3(2048), dim3(256), 0, static_cast<hipStream_t>(stream),
                       static_cast<const __half*>(x_f16), static_cast<uint8_t*>(dst_bfp),
                       m_real, x_stride_h, k_off, k_valid);
    if (const hipError_t e = hipGetLastError(); e != hipSuccess) {
        throw std::runtime_error(std::string("hip_npu_pack_a_f16: ") + hipGetErrorString(e));
    }
}

void hip_npu_unpack_c_bf16_to_f32(const void* c_tiled_bf16, float* dst,
                                  int m_real, int n_cols, int64_t ldy, int col_off, void* stream) {
    const int grid = 128 * (n_cols >> 6);
    hipLaunchKernelGGL(hip_npu_unpack_c_bf16_to_f32_kernel, dim3(grid), dim3(256), 0, static_cast<hipStream_t>(stream),
                       static_cast<const uint16_t*>(c_tiled_bf16), dst, m_real, n_cols, ldy, col_off);
    if (const hipError_t e = hipGetLastError(); e != hipSuccess) {
        throw std::runtime_error(std::string("hip_npu_unpack_c_bf16_to_f32: ") + hipGetErrorString(e));
    }
}

}  // namespace strata::poly

#endif
