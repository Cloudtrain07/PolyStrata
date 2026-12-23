// src/poly/npu_xdna_linear.hpp - AMD XDNA 2 (AIE2P / Strix Halo) BFP16 Dense Linear Offload Engine.
// Supports zero-unpack heterogeneous GPU + NPU prefill overlap for Qwen4-35B-A3B:
//   - Bit 0 (1): GDN Z projection [M, 2048] x [2048, 4096] overlapped with GPU QKV [8192]
//   - Bit 1 (2): QSA Gate projection [M, 2048] x [2048, 4096] overlapped with GPU QKV [5120] + QSA Score/TopK
//   - Bit 2 (4): Shared Expert (sh_gate+sh_up [1024] -> CPU SwiGLU+pack -> sh_down [2048]) overlapped with GPU Routed MoE
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#include <hip/hip_runtime.h>
#endif

namespace strata::poly {

// ---- Device-side zero-unpack tiled BF16 loaders (universal M_pad=2048, m=64, n=64 breuse layout) ----
// Tile layout: [col_tile64 = col>>6][row_tile64 = row>>6][y8 = (row>>3)&7][x8 = (col>>3)&7][row8 = row&7][col8 = col&7]
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
__device__ __forceinline__ size_t npu_xdna_bf16_offset(int row, int col) {
    return ((((size_t) (col >> 6) * 32u + (size_t) (row >> 6)) << 12) +
            ((size_t) (((row >> 3) & 7) * 8 + ((col >> 3) & 7)) << 6) +
            (size_t) ((row & 7) * 8 + (col & 7)));
}

__device__ __forceinline__ float npu_xdna_load_bf16_1(const uint16_t* __restrict__ tiled_bf16, int row, int col) {
    const uint16_t h = tiled_bf16[npu_xdna_bf16_offset(row, col)];
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

// Requires (col & 3) == 0: loads 4 contiguous bfloat16s inside one 8x8 block in a single 64-bit uint2 load.
__device__ __forceinline__ float4 npu_xdna_load_bf16_4(const uint16_t* __restrict__ tiled_bf16, int row, int col) {
    const size_t off = npu_xdna_bf16_offset(row, col);
    const uint2 raw = *reinterpret_cast<const uint2*>(tiled_bf16 + off);
    return make_float4(__uint_as_float((raw.x & 0xFFFFu) << 16),
                       __uint_as_float(raw.x & 0xFFFF0000u),
                       __uint_as_float((raw.y & 0xFFFFu) << 16),
                       __uint_as_float(raw.y & 0xFFFF0000u));
}
#endif

// ---- HIP bridge kernels (npu_xdna_bridge.cu) ----
#if defined(STRATA_POLY_HIP_F16_WMMA) && defined(__linux__)
void hip_npu_pack_a_f16(const void* x_f16, void* dst_bfp, int m_real, int x_stride_h,
                        int k_off, int k_valid, void* stream);
void hip_npu_unpack_c_bf16_to_f32(const void* c_tiled_bf16, float* dst,
                                  int m_real, int n_cols, int64_t ldy, int col_off, void* stream);

// ---- Runtime switches (STRATA_POLY_HIP_NPU / STRATA_POLY_HIP_NPU_MASK) ----
bool hip_npu_enabled();
int hip_npu_mask();

// ---- Per-Engine XDNA 2 NPU Linear Coordinator ----
class XdnaLinearEngine {
public:
    static constexpr int kMPad = 2048;
    static constexpr int kKChunk = 2048;
    static constexpr int kMinRows = 1536;

    // Bitmask targets
    static constexpr int kMaskGdnZ  = 1;
    static constexpr int kMaskQsaG  = 2;
    static constexpr int kMaskShExp = 4;

    XdnaLinearEngine();
    ~XdnaLinearEngine();

    XdnaLinearEngine(const XdnaLinearEngine&) = delete;
    XdnaLinearEngine& operator=(const XdnaLinearEngine&) = delete;

    // Attempt to load libstrata_xdna_npu.so, open /dev/accel/accel0, load xclbin + insts, and allocate shared BOs.
    bool init(int n_layers);
    bool active() const noexcept;

    // Register & pre-pack Q8_0 device weights (called once during Qwen4::prepare_lm_head()).
    // Copies Q8_0 from GPU to host scratch and encodes in parallel across CPU threads into persistent NPU BOs.
    bool register_gdn_z(int il, const void* w_qkv_gate_dev, int n_qkv, int n_z, int k_in, void* stream);
    bool register_qsa_gate(int il, const void* w_q_dev, int n_head, int head_dim, int k_in, void* stream);
    bool register_shexp(int il, const void* w_gate_dev, const void* w_up_dev, const void* w_down_dev,
                        int n_ff, int n_embd, void* stream);

    bool has_gdn_z(int il) const noexcept;
    bool has_qsa_gate(int il) const noexcept;
    bool has_shexp(int il) const noexcept;

    // Target 1: Launch GDN Z [rows, 2048] x [2048, 4096] asynchronously on NPU.
    // Packs `x_f16` on `pack_stream` (e.g. side_st_), records event, and submits NPU job to background worker.
    bool submit_gdn_z(int il, const void* x_f16, int rows, int x_stride_h, void* pack_stream);
    // Wait for GDN Z completion + FROM sync. Returns GPU pointer to tiled BF16 output [2048, 4096].
    const uint16_t* wait_gdn_z();

    // Target 2: Launch QSA Gate [rows, 2048] x [2048, 4096] asynchronously on NPU.
    bool submit_qsa_gate(int il, const void* x_f16, int rows, int x_stride_h, void* pack_stream);
    // Wait for QSA Gate completion + FROM sync. Returns GPU pointer to tiled BF16 output [2048, 4096].
    const uint16_t* wait_qsa_gate();

    // Target 3: Launch full Shared Expert (sh_gate+up -> CPU parallel SwiGLU+clamp+pack -> sh_down) asynchronously.
    // Uses double-buffered sh_down output BOs so deferred HcCombineMoeF16 in layer il+1 never races with layer il+1.
    bool submit_shexp(int il, const void* x_f16, int rows, int x_stride_h, float clamp_limit, void* pack_stream);
    // Wait for Shared Expert completion + FROM sync. Returns GPU pointer to tiled BF16 sh_down output [2048, 2048].
    const uint16_t* wait_shexp();

    // Pre-warm XDNA 2 firmware / PDI once during model load so the first prompt chunk pays zero wakeup tax.
    void warmup();

    // Print summary stats (bytes pre-packed, registered layers).
    void log_summary() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// Per-Engine registry (keyed by `const Engine*`, same pattern as Q4HipRes16State).
void npu_xdna_register_engine(const void* engine_key, XdnaLinearEngine* eng);
XdnaLinearEngine* npu_xdna_find_engine(const void* engine_key);
void npu_xdna_unregister_engine(const void* engine_key);
#endif

}  // namespace strata::poly
