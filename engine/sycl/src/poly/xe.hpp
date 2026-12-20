// engine/sycl/src/poly/xe.hpp - the Xe dpas and 2D block load built-ins, for mmvq.cpp and blas.cpp.
#pragma once

#include "xe_caps.hpp"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstdlib>
#include <string>

// Xe built-ins, as SYCL-TLA's SPIR-V path declares them (cute/arch/mma_xe_legacy_spirv.hpp, copy_xe_legacy_spirv.hpp):
// the fp16 dpas of 8 x 16 x 16 with float sums, and the 2D block load of 8 rows x 2 x 16 halves.  Operands, for a
// sub-group of 16: a, lane k holds A[r][k] in element r; b, lane n holds (B[2i][n], B[2i+1][n]) in int i; the sums,
// lane n holds C[r][n] in element r.  The same dpas as joint_matrix_mad, so the same bits.
namespace strata::poly::xe {
typedef short s8v __attribute__((ext_vector_type(8)));
typedef int i8v __attribute__((ext_vector_type(8)));
typedef float f8v __attribute__((ext_vector_type(8)));
typedef unsigned short u16x16 __attribute__((ext_vector_type(16)));
typedef int i2v __attribute__((ext_vector_type(2)));
// 4 and 2 dwords at a 4-byte aligned address: one load a lane of 16 or 8 bytes
typedef uint32_t u4a __attribute__((ext_vector_type(4), aligned(4)));
typedef uint32_t u2a __attribute__((ext_vector_type(2), aligned(4)));
constexpr int kFp16AB = 0x400 | 0x800;   // MatrixAFp16INTEL | MatrixBFp16INTEL

// #775: runtime Intel GPU generation & SG16 DPAS capability probe so Xe2-only 2D block I/O / SG16 DPAS kernels
// never run on Intel Arc Alchemist (DG2 / ACM-G10/G11/G12) where IGC rejects SPV_INTEL_2d_block_io.
inline xe_caps::IntelGpuGen detect_intel_gen(const sycl::device& d) {
    if (!d.is_gpu()) return xe_caps::IntelGpuGen::Unknown;
    if (const int o = xe_caps::parse_intel_gen_override(std::getenv("STRATA_INTEL_GEN")); o >= 0)
        return (xe_caps::IntelGpuGen) o;
    try {
        namespace exp = sycl::ext::oneapi::experimental;
        const auto a = d.get_info<exp::info::device::architecture>();
        if (a == exp::architecture::intel_gpu_bmg_g21 || a == exp::architecture::intel_gpu_bmg_g31)
            return xe_caps::IntelGpuGen::Battlemage;
        if (a == exp::architecture::intel_gpu_acm_g10 || a == exp::architecture::intel_gpu_acm_g11 ||
            a == exp::architecture::intel_gpu_acm_g12)
            return xe_caps::IntelGpuGen::Alchemist;
    } catch (...) {
    }
    try {
        const std::string name = d.get_info<sycl::info::device::name>();
        return xe_caps::classify_intel_gpu_name(name.c_str());
    } catch (...) {
        return xe_caps::IntelGpuGen::Unknown;
    }
}

inline bool has_sg16_dpas(const sycl::device& d) {
    try {
        for (const auto& c : d.get_info<sycl::ext::oneapi::experimental::info::device::matrix_combinations>()) {
            if (c.nsize == 16) return true;
        }
    } catch (...) {
    }
    return false;
}

inline bool has_2d_block_io(const sycl::device& d) {
    return xe_caps::xe2_2d_block_supported(detect_intel_gen(d), has_sg16_dpas(d));
}
}
#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL strata::poly::xe::f8v __spirv_SubgroupMatrixMultiplyAccumulateINTEL(int32_t, strata::poly::xe::s8v,
                                                                                  strata::poly::xe::i8v,
                                                                                  strata::poly::xe::f8v, int32_t);
SYCL_EXTERNAL __attribute__((convergent)) void __spirv_Subgroup2DBlockLoadINTEL(
    int element_size, int block_width, int block_height, int block_count, const void* base, int width_bytes, int height,
    int pitch_bytes, strata::poly::xe::i2v coord, void* dst);
SYCL_EXTERNAL __attribute__((convergent)) void __spirv_Subgroup2DBlockLoadTransposeINTEL(
    int element_size, int block_width, int block_height, int block_count, const void* base, int width_bytes, int height,
    int pitch_bytes, strata::poly::xe::i2v coord, void* dst);
SYCL_EXTERNAL __attribute__((convergent)) void __spirv_Subgroup2DBlockLoadTransformINTEL(   // VNNI: rows in pairs
    int element_size, int block_width, int block_height, int block_count, const void* base, int width_bytes, int height,
    int pitch_bytes, strata::poly::xe::i2v coord, void* dst);
#else   // the host compiles the kernels' bodies too; never called there
inline strata::poly::xe::f8v __spirv_SubgroupMatrixMultiplyAccumulateINTEL(int32_t, strata::poly::xe::s8v, strata::poly::xe::i8v,
                                                                           strata::poly::xe::f8v c, int32_t) { std::abort(); return c; }
inline void __spirv_Subgroup2DBlockLoadINTEL(int, int, int, int, const void*, int, int, int, strata::poly::xe::i2v, void*) {
    std::abort();
}
inline void __spirv_Subgroup2DBlockLoadTransposeINTEL(int, int, int, int, const void*, int, int, int, strata::poly::xe::i2v, void*) {
    std::abort();
}
inline void __spirv_Subgroup2DBlockLoadTransformINTEL(int, int, int, int, const void*, int, int, int, strata::poly::xe::i2v, void*) {
    std::abort();
}
#endif
