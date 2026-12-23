// src/poly/npu_xdna_abi.h - Pure-C runtime ABI between strata-poly and optional libstrata_xdna_npu.so.
// Keeps strata-poly free of compile-time and link-time XRT dependencies.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define STRATA_XDNA_ABI_VERSION 1

typedef struct StrataXdnaDev_s* StrataXdnaDev;
typedef struct StrataXdnaBo_s* StrataXdnaBo;

// Instruction slot IDs matching universal K=2048, M=2048 breuse xclbin.
enum StrataXdnaInstSlot {
    STRATA_XDNA_INST_N1024 = 0,
    STRATA_XDNA_INST_N2048 = 1,
    STRATA_XDNA_INST_N4096 = 2,
    STRATA_XDNA_INST_COUNT = 3,
};

typedef struct StrataXdnaApi {
    int abi_version;

    // Open XDNA 2 device 0, load xclbin and instruction streams for N={1024,2048,4096}.
    // Returns nullptr on failure (writes optional error message into err_buf).
    StrataXdnaDev (*open)(const char* xclbin_path,
                          const char* inst_n1024_path,
                          const char* inst_n2048_path,
                          const char* inst_n4096_path,
                          char* err_buf,
                          size_t err_cap);
    void (*close)(StrataXdnaDev dev);

    // Bind a caller-owned page-aligned mmap buffer as an XRT host_only userptr BO.
    // arg_idx: 3 = A, 4 = B, 5 = C.
    StrataXdnaBo (*alloc_userptr_bo)(StrataXdnaDev dev, void* user_ptr, size_t bytes, int arg_idx);
    void (*free_bo)(StrataXdnaBo bo);

    // Cache maintenance (x86 clflush via amdxdna shim). Returns 0 on success.
    int (*sync_to_device)(StrataXdnaBo bo, size_t bytes, size_t offset);
    int (*sync_from_device)(StrataXdnaBo bo, size_t bytes, size_t offset);

    // Execute synchronous XRT run for inst_slot in [0, STRATA_XDNA_INST_COUNT). Returns 0 on success.
    int (*run_sync)(StrataXdnaDev dev, int inst_slot, StrataXdnaBo bo_a, StrataXdnaBo bo_b, StrataXdnaBo bo_c);
} StrataXdnaApi;

typedef const StrataXdnaApi* (*strata_xdna_get_api_fn)(void);

#ifdef __cplusplus
}
#endif
