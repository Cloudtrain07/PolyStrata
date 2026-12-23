# AMD XDNA 2 (AIE2P) BFP16 Linear Offload Assets for `strata-poly`

This directory contains the reproducible AIE2P kernel and MLIR generator used to build the optional AMD XDNA 2 (Ryzen AI Strix Halo / `npu5`, 4×8 = 32-tile array) BFP16 GEMM assets loaded at runtime by `strata-poly` when `STRATA_POLY_HIP_NPU=1`.

## Design Summary

- **Universal PDI (`qwen4_k2048.xclbin`)**: One 4×8 AIE2P B-reuse graph (`m=64, n=64, k=128, K=2048, M_pad=2048`) with `bfp16ebs8` inputs and tiled `bfloat16` output (`cd=1`, `b_mt_depth=2`).
- **Per-shape instruction streams**:
  - `insts_n4096.bin`: `2048 × 4096 × 2048` — used for Qwen4 **GDN Z** (bit `1`) and **QSA Gate** (bit `2`), overlapped with GPU QKV / QSA Score.
  - `insts_n1024.bin` / `insts_n2048.bin`: `2048 × 1024 × 2048` and `2048 × 2048 × 2048` — opt-in **Shared Expert** (bit `4`, `STRATA_POLY_HIP_NPU_MASK=7`).
- **Zero-unpack GPU consumption**: GPU consumers (`q4_gdn_prompt_fused_f16`, `q4_qsa_attend_wmma_g8_kernel`, `q4_dense_attend_hip`) read directly from the NPU's `hipHostRegisterMapped` tiled BF16 output BO using `npu_xdna_load_bf16_4()`, eliminating intermediate unpack kernels.
- **Zero link dependency**: `strata-poly` loads `libstrata_xdna_npu.so` lazily via `dlopen`. Building without `-DSTRATA_XRT_ROOT` produces a standard GPU-only binary with no XRT dependency.

## Reproducing the Assets

```bash
export PEANO_INSTALL_DIR=/path/to/peano
export MLIR_AIE_INSTALL_DIR=/path/to/mlir-aie
./tools/npu_xdna/build_xclbin.sh /path/to/build/npu_xdna
```

Then configure CMake with `-DSTRATA_XRT_ROOT=/path/to/xrt/usr` (to build `libstrata_xdna_npu.so` alongside `strata-poly`) and run with:

```bash
STRATA_POLY_HIP_NPU=1 STRATA_POLY_HIP_NPU_DIR=/path/to/build/npu_xdna \
  ./strata-poly ...
```
