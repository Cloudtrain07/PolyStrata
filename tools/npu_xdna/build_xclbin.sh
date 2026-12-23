#!/usr/bin/env bash
# Reproducibly build AMD XDNA 2 (AIE2P / Strix Halo) universal K=2048 BFP16 GEMM assets
# (`qwen4_k2048.xclbin` + `insts_n{1024,2048,4096}.bin`) for strata-poly's optional NPU offload.
#
# Required environment variables (from an mlir-aie / IRON + Peano toolchain install):
#   PEANO_INSTALL_DIR     - Peano LLVM install directory containing bin/clang++
#   MLIR_AIE_INSTALL_DIR  - mlir-aie install directory containing include/aie_api
#   PYTHON                - Python with mlir-aie bindings (`aie`, `numpy`, `ml_dtypes`) (default: python3)
#   AIECC                 - Path to `aiecc` / `aiecc.py` (default: aiecc)
#
# Usage:
#   ./tools/npu_xdna/build_xclbin.sh /path/to/output/npu_xdna
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-${SCRIPT_DIR}/out}"
PYTHON="${PYTHON:-python3}"
AIECC="${AIECC:-aiecc}"

: "${PEANO_INSTALL_DIR:?Set PEANO_INSTALL_DIR to your Peano LLVM toolchain root}"
: "${MLIR_AIE_INSTALL_DIR:?Set MLIR_AIE_INSTALL_DIR to your mlir-aie install root}"

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

mkdir -p "${OUT_DIR}"
cd "${WORK_DIR}"

# 1. Compile universal 64x64x128 BFP16ebs8 AIE2P core kernel (16-row/16-col paired, zero-pop_seek, 1.0 MAC/cycle)
"${PEANO_INSTALL_DIR}/bin/clang++" \
  --target=aie2p-none-unknown-elf -std=c++20 -O3 -DNDEBUG \
  -D__AIE_API_AIE_ADF_HPP__ -ffunction-sections -fdata-sections -fstack-size-section \
  -I"${MLIR_AIE_INSTALL_DIR}/include" \
  -DBLOCK_M=64 -DBLOCK_N=64 -DBLOCK_K=128 -DUNROLL=1 -DOUT_F32=0 \
  -c "${SCRIPT_DIR}/bfp_dot.cc" -o bfp_dot.o

# 2. Build universal K=2048 XCLBIN + N=4096 instruction sequence (used for GDN Z & QSA Gate)
cat > cfg_n4096.json <<'EOF'
{"m":64,"n":64,"k":128,"rows":4,"cols":8,"M":2048,"N":4096,"K":2048,"ad":2,"bd":2,"cd":1,"b_mt_depth":2,"mode":"breuse","out_f32":false}
EOF
"${PYTHON}" "${SCRIPT_DIR}/gen_mlir.py" cfg_n4096.json > arr_n4096.mlir
"${AIECC}" --no-progress --peano="${PEANO_INSTALL_DIR}" \
  --get-input-with-addresses --get-core-elfs --get-xclbin --get-npu-insts \
  --xclbin-name=qwen4_k2048.xclbin --npu-insts-name=insts_n4096.bin \
  --output-dir=. -j 6 arr_n4096.mlir

# 3. Generate instruction-only sequences for N=1024 (sh_gate+sh_up) and N=2048 (sh_down) sharing qwen4_k2048.xclbin
for Nval in 1024 2048; do
  cat > "cfg_n${Nval}.json" <<EOF
{"m":64,"n":64,"k":128,"rows":4,"cols":8,"M":2048,"N":${Nval},"K":2048,"ad":2,"bd":2,"cd":1,"b_mt_depth":2,"mode":"breuse","out_f32":false}
EOF
  "${PYTHON}" "${SCRIPT_DIR}/gen_mlir.py" "cfg_n${Nval}.json" > "arr_n${Nval}.mlir"
  "${AIECC}" --no-progress --peano="${PEANO_INSTALL_DIR}" \
    --get-npu-insts --npu-insts-name="insts_n${Nval}.bin" \
    --output-dir=. -j 6 "arr_n${Nval}.mlir"
done

cp qwen4_k2048.xclbin insts_n1024.bin insts_n2048.bin insts_n4096.bin "${OUT_DIR}/"
ls -lh "${OUT_DIR}/qwen4_k2048.xclbin" "${OUT_DIR}/insts_n"*.bin
