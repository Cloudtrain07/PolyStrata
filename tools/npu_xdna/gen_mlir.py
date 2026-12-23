"""Parameterized XDNA 2 (AIE2P) BFP16 GEMM MLIR generator for Qwen4 Dense Linear shapes.

Supports:
  - mode='breuse': each column MemTile holds a full K x n B-stripe (bfp16ebs8) and replays it
    mr = M / (rows * m) times across all rows of A! Optimal when K*n*9/8 fits in MemTile
    (e.g. K=2048, n=64 -> 144 KiB; K=4096, n=64 -> 288 KiB; K=512, n=64 -> 36 KiB).
  - mode='areuse': each even MemTile holds a full m x K A-stripe and replays it nc times.
Output C is emitted in bfloat16 (2 B/elem) or float32 (4 B/elem), tiled as:
  For breuse: [col j in 0..7][nc_idx q in 0..nc-1][mr_idx r in 0..mr-1][row_core i in 0..3][tile m x n]
  where inside each (m x n) tile, elements are (m/8) x (n/8) blocks of (8x8) row-major!
"""
import json, sys
from pathlib import Path
import numpy as np
from ml_dtypes import bfloat16
from aie.dialects.aie import (
    AIEDevice, object_fifo, object_fifo_link, ObjectFifoPort, tile, core, device, external_func
)
from aie.dialects.aiex import runtime_sequence, npu_dma_memcpy_nd, dma_wait
from aie.extras.context import mlir_mod_ctx
from aie.iron.controlflow import range_


def mem(count, ty=np.uint8):
    return np.ndarray[(count,), np.dtype[ty]]


def bfp_bytes(elems):
    assert elems % 8 == 0
    return elems * 9 // 8


def generate(cfg):
    m, n, k = cfg["m"], cfg["n"], cfg["k"]
    rows, cols = cfg["rows"], cfg["cols"]
    M, N, K = cfg["M"], cfg["N"], cfg["K"]
    ad, bd, cd = cfg.get("ad", 2), cfg.get("bd", 2), cfg.get("cd", 2)
    b_mt_depth = cfg.get("b_mt_depth", 2)
    mode = cfg.get("mode", "breuse")
    out_f32 = bool(cfg.get("out_f32", False))
    c_ty = np.float32 if out_f32 else bfloat16

    assert M % (m * rows) == 0, f"M={M} not divisible by rows*m={rows*m}"
    assert N % (n * cols) == 0, f"N={N} not divisible by cols*n={cols*n}"
    assert K % k == 0 and K // k >= 2, f"K={K}, k={k} must have K/k >= 2"
    assert cols in (1, 8) and rows in (1, 4)

    mr = M // (rows * m)
    nc = N // (cols * n)
    ktiles = K // k

    A_tile = mem(bfp_bytes(m * k), np.uint8)
    B_tile = mem(bfp_bytes(n * k), np.uint8)
    C_tile = mem(m * n, c_ty)

    A_bo_sz = bfp_bytes(M * K)
    B_bo_sz = bfp_bytes(N * K)
    C_bo_sz = M * N

    with mlir_mod_ctx() as ctx:
        @device(AIEDevice.npu2 if cols == 8 else AIEDevice.npu2_1col)
        def array():
            setup = external_func("bfp_setup", inputs=[], link_with="bfp_dot.o")
            dot_first = external_func("bfp_dot_first", inputs=[A_tile, B_tile], link_with="bfp_dot.o")
            dot_mid = external_func("bfp_dot_mid", inputs=[A_tile, B_tile], link_with="bfp_dot.o")
            dot_last = external_func("bfp_dot_last", inputs=[A_tile, B_tile, C_tile], link_with="bfp_dot.o")

            shim = [tile(i, 0) for i in range(cols)]
            mt = [tile(i, 1) for i in range(cols)]
            cores = [[tile(j, 2 + i) for j in range(cols)] for i in range(rows)]

            ai, bi, co, af, bf, cf = [], [], [], [], [], []

            if mode == "breuse":
                # Horizontal multicast A (streaming tiles per row).
                for i in range(rows):
                    j = 2 * i if cols == 8 else 0
                    ai.append(object_fifo(f"ai{i}", shim[j], mt[j], 2, A_tile))
                    af.append(object_fifo(f"af{i}", mt[j], cores[i], ad, A_tile))
                    object_fifo_link(ai[i], af[i])

                # Vertical multicast B: full K x n weight stripe resident in MemTile, replayed mr times!
                B_stripe = mem(bfp_bytes(n * K), np.uint8)
                for j in range(cols):
                    bi.append(object_fifo(f"bi{j}", shim[j], mt[j], b_mt_depth, B_stripe))
                    bf.append(object_fifo(
                        f"bf{j}", mt[j], [r[j] for r in cores],
                        [b_mt_depth] + [bd] * rows, B_stripe, consumer_datatype=B_tile
                    ))
                    if mr > 1:
                        bf[j].set_repeat_count(mr)
                    object_fifo_link(bi[j], bf[j])

                    co.append(object_fifo(f"co{j}", mt[j], shim[j], 2, mem(rows * m * n, c_ty)))
                    cf.append([object_fifo(f"cf{j}_{i}", r[j], mt[j], cd, C_tile) for i, r in enumerate(cores)])
                    object_fifo_link(cf[j], co[j], [i * m * n for i in range(rows)] if rows > 1 else [], [])
            else:
                raise ValueError(f"Unsupported mode: {mode}")

            ip = ObjectFifoPort.Consume
            op = ObjectFifoPort.Produce

            for i in range(rows):
                for j in range(cols):
                    @core(cores[i][j], stack_size=2048)
                    def work():
                        setup()
                        for _ in range_(0x7fffffff):
                            # First K-tile
                            a0 = af[i].acquire(ip, 1)
                            b0 = bf[j].acquire(ip, 1)
                            dot_first(a0, b0)
                            af[i].release(ip, 1)
                            bf[j].release(ip, 1)
                            # Middle K-tiles
                            if ktiles > 2:
                                for _ in range_(ktiles - 2):
                                    am = af[i].acquire(ip, 1)
                                    bm = bf[j].acquire(ip, 1)
                                    dot_mid(am, bm)
                                    af[i].release(ip, 1)
                                    bf[j].release(ip, 1)
                            # Final K-tile -> emits C directly to output FIFO
                            c = cf[j][i].acquire(op, 1)
                            al = af[i].acquire(ip, 1)
                            bl = bf[j].acquire(ip, 1)
                            dot_last(al, bl, c)
                            af[i].release(ip, 1)
                            bf[j].release(ip, 1)
                            cf[j][i].release(op, 1)

            # Note: DMA transfers use uint32 words (4 bytes each) for 4-byte aligned offsets/counts
            # Wait: npu_dma_memcpy_nd counts in element units of the runtime_sequence memref!
            # Using uint32 (4 B) avoids 20-bit byte-count overflow AND guarantees 32-bit DMA alignment!
            assert A_bo_sz % 4 == 0 and B_bo_sz % 4 == 0
            c_elem_bytes = 4 if out_f32 else 2
            assert (C_bo_sz * c_elem_bytes) % 4 == 0

            A_u32 = mem(A_bo_sz // 4, np.uint32)
            B_u32 = mem(B_bo_sz // 4, np.uint32)
            C_u32 = mem(C_bo_sz * c_elem_bytes // 4, np.uint32)

            a_row_strip_w = bfp_bytes(m * K) // 4
            a_row_grp_w = bfp_bytes(rows * m * K) // 4
            b_stripe_w = bfp_bytes(n * K) // 4
            c_grp_w = (rows * m * n * c_elem_bytes) // 4

            @runtime_sequence(A_u32, B_u32, C_u32)
            def sequence(a, b, c):
                def transfer(f, bd_id, bo, off, count, rep=1, step=0, issue=False):
                    npu_dma_memcpy_nd(
                        f, bd_id, bo,
                        offsets=[0, 0, 0, off],
                        sizes=[rep, 1, 1, count],
                        strides=[step, 0, 0, 1],
                        issue_token=issue,
                    )

                for q in range(nc):
                    base = (q % 4) * 3
                    for j in range(cols):
                        # Contiguous output block per (j, q): mr groups of (rows*m*n)
                        c_off = (j * nc + q) * mr * c_grp_w
                        transfer(co[j], base, c, c_off, mr * c_grp_w, issue=True)
                        if cols == 8:
                            if j % 2 == 0:
                                i = j // 2
                                # A layout: [r in 0..mr-1][i in 0..rows-1][tile m x K]
                                # Each shim i reads strip i of all mr row groups!
                                transfer(ai[i], base + 1, a, i * a_row_strip_w, a_row_strip_w, mr, a_row_grp_w)
                        else:
                            for i in range(rows):
                                transfer(ai[i], base + 1, a, i * a_row_strip_w, a_row_strip_w, mr, a_row_grp_w)
                        # B layout: [j in 0..cols-1][q in 0..nc-1][stripe n x K]
                        b_off = (j * nc + q) * b_stripe_w
                        transfer(bi[j], base + 2, b, b_off, b_stripe_w, issue=(q % 4 == 3 or q == nc - 1))
                    if q % 4 == 3 or q == nc - 1:
                        for _ in range(q % 4 + 1):
                            dma_wait(*co)
                        dma_wait(*bi)

        ctx.module.operation.verify()
        return str(ctx.module)


if __name__ == "__main__":
    cfg = json.loads(Path(sys.argv[1]).read_text())
    print(generate(cfg))
