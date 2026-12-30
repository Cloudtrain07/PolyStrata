# Inkling 2 Mini UD-Q4_K_XL — RTX 3080 Ti 12 GB (Linux, CUDA 13)

**Date:** 2026-12-24
**Run ID:** `20261224T223316Z-d50fa473`
**Report type:** Community benchmark (`standard-v1`, nonconforming)
**Runtime:** PolyStrata `v0.2.20-poly.17` (`0.1.66`, prebuilt `strata-poly-linux-x64-cuda13-09460b8a0ef23008.tar.gz`, commit `bac6c1c3e26990e20ba6a17304d3ef5e5d4be63e`)
**Thinking:** Enabled (`reasoning_effort: xhigh`, preserved)
**Context:** 131,072 tokens (`--max-context 131072 --kv q8_0 --vram-pool`)
**GPU:** NVIDIA GeForce RTX 3080 Ti (12.0 GiB VRAM, `sm_86`, headless)

## Hardware and software

| Component | Configuration |
|---|---|
| CPU | AMD Ryzen 7 7800X3D (8 cores / 16 threads; 11 CPU worker threads auto-selected) |
| RAM | 32 GB DDR5-6000 installed; 30.5 GiB usable |
| GPU | NVIDIA GeForce RTX 3080 Ti, 12.0 GiB dedicated VRAM (PCIe H2D probe 26.3 GB/s) |
| GPU driver / CUDA | NVIDIA `620.70.06` (open kernel modules), CUDA 13.5 runtime |
| OS | Ubuntu 26.04.1 LTS (kernel `7.0.0-56-generic`) |
| Runtime | Official `v0.2.20-poly.17` prebuilt `strata-poly` (`0.1.66`, source hash `9efc4ee60167d888`) |
| Model | `Inkling-2-Mini-UD-Q4_K_XL.gguf` (`sha256: e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3`) |
| Drafter | None (`0/0` drafts) |
| Context & KV | `131072`, `--kv q8_0`, `--vram-pool` |
| VRAM / RAM placement | 1,909/3,072 routed experts initially in VRAM (9.1 GiB; dynamic `--vram-pool` 2,005–2,050 during run), 7.9 GiB pinned RAM; load time 9.9 s |
| Slots | 1 |

## Launch command

```bash
strata-poly --serve \
  --model /home/<user>/Strata-data/models/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --max-context 131072 \
  --kv q8_0 \
  --vram-pool
```

Benchmark command (from `PolyStrata/terminal`):

```bash
python strata.py bench run \
  --url http://127.0.0.1:8080 \
  --suite standard-v1 \
  --skip-model-hash \
  --out <out-dir>
```

## Benchmark results

Values below are medians (min–max, `n=3`) from `results.json` / `engine-log.txt`. Note that `engine-log.txt` records `12 reused` shared template-prefix tokens on the 4K and 16K runs (`3,411` and `13,763` freshly processed).

| Workload | Actual prompt tokens (fresh / reused) | Prompt tok/s | Decode tok/s | TTFT s | Total s | Capped |
|---|---:|---:|---:|---:|---:|---:|
| Short | 42 (30–42 / 0–12) | n/a | 87.7 (86.9–91.9) | 0.50 (0.20–0.64) | 6.3 (5.7–6.5) | 3/3 |
| 4K prompt | 3,423 (3,411 / 12) | 881.6 (878.8–886.0) | 86.1 (85.4–87.1) | 3.91 (3.90–3.92) | 9.8 (9.8–9.9) | 3/3 |
| 16K prompt | 13,775 (13,763 / 12) | 1,067.1 (1,058.2–1,077.1) | 83.7 (82.5–84.2) | 12.97 (12.83–13.07) | 19.1 (18.9–19.1) | 3/3 |

- **Time after model load:** 2 min 47 s.

### Execution status and sanity checks

| Phase | Planned | Completed | Truncated | Failed |
|---|---:|---:|---:|---:|
| Warmup | 1 | 0 | 1 | 0 |
| Performance | 9 | 0 | 9 | 0 |
| Sanity | 12 | 12 | 0 | 0 |

- **Sanity checks:** **12 of 12 passed** (instruction `4/4`, retrieval `4/4`, tool calls `4/4`).
- No inference requests failed.

## Limitations and nonconforming status

This run is published as a community benchmark (`nonconforming` under the draft `standard-v1` protocol):

- Model file hashing was skipped by the runner (`--skip-model-hash`; standalone SHA-256 hash is recorded above) and the harness did not find a `COMMIT` file for the standalone prebuilt tarball.
- The `standard-v1` corpus is sized for the Qwen3.8 tokenizer; under the Inkling 2 tokenizer, the 4K and 16K prompts tokenized to 3,423 and 13,775 tokens (outside ±2% of 4,096 / 16,384).
- All 9 performance requests reached the 512-token output cap (`truncated`).
- Raw artifacts (`results.json`, `outputs.jsonl`, `config.json`, `RUNNER-README.md`, `provenance/`) are preserved unchanged; local `/home/<user>` paths in `engine-log.txt` were redacted.

## Artifacts

- `RUNNER-README.md` — verbatim runner-generated report.
- `results.json` — structured per-request metrics and summaries.
- `outputs.jsonl` — per-request timings and raw outputs.
- `config.json` — runner configuration snapshot.
- `engine-log.txt` — sanitized `strata-poly` stderr log with per-request timings and prefix-reuse counts.
- `provenance/` — chat template and corpus manifest.
