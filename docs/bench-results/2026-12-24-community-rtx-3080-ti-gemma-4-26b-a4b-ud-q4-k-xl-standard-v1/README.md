# Gemma 4 26B-A4B IT QAT UD-Q4_K_XL — RTX 3080 Ti 12 GB (Linux, CUDA 13)

**Date:** 2026-12-24
**Run ID:** `20261224T223147Z-1e023316`
**Report type:** Community benchmark (`standard-v1`, nonconforming)
**Runtime:** PolyStrata `v0.2.20-poly.17` (`0.1.66`, prebuilt `strata-poly-linux-x64-cuda13-09460b8a0ef23008.tar.gz`, commit `bac6c1c3e26990e20ba6a17304d3ef5e5d4be63e`)
**Thinking:** Enabled (`reasoning_effort: xhigh`, preserved)
**Context:** 131,072 tokens (`--max-context 131072 --vram-pool`)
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
| Model | `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (`sha256: a7c5bc715f5ff8e99a3e8901ce7d2b42b402c669bf24f7c5250747633d0f5891`) |
| Drafter | `mtp-gemma-4-26B-A4B-it-qat.gguf` (`sha256: 7272d97595f0d4c74bd7b623492b7dbdaafd8b7c72f329a8270ba4eca68f768a`) |
| Context & KV | `131072`, default KV (`--kv q8_0` is not supported for `gemma4` in v1), `--vram-pool` |
| VRAM / RAM placement | 2,691/3,840 routed experts initially in VRAM (8.4 GiB; dynamic `--vram-pool` 2,541–2,641 during run), 4.4 GiB pinned RAM; load time 10.1 s |
| Slots | 1 |

## Launch command

```bash
strata-poly --serve \
  --model /home/<user>/models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  --draft-model /home/<user>/models/mtp-gemma-4-26B-A4B-it-qat.gguf \
  --max-context 131072 \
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

Values below are medians (min–max, `n=3`) from `results.json` / `engine-log.txt`. All prompt tokens were freshly read (`0 reused` across all 22 requests).

| Workload | Actual prompt tokens (fresh / reused) | Prompt tok/s | Decode tok/s | TTFT s | Total s | Capped |
|---|---:|---:|---:|---:|---:|---:|
| Short | 42 (42 / 0) | n/a | 195.3 (193.4–206.3) | 0.23 (0.15–0.52) | 2.9 (2.6–3.1) | 3/3 |
| 4K prompt | 3,846 (3,846 / 0) | 3,118.5 (3,104.9–3,142.7) | 185.8 (177.5–187.3) | 1.26 (1.25–1.26) | 4.0 (4.0–4.1) | 3/3 |
| 16K prompt | 15,493 (15,493 / 0) | 3,513.2 (3,506.6–3,521.3) | 158.8 (157.5–159.0) | 4.44 (4.44–4.52) | 7.6 (7.6–7.7) | 3/3 |

- **External MTP acceptance (from `engine-log.txt`):** `4,486 / 6,220` drafts accepted across all 22 requests (**72.1%**); `65.1%–70.8%` across the 9 performance requests. *(Note: `outputs.jsonl` reports `draft_n: 0` because the runner does not parse the `strata serve:` draft counters from stderr.)*
- **Time after model load:** 1 min 7 s.

### Execution status and sanity checks

| Phase | Planned | Completed | Truncated | Failed |
|---|---:|---:|---:|---:|
| Warmup | 1 | 0 | 1 | 0 |
| Performance | 9 | 0 | 9 | 0 |
| Sanity | 12 | 12 | 0 | 0 |

- **Sanity checks:** **9 of 12 passed** (instruction `2/4`, retrieval `3/4`, tool calls `4/4`).
- **Not passed:** `I1`, `I3`, `R4` failed strict JSON parsing (`Expecting value: line 1 column 1 (char 0)`).
- No inference requests failed.

## Limitations and nonconforming status

This run is published as a community benchmark (`nonconforming` under the draft `standard-v1` protocol):

- Model file hashing was skipped by the runner (`--skip-model-hash`; standalone SHA-256 hashes are recorded above) and the harness did not find a `COMMIT` file for the standalone prebuilt tarball.
- The `standard-v1` corpus is sized for the Qwen3.8 tokenizer; under the Gemma 4 tokenizer, the 4K and 16K prompts tokenized to 3,846 and 15,493 tokens (outside ±2% of 4,096 / 16,384).
- All 9 performance requests reached the 512-token output cap (`truncated`).
- Raw artifacts (`results.json`, `outputs.jsonl`, `config.json`, `RUNNER-README.md`, `provenance/`) are preserved unchanged; local `/home/<user>` paths in `engine-log.txt` were redacted.

## Artifacts

- `RUNNER-README.md` — verbatim runner-generated report.
- `results.json` — structured per-request metrics and summaries.
- `outputs.jsonl` — per-request timings and raw outputs.
- `config.json` — runner configuration snapshot.
- `engine-log.txt` — sanitized `strata-poly` stderr log with per-request timings and MTP draft counts.
- `provenance/` — chat template and corpus manifest.
