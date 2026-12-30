# Reproduction & Independent Verification Guide

> **Reproducibility Classification: `NON_REPLAYABLE_HISTORICAL_INPUTS_PRIVATE`**
>
> This folder is a **historical community benchmark report** providing public per-request CSV datasets, documented methodology, portable configuration guidance (`config.template.json`), and sanitized log excerpts (`sanitized-logs.md`). External readers can inspect the method and run `python3 -IB verify_recompute.py` for selected CSV-based checks (or compute full min–max ranges, `pp` deltas, and `ms/step` metrics directly from `results.csv`). Private raw-evidence verification against retained traces/SSEs/logs was performed separately during independent review. **Exact external replay of the historical measurements is not possible** because the four historical prompt fixtures (`P2A_S`, `P2A_C`, `P2A_R`, `W3-D`) and the 149,552-byte seed expert profile (`03a6057f...`) originate from private research archives (including archived engine logs and Windows paths in `W3-D`) and are not cleared for public redistribution. Do not substitute redacted or fabricated prompts and label them as the historical fixtures. Upstream maintainer acceptance of this historical scope is discretionary.

## 1. Engine Source, Wrapper & Build Configuration

- **Upstream commit / tag:** PolyStrata `v0.2.20-poly.17` (`bac6c1c3e26990e20ba6a17304d3ef5e5d4be63e`, ABI `56`). Both the `strata-poly` engine and the Python `terminal/serve/server.py` wrapper come from this unmodified commit.
- **CMake build configuration (both platforms):**
  - `CMAKE_BUILD_TYPE=Release`
  - `CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=75` (SM75 Turing)
  - `STRATA_POLY_MMQ=OFF`
  - `STRATA_PORTABLE=OFF`
- **Observed toolchains (stack confounder, not bit-identical builds):**
  - Windows 11 historical build: MSVC `19.44.35230.0` (toolset `14.44`, `/O2`), NVCC `13.0.88`, WDDM driver `621.47` (driver CUDA UMD `13.5`). Binary SHA-256: `fa453ef319815463494bd942d3cca36ff1ab55270b3b8e9781451b56e57e4d1a`.
  - CachyOS Linux build: GCC `16.2.1` (`-O3`), NVCC `13.5.1` (`V13.5.79`), `nvidia-open 620.85.02`. Binary SHA-256: `026c31de222c71fb524060a20867f76607fe56147c332366ee4b646349d05a68`.

## 2. Model, Tokenizer & Seed Expert Profile

- **Model:** `Swift-Qwen4-35B-A3B UD-IQ4_XS` (two GGUF shards; text-only runs do not require a vision projection):
  - `Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf` — `20,516,282,336 B`, SHA-256 `5789d454f5edafd01ad383212d223d30ed7c6859c1525f98f8c251adb45bb2b3`
  - `Swift-Qwen4-35B-A3B-IQ4_XS-00002-of-00002.gguf` — `11,520,258,240 B`, SHA-256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`
- **Tokenizer:** Standard Qwen4 tokenizer directory matching the model (`tokenizer` key in `config.template.json`).
- **Seed expert profile (retained privately, unavailable publicly):** `149,552 B` (`10,493` numeric `<layer> <expert> <count>` rows), SHA-256 `03a6057febe08baa8c538ea986e9435051a62fb440c01f0f18ff5326626db4bf`. In the historical protocol, a **fresh copy** of the original seed file was copied into an isolated per-session directory before **every** server launch (a profile saved after serving is mutated and unsuitable). The sampling seed `2060131072` cannot reconstruct an expert profile.

## 3. Server Configuration, Flags & Environment Variables

Launch `server.py` bound to loopback using [`config.template.json`](config.template.json) with user-supplied local paths:

```bash
python terminal/serve/server.py --engine strata --config <SESSION_CONFIG_JSON> --port 12430
```

- **Common engine arguments:** `--serve --model <SHARD_1_GGUF> --max-context 131072 --kv-whole --kv q8_0 --layer-split 24 --prompt-batch 1024 --stage-ring 0 --stage-next 0 --prompt-cache 0 --conversation-cache-mib 0 --vram-reserve-mib 256 --mtp-window 4 --draft-cache-boost 4.0 --threads 8 --expert-profile <FRESH_SESSION_PROFILE> --trace-events`
- **GPU binding:** `gpu: [0, 1]`, `gpu_roles: {"0": "helper", "1": "main"}`, `gpu_order: "as_given"`.
- **Complete 15 environment variables (set identically on Linux Track A):**
  - `CUDA_DEVICE_ORDER=PCI_BUS_ID`
  - `STRATA_FREEZE_EXPERTS=1`
  - `STRATA_POLY_STAGE_POOL_MIB=2048,1600`
  - `STRATA_POLY_PREFILL_FAST=0`
  - `STRATA_POLY_STAGE_RING=0`
  - `STRATA_TRACE_EVENTS=1`
  - `STRATA_READ_AHEAD=auto`
  - `STRATA_RAM_KEEP_GIB=8`
  - `STRATA_FAST_BPE=0`
  - `STRATA_TRACE_STAGE_EXPERTS=0`
  - `STRATA_TRACE_CACHE_PRESSURE=0`
  - `STRATA_POLY_EARLY_TRUNK_SWAPS=0`
  - `STRATA_QUANT_IQ4XS_X4_V2=0`
  - `STRATA_QUANT_IQ4XS_X4_PREFETCH=0`
  - `STRATA_START_RETRIES=0`

### Windows VRAM-Budget Guidance & Historical `--vram-physical` Exception

Distinguish six separate VRAM quantities on Windows WDDM hosts:
1. **Physical VRAM capacity:** `6,144 MiB` per RTX 2060.
2. **WDDM/DXGI local memory budget:** `5,187 MiB` (GPU 0) and `5,177 MiB` (GPU 1); default CUDA `cudaMemGetInfo` free memory was capped at `5,097 / 5,087 MiB`.
3. **Desktop GPU memory usage:** GPU 1 drove the Windows desktop (`5,320–5,324 MiB` NVML free vs `5,864 MiB` on headless GPU 0).
4. **Engine VRAM reserve:** `--vram-reserve-mib 256`, audited post-cache to effective reserves of `304 MiB` (GPU 0: `+48 MiB` CUDA graphs) and `336 MiB` (GPU 1: `+48 MiB` graphs + `32 MiB` draft).
5. **Staging pool capacity:** `STRATA_POLY_STAGE_POOL_MIB=2048,1600`.
6. **Expert cache admission:** `1,258 / 6,144` (GPU 0) and `977 / 4,352` (GPU 1) = `2,235 / 10,496` routed experts (`3.6 GiB`).

The historical Windows baselines passed `--vram-physical` (and `--conversation-cache-min-free-mib 8192`), which ignores the DXGI budget and reads NVML physical free memory (`engine/src/poly/engine.cpp:15016–15057`). Because GPU 1 drove the Windows desktop, `strata-poly` emitted its built-in safety warning on every Windows session (see [`sanitized-logs.md`](sanitized-logs.md)). **Do NOT enable `--vram-physical` as a generic Windows default** — use it only on dedicated GPUs with no display attached. Reproducing the exact historical Windows `1,258 / 977` admission counts on a display-driving 6 GiB Windows GPU without `--vram-physical` may admit fewer experts under WDDM/DXGI budgeting.

## 4. Workloads, Sampling, Cold/Warm Procedure & Run Schedule

- **Sampling parameters (all requests):** `temperature=0.0`, `top_p=1.0`, `seed=2060131072`, `stream=true`, `stream_options={"include_usage": true}`, `chat_template_kwargs={"enable_thinking": false}`.
- **Private historical request identities (retained privately, not redistributable):**

| Workload | Exact Request SHA-256 (Private) | Prompt Tokens | `max_tokens` | Observed Generated | Finish Reason |
| --- | --- | ---: | ---: | ---: | --- |
| `P2A_S` | `8bb64d6da3412eee995ef78a99743335248a0a29b39315ee40b034c53b83915b` | `2,048` | `384` | `384` | `length` |
| `P2A_C` | `a4d518819f59fdb0226e88a943670228bf085719454deb23846b84c1c0790c4f` | `2,048` | `384` | `384` | `length` |
| `P2A_R` | `197c02ac1007d312bf6538ad5a64fc8f59bd3ded2071ab96f6f88ad4c9ebaf1b` | `2,048` | `384` | `384` | `length` |
| `W3-D` | `e4b827f823463992f9c8c4e83bf5805f9b2e1730bdc480efde2ddb481cc5b1a5` | `40,960` | `256` | `12` | `stop` |

- **Cold vs. Warm definition:** Each session starts a fresh `server.py` + `strata-poly` process with a fresh seed copy and confirms `1,258 / 977` experts plus two `STRATA_FREEZE_EXPERTS` log lines. **Cold** is the first measured request in that loaded server process; **Warm** is the second identical request in the same process (`cached_tokens == 0` on both; neither implies a flushed OS page cache). Model loading and inter-session cooldown are excluded from request timings.
- **Session schedule & cooldown:**
  - Windows historical controls (`gate2` stock `A1`, `A2` from earlier ABBA experiments; `B` arms excluded by design): `P2A` ran `R → C → S` per A round (`2026-12-25 UTC`); `W3-D` ran in a separate campaign (`2026-12-24 UTC`).
  - Linux completed runs (`2026-12-29 UTC`): `osb01b_c1_primary_r2` ran `P2A_S → W3-D` twice; `osb01b_c1_support_r1` ran `P2A_C → P2A_R` twice. All 8 included Linux sessions met a `≤ 50.0 °C` GPU cooldown target (recorded waits `0–65 s`). Two independent sessions per workload per platform yield `n = 2` Cold and `n = 2` Warm observations (never pooled as `n = 4`).

## 5. Trace Extraction, Output Hashing & Client Boundaries

1. **Trace slicing:** Windows `trace-snapshot.json` holds both requests; split immediately after the first `request_done`. Linux stores cumulative traces per phase; verify the Cold trace is an exact prefix of Warm and take the suffix. Require HTTP 200, SSE `[DONE]`, exactly one `request_done`, `reused == 0`, full `prompt_read`, and exact `htod_bytes == 13679198208`.
2. **Aligned `segment_sums` extraction (primary CSV columns):**
   - Prefill (`prefill_chunk` sums): `prefill_ms_ttrace = sum(dur_ms)`, `prefill_tps_ttrace = 1000 * sum(chunk_tokens) / prefill_ms_ttrace`, `stage_wait_ms = sum(stage_wait_ms)`, `route_wait_ms = sum(route_wait_ms)`, `htod_bytes = sum(htod_bytes)`.
   - Decode (`decode_window` sums, non-`W3-D` only): `decode_ms_ttrace = sum(dur_ms)`, `decode_tps_ttrace = 1000 * request_done.generated / decode_ms_ttrace`, `cpu_ms = sum(cpu_ms)`, `expert_hit_rate = sum(gpu_experts) / (sum(gpu_experts) + sum(cpu_experts))`.
   - Drafts & step proxy (authoritative `request_done` fields, non-`W3-D` only): `drafts_offered`, `drafts_accepted`, `mtp_acceptance_rate = drafts_accepted / drafts_offered`, `implied_verify_steps = completion_tokens - drafts_accepted`, `decode_ms_per_step = decode_ms_ttrace / implied_verify_steps`.
   - Audit columns: `route_wait_ms_request_done` and `cpu_ms_request_done` preserve aligned whole-request `request_done` counters on both platforms.
3. **Output canonicalization & SHA-256:** Concatenate all non-empty string values of `choices[0].delta.content` in SSE arrival order (ignoring keepalives, JSON wrappers, usage frames, and `[DONE]`), preserving internal whitespace/newlines, and hash the resulting UTF-8 bytes with SHA-256. Do not hash the raw `.sse` container.
4. **Client timing boundaries:** `ttft_ms_client` runs from pre-dispatch to first non-empty streamed content; `elapsed_ms_client` runs from pre-dispatch through SSE loop exit. Because Windows (`urllib`, `time.monotonic_ns`, raw-line flushes) and Linux (`requests`, `time.time`, buffered writes) used different client implementations and archived SSE files have no per-line timestamps, client clocks cannot be retimed from SSE logs.
5. **Public CSV-based numerical check (limited scope):** Run `python3 -IB verify_recompute.py` (Python 3 standard library only) inside this directory to evaluate selected assertions on [`results.csv`](results.csv) (32 rows, `cached_tokens == 0`, `htod_bytes == 13679198208`, primary `content_sha256` strings, 10 symmetric blank `W3-D` columns, `implied_verify_steps` and MTP arithmetic, `2×2` group sizes) and [`interrupted_observations.csv`](interrupted_observations.csv) (`4` rows), and to print selected group medians, relative `%` deltas, interrupted-run sensitivity deltas, and the echoed cancellation note. This script does **not** compute min–max ranges, percentage-point (`pp`) deltas, or `ms/step` deltas; does **not** recompute throughput from tokens/durations; does **not** read `README.md` or `evidence-manifest.json`; does **not** independently verify the `3+1` interrupted split, SSH reset, or cancellation event; and does **not** authenticate private raw traces or replay historical runs.
