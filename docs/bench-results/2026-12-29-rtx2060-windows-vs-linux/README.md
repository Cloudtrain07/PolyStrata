# Compare Windows 11 and CachyOS Linux on dual RTX 2060 (PolyStrata poly.17)

Historical configuration-matched, **full software-stack** comparison of **Windows 11 Pro (`10.0.22631`)** and **CachyOS Linux (`7.4.0-6-cachyos`)** running unmodified **PolyStrata `v0.2.20-poly.17`** (`bac6c1c3e26990e20ba6a17304d3ef5e5d4be63e`, ABI `56`, `STRATA_POLY_MMQ=OFF`) on the **same physical dual-RTX-2060 host**.

- **Measurement dates:** Historical Windows 11 baselines were measured **2026-12-24 UTC** (`W3-D`, `2026-12-25 +07:00`) and **2026-12-25 UTC** (`P2A`, `2026-12-25 +07:00`); CachyOS Linux runs were measured **2026-12-29 UTC** (`2026-12-29 +07:00`). This departs from upstream's same-day baseline guidance.
- **Residency classification:** **`COUNT_MATCHED_IDENTITY_UNVERIFIED`** (`1,258 / 6,144` experts on GPU 0 and `977 / 4,352` on GPU 1 in all 16 selected sessions; stock `poly.17` under `--layer-split` does not emit runtime FNV-1a expert-set hashes, and `STRATA_GPU_EXPERTS` is restricted to single-card runs).
- **Reproducibility classification & historical-report scope:** **`NON_REPLAYABLE_HISTORICAL_INPUTS_PRIVATE`**. This submission is framed as a **historical community benchmark report** providing public numerical results (`results.csv`, `interrupted_observations.csv`), documented methodology (`REPRODUCE.md`), portable configuration guidance (`config.template.json`), and sanitized log excerpts (`sanitized-logs.md`). Exact external replay is **not possible** because the four historical prompt fixtures and the 149,552-byte seed expert profile have private research provenance (including archived engine logs and Windows paths in `W3-D`) and lack redistribution clearance. Three verification layers are kept distinct: (1) **public CSV-based checks** via `verify_recompute.py` (checks selected CSV assertions and prints selected group medians, relative `%` deltas, and interrupted sensitivities); (2) **private raw-evidence verification** performed separately during independent review against retained traces/SSEs/logs; and (3) **exact benchmark replay** (unavailable externally). Upstream maintainer acceptance of this narrower historical scope is discretionary.
- **Protocol scope:** Custom controlled prompts, descriptive `n = 2` paired sessions per workload per platform (departing from the community 3-run suggestion; no inferential p-values; cold and warm are never pooled), and **not** equivalent to `standard-v1`.

## Executive Summary (Aligned Segment Boundaries)

All engine timing comparisons below use **identical event boundaries on both platforms** (`prefill_chunk` sums for prefill duration, `stage_wait_ms`, `route_wait_ms`, and `htod_bytes`; `decode_window` sums for sustained decode duration, `cpu_ms`, and `expert_hit_rate`; `request_done` for authoritative `drafts_offered`, `drafts_accepted`, and `completion_tokens`). Percentages are computed from full-precision per-request medians before half-up display rounding.

- **Prefill throughput (`prefill_chunk` sum):** **`+18.66%` to `+23.01%`** higher on the observed Linux stack across all 4 workloads (Cold and Warm); primary workloads (`P2A_S`, `W3-D`) span **`+20.16%` to `+21.69%`**.
- **40K long-context prefill (`W3-D`, `40,960` tokens, prefill-only):** **`488.34 → 593.77 tok/s` Cold** (`+21.59%`; prefill latency `83,876.60 → 68,983.24 ms`, **`-17.76%`**; client E2E **`-17.87%`**) and **`488.66 → 592.58 tok/s` Warm** (`+21.27%`; prefill latency `83,820.41 → 69,121.14 ms`, **`-17.54%`**; client E2E **`-17.42%`**).
- **Sustained decode throughput (`2,048 → 384`, `decode_window` sum):** **`+21.53%` to `+26.22%`** higher on Linux (`P2A_S` exact UTF-8 parity: **`44.17 → 54.77 tok/s` Cold**, `+24.00%`; **`45.35 → 57.22 tok/s` Warm**, `+26.18%`).
- **Client E2E wall time:** **`-17.16%` to `-19.88%`** lower on Linux (measured by separate OS clients; see [`REPRODUCE.md`](REPRODUCE.md)).
- **Internal counter behavior (non-additive):** On aligned boundaries, `stage_wait_ms` changed **`-2.14%` to `-26.68%`** (on `W3-D`, median `stage_wait_ms` fell `494.83 ms` Cold and `650.53 ms` Warm alongside `14,893.36 ms` and `14,699.28 ms` prefill-latency reductions), decode `cpu_ms` changed **`-8.72%` to `-13.45%`**, and cold short-prompt `route_wait_ms` was **`+1.99%` to `+2.61%` higher** on Linux (reversing an earlier mixed-boundary artifact; see below).

## Hardware Topology (Identical Host)

- **CPU / RAM / Board:** Intel Core i7-8700K (6C/12T), 48 GiB DDR4, MSI MAG Z390 TOMAHAWK (`MS-7B18`)
- **GPU 0:** NVIDIA GeForce RTX 2060 6 GiB (SM75), PCIe `Gen3 ×16` capable/observed under load (links may idle at Gen1), headless helper (layers `0..23`)
- **GPU 1:** NVIDIA GeForce RTX 2060 6 GiB (SM75), PCIe `Gen3 ×4` capable/observed under load, main (layers `24..39` + draft `blk.40`)
- **Interconnect:** `PHB`, no NVLink; archived host inventory noted no P2P (no fresh peer-access probe run)

## Software-Stack Differences (Full-Stack Comparison)

| Component | Windows 11 Historical Baseline | CachyOS Linux Run |
| --- | --- | --- |
| Measurement Dates | `W3-D`: `2026-12-24 UTC` (`Dec 25 +07:00`)<br>`P2A`: `2026-12-25 UTC` (`Dec 25 +07:00`) | `2026-12-29 UTC` (`Dec 29 +07:00`) |
| OS / Kernel | Windows 11 Pro `10.0.22631` | CachyOS Linux `7.4.0-6-cachyos` (`sched_ext` disabled) |
| NVIDIA Driver | WDDM `621.47` (driver CUDA UMD `13.5`) | `nvidia-open 620.85.02` |
| CUDA Compiler (`nvcc`) | `13.0.88` | `13.5.1` (`V13.5.79`) |
| Host Compiler | MSVC `19.44.35230.0` (toolset `14.44`, `/O2` Release) | GCC `16.2.1` (`-O3` Release) |
| Desktop GPU & VRAM Budget | GPU 1 drove desktop; historical `--vram-physical` bypassed DXGI budget (`5,187 / 5,177 MiB`) | Intel UHD 630 iGPU (`8 MiB` residual/RTX 2060); standard CUDA VRAM sizing (no `--vram-physical`) |
| Client Collector | `urllib`, `time.monotonic_ns`, raw-line flushes | `requests`, `time.time`, buffered writes |
| Engine Binary SHA-256 | `fa453ef319815463494bd942d3cca36ff1ab55270b3b8e9781451b56e57e4d1a` | `026c31de222c71fb524060a20867f76607fe56147c332366ee4b646349d05a68` |

## Matched Runtime Contract

- **Source / wrapper:** Unmodified PolyStrata `v0.2.20-poly.17` (`bac6c1c3e26990e20ba6a17304d3ef5e5d4be63e`, ABI `56`, Release build, `CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=75`, `STRATA_POLY_MMQ=OFF`, `STRATA_PORTABLE=OFF`).
- **Model:** `Swift-Qwen4-35B-A3B UD-IQ4_XS` (`Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf` SHA-256 `5789d454f5edafd01ad383212d223d30ed7c6859c1525f98f8c251adb45bb2b3`; `Swift-Qwen4-35B-A3B-IQ4_XS-00002-of-00002.gguf` SHA-256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`). Vision projection is unused in these text-only runs.
- **Common engine flags:** `--max-context 131072 --kv-whole --kv q8_0 --layer-split 24 --prompt-batch 1024 --stage-ring 0 --stage-next 0 --prompt-cache 0 --conversation-cache-mib 0 --vram-reserve-mib 256 --mtp-window 4 --draft-cache-boost 4.0 --threads 8 --trace-events` (Windows historical baselines also passed `--vram-physical` and `--conversation-cache-min-free-mib 8192`; see Windows VRAM-Budget Notes below).
- **Environment variables:** Complete 15-variable set in [`config.template.json`](config.template.json) and [`REPRODUCE.md`](REPRODUCE.md).
- **Residency & staging invariants across all 32 included requests:** `1,258 / 6,144` experts on GPU 0 and `977 / 4,352` on GPU 1 (`effective reserve 304 / 336 MiB`), `0` expert swaps, `0` cached prompt tokens, `466` H2D operations, and exactly `13,679,198,208 B` aggregate staging bytes per request. Note that per-chunk H2D byte grouping still differs across platforms (e.g., `P2A_S` cold chunk 1: `698,613,760 B` Windows vs `1,743,126,528 B` Linux), so aggregate byte equality does not establish identical transfer order or expert-set identity.

## Primary Results (`n = 2` vs `n = 2`, Exact UTF-8 Output Parity)

Values show **median (`min–max`)** of two independent sessions per platform and state. Deltas (`%`) are relative changes `100 × (Linux median / Windows median − 1)` computed before rounding.

| Workload | State | Prefill `tok/s` (WIN → LX) | Prefill Δ | Decode `tok/s` (WIN → LX) | Decode Δ | `stage_wait_ms` Δ | `route_wait_ms` Δ (prefill) | `ms/step` Δ | E2E Client `ms` (WIN → LX) | E2E Δ |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- | ---: |
| `P2A_S` (`2048→384`) | Cold | `333.64` (`333.41–333.87`) → `406.01` (`403.71–408.30`) | `+21.69%` | `44.17` (`44.08–44.26`) → `54.77` (`54.20–55.34`) | `+24.00%` | `-10.01%` | `+2.30%` | `-6.77%` | `14852 → 12066` | `-18.76%` |
| `P2A_S` (`2048→384`) | Warm | `349.60` (`348.45–350.74`) → `420.09` (`419.56–420.63`) | `+20.16%` | `45.35` (`44.25–46.44`) → `57.22` (`56.64–57.79`) | `+26.18%` | `-10.44%` | `-6.39%` | `-2.86%` | `14336 → 11591` | `-19.15%` |
| `W3-D` (`40960→12`) | Cold | `488.34` (`487.69–488.99`) → `593.77` (`593.14–594.39`) | `+21.59%` | *(prefill only)* | — | `-21.95%` | `-5.76%` | — | `84329 → 69257` | `-17.87%` |
| `W3-D` (`40960→12`) | Warm | `488.66` (`488.53–488.79`) → `592.58` (`592.55–592.61`) | `+21.27%` | *(prefill only)* | — | `-26.68%` | `-4.86%` | — | `84203 → 69531` | `-17.42%` |

- **`W3-D` prefill latency (`prefill_chunk` sum):** Cold `83,876.60 ms` (`83,764.70–83,988.49`) → `68,983.24 ms` (`68,910.78–69,055.69`, **`-17.76%`**, `-14,893.36 ms`); Warm `83,820.41 ms` (`83,798.18–83,842.64`) → `69,121.14 ms` (`69,117.84–69,124.43`, **`-17.54%`**, `-14,699.28 ms`). `W3-D` stops naturally after `12` tokens (`max_tokens=256`); its decode columns are left symmetrically empty on both platforms in [`results.csv`](results.csv) to prevent averaging a 12-token marker into sustained decode.
- **`P2A_S` output parity vs. trajectory:** All 8 `P2A_S` requests produced the identical UTF-8 content SHA-256 (`06546f40...`), and all 8 `W3-D` requests produced `2fa4dca6...`. Equal final UTF-8 content does **not** guarantee identical internal execution trajectories: `P2A_S` Cold took `109 / 113` implied verify steps on Windows (median `111.0`) vs `96 / 96` on Linux (median `96.0`, `-13.51%`); Warm took `112 / 123` (median `117.5`) vs `96 / 95` (median `95.5`, `-18.72%`). Here `implied_verify_steps = completion_tokens − drafts_accepted` (from `request_done`) is a derived proxy, and `decode_ms_per_step = decode_ms / implied_verify_steps` is a mathematically coupled quotient — do not treat them as independent causal factors or multiply separate medians.

## Supporting Results (`n = 2` vs `n = 2`, Non-Deterministic Greedy Trajectories)

All 8 `P2A_C` and all 8 `P2A_R` requests produced distinct UTF-8 content hashes (including within Windows). MTP acceptance changes are shown as both relative `%` and percentage points (`pp`).

| Workload | State | Prefill `tok/s` (WIN → LX) | Prefill Δ | Decode `tok/s` (WIN → LX) | Decode Δ | `route_wait_ms` Δ (prefill) | `cpu_ms` Δ (decode) | `ms/step` Δ | MTP Acc Δ (`%` / `pp`) | E2E Δ |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `P2A_C` (`2048→384`) | Cold | `340.39` (`335.86–344.91`) → `403.89` (`403.85–403.93`) | `+18.66%` | `46.24` (`45.84–46.64`) → `56.55` (`56.11–56.99`) | `+22.30%` | `+2.61%` | `-10.36%` | `-12.73%` | `-3.78%` (`-3.28 pp`) | `-17.16%` |
| `P2A_C` (`2048→384`) | Warm | `349.72` (`345.42–354.02`) → `418.73` (`418.59–418.87`) | `+19.73%` | `47.41` (`46.87–47.94`) → `57.61` (`56.36–58.86`) | `+21.53%` | `-5.26%` | `-8.72%` | `-15.41%` | `-0.39%` (`-0.34 pp`) | `-17.17%` |
| `P2A_R` (`2048→384`) | Cold | `335.11` (`333.28–336.94`) → `412.21` (`411.66–412.77`) | `+23.01%` | `45.05` (`44.72–45.38`) → `56.82` (`54.97–58.67`) | `+26.13%` | `+1.99%` | `-12.05%` | `-15.97%` | `+6.26%` (`+4.75 pp`) | `-19.88%` |
| `P2A_R` (`2048→384`) | Warm | `353.69` (`352.88–354.49`) → `425.07` (`424.32–425.81`) | `+20.18%` | `47.50` (`46.93–48.07`) → `59.96` (`59.41–60.51`) | `+26.22%` | `-1.59%` | `-12.31%` | `-10.46%` | `+3.06%` (`+2.52 pp`) | `-19.08%` |

See [`results.csv`](results.csv) for all 32 individual completed-run observations (including underlying `drafts_offered` and `drafts_accepted` counts and both `segment_sums` and `request_done` audit columns) and run `python3 -IB verify_recompute.py` to evaluate selected CSV assertions and print group medians and relative `%` deltas for selected metrics (throughput, `stage_wait_ms`, `route_wait_ms`, `route_wait_ms_request_done`, `cpu_ms`, client E2E, and interrupted sensitivities). The script does not compute min–max ranges, percentage-point (`pp`) deltas, or `ms/step` deltas, does not read `README.md` or `evidence-manifest.json`, and does not independently authenticate private source traces.

## Timing-Boundary Reconciliation (`route_wait_ms` Sign Reversal)

In `poly.17` (`engine/src/poly/main.cpp:275–295, 1501–1526, 6582–6610, 8420–8435`), `request_done` accumulates counters across the **entire request** (prefill + decode), whereas `prefill_chunk` sums cover **prefill only** and `decode_window` sums cover **decode only**. Comparing Windows `request_done` against Linux `prefill_chunk` sums previously produced apparent negative deltas on all three short-prompt cold `route_wait_ms` comparisons because Windows included `45.76–77.36 ms` of decode-phase `route_wait_ms` per request while Linux did not. Aligning **both** platforms reverses the sign under **both** uniform conventions:

| Workload (Cold) | Aligned `prefill_chunk` sum (WIN → LX) | Aligned Prefill Δ | Aligned `request_done` whole-request (WIN → LX) | Aligned Whole-Request Δ |
| --- | --- | ---: | --- | ---: |
| `P2A_S` | `1,668.55 → 1,706.86 ms` | **`+2.30%`** | `1,719.03 → 1,767.22 ms` | **`+2.80%`** |
| `P2A_C` | `1,684.73 → 1,728.69 ms` | **`+2.61%`** | `1,755.70 → 1,803.98 ms` | **`+2.75%`** |
| `P2A_R` | `1,645.80 → 1,678.61 ms` | **`+1.99%`** | `1,720.94 → 1,756.19 ms` | **`+2.05%`** |

Primary prefill, decode, and E2E directions and magnitudes agree closely across both aligned conventions (`segment_sums` and `request_done`).

## Performance Attribution Boundaries

1. **Direct measurements:** Token counts, streamed UTF-8 output hashes, client TTFT/E2E durations, engine `TTRACE` event counters (`prefill_chunk`, `decode_window`, `request_done`), startup expert counts, and `/proc` memory snapshots.
2. **Supported associations:** On this host and these fixtures, the observed Linux software stack achieved higher prefill throughput (`+18.66%` to `+23.01%`), higher sustained decode throughput (`+21.53%` to `+26.22%`), and lower client E2E time (`-17.16%` to `-19.88%`) across all evaluated cells under both aligned boundary conventions.
3. **Exploratory observations:** `stage_wait_ms` (`engine.cpp:22754–22764, 22822–22830`) measures host waits before staging-buffer reuse (not total transfer time); `route_wait_ms` (`engine.cpp:19858, 20348, 24491–24494, 25973–25987`) measures route-readiness waits including queued work; `cpu_ms` (`engine.cpp:20274, 20320, 20803, 22016–22107`) measures elapsed expert-servicing/pool intervals. Because host and GPU work overlap, these counters are **not additive** and cannot be subtracted from total prefill or decode latency to assign percentage causal shares.
4. **Unverified causal hypotheses:** This study cannot attribute gains individually to CachyOS scheduling, the Linux kernel, `nvidia-open` vs WDDM, CUDA `13.5` vs `13.0`, GCC `16.2` vs MSVC `19.44`, desktop GPU assignment, physical PCIe bandwidth, or expert-set membership differences.

## Windows VRAM-Budget Notes (`--vram-physical` Historical Exception)

The historical Windows baselines passed `--vram-physical`, which caused `poly.17` (`engine/src/poly/engine.cpp:15016–15057`) to bypass the WDDM/DXGI local memory budget (`5,187 MiB` on GPU 0, `5,177 MiB` on GPU 1; CUDA free capped at `5,097 / 5,087 MiB`) and size the expert cache from NVML physical free VRAM (`5,864 MiB` on GPU 0, `5,320–5,324 MiB` on GPU 1 of `6,144 MiB` physical) minus the engine reserve (`--vram-reserve-mib 256` → effective `304 / 336 MiB`), admitting `1,258 / 977` experts alongside the `2,048 / 1,600 MiB` staging pool.

Because GPU 1 drove the Windows desktop, the engine logged its explicit safety warning on every Windows session (see [`sanitized-logs.md`](sanitized-logs.md)): `--vram-physical` is intended **only for dedicated GPUs with no display attached** because exceeding the DXGI budget on a display-driving GPU can cause WDDM spillover to system RAM. While no spillover evidence appeared in the retained Windows logs (`540–576 MiB` free at session end), **`--vram-physical` is documented solely as a historical baseline fact and is NOT recommended for display-driving Windows GPUs.**

## Linux Memory Accounting Notes

Across the **8 included completed Linux sessions**, sequential post-load `/proc` snapshots (not atomic; in binary **GiB** = bytes / 2³⁰) recorded: `MemTotal = 46.93 GiB`, `MemAvailable = 43.64–43.68 GiB`, `Cached = 32.36–32.37 GiB`, `VmRSS = 27.00–27.07 GiB` (`Pss = 26.88 GiB`, `RssAnon = 0.26 GiB`, `RssFile = 26.11–26.18 GiB`, `RssShmem = 0.63 GiB`, `VmSwap = 0.00 GiB`), `majflt = 0`, and `minflt = 427,630–429,217`. Post-session `VmRSS` ranged `27.66–28.91 GiB`. The excluded `primary_r1` `r1_P2A_S` post-load snapshot had `VmRSS = 24.96 GiB` and `50` major faults, so zero major faults is not universal.

Because PolyStrata's web dashboard computes `(MemTotal − MemAvailable) / 2^30` (`3.25–3.28 GiB` post-load across the 8 sessions) and labels it `GB`, reclaimable file-backed pages (`RssFile`, which also includes mappings beyond GGUF weights) are a plausible explanation for why host-available memory stays high while `VmRSS` is ~27 GiB. No simultaneous matched cross-OS UI measurement or per-file mapping breakdown was captured; do not equate Linux `VmRSS` to Windows working set/commit or claim physical RAM savings.

## Interrupted-Run Disclosure & Sensitivity Check (`osb01b_c1_primary_r1`)

The first Linux primary attempt (`osb01b_c1_primary_r1`, started `2026-12-29T15:31:18Z` / `22:31:18 +07:00`, policy `allow-relaxed-deployment`) was interrupted during `r1_W3_D` warm. All 4 observations from `primary_r1` (3 completed + 1 cancelled) are **excluded** from the 32-row primary dataset and preserved separately in [`interrupted_observations.csv`](interrupted_observations.csv):

- **Timeline (2026-12-29):** `P2A_S` cold (`15:31:34.737Z`), `P2A_S` warm (`15:31:46.607Z`), and `W3-D` cold (`15:33:06.656Z`) completed with exact output parity. At `15:33:40Z` (`22:33:40 +07:00`), host `sshd` logged `Connection reset by peer` (delivery of `SIGHUP` to the harness is **inferred**, not directly logged). `W3-D` warm was cancelled around `15:33:41Z` after `34,812 ms` partial prefill (`0` tokens generated, `0 B` SSE, no warm trace). Residual server processes exited cleanly (`exit code 0`) at `15:53:11Z` (`22:53:11 +07:00`). Clean reruns `osb01b_c1_primary_r2` (`15:54:18Z–16:01:42Z`) and `osb01b_c1_support_r1` (`16:02:40Z–16:06:22Z`) ran under the tighter `allow-count-matched-unverified` policy.
- **Selection-bias disclosure:** Pre-run documents did not prospectively specify a whole-attempt exclusion rule for mid-run interruptions. No evidence of performance-based exclusion was identified in the retained execution records, though the retained record cannot prove the absence of selection effects. Completed `primary_r1` rows are **not** pooled as a third repetition.

| Excluded `primary_r1` Observation | Prefill `tok/s` (vs `primary_r2` median) | Decode `tok/s` (vs `primary_r2` median) | Client E2E `ms` (vs `primary_r2` median) | Output Parity |
| --- | --- | --- | --- | --- |
| `P2A_S` Cold (`r1_P2A_S`) | `406.86` (`+0.21%`) | `54.95` (`+0.33%`) | `12,031.5` (`-0.28%`) | Exact (`06546f40...`) |
| `P2A_S` Warm (`r1_P2A_S`) | `420.63` (`+0.13%`) | **`54.90` (`-4.05%`)** | **`11,868.1` (`+2.39%`)** | Exact (`06546f40...`) |
| `W3-D` Cold (`r1_W3_D`) | `592.83` (`-0.16%`) | *(prefill only)* | *(missing / null)* | Exact (`2fa4dca6...`) |
| `W3-D` Warm (`r1_W3_D`) | *(cancelled at `34,812 ms`)* | — | — | `0` generated (`0 B` SSE) |

## Limitations & Files

- **Limitations:** Non-replayable historical private fixtures and seed (`NON_REPLAYABLE_HISTORICAL_INPUTS_PRIVATE`); `n = 2` descriptive samples only; non-same-day Windows baselines (`Dec 24–25`) vs Linux (`Dec 29`); full software-stack differences; different client collectors; Windows thermal/fan curves unavailable; `COUNT_MATCHED_IDENTITY_UNVERIFIED`; `W3-D` is prefill-only (`ct = 12`); `P2A_C`/`P2A_R` diverge greedily even within Windows; not `standard-v1`; upstream maintainer acceptance of withheld private replay inputs and historical dates is discretionary.
- **Supporting files:** [`REPRODUCE.md`](REPRODUCE.md) · [`results.csv`](results.csv) · [`interrupted_observations.csv`](interrupted_observations.csv) · [`evidence-manifest.json`](evidence-manifest.json) · [`config.template.json`](config.template.json) · [`sanitized-logs.md`](sanitized-logs.md) · [`verify_recompute.py`](verify_recompute.py)
