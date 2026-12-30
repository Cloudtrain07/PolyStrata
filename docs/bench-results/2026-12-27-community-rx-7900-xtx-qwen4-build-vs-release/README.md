# Community benchmark on AMD Radeon RX 7900 XTX: source build against release package (Qwen4)

Measured on 2026-12-27 by @dontaskmeformyname. The same `v0.2.20-poly.18` source, once compiled on my PC with
Arch's ROCm 10.2 compiler and once as the release package. **The source build read prompts 7.5 to 10% slower;
writing speed showed no consistent difference.** One card, one model, one distribution.

## The two arms

| | Source build | Release package |
| --- | --- | --- |
| Program | built from 1d358f5cc, engine source hash `7519242a8142cce4` | `strata-poly-linux-x64-hip-rdna3-7519242a8142cce4` |
| GPU compiler | `rocm-llvm 2:10.2-2` (`bdc35841c`, Arch `extra`) | TheRock `10.2.0a20260930` (`4f43f4746`) |
| ROCm libraries | system `/opt/rocm` | the package's own `rocm/lib` |
| Build | `cmake`, the HIP options of `build_engine_poly_hip`, gfx1100, `STRATA_PORTABLE=OFF` | as shipped (portable) |

Loaded libraries were checked in `/proc/<pid>/maps` for the running engines.

## Hardware and software

- RX 7900 XTX 24 GB (gfx1100), Ryzen 7 7800X3D, 92 GiB RAM
- CachyOS Linux, kernel 7.4.0-6; `rocm-core 10.2-1.1`, `hip-runtime-amd 10.2-1`
- Desktop on the iGPU; a web browser and a chat app were open in both arms
- GPU core voltage offset -100 mV in both arms (undervolt), so the absolute numbers are not stock values

## Model and configuration

- ISTA-DASLab Qwen4-35B-A3B GSQ-RCO IQ3_XXS, revision `59927ab1c064e8e822557d052bc92023ec7e26c3`
- `--max-context 65536 --conversation-cache-mib auto --kv-whole`, the shipped expert profile (a fresh copy for every
  load), no environment switches, all 10496 routed experts in VRAM, no picture reader
- Run configs: `run-config-source-build.json`, `run-config-release.json`
- Not setup's defaults: context 65536 instead of the recommended 32768, so that the 32K prompt test fits

## Method

1. `terminal/tools/strata_bench.py --long --runs 3`, four loads in the order source, release, release, source
2. `strata bench run --suite standard-v1`, once per arm on a freshly loaded engine
3. `terminal/tools/ab_engine.py --rounds 4` (order alternates each round)

The files in the subfolders are as the tools wrote them.

## Results

`strata_bench.py`: prompt tokens/s, median of 3 fresh prompts, both loads listed.

| Fresh prompt | Source build | Release package | Source build against release |
| --- | --- | --- | --- |
| 4K (4020 tokens) | 5514, 5503 | 5938, 5979 | -7.5% |
| 16K (16058 tokens) | 5435, 5422 | 5882, 5885 | -7.7% |
| 32K (32049 tokens) | 5342, 5367 | 5825, 5816 | -8.0% |

Decode: short chat 211 and 244 tokens/s (source) against 243 and 234 (release); agent session 206 and 193 against
199 and 196.

`standard-v1`: median (range) of 3 repetitions, one load per arm.

| Case | Source build | Release package | Source build against release |
| --- | --- | --- | --- |
| prompt-4k, prompt tokens/s | 5315 (5287-5345) | 5902 (5883-5930) | -10.0% |
| prompt-16k, prompt tokens/s | 5231 (5221-5257) | 5786 (5773-5811) | -9.6% |
| prompt-4k, decode tokens/s | 216 (208-229) | 217 (211-232) | |
| prompt-16k, decode tokens/s | 240 (236-241) | 230 (210-242) | |

`ab_engine.py`, medians of 4 rounds: the long prompt (6356 tokens) read at 5462 tokens/s (source) against 5978
(release), -8.6%. Chat decode was 300/300, 235/236 and 217/217 tokens/s.

## Correctness and limitations

- `standard-v1` sanity checks: source build 8 of 12, release package 9 of 12, one sampled run each
  (temperature 1.0). This does not show a difference between the builds.
  - I1, I2 (both arms) and I3 (source build): the right JSON inside a Markdown code fence, which the check rejects.
  - R4: the source build gave the right values inside a code fence; the release package answered
    `{"north": 85, "south": 86}`, a misreading of the task.
- The reports say "release build" for both arms. That means the tagged source; arm "source build" is not the
  ready-made package (see the track notes). Their "rocm 10.2.0" is the system's, also for the release package, which
  loads its own libraries.
- `standard-v1` is defined for Qwen3.8-Flash-Next; here it ran on Qwen4 as a custom track.
- Not tested: Arch itself, other distributions, AMD's own ROCm packages, other GPUs, other models, Windows. This is
  not a statement about source builds in general.
