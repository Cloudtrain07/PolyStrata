# Community benchmark on AMD Radeon RX 7900 XTX

Measured on 2026-12-27 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon RX 7900 XTX, 24 GiB VRAM
- CPU: AMD Ryzen 7 7800X3D 8-Core Processor (8 cores, 16 threads); installed RAM: 91.9 GiB; storage: sda     Samsung SSD 860 PRO 2TB sata; sdb     Flash Drive             usb; zram0; nvme1n1 CT1000T700SSD3          nvme; nvme0n1 Samsung SSD 980 1TB     nvme
- OS: Linux 7.4.0-6-cachyos; GPU driver: not read; CUDA (driver supports up to): not read
- PolyStrata: project 0.1.66, commit 1d358f5c; engine 0.1.66
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ista-iq3_xxs
- Context: 65536 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged (hip backend); thinking off for the suite; temperature 0

```text
strata-poly --model Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 65536 --expert-profile sb3-R-profile.txt --conversation-cache-mib auto --kv-whole
```

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a PolyStrata server (started by the benchmark from the install configuration); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 233.8 (220.0-295.2) | 0.07 (0.07-0.08) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 5978.6 (5878.1-6132.7) | not measured | 0.68 (0.66-0.69) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 5884.9 (5849.3-6011.5) | not measured | 2.74 (2.69-2.76) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 5816.4 (5798.1-5939.1) | not measured | 5.53 (5.42-5.55) |
| agent session, follow-up turns | 15010 (14998-15014) at the last turn | see below | up to 64 | 3 | see below | 195.8 (175.6-228.2) | 0.60 (0.32-0.67) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.2 % (69.1-69.2); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14180 (14178-14180) new tokens of the files are read once); first turn (nothing cached) first token: 0.19 s (0.19-0.31). Corpus: `repo_docs` (db5b617cae17) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 2550.2 | 0.307 | 269.3 |
| 1 | 4095 | 588 | 3507 | 5494.3 | 0.645 | 181.9 |
| 2 | 5757 | 4158 | 1599 | 5076.2 | 0.32 | 200.7 |
| 3 | 9152 | 5820 | 3332 | 5170.7 | 0.652 | 204.1 |
| 4 | 12010 | 9211 | 2799 | 5179.5 | 0.548 | 223.9 |
| 5 | 15014 | 12066 | 2948 | 4963.0 | 0.602 | 187.3 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 47 s.
