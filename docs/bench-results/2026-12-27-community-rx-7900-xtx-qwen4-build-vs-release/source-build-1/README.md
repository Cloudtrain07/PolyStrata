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
strata-poly --model Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --max-context 65536 --expert-profile sb1-E-profile.txt --conversation-cache-mib auto --kv-whole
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 210.9 (166.1-267.0) | 0.08 (0.07-0.10) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 5514.4 (5411.2-5628.7) | not measured | 0.73 (0.72-0.75) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 5434.9 (5361.4-5542.0) | not measured | 2.97 (2.91-3.01) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 5342.4 (5314.5-5440.9) | not measured | 6.02 (5.91-6.05) |
| agent session, follow-up turns | 14969 (14945-14993) at the last turn | see below | up to 64 | 3 | see below | 206.4 (157.7-239.0) | 0.67 (0.36-0.74) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.1 % (69.0-69.1); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14178 (14178-14178) new tokens of the files are read once); first turn (nothing cached) first token: 0.21 s (0.20-0.31). Corpus: `repo_docs` (db5b617cae17) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 2349.4 | 0.314 | 252.6 |
| 1 | 4084 | 577 | 3507 | 4776.6 | 0.741 | 238.7 |
| 2 | 5734 | 4136 | 1598 | 4490.0 | 0.361 | 219.7 |
| 3 | 9125 | 5794 | 3331 | 4619.3 | 0.728 | 178.2 |
| 4 | 11974 | 9175 | 2799 | 4375.5 | 0.654 | 195.4 |
| 5 | 14969 | 12021 | 2948 | 4419.1 | 0.675 | 162.0 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 51 s.
