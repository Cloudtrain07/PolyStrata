# Community benchmark on NVIDIA RTX 3060 12 GB

Measured on 2026-12-26 by firetussin. Qwen4-35B-A3B UD-Q4_K_XL on the poly.18 Windows CUDA package across three fresh loads on one card.

## Hardware and software

- RTX 3060 12 GB, Xeon W-2145 (8 cores, 16 threads), 64 GB RAM, NVMe SSD, PCIe 3.0 x16.
- Windows 11 build 26300, NVIDIA driver 591.59, engine built with CUDA 13.0 (driver reports 13.1).
- PolyStrata v0.2.20-poly.18 (`1d358f5c`), release binary `strata-poly` 0.1.66 (`7519242a8142cce4`, asset `strata-poly-windows-x64-932700327a247a50.zip`, SHA-256 `963bcf47bf0670d9e422ac0569669d0fc5ae93736b1619c52b5009f5e760e701`).
- Idle Windows desktop on this GPU (~634 MiB VRAM before load), 170 W power limit.

## Model and configuration

- [Pinned repository and SHA-256 checksums](https://github.com/simplexai-labs/PolyStrata/blob/1d358f5cc985e559ff9ec0517c23836cb659e4a5/terminal/setup.py#L1526) for `Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf` (Unsloth Dynamic, SHA-256 verified).
- Vision off. No custom packs or profiles; each load started from the bundled `terminal/data/expert-profile-qwen4.txt`.
- 32,768 tokens, `--vram-reserve-mib 960`, `--conversation-cache-mib auto`, default KV, streaming, prefill and RAM settings.
- Embedded MTP on, thinking off, temperature 0, no calibration or speed projection.

```text
python serve/server.py --engine strata --config strata-qwen4-ud-q4_k_xl.json --port 8099
```

## Method

From `terminal/`, reset the expert profile to the bundled `data/expert-profile-qwen4.txt` and start a fresh server for each of three loads (`N1`–`N3`). After the ready check, run [`python tools/strata_bench.py --url http://127.0.0.1:8099 --clients 2 --long`](https://github.com/simplexai-labs/PolyStrata/blob/1d358f5cc985e559ff9ec0517c23836cb659e4a5/terminal/tools/strata_bench.py). Discard one warm-up chat and a 1K prompt. Keep the expert cache warm within each load. Repeat each test three times with fresh tags, retaining conversation history within each agent session (`corpus_sha256`: `db5b617cae17`). Output caps were 100 tokens per chat, 24 per fresh prompt, 64 per agent turn and 128 per client. On `N1`, also run `python tools/needle_bench.py` at defaults and with `--lengths 8k,16k,32k --depths 10,50,90`.

## Results

Medians and ranges across the three load medians (`N1`–`N3`). Runs count requests, agent follow-up turns or two-client bursts. Rates use engine timings except for burst totals over wall time. TTFT is per request over HTTP, excluding loading (29.6–32.1 s to ready). Two clients shared one server slot, so latency includes queueing.

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Qwen4 short chat | 57 | 0 | 100 | 27 | 211.1 (207.4–211.8) | 81.5 (79.1–82.4) | 0.29 (0.28–0.29) |
| Qwen4 4K | 4020 | 0 | 24 | 9 | 1274.0 (1258.9–1274.7) | 72.2 (69.3–74.2) | 3.17 (3.17–3.21) |
| Qwen4 16K | 16058 | 0 | 24 | 9 | 1745.8 (1724.9–1746.2) | 81.9 (77.3–82.6) | 9.23 (9.23–9.38) |
| Qwen4 agent session | 9112 (9110–9116) | 5781 (5779–5785) | 57 (56–60) | 45 | 986.2 (907.8–986.8) | 75.4 (34.2–79.5) | 3.14 (3.14–3.16) |
| Qwen4 2 clients | not measured | not measured | 256 | 9 | not measured | 67.4 (66.4–67.7) | 1.27 (1.24–1.30) |

Per-load JSON — Qwen4 [N1](qwen4-ud-q4_k_xl/N1/results.json), [N2](qwen4-ud-q4_k_xl/N2/results.json), [N3](qwen4-ud-q4_k_xl/N3/results.json)

The engine loaded 3,555–3,560 of 10,496 routed experts into VRAM (6,910–6,922 MiB expert cache) and reported 1,214–1,226 MiB of free VRAM after the suite. Whole-load GPU samples peaked at 11,566–11,646 MiB VRAM, 65 °C and 155 W. Two-client request latency was 3.03 (1.71–4.57) seconds across all 18 requests. No requests failed. The suite skipped the 32K prompt because it exceeded the 32,768-token context.

## Correctness and limitations

All three loads replied `ready`. On `N1`, `tools/needle_bench.py` found 3/3 needles at 32K (27,298–27,299 prompt tokens) and 9/9 across the 8K/16K/32K ladder at 10%/50%/90% depth. No quality or vision evaluation was run.

One agent-session load (`N1`) had a lower decode median (34.2 tok/s) than `N2` (75.4) and `N3` (79.5), pulling the reported agent decode range to 34.2–79.5 tok/s; all three loads reached 69.1% conversation cache hits. Compared with the earlier [poly.15 report on this card](https://github.com/simplexai-labs/PolyStrata/pull/809), short-chat decode (81.5 vs 80.1 tok/s), 4K prefill (1,274.0 vs 1,265.7), 16K prefill (1,745.8 vs 1,730.1) and 2-client throughput (67.4 vs 64.3) are within ~1–5%; the agent corpus hash differs (`db5b617cae17` vs `385bf60361b7`), and no same-night poly.15 vs poly.18 A/B was run.
