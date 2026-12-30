# Sanitized Supporting Log Excerpts

All private filesystem paths have been replaced with `<PATH_TO_...>` placeholders. Numeric measurements, timestamps, flags, warnings, expert admission counts, and timing lines are preserved verbatim from retained session logs.

## 1. Windows 11 Historical Baseline Startup & Request Lines (`mmq-p2a-owner-r2` / `A1_P2A_S`)

Shows the historical `--vram-physical` exception, the verbatim `poly.17` DXGI budget warning on both cards (GPU 1 drove the Windows desktop), effective reserves (`304 / 336 MiB`), matched expert admission (`1,258 / 977`), and request timing lines.

```text
[strata] 2026-12-25 10:35:47 engine started: <PATH_TO_STRATA_POLY_WIN> --serve --model <PATH_TO_MODEL_SHARD_1_GGUF> --max-context 131072 --kv-whole --kv q8_0 --layer-split 24 --prompt-batch 1024 --stage-ring 0 --stage-next 0 --prompt-cache 0 --conversation-cache-mib 0 --vram-reserve-mib 256 --mtp-window 4 --draft-cache-boost 4.0 --threads 8 --expert-profile <PATH_TO_SESSION_EXPERT_PROFILE> --vram-physical --conversation-cache-min-free-mib 8192 --trace-events
strata-poly: Qwen4 PLE gather pool: 32 threads (STRATA_PLE_THREADS)
strata-poly: the experts' split is frozen for the engine's whole run (STRATA_FREEZE_EXPERTS): greedy answers are a function of the request alone, and the only cache change after load is the serve VRAM resize
strata-poly: WARNING: --vram-physical / STRATA_VRAM_PHYSICAL=1 ignores the Windows DXGI budget (5187 MiB); use only on a dedicated GPU with no display attached (exceeding the DXGI budget on a display-driving GPU can cause WDDM spillover to system RAM)
strata-poly: --vram-physical: the card's free VRAM is read from NVML: 5864 of 6144 MiB free now (CUDA's figure, capped by the Windows budget: 5097 MiB)
strata-poly: post-cache VRAM audit: +48 MiB (graphs=48 MiB) -> effective reserve 304 MiB
strata-poly: the experts' split is frozen for the engine's whole run (STRATA_FREEZE_EXPERTS): greedy answers are a function of the request alone, and the only cache change after load is the serve VRAM resize
strata-poly: WARNING: --vram-physical / STRATA_VRAM_PHYSICAL=1 ignores the Windows DXGI budget (5177 MiB); use only on a dedicated GPU with no display attached (exceeding the DXGI budget on a display-driving GPU can cause WDDM spillover to system RAM)
strata-poly: --vram-physical: the card's free VRAM is read from NVML: 5324 of 6144 MiB free now (CUDA's figure, capped by the Windows budget: 5087 MiB)
strata-poly: post-cache VRAM audit: +80 MiB (graphs=48 MiB, draft=32 MiB) -> effective reserve 336 MiB
strata-poly: layers 0 to 23 on card 0: 1258 of 6144 routed experts in VRAM (2.0 GiB)
strata-poly: layers 24 to 39 on card 1: 977 of 4352 routed experts in VRAM (1.6 GiB)
strata-poly: split elastic KV ceiling: 131072 tokens across 1 sequence
strata-poly: loaded in 4.4 s; 2235 of 10496 routed experts in VRAM (3.6 GiB), 8 CPU threads
strata-poly: ready for requests (context 131072); an engine that waits for one uses no CPU
strata serve: prompt 2048 tokens = 0 reused + 2048 read in 6134 ms (333.9 tok/s), 384 generated in 8676 ms (44.3 tok/s), drafts accepted 275 of 306
strata serve: prompt 2048 tokens = 0 reused + 2048 read in 5878 ms (348.4 tok/s), 384 generated in 8679 ms (44.2 tok/s), drafts accepted 272 of 302
strata-poly: 0 of 4096 prompt tokens were not read again (0.0%); 0 conversations parked in 0 MiB, 0 pushed out; 540 MiB of VRAM free at the end
strata-poly: the engine ends (exit code 0)
```

## 2. CachyOS Linux Completed Startup & Request Lines (`osb01b_c1_primary_r2` / `r1_P2A_S`)

Shows matched flags (without `--vram-physical`), identical effective reserves (`304 / 336 MiB`), identical expert counts (`1,258 / 977`), and clean exit.

```text
[strata] 2026-12-29 22:54:20 engine started: <PATH_TO_STRATA_POLY_LINUX> --serve --model <PATH_TO_MODEL_SHARD_1_GGUF> --max-context 131072 --kv-whole --kv q8_0 --layer-split 24 --prompt-batch 1024 --stage-ring 0 --stage-next 0 --prompt-cache 0 --conversation-cache-mib 0 --vram-reserve-mib 256 --mtp-window 4 --draft-cache-boost 4.0 --threads 8 --expert-profile <PATH_TO_SESSION_EXPERT_PROFILE> --trace-events
strata-poly: Qwen4 PLE table 10986 MiB: madvise(MADV_RANDOM) applied
strata-poly: Qwen4 PLE gather pool: 32 threads (STRATA_PLE_THREADS)
strata-poly: the experts' split is frozen for the engine's whole run (STRATA_FREEZE_EXPERTS): greedy answers are a function of the request alone, and the only cache change after load is the serve VRAM resize
strata-poly: post-cache VRAM audit: +48 MiB (graphs=48 MiB) -> effective reserve 304 MiB
strata-poly: post-cache VRAM audit: +80 MiB (graphs=48 MiB, draft=32 MiB) -> effective reserve 336 MiB
strata-poly: layers 0 to 23 on card 0: 1258 of 6144 routed experts in VRAM (2.0 GiB)
strata-poly: layers 24 to 39 on card 1: 977 of 4352 routed experts in VRAM (1.6 GiB)
strata-poly: loaded in 1.8 s; 2235 of 10496 routed experts in VRAM (3.6 GiB), 8 CPU threads
strata-poly: ready for requests (context 131072); an engine that waits for one uses no CPU
strata serve: prompt 2048 tokens = 0 reused + 2048 read in 5016 ms (408.3 tok/s), 384 generated in 7085 ms (54.2 tok/s), drafts accepted 288 of 327
strata serve: prompt 2048 tokens = 0 reused + 2048 read in 4869 ms (420.6 tok/s), 384 generated in 6780 ms (56.6 tok/s), drafts accepted 288 of 291
strata-poly: 0 of 4096 prompt tokens were not read again (0.0%); 0 conversations parked in 0 MiB, 0 pushed out; 326 MiB of VRAM free at the end
strata-poly: the engine ends (exit code 0)
```

## 3. Interrupted Linux Attempt (`osb01b_c1_primary_r1` / `r1_W3_D`) Cancellation & Shutdown

Shows `W3-D` cold completing normally (`40,960` read in `69,092 ms`, `12` generated), followed by `W3-D` warm cancellation after `34,812 ms` (`0` generated) following the observed `sshd` connection reset at `2026-12-29T15:33:40Z` (`22:33:40 +07:00`), and clean residual shutdown (`exit code 0`) at `2026-12-29T15:53:11Z` (`22:53:11 +07:00`).

### Engine log excerpt
```text
[strata] 2026-12-29 22:31:54 engine started: <PATH_TO_STRATA_POLY_LINUX> --serve --model <PATH_TO_MODEL_SHARD_1_GGUF> ... --expert-profile <PATH_TO_SESSION_EXPERT_PROFILE> --trace-events
strata-poly: layers 0 to 23 on card 0: 1258 of 6144 routed experts in VRAM (2.0 GiB)
strata-poly: layers 24 to 39 on card 1: 977 of 4352 routed experts in VRAM (1.6 GiB)
strata-poly: loaded in 1.8 s; 2235 of 10496 routed experts in VRAM (3.6 GiB), 8 CPU threads
strata serve: prompt 40960 tokens = 0 reused + 40960 read in 69092 ms (592.8 tok/s), 12 generated in 207 ms (58.1 tok/s), drafts accepted 8 of 9
strata serve: prompt 40960 tokens = 0 reused + 0 read in 34812 ms (0.0 tok/s), 0 generated in 0 ms (0.0 tok/s)
strata-poly: 0 of 81920 prompt tokens were not read again (0.0%); 0 conversations parked in 0 MiB, 0 pushed out; 356 MiB of VRAM free at the end
strata-poly: the engine ends (exit code 0)
```

### Console log excerpt (warm cancellation & shutdown)
```text
[strata] reading the prompt: 19,455 of 40,960 tokens, 31 s so far
[strata] reading the prompt: 20,479 of 40,960 tokens, 34 s so far
[strata] done: 0 tokens in 35 s (no speed) (cancel, cancel=True)
[strata] slo: {"queue_wait_ms":0.05,"vision_ms":0.0,"vision_hit":0,"vision_miss":0,"vision_kv_skip":0,"quiesce_ms":0.0,"prefill_ms":34812.4,"prefill_tps":0.0,"decode_ms":0.0,"decode_tps":0.0,"solo_switches":0,"d_per_r":0.0}

[strata] stopping (Ctrl+C again to end the engine at once) ...
[strata] stopped
```
