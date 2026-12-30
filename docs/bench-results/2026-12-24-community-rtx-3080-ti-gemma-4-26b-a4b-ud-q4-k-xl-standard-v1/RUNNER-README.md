# Strata standard benchmark: NVIDIA GeForce RTX 3080 Ti

Protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261224T223147Z-1e023316`, started 2026-12-24T22:31:47Z. **Status: nonconforming.**

Written by `strata bench run`. The machine-readable result is [results.json](results.json); every request, its raw usage and timings and the client event offsets are in [outputs.jsonl](outputs.jsonl).

This run is not a complete standard result:

- the Strata commit is unknown (not a git checkout and no COMMIT file)
- no model file could be hashed
- performance-prompt-4k-r1 measured 3846 prompt tokens, outside 2% of its target
- performance-prompt-16k-r1 measured 15493 prompt tokens, outside 2% of its target
- performance-prompt-4k-r2 measured 3846 prompt tokens, outside 2% of its target
- performance-prompt-16k-r2 measured 15493 prompt tokens, outside 2% of its target
- performance-prompt-4k-r3 measured 3846 prompt tokens, outside 2% of its target
- performance-prompt-16k-r3 measured 15493 prompt tokens, outside 2% of its target
- sanity-R1 measured 3845 prompt tokens, outside 2% of its target
- sanity-R2 measured 3845 prompt tokens, outside 2% of its target
- sanity-R3 measured 15491 prompt tokens, outside 2% of its target
- sanity-R4 measured 15497 prompt tokens, outside 2% of its target

## Hardware and software

- GPU: NVIDIA GeForce RTX 3080 Ti (12.0 GiB dedicated)
- CPU: AMD Ryzen 7 7800X3D 8-Core Processor; RAM: 30.5 GiB
- Storage of the model files: not measured
- OS: Ubuntu 26.04.1 LTS 7.0.0-56-generic; drivers: gpu-driver 620.70.06; runtime: cuda 13.5
- Strata commit: `not measured`; engine 0.1.66; release build
- Background work: not measured

## Model and configuration

- Model: gemma-4-26b-a4b-it-qat-ud-q4_k_xl; quantization UD-Q4_K_XL; revision not measured; source revision not measured
- Files: not measured
- Track: **custom** (no notes given by the operator)
- Context 131072 tokens; server capacity 1 slot(s)
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0, reasoning_effort xhigh; thinking on, preserved
- Engine options: `config.json`; chat template: `provenance/chat_template.jinja`

## Method

The frozen requests of `bench/prompts/standard-v1` (corpus `e75eff8b9feea04f...`) were sent over loopback HTTP, streaming, one at a time, in this order: 1 warm-up (excluded), 3 repetitions of the short, 4K and 16K prompts, and the twelve sanity checks. Prompt and decode speed are the engine's own `timings`; time to first token is the client's monotonic clock from dispatch to the first nonempty reasoning, answer or tool-call delta. No request was retried. Time after the model loaded: 1 min 7 s.

## Results

| Case | Prompt tok/s | Decode tok/s | TTFT s | First answer s | Total s | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| short | n/a | 195.3 (193.4-206.3) n=3 | 0.23 (0.15-0.52) n=3 | not measured | 2.9 (2.6-3.1) n=3 | 3/3 |
| prompt-4k | 3118.5 (3104.9-3142.7) n=3 | 185.8 (177.5-187.3) n=3 | 1.26 (1.25-1.26) n=3 | not measured | 4.0 (4.0-4.1) n=3 | 3/3 |
| prompt-16k | 3513.2 (3506.6-3521.3) n=3 | 158.8 (157.5-159.0) n=3 | 4.44 (4.44-4.52) n=3 | not measured | 7.6 (7.6-7.7) n=3 | 3/3 |

Cells are median (min-max) n=samples. Short is a prompt of about 80 tokens: its prompt rate is dominated by the fixed cost of a request, so it is not shown; read prompt speed from prompt-4k and prompt-16k. Capped = requests that reached the 512-token cap, reasoning and answer together. A capped request's total time is the time to the cap, not to an answer, and it has no first-answer time when it was still reasoning.

| Phase | Planned | Completed | Truncated | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| warmup | 1 | 0 | 1 | 0 | 0 |
| performance | 9 | 0 | 9 | 0 | 0 |
| sanity | 12 | 12 | 0 | 0 | 0 |
| concurrency | 0 | 0 | 0 | 0 | 0 |

Sanity checks: **9 of 12**.

| Case | Result | Reason |
| --- | --- | --- |
| I1 | fail | the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0)) |
| I2 | pass | the expected JSON value |
| I3 | fail | the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0)) |
| I4 | pass | the exact expected text |
| R1 | pass | the exact expected text |
| R2 | pass | the exact expected text |
| R3 | pass | the exact expected text |
| R4 | fail | the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0)) |
| T1 | pass | the expected tool call |
| T2 | pass | the expected tool call |
| T3 | pass | the expected tool call |
| T4 | pass | the expected tool call |

## Failures, exclusions and limitations

- No request failed.
- Excluded from speed summaries: performance-prompt-16k-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-16k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-prompt-4k-r3: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r1: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r2: first_answer_s is not available for this request
- Excluded from speed summaries: performance-short-r3: first_answer_s is not available for this request
- Prompt-prefix reuse is the shared template prefix only; the cache was not emptied between requests, and the expert cache stays warm and evolves. These are not cold-model measurements.
- Output caps include reasoning; a request that reaches its cap is `truncated` and fails its sanity check.
- The runner cannot see other programs on the machine, the repeat-stop and loop-recovery switches of the server, or the quantization repository's revision; see `missing` in results.json for every value it could not read.
- The server had answered no request before this run (a freshly loaded engine).
