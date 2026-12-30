# Muse-Glimmer-1.5-30B

Back to [README.md](../../README.md)

**Muse-Glimmer-1.5-30B** by Meta is a 30B dense multimodal Transformer (`general.architecture`: `muse-glimmer` /
`muse_glimmer`, 52 layers, hybrid Sliding-Window Attention + Global Attention, per-head QK-norm, sigmoid attention
output gate, and dense SwiGLU FFN). Unlike PolyStrata's mixture-of-experts models, every parameter is active on every
token. It reads both text and images, supports structured tool calling and reasoning effort levels, and pairs with an
external DFlash2 block drafter.

> **Status:** The full engine, vision, and server stack is live on `strata-poly` for **NVIDIA CUDA** (standard GGUFs
> and lossless NVFP4 dense weights), **Apple Silicon Metal** (`Apple9` and `Apple10`, including calibrated 64 GB+
> defaults), **Vision** (`strata-vision` on CUDA, Metal, and CPU), and **HTTP serving** (`terminal/serve/` across
> OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages). Interactive `setup.py --family` download wiring
> is not yet added, so you currently point PolyStrata at a local GGUF or convert a local ModelOpt NVFP4 checkpoint.

## How fast is it?

Measured on the release-freeze build (`strata-poly`, same-window runs):

| Hardware | Backend | Format | Mode / Workload | Prefill (tokens/s) | Decode (tokens/s) | Memory / Notes |
| --- | --- | --- | --- | ---: | ---: | --- |
| Apple M5 Pro (20-core GPU, 64 GB UMA, macOS) | Metal | UD-Q4_K_XL (`--kv q8_0`) | `0-env` default (`solo_600` / `solo_4k`, `T=0.6`) | — | 175.1 (`solo_600`) / 39.7 (`solo_4k`) | `0.00 MiB` swap; `8×32K` concurrent `ITL p95` `+39.1%` tighter |
| Apple M5 Pro (20-core GPU, 64 GB UMA, macOS) | Metal | UD-Q4_K_XL (`--kv q8_0`) | `0-env` default (`16×32K` concurrent) | — | 176.3 (aggregate) | `0.00 MiB` swap |
| Apple M5 Pro (20-core GPU, 64 GB UMA, macOS) | Metal | UD-Q4_K_XL (`--kv q8_0`) | Opt-in Apple10 Tree16 (`solo_4k` / `solo_32k`) | — | 54.9 (`solo_4k` `T=0.6`, `+38.4%`) / 40.5 (`solo_4k` `T=0`, `+20.4%`) / 43.7 (`solo_32k` `T=0.6`) | `0.00 MiB` swap |
| NVIDIA DGX Spark (GB10, 128 GB UMA, Linux aarch64) | CUDA 13 | `0-env` `linux-uma` | Solo | 3,128.4 | 62.8 | `4.15×` reads / `+11.0%` writes vs `AUTOTUNE=0` |
| NVIDIA RTX 4090 D (24 GB, Linux) | CUDA 13 | Q4_K_M / NVFP4 | — | — | Supported (CUDA / NVFP4; same-window release numbers pending) | — |
| NVIDIA RTX PRO 6000 Blackwell (96 GB, Linux) | CUDA 13 | NVFP4 / Q4_K_M | — | — | Supported (CUDA / NVFP4; same-window release numbers pending) | — |

## What you need

Because Muse-Glimmer-1.5-30B is a 30B dense model, interactive speeds require fitting the weights and KV cache inside
GPU VRAM or Apple Silicon unified memory.

| | |
| --- | --- |
| **NVIDIA CUDA** | **24 GB VRAM or more** recommended for 4-bit GGUF (`Q4_K_M`) or lossless NVFP4 weights; 48–96 GB VRAM for larger quantizations (`Q8_0`), long contexts, or concurrent batch serving. Supports `fp16`, `--kv q8_0`, and `--kv nvfp4` KV caches, KV Copy-on-Write (`CoW`) shared prefix, and solo/batch DFlash2 speculative decoding. |
| **Apple Silicon (Metal)** | **Apple Silicon Mac (`Apple9` / `Apple10`, e.g., M4 / M5)** with **32 GB+ unified memory** for 4-bit GGUF (`Q4_K_M`); **64 GB+ unified memory** enables calibrated `Apple10` defaults, `Q4_K` planar/wide kernels, KV CoW shared prefix, and solo/batch DFlash2. |
| **Vision (images)** | Supported by `strata-vision` on CUDA, Metal, and CPU (`<\|patch\|>`, `<\|image_start\|>`, `<\|image_end\|>`). |
| **System** | Linux, Windows (CUDA), or macOS 15+ (Apple Silicon Metal). |

Memory sizes above are architectural sizing guides for a 30B dense checkpoint (on Apple M5 Pro 64 GB UMA, `UD-Q4_K_XL`
with `--kv q8_0` ran with `0.00 MiB` swap across solo and `16×32K` concurrent workloads).

## Running Muse-Glimmer-1.5-30B

### From an existing GGUF

Point `strata-poly` (or a `terminal/strata-muse-glimmer.json` run config) at your local `muse-glimmer` GGUF file. To
enable speculative block drafting, pass your DFlash2 drafter with `--draft-model`:

```bash
strata-poly --serve \
  --model /path/to/Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --max-context 32768 \
  --kv q8_0
```

Add `--draft-model /path/to/muse-dflash2.safetensors` to enable DFlash2 drafting (solo and concurrent batch decoding on
CUDA and Metal).

### Converting a ModelOpt NVFP4 checkpoint (NVIDIA CUDA)

If you have a Hugging Face ModelOpt QAT NVFP4 checkpoint and a template `muse-glimmer` GGUF (for metadata and tokenizer
tables), convert it losslessly to a PolyStrata `block_nvfp4` GGUF using `terminal/tools/muse_nvfp4_gguf.py` (standard
library + `numpy`, no PyTorch required, under 2 GiB RAM):

```bash
python3 terminal/tools/muse_nvfp4_gguf.py \
  --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --template-gguf /path/to/Muse-Glimmer-1.5-30B-template.gguf \
  --outfile /path/to/Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --verify
```

`--verify` checks bit-exact dequantization parity against the source safetensors (`--verify-all` checks every layer and
tensor).

## API, thinking and tool calling

When served through `terminal/serve/server.py`, Muse-Glimmer-1.5-30B works with all three PolyStrata APIs (OpenAI Chat
Completions `/v1/chat/completions`, OpenAI Responses `/v1/responses`, and Anthropic Messages `/v1/messages`) as well as
the one-command Coding Agent launchers (`polystrata claude`, `polystrata codex`, `polystrata opencode`):

- **Tokenizer:** extracts the embedded tokenizer from the GGUF (`llama4` GPT-4o pre-tokenizer pattern, cleanly
  disambiguated even when a GGUF declares `tokenizer.ggml.pre = "inkling2"`).
- **Turn boundaries:** keeps `<|eom|>` internal between reasoning/commentary and final/tool turns; only `<|eot|>` and
  `<|end_of_text|>` stop generation.
- **Reasoning effort:** supports `low`, `medium`, `high`, and `xhigh` (`off` / `none` / `minimal` map to `low`, and
  `max` maps to `xhigh` to satisfy the model's chat template).
- **Tool calling:** parses `<atem:function_calls>` (`<atem:invoke>` / `<atem:parameter>`) into standard streaming and
  non-streaming tool calls and normalizes assistant `tool_calls` arguments to JSON objects for the chat template.
- **KV cache formats:** `fp16` (default), `--kv q8_0`, and `--kv nvfp4`.

## Engine details

- **Hybrid SWA / Global attention:** rolling ring buffer on SWA layers and growable KV cache on Global layers, with
  shared-prefix KV Copy-on-Write (`CoW`) on supported CUDA (`sm_80+`) and Metal configurations.
- **NVFP4 dense kernels (CUDA):** native NVFP4 dense weight execution and `head_dim = 128` NVFP4 KV attention paths on
  supported NVIDIA GPUs.
- **Apple Silicon Metal (`Apple9` / `Apple10`):** fused `Q4_K` decode/prefill kernels, Q8/NVFP4 MPP attention, and
  solo/batch DFlash2 drafting. See [docs/MAC.md](../MAC.md) and [docs/BACKENDS.md](../BACKENDS.md).
