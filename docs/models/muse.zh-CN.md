# Muse-Glimmer-1.5-30B

返回 [README.zh-CN.md](../../README.zh-CN.md)

**Muse-Glimmer-1.5-30B** 是 Meta 发布的 30B 稠密多模态 Transformer 模型（GGUF `general.architecture` 为 `muse-glimmer` /
`muse_glimmer`，52 层，混合滑动窗口注意力 SWA + 全局注意力，带逐头 QK-norm、sigmoid 注意力输出门控和稠密 SwiGLU FFN）。
与 PolyStrata 支持的 MoE 模型不同，它每个 token 都会激活全部 30B 参数。它支持文字和图片输入、结构化工具调用、思考力度控制，
并支持外接 DFlash2 块级草稿模型做投机解码。

> **当前状态：** `strata-poly` 已经完整接入引擎、视觉和服务端全栈：支持 **NVIDIA CUDA**（标准 GGUF 与无损 NVFP4 稠密权重）、
> **Apple 芯片 Metal**（`Apple9` / `Apple10`，含 64 GB+ 内存的校准默认配置）、**视觉编码**（`strata-vision` 的 CUDA / Metal / CPU
> 后端），以及 **HTTP 服务**（`terminal/serve/` 完整兼容 OpenAI Chat Completions、OpenAI Responses 和 Anthropic Messages）。
> 交互式 `setup.py --family` 自动下载菜单尚未接入，当前请直接指向本地 GGUF 文件，或使用内置脚本转换本地 ModelOpt NVFP4 权重。

## 速度有多快？

以下为封板构建在 `strata-poly` 上的同窗实测数据：

| 硬件 | 后端 | 权重格式 | 模式 / 负载 | 读提示（tokens/s） | 写回答（tokens/s） | 内存 / 备注 |
| --- | --- | --- | --- | ---: | ---: | --- |
| Apple M5 Pro（20 核 GPU，64 GB 统一内存，macOS） | Metal | UD-Q4_K_XL（`--kv q8_0`） | `0-env` 默认（`solo_600` / `solo_4k`，`T=0.6`） | — | 175.1（`solo_600`）/ 39.7（`solo_4k`） | `0.00 MiB` swap；`8×32K` 并发 `ITL p95` 收紧 `+39.1%` |
| Apple M5 Pro（20 核 GPU，64 GB 统一内存，macOS） | Metal | UD-Q4_K_XL（`--kv q8_0`） | `0-env` 默认（`16×32K` 并发） | — | 176.3（总吞吐） | `0.00 MiB` swap |
| Apple M5 Pro（20 核 GPU，64 GB 统一内存，macOS） | Metal | UD-Q4_K_XL（`--kv q8_0`） | 可选 Apple10 Tree16（`solo_4k` / `solo_32k`） | — | 54.9（`solo_4k` `T=0.6`，`+38.4%`）/ 40.5（`solo_4k` `T=0`，`+20.4%`）/ 43.7（`solo_32k` `T=0.6`） | `0.00 MiB` swap |
| NVIDIA DGX Spark（GB10，128 GB 统一内存，Linux aarch64） | CUDA 13 | `0-env` `linux-uma` | 单路 | 3,128.4 | 62.8 | 较 `AUTOTUNE=0` 读提示 `4.15×`、写回答 `+11.0%` |
| NVIDIA RTX 4090 D（24 GB，Linux） | CUDA 13 | Q4_K_M / NVFP4 | — | — | 已支持（CUDA / NVFP4；同窗封板数据待补） | — |
| NVIDIA RTX PRO 6000 Blackwell（96 GB，Linux） | CUDA 13 | NVFP4 / Q4_K_M | — | — | 已支持（CUDA / NVFP4；同窗封板数据待补） | — |

## 你需要什么

Muse-Glimmer-1.5-30B 是 30B 稠密模型，要获得流畅的交互速度，建议将权重与 KV 缓存完整放入显存或 Apple 芯片统一内存中。

| | |
| --- | --- |
| **NVIDIA CUDA** | 推荐 **24 GB 及以上显存**运行 4-bit GGUF（`Q4_K_M`）或无损 NVFP4 权重；更高精度（如 `Q8_0`）、长上下文或高并发批处理建议 48–96 GB 显存。支持 `fp16`、`--kv q8_0` 和 `--kv nvfp4` KV 缓存、KV Copy-on-Write（`CoW`）共享前缀，以及单路与并发批量 DFlash2 投机解码。 |
| **Apple 芯片（Metal）** | **Apple 芯片 Mac（`Apple9` / `Apple10`，如 M4 / M5）**，建议 **32 GB+ 统一内存**运行 4-bit GGUF（`Q4_K_M`）；**64 GB+ 统一内存**默认启用校准后的 `Apple10` 内核路径（含 `Q4_K` 平面/宽矩阵内核、KV CoW 共享前缀与单路/批量 DFlash2）。 |
| **视觉（图片）** | `strata-vision` 已支持 CUDA、Metal 和 CPU 后端（`<\|patch\|>`、`<\|image_start\|>`、`<\|image_end\|>`）。 |
| **系统** | Linux、Windows（CUDA）或 macOS 15+（Apple 芯片 Metal）。 |

上述内存建议基于 30B 稠密模型规模估算（在 64 GB 统一内存的 Apple M5 Pro 上，`UD-Q4_K_XL` 配合 `--kv q8_0` 在单路与
`16×32K` 并发负载下均保持 `0.00 MiB` swap）。

## 运行 Muse-Glimmer-1.5-30B

### 使用已有 GGUF

直接将 `strata-poly`（或 `terminal/strata-muse-glimmer.json` 运行配置）指向本地 `muse-glimmer` GGUF 文件；如需启用 DFlash2
块级投机解码，附加 `--draft-model` 参数：

```bash
strata-poly --serve \
  --model /path/to/Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --max-context 32768 \
  --kv q8_0
```

加上 `--draft-model /path/to/muse-dflash2.safetensors` 即可在 CUDA 与 Metal 上开启单路或并发批量 DFlash2 草稿推理。

### 转换 ModelOpt NVFP4 权重（NVIDIA CUDA）

如果你本地已有 Hugging Face ModelOpt QAT NVFP4 权重目录以及一个提供元数据和分词器的 `muse-glimmer` 模板 GGUF，
可以用 `terminal/tools/muse_nvfp4_gguf.py` 无损流式转换为 PolyStrata `block_nvfp4` GGUF（仅需 Python 标准库和 `numpy`，
不依赖 PyTorch，峰值内存低于 2 GiB）：

```bash
python3 terminal/tools/muse_nvfp4_gguf.py \
  --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --template-gguf /path/to/Muse-Glimmer-1.5-30B-template.gguf \
  --outfile /path/to/Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --verify
```

`--verify` 会逐张量比对转换后的反量化数值与原始 safetensors 完全逐比特一致（`--verify-all` 校验全部层和张量）。

## API、思考与工具调用

通过 `terminal/serve/server.py` 启动后，Muse-Glimmer-1.5-30B 完整支持 PolyStrata 的三套 API（OpenAI Chat Completions
`/v1/chat/completions`、OpenAI Responses `/v1/responses`、Anthropic Messages `/v1/messages`）以及一键 Coding Agent
启动器（`polystrata claude`、`polystrata codex`、`polystrata opencode`）：

- **分词器：** 直接从 GGUF 提取内置分词器（采用 `llama4` GPT-4o 预分词规则；即使 GGUF 声明 `tokenizer.ggml.pre = "inkling2"`
  也会按架构与模板自动正确区分）。
- **轮次边界：** 内部消息分隔符 `<|eom|>` 不会被误判为停止符，仅 `<|eot|>` 和 `<|end_of_text|>` 结束生成。
- **思考力度（`reasoning_effort`）：** 支持 `low`、`medium`、`high`、`xhigh`（传入 `off` / `none` / `minimal` 时自动映射为
  `low`，`max` 映射为 `xhigh`，以兼容模型自带的对话模板）。
- **工具调用：** 原生解析 `<atem:function_calls>`（`<atem:invoke>` / `<atem:parameter>`）为标准流式和非流式工具调用，
  并自动将历史消息中的 `tool_calls` 参数规范化为模板所需的字典对象。
- **KV 缓存格式：** `fp16`（默认）、`--kv q8_0` 和 `--kv nvfp4`。

## 引擎特性

- **混合 SWA / 全局注意力：** 滑动窗口层使用紧凑环形缓存，全局层使用可增长 KV 缓存，并在支持的 CUDA（`sm_80+`）和 Metal
  配置下启用共享前缀 KV Copy-on-Write（`CoW`）。
- **CUDA NVFP4 稠密内核：** 原生 NVFP4 稠密权重矩阵乘与 `head_dim = 128` NVFP4 KV 注意力内核。
- **Apple 芯片 Metal（`Apple9` / `Apple10`）：** 融合 `Q4_K` 解码与预填充内核、Q8/NVFP4 MPP 注意力，以及单路与并发批量
  DFlash2 投机解码。更多细节见 [docs/MAC.md](../MAC.md) 与 [docs/BACKENDS.md](../BACKENDS.md)。
