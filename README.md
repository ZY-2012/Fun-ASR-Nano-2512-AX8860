# Fun-ASR-Nano-2512-AX8860

![RTF](https://img.shields.io/badge/RTF-0.024--0.061-brightgreen)
![Decode](https://img.shields.io/badge/decode-162--177%20tok%2Fs-blue)
![Cos](https://img.shields.io/badge/audio%20vs%20FP32-0.9895--0.9998-blue)
![NPU](https://img.shields.io/badge/NPU-AX8860%20(4--core)-orange)
![Lang](https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E4%B8%AD%E6%96%87%20%2F%20EN%20%2F%20JA%20%2F%20YUE-lightgrey)
![License](https://img.shields.io/badge/license-Apache--2.0-green)

**`FunAudioLLM/Fun-ASR-Nano-2512` 在爱芯 AX8860 四核 NPU 上的完整适配工程**（原始模型下载 → GGUF 转换 → 3 个 4 核 NPU kernel 编译 → `llama.cpp` 静态交叉编译 → 打包部署 → 板端基准验证）。

| 项目 | 说明 |
|---|---|
| **模型架构** | 70L `SenseVoiceEncoderSmall` (SAN-M) + 2L `Transformer` Adaptor + 28L `Qwen3-0.6B` (1D-RoPE) |
| **支持语言** | 中文、英文、日文、粤语 |
| **支持芯片** | AX8860（NPU 4 核，`c4096`，单 chunk 最长 30s） |
| **实时率 (RTF)** | **RTF 0.024–0.031**（核心 enc+LLM）；HTTP 端到端 **RTF 0.055–0.061** |
| **解码速度** | **162.4–176.5 tok/s**（稳态） |
| **精度** | `audio.enc` vs Host FP32 **cos 0.9895–0.9998** |
| **CMM 占用** | **2,300 MB / 48,128 MB（4.8%）** |

- HuggingFace（预编译发布包）：https://huggingface.co/HY-2012/Fun-ASR-Nano-2512-AX8860-llama.cpp
- `llama.cpp` 分支：https://github.com/ZY-2012/llama.cpp/tree/fun-asr-nano （基线 `ZHEQIUSHUI/llama.cpp@axera-dev`）
- `ax-dsl-kernels` 分支：https://github.com/ZY-2012/ax-dsl-kernels/tree/fun-asr-nano （基线 `ZHEQIUSHUI/ax-dsl-kernels@main`）
- 上游模型：https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512

## 目录

- [工程结构](#structure)
- [模型转换与编译](#convert)
- [板端部署与快速开始](#quickstart)
- [精度与速度（含 RTF）](#bench)
- [常见问题](#troubleshooting)
- [参考](#refs)

<a id="structure"></a>
## 工程结构

```text
Fun-ASR-Nano-2512-AX8860/
├── README.md
├── model_convert/
│   ├── README.md                    # 完整转换/编译/打包步骤说明
│   ├── env.sh                       # 全相对路径环境变量（支持 env.local.sh 覆盖）
│   ├── env.sh.example               # 自定义路径模板
│   ├── download_deps.sh             # 自动下载原始模型、源码、ARM 交叉编译器；BSP/npu-codebase 校验与解压
│   ├── 00_prepare_golden.sh         # 生成 Host PyTorch FP32 黄金参考
│   ├── make_host_golden.py
│   ├── 01_convert_gguf.sh           # model.pt -> text BF16 GGUF + mmproj BF16 / Q8_0 GGUF
│   ├── _make_clean_sgl.sh           # 从 NPU_CAD HEAD 提取干净 sgl_kernel_axera overlay
│   ├── 02_build_kernel_audio.sh     # 4 核 BF16 融合音频编码器+适配器 kernel
│   ├── 03_build_kernel_prefill.sh   # 4 核 MXFP8 1D-RoPE Qwen3-0.6B prefill256
│   ├── 04_build_kernel_decode.sh    # 4 核 MXFP8 1D-RoPE decode group + 融合 lm_head
│   ├── 05_make_manifest.sh          # 生成 manifest.json 与 kernels.md5（校验 40 共享 bank）
│   ├── 06_build_llama_axera.sh      # x86 Host CPU 校验构建 + ARM64 静态交叉编译
│   └── 07_assemble_package.sh       # 组装自包含板端发布包 ./package/
├── deploy/
│   ├── run.sh                       # 启动 llama-server（-np 1, FUNASR_CHUNK_SEC=30）
│   ├── client.py                    # 纯标准库 HTTP 客户端（无需 ffmpeg）
│   ├── bench.sh                     # 板端 MD5 / CLI / Server / 确定性验证脚本
│   └── deploy_board.sh              # 通过环境变量指定板端地址与目录的部署脚本
└── docs/
    └── TROUBLESHOOTING.md           # 关键踩坑与排查指南
```

<a id="convert"></a>
## 模型转换与编译

本仓库不包含大体积权重与 `.axmodel`；所有脚本均使用相对路径，可直接在仓库根目录执行。详细步骤与依赖说明见 [model_convert/README.md](model_convert/README.md)。

```bash
# 1. 下载公开依赖（原始模型、llama.cpp/ax-dsl-kernels 分支、ARM GNU 交叉编译器）
#    BSP 与 npu-codebase 通过参数或环境变量指定（详见 model_convert/README.md）
bash model_convert/download_deps.sh \
    --bsp-archive path/to/arm64_glibc.zip \
    --npu-cad path/to/npu-codebase-cad \
    --npu-791 path/to/npu-codebase-791

# 2. 生成 Host 参考 -> GGUF 转换 -> 编译 3 个 NPU kernel -> 生成 manifest
bash model_convert/00_prepare_golden.sh
bash model_convert/01_convert_gguf.sh
bash model_convert/02_build_kernel_audio.sh
bash model_convert/03_build_kernel_prefill.sh
bash model_convert/04_build_kernel_decode.sh
bash model_convert/05_make_manifest.sh

# 3. 编译 Host CPU 与板端 ARM64 静态二进制，并组装发布包
bash model_convert/06_build_llama_axera.sh all
bash model_convert/07_assemble_package.sh
```

> 若只想直接部署预编译产物，可跳过编译，执行：
> `bash model_convert/download_deps.sh --prebuilt-only`

<a id="quickstart"></a>
## 板端部署与快速开始

```bash
# 部署到板端（自行指定目标地址与目录）
BOARD=root@<board-ip> BOARD_DIR=<board-target-dir> bash deploy/deploy_board.sh

# 登录板端后启动服务
cd <board-target-dir>
./run.sh --port 8080
python3 ./client.py ./audio/zh.mp3 --url http://127.0.0.1:8080

# 或直接运行命令行转写 / 基准测试
./bench.sh
```

<a id="bench"></a>
## 精度与速度（含 RTF）

AX8860 四核 NPU（`ax_sys V0.13.1`，`bf16` mmproj，CMM **2,300 / 48,128 MB**）：

- `audio.enc` vs Host PyTorch FP32（`zh.mp3`，12 tokens）：`std 36.68 vs 36.89`，`max 1124.86 vs 1123.05`，**cos 0.9895 – 0.9998**。

| 用例 | 音频时长 | Enc+Prefill | Decode | 解码速度 | 核心耗时 | RTF (核心) | HTTP 端到端 | RTF (HTTP) | 转写结果 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `zh.mp3` | 5.62 s | 75.0 ms | 57.6 ms (11 tok) | **173.5 tok/s** | **132.6 ms** | **0.0236** | 312.1 ms | **0.0556** | `开放时间早上九点至下午五点。` |
| `en.mp3` | 7.18 s | 97.2 ms | 123.1 ms (21 tok) | **162.4 tok/s** | **220.4 ms** | **0.0307** | 434.1 ms | **0.0605** | `The tribal chieftain called for the boy, and presented him with fifty pieces of gold.` |
| `ja.mp3` | 7.22 s | 74.6 ms | 148.6 ms (27 tok) | **175.0 tok/s** | **223.2 ms** | **0.0309** | 437.2 ms | **0.0605** | `うちの中学は弁当制で、持っていけない場合は、五十円の学校販売のパンを買う。` |
| `yue.mp3` | 5.18 s | 74.3 ms | 73.7 ms (14 tok) | **176.5 tok/s** | **148.0 ms** | **0.0285** | 315.8 ms | **0.0609** | `呢几个字都表达唔到我想讲嘅意思。` |
| `zh.mp3` ×3 | 5.62 s | 74.0–74.8 ms | 57.1–57.6 ms | **173.6–175.1 tok/s** | **131.3–132.3 ms** | **0.0234–0.0236** | 309.3–316.8 ms | **0.0551–0.0564** | 3/3 逐字一致 |
| `long_20s.wav`* | 20.02 s | 907.4 ms | 201.6 ms (37 tok) | **178.6 tok/s** | **1109.0 ms** | **0.0554** | 1499.9 ms | **0.0749** | 中文+日文完整识别 |

\* 新服务进程首次请求（含 `audio.enc` 权重打包到 CMM 的一次性开销），`FUNASR_CHUNK_SEC=30` 单 chunk。

<a id="troubleshooting"></a>
## 常见问题

参见 [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)，涵盖：
- `ax.dsl.range` 在 `CRUN` 下原地修改 `index`/`start` 导致跳过 Adaptor 层；
- `manifest.json` `"model": "fun_asr_nano"` 路由字段；
- `GGML_AXERA_KERNEL_DIR`、`-np 1`、`FUNASR_CHUNK_SEC=30`；
- 上游 `/v1/audio/transcriptions` forced aligner 判定问题（请使用 `/v1/chat/completions`）。

<a id="refs"></a>
## 参考

- 上游模型：https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512
- 参考发布包：https://huggingface.co/AXERA-TECH/Qwen3-ASR-0.6B-AX8860-llama.cpp
- 参考工程风格：https://github.com/ZY-2012/paradee-zh.AXERA
- `llama.cpp`：https://github.com/ZHEQIUSHUI/llama.cpp （分支：`ZY-2012/llama.cpp@fun-asr-nano`）
- `ax-dsl-kernels`：https://github.com/ZHEQIUSHUI/ax-dsl-kernels （分支：`ZY-2012/ax-dsl-kernels@fun-asr-nano`）

## License

Apache-2.0
