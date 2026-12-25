# Model Conversion & NPU Kernel Build (Fun-ASR-Nano-2512 → AX8860)

完整流程：从 **原始 `FunAudioLLM/Fun-ASR-Nano-2512` 权重** 与 **`llama.cpp` / `ax-dsl-kernels` 源码** 出发，生成双 GGUF、3 个 4 核 AX8860 `.axmodel` kernel、`manifest.json`、静态 ARM64 可执行文件与自包含板端发布包。

> 所有脚本均基于仓库相对路径（`REPO_ROOT` 自动解析），无任何硬编码绝对路径。如需覆盖本地路径，请复制 `model_convert/env.sh.example` 为 `model_convert/env.local.sh`（已在 `.gitignore` 中忽略）。

## 目录布局（运行后自动生成）

```text
.
├── original-model/     # FunAudioLLM/Fun-ASR-Nano-2512 原始文件（model.pt, config.yaml, Qwen3-0.6B/）
├── third_party/        # ARM GNU 交叉编译器、AX8860 BSP (arm64_glibc)、npu-codebase (cad / 791)
├── src/
│   ├── llama.cpp/      # ZY-2012/llama.cpp (branch: fun-asr-nano)
│   └── ax-dsl-kernels/ # ZY-2012/ax-dsl-kernels (branch: fun-asr-nano)
├── build/
│   ├── clean_sgl/      # 从 NPU_CAD HEAD 提取的干净 sgl_kernel_axera overlay
│   ├── kernels/        # 3 个 .axmodel + .layout + manifest.json + kernels.md5
│   ├── llama-host/     # x86 Host CPU 校验构建
│   └── llama-axera-arm64/ # 板端静态 AArch64 二进制
├── artifacts/
│   ├── host_golden/    # Host PyTorch FP32 参考输出
│   └── *.gguf          # 转换得到的 text BF16 + mmproj BF16/Q8_0 GGUF
└── package/            # 可直接上板部署的自包含目录
```

## 依赖说明与下载

| 依赖 | 是否可匿名自动下载 | 获取方式 |
|---|---|---|
| `FunAudioLLM/Fun-ASR-Nano-2512` | 是 | `download_deps.sh` 默认走 ModelScope 镜像（`--source hf` 可切 HuggingFace），自动校验 `model.pt` SHA256 |
| `llama.cpp` / `ax-dsl-kernels` (`fun-asr-nano`) | 是 | `download_deps.sh` 自动 clone |
| ARM GNU 交叉编译器 13.2.Rel1 (`aarch64-none-linux-gnu`) | 是 | `download_deps.sh` 从 ARM 官方地址下载并解压 |
| AX8860 BSP (`arm64_glibc`) | 否（需 SDK 权限） | 通过 `--bsp-url <URL>` 或 `--bsp-archive <zip/tar.gz>` 导入，或在 `env.local.sh` 设置 `AXERA_BSP` |
| `npu-codebase` (`cad0db3d6` & `7913a059`) | 否（需 SDK 仓库权限） | 通过 `--npu-repo-url <git-url>` 自动建双 worktree，或在 `env.local.sh` 设置 `NPU_CAD` / `NPU_791` |
| Python 包 | — | `torch`, `transformers`, `funasr`, `pyyaml`, `onnx`, `numpy`, `axnn`（以及 `ffmpeg` 仅用于 Host 生成黄金参考） |

```bash
# 示例 1：自动下载公开依赖，并导入本地 BSP 压缩包 + 已有 npu-codebase 路径
bash model_convert/download_deps.sh \
    --bsp-archive path/to/arm64_glibc.zip \
    --npu-cad path/to/npu-codebase-cad \
    --npu-791 path/to/npu-codebase-791

# 示例 2：若拥有 internal/SDK URL，可一次拉齐
bash model_convert/download_deps.sh \
    --bsp-url <ax8860-bsp-url> \
    --npu-repo-url <npu-codebase-git-url>

# 示例 3：只下载预编译发布包（跳过 GGUF 转换与 kernel 编译）
bash model_convert/download_deps.sh --prebuilt-only
```

> 若系统默认 `python3` 不在所需虚拟环境中，请在执行前设置 `export PYTHON_BIN=path/to/venv/bin/python3`（或写入 `model_convert/env.local.sh`）。

## 逐步转换与编译

### Step 0：生成 Host PyTorch FP32 参考输出

```bash
bash model_convert/00_prepare_golden.sh
```

输出 `artifacts/host_golden/{zh,en,ja,yue,ko}_golden.npz` 和 `summary.json`。使用官方 `use_low_frame_rate: true`（`T_lfr -> n_aud` 约 2.08 tok/s）与无 `<think>` 的 ChatML prompt。

### Step 1：导出 Text GGUF 与 MMProj GGUF

```bash
bash model_convert/01_convert_gguf.sh
```

调用 `src/llama.cpp/tools/axera/convert_fun_asr_nano_to_gguf.py` 生成：
- `artifacts/fun-asr-nano-2512-bf16.gguf`（Qwen3-0.6B BF16，清理 `<think>` 模板，保留 tied embeddings）
- `artifacts/mmproj-fun-asr-nano-2512-bf16.gguf`（70L SAN-M + 2L Adaptor BF16，FSMN 权重转为 tap-major `[11, 512]` F32）
- `artifacts/mmproj-fun-asr-nano-2512-q8_0.gguf`（可选 Q8_0 音频编码器/适配器，冷启动更快）

### Step 2：编译 4 核音频编码器 + 适配器 kernel（`NPU_CAD`）

```bash
bash model_convert/02_build_kernel_audio.sh
```

产出 `build/kernels/fun_asr_nano_audio_enc_bf16_npu4.axmodel`（约 1.2 MB）：
- 单 kernel 融合 `encoders0.0` (560->512, 无注意力残差) + 49L `encoders` + `after_norm` + 20L `tp_encoders` + `tp_norm` + `linear1/2` + 2L `AdaptorTransformer`（LN `eps=1e-12`, FFN `256` ReLU）。
- `P=512`（最长支持 30.72s 单 chunk），4 核各管 `NQ=128` 行，残差全程保持 OCM FP32，跨核 K/V 走 512 KB `SHARED_OCM`。
- **注意**：`ax.dsl.range` 在 `CRUN` 下会原地改写 `index`/`start` 张量，因此 3 个循环必须各自使用独立 `prefix` 的 `(index, start, stop, step)` 张量。

### Step 3：编译 Qwen3-0.6B 1D-RoPE MXFP8 Prefill kernel（`NPU_CAD`）

```bash
bash model_convert/03_build_kernel_prefill.sh
```

产出 `build/kernels/fun_asr_nano_prefill256_mx8_c4096_npu4.axmodel`（约 1.8 MB，已执行 `board_io.py` E8M0->u8 patch）。

### Step 4：编译 Qwen3-0.6B 1D-RoPE MXFP8 Decode Group + 融合 `lm_head`（`NPU_791`）

```bash
bash model_convert/04_build_kernel_decode.sh
```

产出 `build/kernels/fun_asr_nano_decode_g28_mx8_lm8_c4096_npu4.axmodel`（约 6.2 MB）和 `.layout`（`BANKS=1`，与 prefill 共享 40 个 `k_b*` 权重 bank）。

### Step 5：生成 `manifest.json` 与 `kernels.md5`

```bash
bash model_convert/05_make_manifest.sh
```

自动校验全部 **40 个共享 `k_b*` bank** 与 KV buffer 大小一致，并写入 `"model": "fun_asr_nano"`。

### Step 6：编译 Host CPU 校验二进制与板端静态 AArch64 二进制

```bash
# 同时编译 host (GGML_AXERA=OFF) 和 arm64 静态板端 bin (GGML_AXERA=ON)
bash model_convert/06_build_llama_axera.sh all
# 或分别执行：
bash model_convert/06_build_llama_axera.sh host
bash model_convert/06_build_llama_axera.sh arm64
```

产出 `build/llama-axera-arm64/bin/{llama-mtmd-cli,llama-server,llama-completion}`。

### Step 7：组装自包含发布包

```bash
bash model_convert/07_assemble_package.sh
```

产出 `package/`（含二进制、GGUF、kernels、样例音频、`ref/host_golden_summary.json`、`run.sh`、`client.py`、`bench.sh`、`BIN_COMMIT`）。

## 预期校验值（参考）

| 文件 | MD5 |
|---|---|
| `fun-asr-nano-2512-bf16.gguf` | `9318795f4e56b467e33cf5cfd1d33d63` |
| `mmproj-fun-asr-nano-2512-bf16.gguf` | `b7b9e9b7e27aeadf05d07dcf441dbdce` |
| `mmproj-fun-asr-nano-2512-q8_0.gguf` | `685e96c484b47e707a2b3a71bf2e315f` |
| `fun_asr_nano_audio_enc_bf16_npu4.axmodel` | `366cc32e25075cb415416a66e7da1747` |
| `fun_asr_nano_prefill256_mx8_c4096_npu4.axmodel` | `74b0a739da5e2cc290e94dc388368bdb` |
| `fun_asr_nano_decode_g28_mx8_lm8_c4096_npu4.axmodel` | `44b8e1fb35532fd03fcca5c014fccff2` |
| `fun_asr_nano_decode_g28_mx8_lm8_c4096_npu4.layout` | `50dfbcbb4930c59fd1660e3060f544d8` |
| `manifest.json` | `4a41d5bcf9074ca4d6de893551d933b4` |
