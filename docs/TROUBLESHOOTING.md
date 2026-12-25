# Troubleshooting

记录适配 `Fun-ASR-Nano-2512` 至 AX8860 四核 NPU 过程中的关键问题与解决方案。

## 1. 板端音频转写输出 `/sil`
- **现象**：`llama-mtmd-cli` 无报错跑完，但所有音频都输出 `/sil`，`audio.enc` 输出 `std` 仅约 `5.05`（Host FP32 黄金约为 `36.89`）。
- **根因**：`ax.dsl.range` 在 `CRUN` 编译模式下会**原地改写**传入的 `index`/`start` 张量。此前 `range_0`（49 层 `encoders`）和 `range_2`（2 层 `adaptor`）共用了同一个 `zero_i`，`range_0` 执行完将其写为 `49`，导致 `range_2` 变成 `range(49, 2)`（**0 次迭代**，完全跳过 2 层 Adaptor Transformer）。
- **解决**：为每个 `ax.dsl.range` 创建各自独立 `prefix` 的 `(index, start, stop, step)` 张量（已合入 `ZY-2012/ax-dsl-kernels@fun-asr-nano` 的 `models/fun_asr_nano/encoder/audio_kernel.py`）。

## 2. `manifest.json` 的 `"model"` 字段不能沿用 `"qwen3"`
- **现象**：若沿用参考 `qwen3_asr_0.6b.manifest.json` 中的 `"model": "qwen3"`，`ggml-axera` 的 `model.cpp` 会把音频图路由给 `make_qwen3_asr` 而非 `make_fun_asr_nano`，且 `mmproj_host_weights()` 返回 `false`。
- **解决**：在 `make_manifest.py` 中明确设置 `"model": "fun_asr_nano"`。

## 3. `GGML_AXERA_KERNEL_DIR` 环境变量名
- **现象**：板端报错 `axera: GGML_AXERA_KERNEL_DIR is not set`。
- **解决**：`ggml-axera` 读取的是 `GGML_AXERA_KERNEL_DIR`（不是 `GGML_AXERA_KERNELS`），已写入 `deploy/run.sh` 和 `deploy/bench.sh`。

## 4. `llama-server` 提示 `n_seq_max = 4`
- **现象**：`failed to initialize the context: the backend supports at most 1 sequence(s), but n_seq_max = 4; run the Axera server with -np 1`。
- **解决**：启动 `llama-server` 时传 `-np 1`（已写入 `deploy/run.sh`）。

## 5. `/v1/audio/transcriptions` 返回 HTTP 400 forced aligner 错误
- **现象**：`The loaded forced aligner requires a known transcript in "transcript" (or "text").`
- **根因**：上游 `ZHEQIUSHUI/llama.cpp`（`dce3e4e5f`）中 `tools/server/server-context.cpp:6555` 用 `llama_model_n_embd_out() > 0` 判断是否为 forced aligner，Qwen3-0.6B 会命中该分支。
- **解决**：使用 OpenAI 兼容的 `/v1/chat/completions` 接口携带 `input_audio`（参见 `deploy/client.py`）。

## 6. 长音频（>15s）跨 chunk 断句
- **解决**：`audio.enc` 编译为 `P=512`（最长约 `30.72 s`）。设置 `FUNASR_CHUNK_SEC=30`（`deploy/run.sh` 已设为默认值）即可在单个 chunk 内处理 30s 以内的音频。

## 7. `audio.enc` 精度定位开关
- 设置 `FUNASR_DUMP_AUDIO=<output.f32>` 后运行 `llama-mtmd-cli` 或 `llama-server`，会打印 `T_lfr`、`n_aud`、`inp`/`out` 统计量并将输出 FP32 embedding 落盘以便与 Host `host_golden/*.npz` 计算逐行 cosine。
