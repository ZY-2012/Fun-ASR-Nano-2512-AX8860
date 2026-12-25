#!/usr/bin/env python3
"""Generate Host PyTorch FP32 golden dumps for Fun-ASR-Nano-2512.

Saves per-clip golden fbank_lfr, scaled_pe, enc0_out, after_norm_out, tp_norm_out,
adaptor_out, n_aud (use_low_frame_rate=True), and greedy LLM transcription.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch


def compute_kaldi_fbank_lfr(wav: np.ndarray) -> np.ndarray:
    """Deterministic Kaldi 80-mel Hamming fbank (dither=0, snip_edges=True) + LFR(7,6)."""
    FS, WINLEN, SHIFT, NFFT, NMEL, LFR_M, LFR_N = 16000, 400, 160, 512, 80, 7, 6
    s_scaled = wav.astype(np.float32) * 32768.0
    win = (0.54 - 0.46 * np.cos(2.0 * np.pi * np.arange(WINLEN) / (WINLEN - 1))).astype(np.float32)

    def mel(f):
        return 1127.0 * np.log(1.0 + f / 700.0)

    pts = np.linspace(mel(20.0), mel(8000.0), NMEL + 2)
    mels = mel(np.arange(NFFT // 2 + 1) * (FS / NFFT))
    fb = np.zeros((NMEL, NFFT // 2 + 1), dtype=np.float32)
    for m in range(NMEL):
        L, C, R = pts[m], pts[m + 1], pts[m + 2]
        fb[m] = np.maximum(0.0, np.minimum((mels - L) / (C - L), (R - mels) / (R - C)))

    T = (len(s_scaled) - WINLEN) // SHIFT + 1
    if T <= 0:
        return np.zeros((0, LFR_M * NMEL), dtype=np.float32)
    frames = np.lib.stride_tricks.as_strided(
        s_scaled, shape=(T, WINLEN), strides=(SHIFT * 4, 4)
    ).copy()
    frames -= frames.mean(axis=1, keepdims=True)
    pre = np.empty_like(frames)
    pre[:, 0] = frames[:, 0] * (1.0 - 0.97)
    pre[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]
    pre *= win
    spec = np.abs(np.fft.rfft(pre, n=NFFT, axis=1)) ** 2
    feat = np.log(np.maximum(spec @ fb.T, np.finfo(np.float32).eps)).astype(np.float32)

    pad_l = (LFR_M - 1) // 2
    T_lfr = (T + LFR_N - 1) // LFR_N
    need = (T_lfr - 1) * LFR_N + LFR_M
    pad_r = max(0, need - (T + pad_l))
    pd = np.concatenate(
        [np.repeat(feat[:1], pad_l, axis=0), feat, np.repeat(feat[-1:], pad_r, axis=0)], axis=0
    )
    lfr = np.stack([pd[i * LFR_N : i * LFR_N + LFR_M].reshape(-1) for i in range(T_lfr)], axis=0)
    return np.ascontiguousarray(lfr, dtype=np.float32)


def low_frame_rate_len(T_lfr: int) -> int:
    ol = 1 + (T_lfr - 3 + 2) // 2
    ol = 1 + (ol - 3 + 2) // 2
    return (ol - 1) // 2 + 1


def load_audio_16k(path: Path) -> np.ndarray:
    raw = subprocess.check_output(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", "16000", "-"]
    )
    return np.frombuffer(raw, dtype=np.float32).copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--funasr-repo", default=None, help="Optional path to FunASR source checkout if not pip-installed")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--files", nargs="*", default=["zh.mp3", "en.mp3", "ja.mp3", "yue.mp3", "ko.mp3"])
    args = ap.parse_args()

    torch.set_num_threads(min(16, torch.get_num_threads()))
    if args.funasr_repo:
        sys.path.insert(0, args.funasr_repo)
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from funasr.models.sense_voice.model import SenseVoiceEncoderSmall
    from funasr.models.llm_asr.adaptor import Transformer as AdaptorTransformer

    m_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sd = torch.load(m_dir / "model.pt", map_location="cpu")
    sd = sd.get("state_dict", sd)

    enc = SenseVoiceEncoderSmall(
        input_size=560, output_size=512, attention_heads=4, linear_units=2048,
        num_blocks=50, tp_blocks=20, input_layer="pe", normalize_before=True,
        kernel_size=11, sanm_shfit=0,
    )
    adp = AdaptorTransformer(downsample_rate=1, ffn_dim=2048, llm_dim=1024, encoder_dim=512, n_layer=2)
    cfg = AutoConfig.from_pretrained(m_dir / "Qwen3-0.6B")
    llm = AutoModelForCausalLM.from_config(cfg).float()

    enc.load_state_dict({k[len("audio_encoder."):]: v.float() for k, v in sd.items() if k.startswith("audio_encoder.")})
    adp.load_state_dict({k[len("audio_adaptor."):]: v.float() for k, v in sd.items() if k.startswith("audio_adaptor.")})
    llm.load_state_dict({k[len("llm."):]: v.float() for k, v in sd.items() if k.startswith("llm.")})
    enc.eval()
    adp.eval()
    llm.eval()
    tok = AutoTokenizer.from_pretrained(m_dir / "Qwen3-0.6B")

    pre_ids = tok.encode(
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n语音转写：",
        add_special_tokens=False,
    )
    suf_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)

    summary = {}
    with torch.no_grad():
        pe_emb = llm.model.embed_tokens(torch.tensor([pre_ids]))
        se_emb = llm.model.embed_tokens(torch.tensor([suf_ids]))

        for fname in args.files:
            audio_path = m_dir / "example" / fname
            if not audio_path.is_file():
                continue
            wav = load_audio_16k(audio_path)
            lfr = compute_kaldi_fbank_lfr(wav)
            T_lfr = lfr.shape[0]
            n_aud = low_frame_rate_len(T_lfr)

            x = torch.from_numpy(lfr[None]).float()
            ilens = torch.tensor([T_lfr], dtype=torch.long)

            xs = x * (512.0 ** 0.5)
            xs = enc.embed(xs)
            masks = torch.ones((1, 1, T_lfr), dtype=torch.float32)
            xs_e0, _ = enc.encoders0[0](xs, masks)[:2]
            xs_e = xs_e0
            for blk in enc.encoders:
                xs_e, _ = blk(xs_e, masks)[:2]
            xs_after = enc.after_norm(xs_e)
            xs_tp = xs_after
            for blk in enc.tp_encoders:
                xs_tp, _ = blk(xs_tp, masks)[:2]
            xs_tp_norm = enc.tp_norm(xs_tp)
            adp_out, _ = adp(xs_tp_norm, ilens)

            ie = torch.cat([pe_emb, adp_out[:, :n_aud, :], se_emb], dim=1)
            gen = llm.generate(
                inputs_embeds=ie, max_new_tokens=128, do_sample=False,
                eos_token_id=151645, pad_token_id=151643,
            )
            text = tok.decode(gen[0], skip_special_tokens=True).strip()
            stem = audio_path.stem
            np.savez(
                out_dir / f"{stem}_golden.npz",
                lfr=lfr,
                scaled_pe=xs[0].numpy(),
                enc0_out=xs_e0[0].numpy(),
                after_norm_out=xs_after[0].numpy(),
                tp_norm_out=xs_tp_norm[0].numpy(),
                adaptor_out=adp_out[0].numpy(),
                n_aud=np.int32(n_aud),
            )
            (out_dir / f"{stem}.txt").write_text(text + "\n", encoding="utf-8")
            summary[stem] = {
                "file": fname,
                "duration_s": round(len(wav) / 16000.0, 3),
                "T_lfr": T_lfr,
                "n_aud": n_aud,
                "adaptor_std": float(adp_out.std()),
                "adaptor_max": float(adp_out.abs().max()),
                "text": text,
            }
            print(f"[{stem}] dur={len(wav)/16000:.2f}s T_lfr={T_lfr} n_aud={n_aud} -> {text}", flush=True)

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved host golden to {out_dir}")


if __name__ == "__main__":
    main()
