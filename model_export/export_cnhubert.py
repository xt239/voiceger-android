#!/usr/bin/env python3
"""
Export quantized CNHubert (`cnhubert_int8.onnx`) for on-device zero-shot GPT-SoVITS reference
extraction and verify NumPy/Kotlin-equivalent 2048-pt STFT parity against PyTorch spectrogram_torch.
"""
import os
from pathlib import Path

ROOT = Path(r"D:\antigravity\scratch\voiceger-android")
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "hf"))
os.environ.setdefault("TEMP", str(ROOT / ".cache" / "tmp"))
os.environ.setdefault("TMP", str(ROOT / ".cache" / "tmp"))

import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from huggingface_hub import snapshot_download
from onnxruntime.quantization import quantize_dynamic, QuantType
from transformers import AutoModel

WEIGHTS_DIR = ROOT / "weights" / "pretrained_models" / "chinese-hubert-base"
OUT_DIR = ROOT / "exported_models" / "tts"
OUT_DIR.mkdir(parents=True, exist_ok=True)


class CnHubertWrapper(nn.Module):
    def __init__(self, hubert_model: nn.Module):
        super().__init__()
        self.model = hubert_model

    def forward(self, wav_16k_padded: torch.Tensor) -> torch.Tensor:
        out = self.model(wav_16k_padded)
        return out["last_hidden_state"].transpose(1, 2)


def ensure_cnhubert_weights() -> Path:
    if (WEIGHTS_DIR / "config.json").exists() and (
        (WEIGHTS_DIR / "pytorch_model.bin").exists() or (WEIGHTS_DIR / "model.safetensors").exists()
    ):
        return WEIGHTS_DIR

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    attempts = [
        ("https://huggingface.co", "TencentGameMate/chinese-hubert-base", None),
        ("https://hf-mirror.com", "TencentGameMate/chinese-hubert-base", None),
        ("https://hf-mirror.com", "lj1995/GPT-SoVITS", "chinese-hubert-base/*"),
        ("https://huggingface.co", "lj1995/GPT-SoVITS", "chinese-hubert-base/*"),
    ]
    last_err = None
    for endpoint, repo_id, pattern in attempts:
        try:
            print(f"Downloading CNHubert from {repo_id} via {endpoint}...")
            os.environ["HF_ENDPOINT"] = endpoint
            if pattern is None:
                snapshot_download(repo_id=repo_id, local_dir=str(WEIGHTS_DIR))
            else:
                tmp_parent = ROOT / ".cache" / "hf" / "lj1995_tmp"
                snapshot_download(repo_id=repo_id, allow_patterns=[pattern], local_dir=str(tmp_parent))
                sub = tmp_parent / "chinese-hubert-base"
                for f in sub.iterdir():
                    if f.is_file():
                        (WEIGHTS_DIR / f.name).write_bytes(f.read_bytes())
            if (WEIGHTS_DIR / "config.json").exists():
                return WEIGHTS_DIR
        except Exception as exc:
            last_err = exc
            print(f"  Attempt failed: {exc}")
    raise RuntimeError(f"Failed to download CNHubert weights: {last_err}")


def spectrogram_torch(y: torch.Tensor, n_fft: int = 2048, hop_size: int = 640, win_size: int = 2048) -> torch.Tensor:
    hann_window = torch.hann_window(win_size).to(dtype=y.dtype, device=y.device)
    pad = (n_fft - hop_size) // 2
    y = torch.nn.functional.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    spec = torch.stft(
        y,
        n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=hann_window,
        center=False,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=False,
    )
    return torch.sqrt(spec.pow(2).sum(-1) + 1e-6)


def spectrogram_numpy(wav: np.ndarray, n_fft: int = 2048, hop_size: int = 640, win_size: int = 2048) -> np.ndarray:
    pad = (n_fft - hop_size) // 2  # 704
    y_pad = np.pad(wav.astype(np.float32), (pad, pad), mode="reflect")
    # Periodic Hann window matching torch.hann_window(2048)
    window = (0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(win_size, dtype=np.float64) / win_size))).astype(np.float32)
    n_frames = 1 + (y_pad.shape[0] - win_size) // hop_size
    spec = np.empty((1, 704, n_frames), dtype=np.float32)
    for t in range(n_frames):
        start = t * hop_size
        frame = y_pad[start : start + win_size] * window
        fft_out = np.fft.rfft(frame, n=n_fft)[:704]
        mag = np.sqrt(fft_out.real.astype(np.float32) ** 2 + fft_out.imag.astype(np.float32) ** 2 + 1e-6)
        spec[0, :, t] = mag
    return spec


def verify_stft_parity():
    rng = np.random.default_rng(2026)
    for sec in (1.5, 5.0):
        wav = (rng.standard_normal(int(32000 * sec)) * 0.25).astype(np.float32)
        with torch.no_grad():
            ref = spectrogram_torch(torch.from_numpy(wav).unsqueeze(0))[:, :704, :].numpy()
        got = spectrogram_numpy(wav)
        assert ref.shape == got.shape, f"STFT shape mismatch: {ref.shape} vs {got.shape}"
        max_diff = float(np.max(np.abs(ref - got)))
        print(f"STFT parity ({sec}s, shape={got.shape}): max_abs_diff={max_diff:.3e}")
        assert max_diff < 1e-5, f"STFT max_abs_diff too high: {max_diff}"


def main():
    verify_stft_parity()

    model_dir = ensure_cnhubert_weights()
    print(f"Loading CNHubert from {model_dir}...")
    hubert = AutoModel.from_pretrained(str(model_dir)).eval()
    wrapper = CnHubertWrapper(hubert).eval()

    dummy_wav = torch.randn(1, 16000 * 3 + 4800, dtype=torch.float32)
    tmp_fp32 = OUT_DIR / "_cnhubert_fp32_tmp.onnx"
    out_int8 = OUT_DIR / "cnhubert_int8.onnx"

    print("Exporting temporary FP32 CNHubert ONNX (opset 16)...")
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_wav,),
            str(tmp_fp32),
            input_names=["wav_16k_padded"],
            output_names=["ssl_content"],
            dynamic_axes={
                "wav_16k_padded": {1: "samples"},
                "ssl_content": {2: "ssl_len"},
            },
            opset_version=16,
            do_constant_folding=True,
            dynamo=False,
        )

    print("Quantizing CNHubert MatMul/Gemm -> QUInt8...")
    quantize_dynamic(
        model_input=str(tmp_fp32),
        model_output=str(out_int8),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    tmp_fp32.unlink(missing_ok=True)
    print(f"Saved {out_int8}: {out_int8.stat().st_size / 1e6:.2f} MB")

    # Verify 5s test audio against PyTorch FP32
    rng = np.random.default_rng(42)
    test_wav = (rng.standard_normal((1, 16000 * 5 + 4800)) * 0.2).astype(np.float32)
    with torch.no_grad():
        ref_ssl = wrapper(torch.from_numpy(test_wav)).numpy()

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(out_int8), so, providers=["CPUExecutionProvider"])
    got_ssl = sess.run(None, {"wav_16k_padded": test_wav})[0]
    assert ref_ssl.shape == got_ssl.shape, f"Shape mismatch: {ref_ssl.shape} vs {got_ssl.shape}"

    a = ref_ssl.ravel().astype(np.float64)
    b = got_ssl.ravel().astype(np.float64)
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    print(f"CNHubert INT8 verify (5s): shape={got_ssl.shape}, cosine_sim={cos:.6f}")
    assert cos > 0.99, f"Cosine similarity too low: {cos}"


if __name__ == "__main__":
    main()
