import time
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torchaudio

ROOT = Path(r"D:\antigravity\scratch\voiceger-android")
RAW_MODEL = ROOT / ".cache" / "mdx" / "Kim_Vocal_2.onnx"
OUT_MODEL = ROOT / "exported_models" / "rvc" / "mdx_vocal.onnx"
REF_WAV = next((ROOT / "exported_models").rglob("*.wav"), None) or next((ROOT / "upstream").rglob("*.wav"))
print(f"Using ref wav: {REF_WAV}")

N_FFT = 7680
HOP = 1024
DIM_F = 3072
DIM_T = 256
CHUNK_SIZE = HOP * (DIM_T - 1)  # 261120 samples (~5.921s @ 44.1kHz)
COMPENSATE = 1.009

# 1. Create static batch=1 ONNX copy
m = onnx.load(str(RAW_MODEL))
m.graph.input[0].type.tensor_type.shape.dim[0].ClearField("dim_param")
m.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 1
m.graph.output[0].type.tensor_type.shape.dim[0].ClearField("dim_param")
m.graph.output[0].type.tensor_type.shape.dim[0].dim_value = 1
onnx.save(m, str(OUT_MODEL))
print(f"Saved static batch=1 model -> {OUT_MODEL} ({OUT_MODEL.stat().st_size / 1e6:.2f} MB)")

# 2. Build a 5.92s test mix: real Zundamon voice + synthetic instrumental (drums + synth chords)
wav, sr = torchaudio.load(str(REF_WAV))
if sr != 44100:
    wav = torchaudio.functional.resample(wav, sr, 44100)
if wav.shape[0] == 1:
    wav = wav.repeat(2, 1)
vocal_gt = torch.zeros(2, CHUNK_SIZE, dtype=torch.float32)
copy_len = min(wav.shape[1], CHUNK_SIZE)
vocal_gt[:, :copy_len] = wav[:, :copy_len]
# Normalize vocal RMS to ~0.12
vocal_gt = vocal_gt / (vocal_gt.pow(2).mean().sqrt() + 1e-8) * 0.12

t = torch.arange(CHUNK_SIZE, dtype=torch.float32) / 44100.0
# Synthetic accompaniment: 110Hz bass + 220/277/330Hz pad + stereo kick/hihat
inst_l = 0.08 * torch.sin(2 * np.pi * 110 * t) + 0.05 * torch.sin(2 * np.pi * 220 * t) + 0.04 * torch.sin(2 * np.pi * 330 * t)
inst_r = 0.08 * torch.sin(2 * np.pi * 110 * t + 0.3) + 0.05 * torch.sin(2 * np.pi * 277.18 * t) + 0.04 * torch.sin(2 * np.pi * 440 * t)
# Add percussive pulses every 0.5s
beat = torch.exp(-((t % 0.5) * 40.0)) * torch.sin(2 * np.pi * 65 * t) * 0.2
inst_gt = torch.stack([inst_l + beat, inst_r + beat], dim=0)

mix = vocal_gt + inst_gt

sess = ort.InferenceSession(str(OUT_MODEL), providers=["CPUExecutionProvider"])
window = torch.hann_window(N_FFT)

def run_mdx(mix_chunk: torch.Tensor, layout: str):
    # mix_chunk: [2, CHUNK_SIZE]
    spec = torch.stft(
        mix_chunk, n_fft=N_FFT, hop_length=HOP, window=window, center=True, return_complex=True
    )  # [2, 3841, 256]
    spec_f = spec[:, :DIM_F, :]  # [2, 3072, 256]
    if layout == "L_re_im_R_re_im":
        # Standard UVR5: reshape(B, 2, F, T, 2) -> permute(0, 1, 4, 2, 3) -> reshape(B, 4, F, T)
        x = torch.stack([spec_f[0].real, spec_f[0].imag, spec_f[1].real, spec_f[1].imag], dim=0).unsqueeze(0)
    else:
        x = torch.stack([spec_f[0].real, spec_f[1].real, spec_f[0].imag, spec_f[1].imag], dim=0).unsqueeze(0)

    t0 = time.time()
    y = sess.run(None, {"input": x.numpy()})[0]
    dt = (time.time() - t0) * 1000
    y = torch.from_numpy(y[0])  # [4, 3072, 256]

    out_spec = torch.zeros(2, N_FFT // 2 + 1, DIM_T, dtype=torch.complex64)
    if layout == "L_re_im_R_re_im":
        out_spec[0, :DIM_F, :] = torch.complex(y[0], y[1])
        out_spec[1, :DIM_F, :] = torch.complex(y[2], y[3])
    else:
        out_spec[0, :DIM_F, :] = torch.complex(y[0], y[2])
        out_spec[1, :DIM_F, :] = torch.complex(y[1], y[3])

    est_vocal = torch.istft(
        out_spec, n_fft=N_FFT, hop_length=HOP, window=window, center=True, length=CHUNK_SIZE
    ) * COMPENSATE
    est_inst = mix_chunk - est_vocal

    # Measure SNR on the active vocal region
    v_ref = vocal_gt[:, :copy_len]
    v_est = est_vocal[:, :copy_len]
    v_snr = 10 * torch.log10((v_ref.pow(2).sum() + 1e-9) / ((v_ref - v_est).pow(2).sum() + 1e-9)).item()

    i_ref = inst_gt[:, :copy_len]
    i_est = est_inst[:, :copy_len]
    i_snr = 10 * torch.log10((i_ref.pow(2).sum() + 1e-9) / ((i_ref - i_est).pow(2).sum() + 1e-9)).item()

    # Check quiet region (after vocal ends): vocal residual energy vs inst energy
    quiet_v_rms = est_vocal[:, copy_len:].pow(2).mean().sqrt().item()
    quiet_i_rms = inst_gt[:, copy_len:].pow(2).mean().sqrt().item()
    suppression_db = 20 * np.log10((quiet_i_rms + 1e-9) / (quiet_v_rms + 1e-9))

    print(f"Layout={layout:16s} | {dt:.0f} ms | Vocal SNR={v_snr:+.2f} dB | Inst SNR={i_snr:+.2f} dB | Inst suppression in silence={suppression_db:+.2f} dB")

run_mdx(mix, "L_re_im_R_re_im")
run_mdx(mix, "L_R_re_L_R_im")
