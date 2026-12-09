#!/usr/bin/env python3
"""
End-to-end pure-ONNX verification script for BOTH Voiceger v2 pipelines:
1. TTS (GPT-SoVITS v2 ONNX: t2s_encoder + t2s_fsdec + t2s_sdec + vits + bert_zh_int8)
2. VC  (RVC v2 ONNX: vec-768-layer-12 + rmvpe + zundamon_rvc)

Produces test WAV files in D:\\antigravity\\scratch\\voiceger-android\\model_export\\test_outputs
so we verify mathematical correctness and audio quality BEFORE deploying to Android!
"""
import json
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy import signal

ROOT = Path(r"D:\antigravity\scratch\voiceger-android")
OUT = ROOT / "exported_models"
TEST_OUT = ROOT / "model_export" / "test_outputs"
TEST_OUT.mkdir(parents=True, exist_ok=True)


def sample_logits(logits: np.ndarray, prev_tokens: list[int], temperature=1.0, top_k=15, top_p=1.0, repetition_penalty=1.35) -> int:
    logits = logits.astype(np.float64).copy()
    if repetition_penalty != 1.0 and prev_tokens:
        for t in set(prev_tokens):
            if 0 <= t < len(logits):
                logits[t] = logits[t] * repetition_penalty if logits[t] < 0 else logits[t] / repetition_penalty

    logits = logits / max(temperature, 1e-5)

    if top_k > 0 and top_k < len(logits):
        top_idx = np.argpartition(logits, -top_k)[-top_k:]
        mask = np.ones_like(logits, dtype=bool)
        mask[top_idx] = False
        logits[mask] = -np.inf

    if top_p < 1.0:
        sorted_idx = np.argsort(logits)[::-1]
        sorted_logits = logits[sorted_idx]
        max_l = np.max(sorted_logits[np.isfinite(sorted_logits)])
        probs = np.exp(sorted_logits - max_l)
        probs /= np.sum(probs)
        cum = np.cumsum(probs)
        remove = cum > top_p
        remove[0] = False
        logits[sorted_idx[remove]] = -np.inf

    max_l = np.max(logits[np.isfinite(logits)])
    probs = np.exp(logits - max_l)
    probs /= np.sum(probs)
    return int(np.random.choice(len(probs), p=probs))


def test_tts_onnx():
    print("\n=== Verifying GPT-SoVITS v2 Pure ONNX TTS ===")
    tts_dir = OUT / "tts"
    with open(OUT / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    with open(tts_dir / "frontend" / "symbols_v2.json", "r", encoding="utf-8") as f:
        sym_to_id = json.load(f)["symbol_to_id"]
    with open(tts_dir / "presets" / "presets.json", "r", encoding="utf-8") as f:
        presets = json.load(f)

    preset = presets[0]  # Neutral
    eos_token = manifest["tts"]["eos_token"]
    sr = manifest["tts"]["sampling_rate"]

    ssl = np.fromfile(tts_dir / "presets" / preset["ssl"]["file"], dtype=np.float32).reshape(preset["ssl"]["shape"])
    refer_spec = np.fromfile(tts_dir / "presets" / preset["refer_spec"]["file"], dtype=np.float32).reshape(preset["refer_spec"]["shape"])
    ref_seq = np.array([preset["ref_seq"]], dtype=np.int64)
    ref_bert = np.zeros((ref_seq.shape[1], 1024), dtype=np.float32)

    # Japanese test sentence: "こんにちは、ずんだもんなのだ！"
    ja_phones = ["k", "o", "N", "n", "i", "ch", "i", "w", "a", ",", "z", "u", "N", "d", "a", "m", "o", "N", "n", "a", "n", "o", "d", "a", "!"]
    text_seq = np.array([[sym_to_id[p] for p in ja_phones]], dtype=np.int64)
    text_bert = np.zeros((text_seq.shape[1], 1024), dtype=np.float32)

    t0 = time.time()
    sess_enc = ort.InferenceSession(str(tts_dir / "t2s_encoder.onnx"), providers=["CPUExecutionProvider"])
    sess_fs = ort.InferenceSession(str(tts_dir / "t2s_fsdec.onnx"), providers=["CPUExecutionProvider"])
    sess_sd = ort.InferenceSession(str(tts_dir / "t2s_sdec.onnx"), providers=["CPUExecutionProvider"])
    sess_vits = ort.InferenceSession(str(tts_dir / "vits.onnx"), providers=["CPUExecutionProvider"])

    x, prompts = sess_enc.run(None, {
        "ref_seq": ref_seq,
        "text_seq": text_seq,
        "ref_bert": ref_bert,
        "text_bert": text_bert,
        "ssl_content": ssl,
    })

    logits, k, v, y_emb, x_example = sess_fs.run(None, {"x": x, "prompts": prompts})
    history = prompts[0].tolist()
    generated = []
    next_tok = sample_logits(logits[0], history, temperature=1.0, top_k=15, top_p=1.0, repetition_penalty=1.35)
    if next_tok != eos_token:
        generated.append(next_tok)
        history.append(next_tok)

        for _ in range(400):
            next_y = np.array([[next_tok]], dtype=np.int64)
            logits, k, v, y_emb = sess_sd.run(None, {
                "next_y": next_y,
                "ik": k,
                "iv": v,
                "iy_emb": y_emb,
                "ix_example": x_example,
            })
            next_tok = sample_logits(logits[0], history, temperature=1.0, top_k=15, top_p=1.0, repetition_penalty=1.35)
            if next_tok == eos_token or int(np.argmax(logits[0])) == eos_token:
                break
            generated.append(next_tok)
            history.append(next_tok)

    if not generated:
        generated = [0]
    pred_semantic = np.array([[generated]], dtype=np.int64)  # [1, 1, T_sem]
    rnd = np.random.randn(1, 192, pred_semantic.shape[2] * 2).astype(np.float32)

    audio = sess_vits.run(None, {
        "text_seq": text_seq,
        "pred_semantic": pred_semantic,
        "refer_spec": refer_spec,
        "rnd": rnd,
    })[0]

    elapsed = time.time() - t0
    out_wav = TEST_OUT / "test_tts_ja_zundamon.wav"
    sf.write(str(out_wav), audio, sr)
    print(f"  TTS OK! tokens={len(generated)}, duration={len(audio)/sr:.2f}s, elapsed={elapsed:.2f}s -> {out_wav}")


def compute_rmvpe_mel(audio_16k: np.ndarray) -> np.ndarray:
    import librosa
    # Matches rvc/f0/mel.py: n_fft=1024, hop=160, win=1024, n_mels=128, fmin=30, fmax=8000, htk=True, norm='slaney'
    stft = librosa.stft(audio_16k, n_fft=1024, hop_length=160, win_length=1024, window="hann", center=True, pad_mode="reflect")
    mag = np.sqrt(np.real(stft) ** 2 + np.imag(stft) ** 2 + 1e-9)
    mel_basis = librosa.filters.mel(sr=16000, n_fft=1024, n_mels=128, fmin=30, fmax=8000, htk=True)
    mel = np.matmul(mel_basis, mag)
    mel = np.log(np.clip(mel, a_min=1e-5, a_max=None))
    return mel[np.newaxis, :, :].astype(np.float32)  # [1, 128, T]


def decode_rmvpe(hidden: np.ndarray, threshold=0.03) -> np.ndarray:
    # hidden: [T, 360]
    cents_mapping = np.pad(20 * np.arange(360) + 1997.3794084376191, (4, 4))
    center = np.argmax(hidden, axis=1) + 4
    padded = np.pad(hidden, ((0, 0), (4, 4)))
    out_cents = np.zeros(hidden.shape[0], dtype=np.float64)
    maxx = np.max(hidden, axis=1)
    for i in range(hidden.shape[0]):
        if maxx[i] <= threshold:
            continue
        s = center[i] - 4
        w = padded[i, s : s + 9]
        denom = np.sum(w)
        if denom > 0:
            out_cents[i] = np.sum(w * cents_mapping[s : s + 9]) / denom
    f0 = 10.0 * (2.0 ** (out_cents / 1200.0))
    f0[f0 <= 10.01] = 0.0
    return f0.astype(np.float32)


def test_rvc_onnx():
    print("\n=== Verifying RVC v2 Pure ONNX Voice Conversion ===")
    import librosa
    rvc_dir = OUT / "rvc"
    with open(OUT / "manifest.json", "r", encoding="utf-8") as f:
        rvc_meta = json.load(f)["rvc"]

    tgt_sr = rvc_meta["sampling_rate"]
    # Use the bundled example vocals or reference wav for quick verification (first 4 seconds)
    sample_wav = ROOT / "upstream" / "voiceger_v2" / "reference" / "01_ref_emoNormal026.wav"
    audio, orig_sr = sf.read(str(sample_wav), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    audio_16k = librosa.resample(audio, orig_sr=orig_sr, target_sr=16000)
    audio_16k = audio_16k[: 16000 * 4]
    bh, ah = signal.butter(N=5, Wn=48, btype="high", fs=16000)
    audio_16k = signal.filtfilt(bh, ah, audio_16k).astype(np.float32)

    t0 = time.time()
    sess_vec = ort.InferenceSession(str(rvc_dir / "vec-768-layer-12.onnx"), providers=["CPUExecutionProvider"])
    sess_rmvpe = ort.InferenceSession(str(rvc_dir / "rmvpe.onnx"), providers=["CPUExecutionProvider"])
    sess_rvc = ort.InferenceSession(str(rvc_dir / "zundamon_rvc.onnx"), providers=["CPUExecutionProvider"])

    # 1. ContentVec [1, 1, T_wav] -> [1, T_half, 768] -> repeat x2 -> [1, T, 768]
    vec_in = audio_16k[np.newaxis, np.newaxis, :]
    vec_name = sess_vec.get_inputs()[0].name
    feats = sess_vec.run(None, {vec_name: vec_in})[0]
    if feats.shape[1] == 768 and feats.shape[2] != 768:
        feats = feats.transpose(0, 2, 1)
    feats = np.repeat(feats, 2, axis=1).astype(np.float32)
    p_len = feats.shape[1]

    # 2. RMVPE
    mel = compute_rmvpe_mel(audio_16k)
    n_frames = mel.shape[-1]
    n_pad = 32 * ((n_frames - 1) // 32 + 1) - n_frames
    if n_pad > 0:
        mel = np.pad(mel, ((0, 0), (0, 0), (0, n_pad)), mode="constant")
    rmvpe_in_name = sess_rmvpe.get_inputs()[0].name
    hidden = sess_rmvpe.run(None, {rmvpe_in_name: mel})[0][0, :n_frames, :]
    f0 = decode_rmvpe(hidden, threshold=0.03)
    # Resize f0 to p_len
    if len(f0) >= p_len:
        f0 = f0[:p_len]
    else:
        f0 = np.pad(f0, (0, p_len - len(f0)))

    # Convert f0 to coarse mel pitch [1..255]
    f0_min, f0_max = 50.0, 1100.0
    f0_mel_min = 1127.0 * np.log(1.0 + f0_min / 700.0)
    f0_mel_max = 1127.0 * np.log(1.0 + f0_max / 700.0)
    f0_mel = 1127.0 * np.log(1.0 + f0 / 700.0)
    f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
    f0_mel[f0_mel <= 1.0] = 1.0
    f0_mel[f0_mel > 255.0] = 255.0
    pitch = np.rint(f0_mel).astype(np.int64)[np.newaxis, :]
    pitchf = f0.astype(np.float32)[np.newaxis, :]

    # 3. RVC Synthesizer
    rnd = np.random.randn(1, 192, p_len).astype(np.float32)
    out_audio = sess_rvc.run(None, {
        "phone": feats,
        "phone_lengths": np.array([p_len], dtype=np.int64),
        "pitch": pitch,
        "pitchf": pitchf,
        "ds": np.array([0], dtype=np.int64),
        "rnd": rnd,
    })[0].squeeze()

    elapsed = time.time() - t0
    out_wav = TEST_OUT / "test_rvc_zundamon.wav"
    sf.write(str(out_wav), out_audio, tgt_sr)
    print(f"  RVC OK! frames={p_len}, duration={len(out_audio)/tgt_sr:.2f}s, sr={tgt_sr}, elapsed={elapsed:.2f}s -> {out_wav}")


if __name__ == "__main__":
    test_tts_onnx()
    test_rvc_onnx()
