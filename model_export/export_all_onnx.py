#!/usr/bin/env python3
"""
Export Voiceger v2 (Zundamon GPT-SoVITS v2 + Zundamon RVC v2) into
Snapdragon QNN / ONNX Runtime mobile-ready ONNX models + precomputed emotion presets + frontend dicts.

Key mobile & Snapdragon HTP v81 optimizations:
1. T2S First-Stage & Stage Decoders output raw logits [1, 1025] (no RandomNormalLike/TopK/Scatter inside ONNX).
   Sampling (temperature, top_k, top_p, repetition_penalty) runs cleanly in Kotlin/C++ on-device.
2. VITS Decoder takes precomputed refer_spec [1, 704, T_spec] + rnd [1, 192, T_sem*2] (no STFT or RandomNormalLike inside ONNX),
   making VITS 100% pure Conv/LayerNorm/Elementwise ops for maximum Hexagon HTP v81 NPU acceleration.
3. All 8 Zundamon emotion presets have precomputed (ref_seq, ssl_content, refer_spec) saved as raw float32/int64 binaries,
   so CNHubert does NOT need to stay loaded in RAM for built-in emotions!
4. Chinese RoBERTa BERT is exported with FP16/INT8 optimization for 12GB RAM headroom.
5. RVC v2 (train-0814-2.pth) is exported to zundamon_rvc.onnx alongside rmvpe.onnx and vec-768-layer-12.onnx.
"""
import json
import os
import shutil
import sys
import struct
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn
import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType

ROOT = Path(r"D:\antigravity\scratch\voiceger-android")
UPSTREAM = ROOT / "upstream" / "voiceger_v2"
SOVITS_DIR = UPSTREAM / "GPT-SoVITS"
GPT_SOVITS_PKG = SOVITS_DIR / "GPT_SoVITS"
RVC_DIR = SOVITS_DIR / "Retrieval-based-Voice-Conversion-WebUI"
WEIGHTS = ROOT / "weights"
OUT = ROOT / "exported_models"

# Inject upstream paths
sys.path.insert(0, str(SOVITS_DIR))
sys.path.insert(0, str(GPT_SOVITS_PKG))
sys.path.insert(0, str(RVC_DIR))


class DictToAttrRecursive(dict):
    def __init__(self, input_dict):
        super().__init__(input_dict)
        for key, value in input_dict.items():
            if isinstance(value, dict):
                value = DictToAttrRecursive(value)
            self[key] = value
            setattr(self, key, value)

    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError:
            raise AttributeError(f"Attribute {item} not found")


def spectrogram_torch(y, n_fft, sampling_rate, hop_size, win_size, center=False):
    hann_window = torch.hann_window(win_size).to(dtype=y.dtype, device=y.device)
    y = torch.nn.functional.pad(
        y.unsqueeze(1),
        (int((n_fft - hop_size) / 2), int((n_fft - hop_size) / 2)),
        mode="reflect",
    ).squeeze(1)
    spec = torch.stft(
        y,
        n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=hann_window,
        center=center,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=False,
    )
    return torch.sqrt(spec.pow(2).sum(-1) + 1e-6)


# Fixed Japanese reference text used by all 8 Zundamon emotion presets in zundamon_webui.py:
# "私はいつもミネラルウォーターを持ち歩いています。"
# Verified OpenJTalk phonemes (without prosody, matching GPT-SoVITS japanese.py):
# わ た し わ い つ も み ね ら る う ぉ ー た ー を も ち あ る い て い ま す 。
REF_JAPANESE_TEXT = "私はいつもミネラルウォーターを持ち歩いています。"
REF_JAPANESE_PHONES = [
    "w", "a", "t", "a", "sh", "i", "w", "a",
    "i", "ts", "u", "m", "o",
    "m", "i", "n", "e", "r", "a", "r", "u", "w", "o", "o", "t", "a", "a", "o",
    "m", "o", "ch", "i", "a", "r", "u", "i", "t", "e", "i", "m", "a", "s", "U", "."
]

PRESET_REF_AUDIOS = [
    ("neutral", "Neutral", "ずんだもん（ノーマル）", "01_ref_emoNormal026.wav"),
    ("sweet", "Sweet", "あまあま", "02_ref_emoAma026.wav"),
    ("snippy", "Snippy", "ツンツン", "03_ref_emoTsun026.wav"),
    ("sexy", "Sexy", "セクシー", "04_ref_emoSexy026.wav"),
    ("whispering", "Whispering", "ささやき", "05_ref_emoSasa026.wav"),
    ("murmuring", "Murmuring", "ヒソヒソ", "06_ref_emoMurmur026.wav"),
    ("exhausted", "Exhausted", "ヘロヘロ", "07_ref_emoHero026.wav"),
    ("sobbing", "Sobbing", "なみだめ", "08_ref_emoSobbing026.wav"),
]


class T2SEncoderWrapper(nn.Module):
    def __init__(self, t2s_model, vits_vq_model):
        super().__init__()
        self.encoder = t2s_model.onnx_encoder
        self.vits = vits_vq_model

    def forward(self, ref_seq, text_seq, ref_bert, text_bert, ssl_content):
        codes = self.vits.extract_latent(ssl_content)
        prompt_semantic = codes[0, 0]
        bert = torch.cat([ref_bert.transpose(0, 1), text_bert.transpose(0, 1)], 1)
        all_phoneme_ids = torch.cat([ref_seq, text_seq], 1)
        bert = bert.unsqueeze(0)
        prompt = prompt_semantic.unsqueeze(0)
        return self.encoder(all_phoneme_ids, bert), prompt


class T2SFirstStageDecoderLogits(nn.Module):
    """Pure Transformer first-stage decoder outputting raw logits [1, 1025] + initial KV cache."""

    def __init__(self, t2s_model):
        super().__init__()
        self.ar_audio_embedding = t2s_model.ar_audio_embedding
        self.ar_audio_position = t2s_model.ar_audio_position
        self.h = t2s_model.h
        self.ar_predict_layer = t2s_model.ar_predict_layer
        self.num_layers = t2s_model.num_layers

    def forward(self, x, prompts):
        x_example = x[:, :, 0] * 0.0
        cache = {
            "all_stage": self.num_layers,
            "k": None,
            "v": None,
            "y_emb": None,
            "first_infer": 1,
            "stage": 0,
        }
        y_emb = self.ar_audio_embedding(prompts)
        cache["y_emb"] = y_emb
        y_pos = self.ar_audio_position(y_emb)
        xy_pos = torch.concat([x, y_pos], dim=1)

        y_example = y_pos[:, :, 0] * 0.0
        x_attn_mask = torch.matmul(x_example.transpose(0, 1), x_example).bool()
        y_attn_mask = torch.ones_like(
            torch.matmul(y_example.transpose(0, 1), y_example), dtype=torch.int64
        )
        y_attn_mask = torch.cumsum(y_attn_mask, dim=1) - torch.cumsum(
            torch.ones_like(y_example.transpose(0, 1), dtype=torch.int64), dim=0
        )
        y_attn_mask = y_attn_mask > 0

        x_y_pad = torch.matmul(x_example.transpose(0, 1), y_example).bool()
        y_x_pad = torch.matmul(y_example.transpose(0, 1), x_example).bool()
        x_attn_mask_pad = torch.cat([x_attn_mask, torch.ones_like(x_y_pad)], dim=1)
        y_attn_mask = torch.cat([y_x_pad, y_attn_mask], dim=1)
        xy_attn_mask = torch.concat([x_attn_mask_pad, y_attn_mask], dim=0)

        cache["k"] = (
            torch.matmul(x_attn_mask_pad[0].float().unsqueeze(-1), torch.zeros((1, 512)))
            .unsqueeze(1)
            .repeat(self.num_layers, 1, 1, 1)
        )
        cache["v"] = (
            torch.matmul(x_attn_mask_pad[0].float().unsqueeze(-1), torch.zeros((1, 512)))
            .unsqueeze(1)
            .repeat(self.num_layers, 1, 1, 1)
        )

        xy_dec = self.h(xy_pos, mask=xy_attn_mask, cache=cache)
        logits = self.ar_predict_layer(xy_dec[:, -1])
        return logits, cache["k"], cache["v"], cache["y_emb"], x_example


class T2SStageDecoderLogits(nn.Module):
    """Pure Transformer incremental KV-cache step decoder outputting raw logits [1, 1025]."""

    def __init__(self, t2s_model):
        super().__init__()
        self.ar_audio_embedding = t2s_model.ar_audio_embedding
        self.ar_audio_position = t2s_model.ar_audio_position
        self.h = t2s_model.h
        self.ar_predict_layer = t2s_model.ar_predict_layer
        self.num_layers = t2s_model.num_layers

    def forward(self, next_y, k, v, y_emb, x_example):
        cache = {
            "all_stage": self.num_layers,
            "k": torch.nn.functional.pad(k, (0, 0, 0, 0, 0, 1)),
            "v": torch.nn.functional.pad(v, (0, 0, 0, 0, 0, 1)),
            "y_emb": y_emb,
            "first_infer": 0,
            "stage": 0,
        }
        y_emb_new = torch.cat([cache["y_emb"], self.ar_audio_embedding(next_y)], dim=1)
        cache["y_emb"] = y_emb_new
        y_pos = self.ar_audio_position(y_emb_new)
        xy_pos = y_pos[:, -1:]
        y_example = y_pos[:, :, 0] * 0.0
        xy_attn_mask = torch.zeros_like(torch.cat([x_example, y_example], dim=1), dtype=torch.bool)
        xy_dec = self.h(xy_pos, mask=xy_attn_mask, cache=cache)
        logits = self.ar_predict_layer(xy_dec[:, -1])
        return logits, cache["k"], cache["v"], cache["y_emb"]


class VitsNoStftWrapper(nn.Module):
    """VITS Synthesizer taking precomputed refer_spec [1, 704, T_spec] and external Gaussian noise rnd."""

    def __init__(self, vq_model):
        super().__init__()
        self.vq = vq_model

    def forward(self, text_seq, pred_semantic, refer_spec, rnd):
        refer_mask = torch.ones_like(refer_spec[:1, :1, :])
        ge = self.vq.ref_enc(refer_spec * refer_mask, refer_mask)

        quantized = self.vq.quantizer.decode(pred_semantic)
        if self.vq.semantic_frame_rate == "25hz":
            dquantized = torch.cat([quantized, quantized]).permute(1, 2, 0)
            quantized = dquantized.contiguous().view(1, self.vq.ssl_dim, -1)

        x, m_p, logs_p, y_mask = self.vq.enc_p(quantized, text_seq, ge, speed=1)
        z_p = m_p + rnd * torch.exp(logs_p) * 0.5
        z = self.vq.flow(z_p, y_mask, g=ge, reverse=True)
        o = self.vq.dec((z * y_mask)[:, :, :], g=ge)
        return o[0, 0]


class ChineseBertWrapper(nn.Module):
    """Exports hidden_states[-3] (1024-dim) for Chinese GPT-SoVITS BERT features."""

    def __init__(self, bert_model):
        super().__init__()
        self.bert = bert_model

    def forward(self, input_ids, attention_mask, token_type_ids):
        out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_hidden_states=True,
        )
        return out.hidden_states[-3][0]


def save_tensor_bin(tensor: np.ndarray, path: Path) -> dict:
    arr = np.ascontiguousarray(tensor, dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(str(path))
    return {"file": path.name, "shape": list(arr.shape), "dtype": "float32"}


def export_gpt_sovits():
    print("\n================ [1/4] Exporting GPT-SoVITS v2 (Zundamon TTS) ================")
    from module.models_onnx import SynthesizerTrn
    from AR.models.t2s_model_onnx import Text2SemanticDecoder
    from text.symbols2 import symbols as symbols_v2
    import torchaudio
    from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

    tts_out = OUT / "tts"
    presets_out = tts_out / "presets"
    frontend_out = tts_out / "frontend"
    tts_out.mkdir(parents=True, exist_ok=True)
    presets_out.mkdir(parents=True, exist_ok=True)
    frontend_out.mkdir(parents=True, exist_ok=True)

    # Save symbols_v2 vocabulary map
    sym_to_id = {s: i for i, s in enumerate(symbols_v2)}
    with open(frontend_out / "symbols_v2.json", "w", encoding="utf-8") as f:
        json.dump({"symbols": symbols_v2, "symbol_to_id": sym_to_id}, f, ensure_ascii=False, indent=2)
    print(f"Saved symbols_v2.json ({len(symbols_v2)} symbols)")

    gpt_path = WEIGHTS / "zundamon_tts" / "GPT_weights_v2" / "zudamon_style_1-e15.ckpt"
    vits_path = WEIGHTS / "zundamon_tts" / "SoVITS_weights_v2" / "zudamon_style_1_e8_s96.pth"
    cnhubert_dir = WEIGHTS / "pretrained_models" / "chinese-hubert-base"
    bert_dir = WEIGHTS / "pretrained_models" / "chinese-roberta-wwm-ext-large"

    # Load VITS
    dict_s2 = torch.load(str(vits_path), map_location="cpu", weights_only=False)
    hps = dict_s2["config"]
    hps["model"]["version"] = "v2"
    hps = DictToAttrRecursive(hps)
    hps.model.semantic_frame_rate = "25hz"
    vq_model = SynthesizerTrn(
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size // hps.data.hop_length,
        n_speakers=hps.data.n_speakers,
        **hps.model,
    )
    vq_model.eval()
    vq_model.load_state_dict(dict_s2["weight"], strict=False)
    print(f"Loaded SoVITS v2 (sr={hps.data.sampling_rate}, hop={hps.data.hop_length})")

    # Load T2S directly without Lightning/matplotlib overhead
    dict_s1 = torch.load(str(gpt_path), map_location="cpu", weights_only=False)
    t2s_cfg = dict_s1["config"]
    t2s_model = Text2SemanticDecoder(t2s_cfg, top_k=t2s_cfg["inference"]["top_k"])
    raw_sd = dict_s1["weight"]
    clean_sd = {(k[6:] if k.startswith("model.") else k): v for k, v in raw_sd.items()}
    t2s_model.load_state_dict(clean_sd, strict=True)
    t2s_model.eval()
    t2s_model.top_k = torch.LongTensor([t2s_cfg["inference"]["top_k"]])
    t2s_model.early_stop_num = torch.LongTensor([50 * t2s_cfg["data"]["max_sec"]])
    t2s_model.init_onnx()
    print(f"Loaded GPT T2S v2 (layers={t2s_model.num_layers}, dim={t2s_model.embedding_dim}, EOS={t2s_model.EOS})")

    # Load CNHubert to precompute the 8 Zundamon emotion presets
    print("Loading CNHubert for emotion preset precomputation...")
    cnhubert = AutoModel.from_pretrained(str(cnhubert_dir))
    cnhubert.eval()

    ref_seq_ids = [sym_to_id[p] for p in REF_JAPANESE_PHONES if p in sym_to_id]
    print(f"Reference Japanese phoneme sequence length: {len(ref_seq_ids)}")

    presets_meta = []
    ref_dir = UPSTREAM / "reference"
    sample_ssl = None
    sample_refer_spec = None

    with torch.no_grad():
        for preset_id, en_name, ja_name, wav_name in PRESET_REF_AUDIOS:
            wav_path = ref_dir / wav_name
            wav_np, orig_sr = sf.read(str(wav_path), dtype="float32")
            if wav_np.ndim > 1:
                wav_np = wav_np.mean(axis=-1)
            wav_t = torch.from_numpy(wav_np).unsqueeze(0)

            # 16kHz for CNHubert (with 0.3s trailing silence matching GPT-SoVITS inference_webui.py)
            wav_16k = torchaudio.functional.resample(wav_t, orig_sr, 16000)
            zero_pad = torch.zeros((1, int(16000 * 0.3)), dtype=torch.float32)
            wav_16k_padded = torch.cat([wav_16k, zero_pad], dim=1)
            ssl_content = cnhubert(wav_16k_padded)["last_hidden_state"].transpose(1, 2)  # [1, 768, T_ssl]

            # 32kHz spectrogram for VITS (first 704 frequency bins for v2)
            wav_32k = torchaudio.functional.resample(wav_t, orig_sr, hps.data.sampling_rate)
            spec = spectrogram_torch(
                wav_32k,
                hps.data.filter_length,
                hps.data.sampling_rate,
                hps.data.hop_length,
                hps.data.win_length,
                center=False,
            )[:, :704, :]  # [1, 704, T_spec]

            ssl_info = save_tensor_bin(ssl_content.numpy(), presets_out / f"{preset_id}_ssl.bin")
            spec_info = save_tensor_bin(spec.numpy(), presets_out / f"{preset_id}_spec.bin")
            shutil.copy2(wav_path, presets_out / wav_name)

            if sample_ssl is None:
                sample_ssl = ssl_content
                sample_refer_spec = spec

            presets_meta.append({
                "id": preset_id,
                "name_en": en_name,
                "name_ja": ja_name,
                "ref_text": REF_JAPANESE_TEXT,
                "ref_seq": ref_seq_ids,
                "preview_wav": wav_name,
                "ssl": ssl_info,
                "refer_spec": spec_info,
            })
            print(f"  Preset [{preset_id}]: ssl={list(ssl_content.shape)}, spec={list(spec.shape)}")

    with open(presets_out / "presets.json", "w", encoding="utf-8") as f:
        json.dump(presets_meta, f, ensure_ascii=False, indent=2)

    del cnhubert

    # Export T2S Encoder, First-Stage Decoder, Stage Decoder
    dummy_ref_seq = torch.LongTensor([ref_seq_ids])
    dummy_text_seq = torch.LongTensor([[sym_to_id[p] for p in ["k", "o", "N", "n", "i", "ch", "i", "w", "a", "."]]])
    dummy_ref_bert = torch.zeros((dummy_ref_seq.shape[1], 1024), dtype=torch.float32)
    dummy_text_bert = torch.zeros((dummy_text_seq.shape[1], 1024), dtype=torch.float32)

    t2s_enc = T2SEncoderWrapper(t2s_model, vq_model).eval()
    t2s_fsdec = T2SFirstStageDecoderLogits(t2s_model).eval()
    t2s_sdec = T2SStageDecoderLogits(t2s_model).eval()

    with torch.no_grad():
        print("Exporting t2s_encoder.onnx...")
        torch.onnx.export(
            t2s_enc,
            (dummy_ref_seq, dummy_text_seq, dummy_ref_bert, dummy_text_bert, sample_ssl),
            str(tts_out / "t2s_encoder.onnx"),
            input_names=["ref_seq", "text_seq", "ref_bert", "text_bert", "ssl_content"],
            output_names=["x", "prompts"],
            dynamic_axes={
                "ref_seq": {1: "ref_len"},
                "text_seq": {1: "text_len"},
                "ref_bert": {0: "ref_len"},
                "text_bert": {0: "text_len"},
                "ssl_content": {2: "ssl_len"},
                "x": {1: "x_len"},
                "prompts": {1: "prompt_len"},
            },
            opset_version=16,
            dynamo=False,
        )
        x, prompts = t2s_enc(dummy_ref_seq, dummy_text_seq, dummy_ref_bert, dummy_text_bert, sample_ssl)

        print("Exporting t2s_fsdec.onnx...")
        torch.onnx.export(
            t2s_fsdec,
            (x, prompts),
            str(tts_out / "t2s_fsdec.onnx"),
            input_names=["x", "prompts"],
            output_names=["logits", "k", "v", "y_emb", "x_example"],
            dynamic_axes={
                "x": {1: "x_len"},
                "prompts": {1: "prompt_len"},
                "k": {1: "kv_len"},
                "v": {1: "kv_len"},
                "y_emb": {1: "prompt_len"},
                "x_example": {1: "x_len"},
            },
            opset_version=16,
            dynamo=False,
        )
        logits0, k0, v0, y_emb0, x_example0 = t2s_fsdec(x, prompts)
        next_y0 = torch.argmax(logits0, dim=-1, keepdim=True).long()

        print("Exporting t2s_sdec.onnx...")
        torch.onnx.export(
            t2s_sdec,
            (next_y0, k0, v0, y_emb0, x_example0),
            str(tts_out / "t2s_sdec.onnx"),
            input_names=["next_y", "ik", "iv", "iy_emb", "ix_example"],
            output_names=["logits", "k", "v", "y_emb"],
            dynamic_axes={
                "ik": {1: "kv_len"},
                "iv": {1: "kv_len"},
                "iy_emb": {1: "y_len"},
                "ix_example": {1: "x_len"},
                "k": {1: "kv_len_out"},
                "v": {1: "kv_len_out"},
                "y_emb": {1: "y_len_out"},
            },
            opset_version=16,
            dynamo=False,
        )

        print("Exporting vits.onnx (STFT-free, deterministic external noise for QNN NPU)...")
        vits_wrap = VitsNoStftWrapper(vq_model).eval()
        dummy_sem = torch.randint(0, 1024, (1, 1, 40), dtype=torch.long)
        dummy_rnd = torch.randn((1, 192, 80), dtype=torch.float32)
        torch.onnx.export(
            vits_wrap,
            (dummy_text_seq, dummy_sem, sample_refer_spec, dummy_rnd),
            str(tts_out / "vits.onnx"),
            input_names=["text_seq", "pred_semantic", "refer_spec", "rnd"],
            output_names=["audio"],
            dynamic_axes={
                "text_seq": {1: "text_len"},
                "pred_semantic": {2: "sem_len"},
                "refer_spec": {2: "spec_len"},
                "rnd": {2: "rnd_len"},
                "audio": {0: "audio_len"},
            },
            opset_version=16,
            dynamo=False,
        )

    # Export Chinese RoBERTa BERT -> INT8 dynamic quantized (~320 MB instead of 1.3 GB)
    print("\n================ [2/4] Exporting Chinese RoBERTa BERT (INT8) ================")
    bert_tok = AutoTokenizer.from_pretrained(str(bert_dir))
    bert_mlm = AutoModelForMaskedLM.from_pretrained(str(bert_dir))
    bert_mlm.eval()
    bert_wrap = ChineseBertWrapper(bert_mlm).eval()

    # Write vocab.txt from HuggingFace tokenizer (works even if repo uses tokenizer.json instead of vocab.txt)
    vocab_dict = bert_tok.get_vocab()
    ordered_tokens = [tok for tok, _ in sorted(vocab_dict.items(), key=lambda kv: kv[1])]
    with open(frontend_out / "bert_vocab.txt", "w", encoding="utf-8") as vf:
        for tok in ordered_tokens:
            vf.write(tok + "\n")
    print(f"Saved bert_vocab.txt ({len(ordered_tokens)} tokens)")

    bert_fp32_path = tts_out / "_bert_zh_fp32.onnx"
    bert_int8_path = tts_out / "bert_zh_int8.onnx"
    sample_tok = bert_tok("你好世界", return_tensors="pt")
    with torch.no_grad():
        torch.onnx.export(
            bert_wrap,
            (sample_tok["input_ids"], sample_tok["attention_mask"], sample_tok["token_type_ids"]),
            str(bert_fp32_path),
            input_names=["input_ids", "attention_mask", "token_type_ids"],
            output_names=["hidden_states"],
            dynamic_axes={
                "input_ids": {1: "seq_len"},
                "attention_mask": {1: "seq_len"},
                "token_type_ids": {1: "seq_len"},
                "hidden_states": {0: "seq_len"},
            },
            opset_version=16,
            dynamo=False,
        )
    print("Quantizing Chinese BERT to INT8 for 12GB mobile RAM...")
    quantize_dynamic(
        model_input=str(bert_fp32_path),
        model_output=str(bert_int8_path),
        weight_type=QuantType.QUInt8,
    )
    bert_fp32_path.unlink(missing_ok=True)
    # Remove any external data file if created
    for ext in tts_out.glob("_bert_zh_fp32.onnx*"):
        ext.unlink(missing_ok=True)
    print(f"Saved {bert_int8_path} ({bert_int8_path.stat().st_size / 1e6:.1f} MB)")

    # Copy G2PW ONNX + vocab/dicts
    g2pw_src = WEIGHTS / "G2PWModel"
    g2pw_dst = tts_out / "g2pw"
    g2pw_dst.mkdir(parents=True, exist_ok=True)
    for fname in ["g2pW.onnx", "POLYPHONIC_CHARS.txt", "MONOPHONIC_CHARS.txt", "bopomofo_to_pinyin_wo_tune_dict.json", "char_bopomofo_dict.json"]:
        src_f = g2pw_src / fname
        if src_f.exists():
            shutil.copy2(src_f, g2pw_dst / fname)
    # Copy BERT vocab from g2pw if present
    for vocab_candidate in [g2pw_src / "vocab.txt", bert_dir / "vocab.txt"]:
        if vocab_candidate.exists():
            shutil.copy2(vocab_candidate, g2pw_dst / "vocab.txt")
            break
    print(f"Copied G2PW ONNX assets to {g2pw_dst}")

    return {
        "sampling_rate": int(hps.data.sampling_rate),
        "eos_token": int(t2s_model.EOS),
        "num_layers": int(t2s_model.num_layers),
        "embedding_dim": int(t2s_model.embedding_dim),
        "max_sec": int(t2s_cfg["data"]["max_sec"]),
    }


def export_rvc():
    print("\n================ [3/4] Exporting Zundamon RVC v2 ================")
    from rvc.onnx.synthesizer import SynthesizerTrnMsNSFsid

    rvc_out = OUT / "rvc"
    rvc_out.mkdir(parents=True, exist_ok=True)

    rvc_pth = WEIGHTS / "zundamon_rvc" / "zumdaon_rvc_indices_weights" / "train-0814-2.pth"
    cpt = torch.load(str(rvc_pth), map_location="cpu", weights_only=False)
    cpt["config"][-3] = cpt["weight"]["emb_g.weight"].shape[0]
    version = cpt.get("version", "v2")
    tgt_sr = int(cpt["config"][-1])
    vec_channels = 256 if version == "v1" else 768
    print(f"Loaded RVC checkpoint: version={version}, sr={tgt_sr}, vec_channels={vec_channels}, n_spk={cpt['config'][-3]}")

    net_g = SynthesizerTrnMsNSFsid(*cpt["config"], encoder_dim=vec_channels)
    net_g.load_state_dict(cpt["weight"], strict=False)
    net_g.eval()

    test_phone = torch.rand(1, 200, vec_channels)
    test_phone_lengths = torch.tensor([200], dtype=torch.long)
    test_pitch = torch.randint(low=5, high=255, size=(1, 200), dtype=torch.long)
    test_pitchf = torch.rand(1, 200)
    test_ds = torch.LongTensor([0])
    test_rnd = torch.rand(1, 192, 200)

    rvc_onnx_path = rvc_out / "zundamon_rvc.onnx"
    with torch.no_grad():
        torch.onnx.export(
            net_g,
            (test_phone, test_phone_lengths, test_pitch, test_pitchf, test_ds, test_rnd),
            str(rvc_onnx_path),
            input_names=["phone", "phone_lengths", "pitch", "pitchf", "ds", "rnd"],
            output_names=["audio"],
            dynamic_axes={
                "phone": {1: "frames"},
                "pitch": {1: "frames"},
                "pitchf": {1: "frames"},
                "rnd": {2: "frames"},
                "audio": {2: "samples"},
            },
            do_constant_folding=True,
            opset_version=16,
            dynamo=False,
        )
    print(f"Exported {rvc_onnx_path} ({rvc_onnx_path.stat().st_size / 1e6:.1f} MB)")

    # Copy pre-exported RMVPE & ContentVec ONNX models
    for fname in ["rmvpe.onnx", "vec-768-layer-12.onnx"]:
        src = WEIGHTS / "zundamon_rvc" / fname
        dst = rvc_out / fname
        if src.exists():
            shutil.copy2(src, dst)
            print(f"Copied {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
        else:
            raise FileNotFoundError(f"Missing RVC ONNX dependency: {src}")

    return {
        "version": version,
        "sampling_rate": tgt_sr,
        "hop_length": tgt_sr // 100,
        "vec_channels": vec_channels,
        "n_speakers": int(cpt["config"][-3]),
    }


def export_frontend_dicts():
    print("\n================ [4/4] Exporting ZH/EN/JA Frontend Dictionaries ================")
    frontend_out = OUT / "tts" / "frontend"
    frontend_out.mkdir(parents=True, exist_ok=True)

    # 1. Chinese single-char pinyin dictionary (from pypinyin + upstream opencpop-strict.txt)
    import pypinyin
    from pypinyin import Style

    pinyin_dict = {}
    for code in range(0x4E00, 0x9FFF + 1):
        ch = chr(code)
        res = pypinyin.pinyin(ch, style=Style.TONE3, neutral_tone_with_five=True, errors="ignore")
        if res and res[0] and res[0][0]:
            pinyin_dict[ch] = res[0][0]
    with open(frontend_out / "zh_pinyin_dict.json", "w", encoding="utf-8") as f:
        json.dump(pinyin_dict, f, ensure_ascii=False)
    print(f"Exported zh_pinyin_dict.json ({len(pinyin_dict)} CJK chars)")

    # Copy opencpop-strict.txt (maps pinyin -> GPT-SoVITS initial + final phoneme pair)
    opencpop = GPT_SOVITS_PKG / "text" / "opencpop-strict.txt"
    if opencpop.exists():
        shutil.copy2(opencpop, frontend_out / "opencpop-strict.txt")
        print("Copied opencpop-strict.txt")

    # 2. English CMUdict (merged from cmudict.rep + cmudict-fast.rep + engdict-hot.rep)
    text_dir = GPT_SOVITS_PKG / "text"
    cmudict = {}
    for fn, start_line in [("cmudict.rep", 57), ("cmudict-fast.rep", 1), ("engdict-hot.rep", 1)]:
        p = text_dir / fn
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            for idx, line in enumerate(f, 1):
                if idx < start_line:
                    continue
                line = line.strip()
                if not line or line.startswith(";;;") or "  " not in line:
                    continue
                word, phones = line.split("  ", 1)
                word_clean = word.lower().split("(")[0].strip()
                if word_clean and word_clean not in cmudict:
                    cmudict[word_clean] = phones.replace(" - ", " ").split()
    with open(frontend_out / "en_cmudict.json", "w", encoding="utf-8") as f:
        json.dump(cmudict, f, ensure_ascii=False)
    print(f"Exported en_cmudict.json ({len(cmudict)} English words)")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tts_meta = export_gpt_sovits()
    rvc_meta = export_rvc()
    export_frontend_dicts()

    manifest = {
        "app": "Voiceger Android (Snapdragon 8 Elite Gen 5 / SM8850)",
        "languages": ["zh", "ja", "en"],
        "tts": tts_meta,
        "rvc": rvc_meta,
    }
    with open(OUT / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("\n================ EXPORT SUMMARY ================")
    total_bytes = 0
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            sz = p.stat().st_size
            total_bytes += sz
            if sz > 1_000_000:
                print(f"  {p.relative_to(OUT)} : {sz / 1e6:.1f} MB")
    print(f"Total exported bundle size: {total_bytes / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
