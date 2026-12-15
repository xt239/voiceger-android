#!/usr/bin/env python3
"""
Export 5 tiny external-data ONNX graph templates for ANY standard GPT-SoVITS v2 voice (.ckpt + .pth):
  1. t2s_encoder_tpl.onnx          -> t2s_enc_weights.bin (FP32, gpt + vits)
  2. t2s_fsdec_tpl.onnx            -> t2s_weights.bin     (QUInt8 MatMul/Gemm + FP32 emb/LN)
  3. t2s_sdec_static_int8_tpl.onnx -> t2s_weights.bin     (MAX_CACHE=512, shares deduplicated weights!)
  4. vits_pre_tpl.onnx             -> vits_pre_weights.bin (FP32, weight_norm fused)
  5. vits_dec_subpix_T48_tpl.onnx  -> vits_dec_weights.bin (FP32, pure Conv1d Sub-Pixel vocoder, 0 ConvTranspose)

Zero-PyTorch Verification:
  Exports seed=12345 templates, then generates a completely independent seed=99999 GPT+SoVITS state_dict,
  packs all 4 .bin weight blobs + t2s_audio_emb.bin + t2s_pos_pe.bin using PURE NUMPY from weight_map.json,
  and asserts < 1e-4 max_abs_diff across ALL 5 ONNX models in ONNX Runtime!
"""
import builtins
import copy
import json
import math
import sys
import typing
from pathlib import Path

builtins.Tuple = typing.Tuple


class _MockModule:
    pass


sys.modules.setdefault("torchmetrics", _MockModule())
sys.modules.setdefault("torchmetrics.classification", _MockModule())
sys.modules["torchmetrics.classification"].MulticlassAccuracy = lambda *a, **k: None

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(r"D:\antigravity\scratch\voiceger-android")
UPSTREAM = ROOT / "upstream" / "voiceger_v2"
SOVITS_DIR = UPSTREAM / "GPT-SoVITS"
GPT_SOVITS_PKG = SOVITS_DIR / "GPT_SoVITS"
sys.path.insert(0, str(SOVITS_DIR))
sys.path.insert(0, str(GPT_SOVITS_PKG))

from AR.models.t2s_model_onnx import Text2SemanticDecoder  # noqa: E402
from module.models_onnx import SynthesizerTrn  # noqa: E402
from module import modules as sovits_modules  # noqa: E402

TPL_OUT = ROOT / "exported_models" / "tts" / "templates" / "v2"
TPL_OUT.mkdir(parents=True, exist_ok=True)
MAX_CACHE = 512


def align16(n: int) -> int:
    return (n + 15) & ~15


# ---------------------------------------------------------------------------
# PyTorch wrappers (matching export_all_onnx.py, export_t2s_static_npu.py, export_vits_split.py)
# ---------------------------------------------------------------------------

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


class StaticT2SStageDecoder(nn.Module):
    def __init__(self, t2s_model, max_cache: int = MAX_CACHE):
        super().__init__()
        self.num_layers = t2s_model.num_layers
        self.num_heads = t2s_model.num_head
        self.embed_dim = t2s_model.model_dim
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.max_cache = max_cache
        self.layers = t2s_model.h.layers
        self.norm = t2s_model.h.norm
        self.ar_predict_layer = t2s_model.ar_predict_layer

    def forward(self, cur_x, k_cache, v_cache, attn_mask):
        x = cur_x
        k_news = []
        v_news = []
        for i in range(self.num_layers):
            layer = self.layers[i]
            sa = layer.self_attn
            qkv = F.linear(x, sa.in_proj_weight, sa.in_proj_bias)
            q, k_new, v_new = torch.split(qkv, self.embed_dim, dim=-1)
            k_news.append(k_new.reshape(1, self.embed_dim))
            v_news.append(v_new.reshape(1, self.embed_dim))
            k_past = k_cache[i : i + 1, :, :]
            v_past = v_cache[i : i + 1, :, :]
            k_all = torch.cat([k_past, k_new], dim=1)
            v_all = torch.cat([v_past, v_new], dim=1)
            qh = q.reshape(1, 1, self.num_heads, self.head_dim).transpose(1, 2)
            kh = k_all.reshape(1, self.max_cache + 1, self.num_heads, self.head_dim).transpose(1, 2)
            vh = v_all.reshape(1, self.max_cache + 1, self.num_heads, self.head_dim).transpose(1, 2)
            scores = torch.matmul(qh, kh.transpose(-1, -2)) * self.scale + attn_mask
            probs = F.softmax(scores, dim=-1)
            attn_out = torch.matmul(probs, vh)
            attn_out = attn_out.transpose(1, 2).reshape(1, 1, self.embed_dim)
            attn_out = F.linear(attn_out, sa.out_proj.weight, sa.out_proj.bias)
            x = F.layer_norm(x + attn_out, (self.embed_dim,), layer.norm1.weight, layer.norm1.bias, layer.norm1.eps)
            ffn = layer.linear2(F.relu(layer.linear1(x)))
            x = F.layer_norm(x + ffn, (self.embed_dim,), layer.norm2.weight, layer.norm2.bias, layer.norm2.eps)
        if self.norm is not None:
            x = F.layer_norm(x, (self.embed_dim,), self.norm.weight, self.norm.bias, self.norm.eps)
        logits = self.ar_predict_layer(x[:, 0, :]).float()
        return logits, torch.cat(k_news, dim=0), torch.cat(v_news, dim=0)


class GeneralSubPixelUpsample1d(nn.Module):
    def __init__(self, deconv: nn.ConvTranspose1d):
        super().__init__()
        c_in, c_out, k = deconv.weight.shape
        s = deconv.stride[0]
        p = deconv.padding[0]
        assert deconv.dilation[0] == 1 and deconv.groups == 1
        m = (k + s - 1) // s
        self.c_out = c_out
        self.s = s
        self.p = p
        self.m = m
        self.conv = nn.Conv1d(c_in, c_out * s, kernel_size=m, stride=1, padding=m - 1, bias=deconv.bias is not None)
        with torch.no_grad():
            w_pad = torch.zeros(c_out, c_in, m * s, dtype=deconv.weight.dtype)
            w_pad[:, :, :k] = deconv.weight.permute(1, 0, 2)
            w_conv = torch.zeros(c_out, s, c_in, m, dtype=deconv.weight.dtype)
            for j in range(m):
                w_conv[:, :, :, m - 1 - j] = w_pad[:, :, j * s : (j + 1) * s].permute(0, 2, 1)
            self.conv.weight.copy_(w_conv.reshape(c_out * s, c_in, m))
            if deconv.bias is not None:
                self.conv.bias.copy_(deconv.bias.view(c_out, 1).expand(c_out, s).reshape(c_out * s))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t_in = x.shape[-1]
        t_conv = t_in + self.m - 1
        y = self.conv(x)
        y = y.view(1, self.c_out, self.s, t_conv).transpose(2, 3).reshape(1, self.c_out, t_conv * self.s)
        return y[:, :, self.p : self.p + t_in * self.s]


class VitsPre(nn.Module):
    def __init__(self, vq):
        super().__init__()
        self.vq = vq

    def forward(self, text_seq, pred_semantic, refer_spec, rnd):
        refer_mask = torch.ones_like(refer_spec[:1, :1, :])
        ge = self.vq.ref_enc(refer_spec * refer_mask, refer_mask)
        quantized = self.vq.quantizer.decode(pred_semantic)
        if self.vq.semantic_frame_rate == "25hz":
            dquantized = torch.cat([quantized, quantized]).permute(1, 2, 0)
            quantized = dquantized.contiguous().view(1, self.vq.ssl_dim, -1)
        x, m_p, logs_p, y_mask = self.vq.enc_p(quantized, text_seq, ge, speed=1)
        z_p = m_p + rnd * torch.exp(logs_p) * 0.5
        z = self.vq.flow(z_p, y_mask, g=ge, reverse=True) * y_mask
        g_cond = self.vq.dec.cond(ge)
        return z, g_cond


class VitsDecSubPix(nn.Module):
    def __init__(self, vq):
        super().__init__()
        d = vq.dec
        self.num_upsamples = d.num_upsamples
        self.num_kernels = d.num_kernels
        self.conv_pre = d.conv_pre
        self.ups = nn.ModuleList([GeneralSubPixelUpsample1d(u) for u in d.ups])
        self.resblocks = d.resblocks
        self.conv_post = d.conv_post

    def forward(self, z, g_cond):
        x = self.conv_pre(z) + g_cond
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, sovits_modules.LRELU_SLOPE)
            x = self.ups[i](x)
            xs = self.resblocks[i * self.num_kernels](x)
            for j in range(1, self.num_kernels):
                xs = xs + self.resblocks[i * self.num_kernels + j](x)
            x = xs * (1.0 / self.num_kernels)
        return torch.tanh(self.conv_post(F.leaky_relu(x)))


# ---------------------------------------------------------------------------
# Model builders & pure-NumPy recipe engine
# ---------------------------------------------------------------------------

def load_s2_hps():
    hps = json.loads((GPT_SOVITS_PKG / "configs" / "s2.json").read_text(encoding="utf-8"))
    hps["model"]["version"] = "v2"
    hps["model"]["semantic_frame_rate"] = "25hz"
    return hps


def build_randomized_models(seed: int):
    torch.manual_seed(seed)
    t2s_cfg = {
        "model": {
            "embedding_dim": 512,
            "hidden_dim": 512,
            "head": 16,
            "n_layer": 24,
            "vocab_size": 1025,
            "phoneme_vocab_size": 732,
            "dropout": 0.0,
            "EOS": 1024,
        }
    }
    t2s = Text2SemanticDecoder(t2s_cfg, norm_first=False, top_k=15)
    hps = load_s2_hps()
    vq = SynthesizerTrn(
        hps["data"]["filter_length"] // 2 + 1,
        hps["train"]["segment_size"] // hps["data"]["hop_length"],
        n_speakers=hps["data"]["n_speakers"],
        **hps["model"],
    )

    with torch.no_grad():
        for m in (t2s, vq):
            for name, p in m.named_parameters():
                if p.dtype.is_floating_point:
                    p.uniform_(-0.25, 0.25)
                    if name.endswith(".weight_g"):
                        p.abs_().add_(0.15)
                    elif name.endswith(".alpha"):
                        p.uniform_(0.5, 1.5)
        # Codebook embed is a buffer, not nn.Parameter; mark inited=1 so forward doesn't overwrite via kmeans
        cb = vq.quantizer.vq.layers[0]._codebook
        cb.embed.uniform_(-0.25, 0.25)
        cb.embed_avg.copy_(cb.embed)
        cb.inited.fill_(1.0)

    t2s.eval()
    t2s.init_onnx()
    vq.eval()

    gpt_sd = {f"gpt:{k}": v.detach().cpu().numpy().astype(np.float32).copy() for k, v in t2s.state_dict().items()}
    vits_sd = {f"vits:{k}": v.detach().cpu().numpy().astype(np.float32).copy() for k, v in vq.state_dict().items()}
    raw_sd = {}
    raw_sd.update(gpt_sd)
    raw_sd.update(vits_sd)

    for fn in (vq.dec.remove_weight_norm,):
        try:
            fn()
        except Exception:
            pass
    for mod in vq.modules():
        try:
            torch.nn.utils.remove_weight_norm(mod)
        except Exception:
            pass

    return t2s, vq, hps, raw_sd


def fuse_weight_norm_np(g: np.ndarray, v: np.ndarray) -> np.ndarray:
    axes = tuple(range(1, v.ndim))
    norm = np.sqrt(np.sum(v * v, axis=axes, keepdims=True) + 1e-12)
    return (g * (v / norm)).astype(np.float32)


def subpix_weight_np(deconv_w: np.ndarray, s: int) -> np.ndarray:
    c_in, c_out, k = deconv_w.shape
    m = (k + s - 1) // s
    w_pad = np.zeros((c_out, c_in, m * s), dtype=np.float32)
    w_pad[:, :, :k] = np.transpose(deconv_w, (1, 0, 2))
    w_conv = np.zeros((c_out, s, c_in, m), dtype=np.float32)
    for j in range(m):
        w_conv[:, :, :, m - 1 - j] = np.transpose(w_pad[:, :, j * s : (j + 1) * s], (0, 2, 1))
    return w_conv.reshape(c_out * s, c_in, m).astype(np.float32)


def quantize_uint8_ort_np(arr: np.ndarray):
    arr32 = np.asarray(arr, dtype=np.float32)
    rmin = float(min(0.0, float(arr32.min())))
    rmax = float(max(0.0, float(arr32.max())))
    dr = np.float64(rmax - rmin)
    scale64 = dr / 255.0
    if scale64 < np.finfo(np.float32).tiny:
        scale32 = np.float32(1.0)
        zp = np.uint8(0)
    else:
        zp = np.uint8(np.round(0.0 - rmin / scale64))
        scale32 = np.float32(scale64)
    q = np.clip(np.round(arr32 / scale32) + np.float32(zp), 0.0, 255.0).astype(np.uint8)
    return q, np.array(scale32, dtype=np.float32), np.array(zp, dtype=np.uint8)


def build_candidate_recipes(raw_sd: dict, upsample_rates: list, upsample_kernels: list):
    recipes = []

    # 1. VITS sub-pixel upsample layers
    for i, (s, k) in enumerate(zip(upsample_rates, upsample_kernels)):
        gk = f"vits:dec.ups.{i}.weight_g"
        vk = f"vits:dec.ups.{i}.weight_v"
        bk = f"vits:dec.ups.{i}.bias"
        deconv_w = fuse_weight_norm_np(raw_sd[gk], raw_sd[vk])
        sp_w = subpix_weight_np(deconv_w, s)
        recipes.append((sp_w, {"op": "subpix_wn", "g_key": gk, "v_key": vk, "s": int(s), "k": int(k)}))
        if bk in raw_sd:
            b_np = raw_sd[bk]
            sp_b = np.repeat(b_np, s).astype(np.float32)
            recipes.append((sp_b, {"op": "subpix_bias", "key": bk, "s": int(s)}))

    # 2. All other weight_norm pairs (*.weight_g + *.weight_v)
    wn_prefixes = sorted(k[:-9] for k in raw_sd.keys() if k.endswith(".weight_g"))
    for pref in wn_prefixes:
        if pref.startswith("vits:dec.ups."):
            continue
        gk = pref + ".weight_g"
        vk = pref + ".weight_v"
        w_np = fuse_weight_norm_np(raw_sd[gk], raw_sd[vk])
        recipes.append((w_np, {"op": "weight_norm", "g_key": gk, "v_key": vk}))
        if w_np.ndim == 2:
            recipes.append((np.ascontiguousarray(w_np.T), {"op": "weight_norm_t", "g_key": gk, "v_key": vk}))

    # 3. Special VQ codebook square-norm & scaled transpose buffers (from EuclideanCodebook.quantize)
    cb_key = "vits:quantizer.vq.layers.0._codebook.embed"
    if cb_key in raw_sd:
        emb = raw_sd[cb_key]  # [1024, 768]
        emb_sq = np.sum(emb * emb, axis=1, keepdims=False).astype(np.float32)  # [1024]
        recipes.append((emb_sq.reshape(1, -1), {"op": "embed_sq_sum", "key": cb_key, "shape": [1, 1024]}))
        recipes.append(((-emb_sq).reshape(1, -1), {"op": "embed_sq_sum_neg", "key": cb_key, "shape": [1, 1024]}))
        emb_t = np.ascontiguousarray(emb.T)
        recipes.append((np.ascontiguousarray(emb_t * 2.0), {"op": "embed_t_mul2", "key": cb_key}))
        recipes.append((np.ascontiguousarray(emb_t * -2.0), {"op": "embed_t_neg2", "key": cb_key}))

    # 4. Direct parameters and common constant-folded permutations
    for k, arr in raw_sd.items():
        if k.endswith(".weight_g") or k.endswith(".weight_v") or k.startswith("vits:dec.ups."):
            continue
        if k.endswith("_inited") or k.endswith(".inited") or k.endswith(".cluster_size") or k.endswith(".embed_avg"):
            continue
        recipes.append((arr, {"op": "direct", "key": k}))
        if arr.ndim == 2:
            recipes.append((np.ascontiguousarray(arr.T), {"op": "transpose_2d", "key": k}))
        if arr.ndim == 1 and arr.size > 1:
            recipes.append((arr.reshape(1, -1, 1), {"op": "direct", "key": k}))
            recipes.append((arr.reshape(-1, 1), {"op": "direct", "key": k}))
            recipes.append((arr.reshape(1, -1), {"op": "direct", "key": k}))

    return recipes


def match_fp32_recipe(flat: np.ndarray, by_size: dict):
    for cand_flat, rec in by_size.get(flat.size, []):
        if np.max(np.abs(flat - cand_flat)) < 1e-4:
            return rec
    return None


def recipe_canonical_id(rec: dict) -> str:
    return json.dumps(rec, sort_keys=True, ensure_ascii=False)


class SharedBinPool:
    def __init__(self, bin_name: str):
        self.bin_name = bin_name
        self.offset = 0
        self.entries = {}  # canonical_id -> entry dict

    def alloc(self, rec: dict, name_hint: str, nbytes: int, dtype: str, numel: int, shape: list):
        cid = f"{dtype}:{recipe_canonical_id(rec)}"
        if cid in self.entries:
            return self.entries[cid], True
        off = align16(self.offset)
        entry = dict(rec)
        entry["name"] = name_hint
        entry["dtype"] = dtype
        entry["offset"] = off
        entry["length"] = nbytes
        entry["numel"] = int(numel)
        entry["shape"] = [int(x) for x in shape]
        self.offset = off + nbytes
        self.entries[cid] = entry
        return entry, False

    def entry_list(self) -> list:
        return sorted(self.entries.values(), key=lambda e: e["offset"])


def externalize_fp32_model(onnx_path: Path, tpl_path: Path, pool: SharedBinPool, recipes: list):
    by_size = {}
    for arr, rec in recipes:
        by_size.setdefault(arr.size, []).append((arr.ravel(), rec))

    m = onnx.load(str(onnx_path))
    matched = 0
    unmatched_large = []
    for init in m.graph.initializer:
        if init.data_type != TensorProto.FLOAT:
            continue
        arr = numpy_helper.to_array(init).astype(np.float32)
        flat = arr.ravel()
        hit = match_fp32_recipe(flat, by_size)
        if hit is not None:
            nbytes = int(flat.size * 4)
            entry, _ = pool.alloc(hit, init.name, nbytes, "float32", flat.size, list(arr.shape))
            init.ClearField("raw_data")
            init.ClearField("float_data")
            init.data_location = TensorProto.EXTERNAL
            del init.external_data[:]
            for ek, ev in [("location", pool.bin_name), ("offset", str(entry["offset"])), ("length", str(entry["length"]))]:
                kv = init.external_data.add()
                kv.key = ek
                kv.value = ev
            matched += 1
        elif flat.size >= 8:
            unmatched_large.append((init.name, list(arr.shape), float(flat.min()), float(flat.max())))

    onnx.save(m, str(tpl_path))
    print(f"  {tpl_path.name}: {tpl_path.stat().st_size/1024:.1f} KB | matched={matched} | unmatched_large={unmatched_large}")
    assert not unmatched_large, f"Unmatched large float32 initializers in {tpl_path.name}: {unmatched_large}"


def flip_2d_recipe(rec: dict) -> dict:
    op = rec["op"]
    if op == "direct":
        return {"op": "transpose_2d", "key": rec["key"]}
    if op == "transpose_2d":
        return {"op": "direct", "key": rec["key"]}
    if op == "weight_norm":
        return {"op": "weight_norm_t", "g_key": rec["g_key"], "v_key": rec["v_key"]}
    if op == "weight_norm_t":
        return {"op": "weight_norm", "g_key": rec["g_key"], "v_key": rec["v_key"]}
    raise ValueError(f"Cannot flip 2D recipe op={op}")


def externalize_quantized_t2s_model(fp32_onnx: Path, tpl_path: Path, pool: SharedBinPool, recipes: list):
    by_size = {}
    for arr, rec in recipes:
        by_size.setdefault(arr.size, []).append((arr.ravel(), rec))

    # Step 1: Map every FP32 initializer name in pre-quantized ONNX -> recipe
    m_fp32 = onnx.load(str(fp32_onnx))
    fp32_name_to_rec = {}
    fp32_name_to_arr = {}
    unmatched_fp32 = []
    for init in m_fp32.graph.initializer:
        if init.data_type != TensorProto.FLOAT:
            continue
        arr = numpy_helper.to_array(init).astype(np.float32)
        flat = arr.ravel()
        hit = match_fp32_recipe(flat, by_size)
        if hit is not None:
            fp32_name_to_rec[init.name] = hit
            fp32_name_to_arr[init.name] = arr
        elif flat.size >= 8:
            unmatched_fp32.append((init.name, list(arr.shape)))
    assert not unmatched_fp32, f"Unmatched FP32 initializers before quant in {fp32_onnx.name}: {unmatched_fp32}"

    # Step 2: Quantize MatMul/Gemm dynamically (same settings as mobile inference)
    tmp_q = fp32_onnx.with_name(fp32_onnx.stem + "_qtmp.onnx")
    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(tmp_q),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
        per_channel=False,
        reduce_range=False,
    )

    m_q = onnx.load(str(tmp_q))
    tmp_q.unlink(missing_ok=True)

    # Pre-resolve quantized pairs (handling ORT Gemm transB=1 weight transposition)
    quant_resolved = {}  # base -> (effective_rec, effective_fp32_arr, exp_q, exp_s, exp_z)
    for init in m_q.graph.initializer:
        if init.name.endswith("_quantized") and init.name[:-10] in fp32_name_to_rec:
            base = init.name[:-10]
            arr = numpy_helper.to_array(init)
            assert init.data_type == TensorProto.UINT8
            src_arr = fp32_name_to_arr[base]
            src_rec = fp32_name_to_rec[base]
            exp_q, exp_s, exp_z = quantize_uint8_ort_np(src_arr)
            if arr.shape == exp_q.shape and np.array_equal(arr, exp_q):
                quant_resolved[base] = (src_rec, exp_q, exp_s, exp_z)
            elif src_arr.ndim == 2:
                src_arr_t = np.ascontiguousarray(src_arr.T)
                exp_qt, exp_st, exp_zt = quantize_uint8_ort_np(src_arr_t)
                assert arr.shape == exp_qt.shape and np.array_equal(arr, exp_qt), f"UINT8 parity mismatch (direct & T) on {init.name}"
                quant_resolved[base] = (flip_2d_recipe(src_rec), exp_qt, exp_st, exp_zt)
            else:
                raise AssertionError(f"UINT8 parity mismatch on {init.name}")

    matched_q = 0
    matched_f32 = 0
    unmatched_large = []
    for init in m_q.graph.initializer:
        name = init.name
        rec = None
        dtype_str = None
        nbytes = None
        numel = None
        shape = list(init.dims)

        if name in fp32_name_to_rec and init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init).astype(np.float32)
            rec = fp32_name_to_rec[name]
            dtype_str = "float32"
            numel = int(arr.size)
            nbytes = numel * 4
            matched_f32 += 1
        elif name.endswith("_quantized") and name[:-10] in quant_resolved:
            base = name[:-10]
            eff_rec, _, _, _ = quant_resolved[base]
            arr = numpy_helper.to_array(init)
            rec = {"op": "quant_u8_w", "inner": eff_rec}
            dtype_str = "uint8"
            numel = int(arr.size)
            nbytes = numel
            matched_q += 1
        elif name.endswith("_scale") and name[:-6] in quant_resolved:
            base = name[:-6]
            eff_rec, _, exp_s, _ = quant_resolved[base]
            arr = numpy_helper.to_array(init).astype(np.float32)
            assert abs(float(arr.reshape(-1)[0]) - float(exp_s)) == 0.0, f"Scale parity mismatch on {name}"
            rec = {"op": "quant_u8_scale", "inner": eff_rec}
            dtype_str = "float32"
            numel = 1
            nbytes = 4
        elif name.endswith("_zero_point") and name[:-11] in quant_resolved:
            base = name[:-11]
            eff_rec, _, _, exp_z = quant_resolved[base]
            arr = numpy_helper.to_array(init)
            assert int(arr.reshape(-1)[0]) == int(exp_z), f"ZP parity mismatch on {name}"
            rec = {"op": "quant_u8_zp", "inner": eff_rec}
            dtype_str = "uint8"
            numel = 1
            nbytes = 1
        else:
            if init.data_type in (TensorProto.FLOAT, TensorProto.UINT8, TensorProto.INT8):
                arr = numpy_helper.to_array(init)
                if arr.size >= 8:
                    unmatched_large.append((name, int(init.data_type), list(arr.shape)))
            continue

        entry, _ = pool.alloc(rec, name, nbytes, dtype_str, numel, shape)
        init.ClearField("raw_data")
        init.ClearField("float_data")
        init.ClearField("int32_data")
        init.data_location = TensorProto.EXTERNAL
        del init.external_data[:]
        for ek, ev in [("location", pool.bin_name), ("offset", str(entry["offset"])), ("length", str(entry["length"]))]:
            kv = init.external_data.add()
            kv.key = ek
            kv.value = ev

    onnx.save(m_q, str(tpl_path))
    print(f"  {tpl_path.name}: {tpl_path.stat().st_size/1024:.1f} KB | f32={matched_f32}, quant={matched_q} | unmatched_large={unmatched_large}")
    assert not unmatched_large, f"Unmatched large initializers in {tpl_path.name}: {unmatched_large}"


# ---------------------------------------------------------------------------
# Pure NumPy packer (exact mirror of Android GptSovitsToOnnxConverter.kt!)
# ---------------------------------------------------------------------------

def eval_fp32_recipe_np(rec: dict, raw_sd: dict) -> np.ndarray:
    op = rec["op"]
    if op == "direct":
        arr = raw_sd[rec["key"]].astype(np.float32, copy=False)
        return np.ascontiguousarray(arr.reshape(rec["shape"])) if "shape" in rec else np.ascontiguousarray(arr)
    if op == "transpose_2d":
        return np.ascontiguousarray(raw_sd[rec["key"]].astype(np.float32, copy=False).T)
    if op == "weight_norm":
        return fuse_weight_norm_np(raw_sd[rec["g_key"]], raw_sd[rec["v_key"]])
    if op == "weight_norm_t":
        return np.ascontiguousarray(fuse_weight_norm_np(raw_sd[rec["g_key"]], raw_sd[rec["v_key"]]).T)
    if op == "subpix_wn":
        dw = fuse_weight_norm_np(raw_sd[rec["g_key"]], raw_sd[rec["v_key"]])
        return subpix_weight_np(dw, rec["s"])
    if op == "subpix_bias":
        return np.repeat(raw_sd[rec["key"]].astype(np.float32, copy=False), rec["s"]).astype(np.float32)
    if op == "embed_sq_sum":
        emb = raw_sd[rec["key"]].astype(np.float32, copy=False)
        return np.sum(emb * emb, axis=1, keepdims=False).astype(np.float32).reshape(1, -1)
    if op == "embed_sq_sum_neg":
        emb = raw_sd[rec["key"]].astype(np.float32, copy=False)
        return (-np.sum(emb * emb, axis=1, keepdims=False)).astype(np.float32).reshape(1, -1)
    if op == "embed_t_mul2":
        return np.ascontiguousarray(raw_sd[rec["key"]].astype(np.float32, copy=False).T * 2.0)
    if op == "embed_t_neg2":
        return np.ascontiguousarray(raw_sd[rec["key"]].astype(np.float32, copy=False).T * -2.0)
    raise ValueError(f"Unknown fp32 op: {op}")


def pack_bin_pure_numpy(entries: list, total_bytes: int, raw_sd: dict, out_bin: Path):
    total_aligned = align16(total_bytes)
    buf = bytearray(total_aligned)
    q_cache = {}
    for e in entries:
        op = e["op"]
        if op in ("quant_u8_w", "quant_u8_scale", "quant_u8_zp"):
            inner_cid = recipe_canonical_id(e["inner"])
            if inner_cid not in q_cache:
                fp_arr = eval_fp32_recipe_np(e["inner"], raw_sd)
                q_cache[inner_cid] = quantize_uint8_ort_np(fp_arr)
            q, s, z = q_cache[inner_cid]
            arr = q if op == "quant_u8_w" else (s if op == "quant_u8_scale" else z)
        else:
            arr = eval_fp32_recipe_np(e, raw_sd)
        raw = np.ascontiguousarray(arr).tobytes()
        assert len(raw) == e["length"], f"{e['name']}: got {len(raw)} vs {e['length']}"
        off = e["offset"]
        buf[off : off + len(raw)] = raw
    out_bin.write_bytes(buf)


def build_pos_pe_numpy(alpha_val: float, max_pos: int = 1024, dim: int = 512) -> np.ndarray:
    div_term = np.exp(np.arange(0, dim, 2, dtype=np.float64) * -(math.log(10000.0) / dim))
    positions = np.arange(1, max_pos + 1, dtype=np.float64)[:, None]  # [1024, 1]
    angles = positions * div_term[None, :]  # [1024, 256]
    pe = np.empty((max_pos, dim), dtype=np.float32)
    pe[:, 0::2] = (alpha_val * np.sin(angles)).astype(np.float32)
    pe[:, 1::2] = (alpha_val * np.cos(angles)).astype(np.float32)
    return pe


def export_raw_onnx_suite(t2s, vq, out_dir: Path):
    ref_seq = torch.randint(1, 200, (1, 18), dtype=torch.long)
    text_seq = torch.randint(1, 200, (1, 14), dtype=torch.long)
    ref_bert = torch.randn(18, 1024)
    text_bert = torch.randn(14, 1024)
    ssl_content = torch.randn(1, 768, 80)

    enc_wrap = T2SEncoderWrapper(t2s, vq).eval()
    fs_wrap = T2SFirstStageDecoderLogits(t2s).eval()
    sd_wrap = StaticT2SStageDecoder(t2s, max_cache=MAX_CACHE).eval()
    vpre_wrap = VitsPre(vq).eval()
    vdec_wrap = VitsDecSubPix(vq).eval()

    paths = {}
    with torch.no_grad():
        p_enc = out_dir / "_tmp_t2s_encoder.onnx"
        torch.onnx.export(
            enc_wrap, (ref_seq, text_seq, ref_bert, text_bert, ssl_content), str(p_enc),
            input_names=["ref_seq", "text_seq", "ref_bert", "text_bert", "ssl_content"],
            output_names=["x", "prompts"],
            dynamic_axes={
                "ref_seq": {1: "ref_len"}, "text_seq": {1: "text_len"},
                "ref_bert": {0: "ref_len"}, "text_bert": {0: "text_len"},
                "ssl_content": {2: "ssl_len"}, "x": {1: "x_len"}, "prompts": {1: "prompt_len"},
            },
            opset_version=16, do_constant_folding=True, dynamo=False,
        )
        paths["t2s_encoder"] = p_enc

        x, prompts = enc_wrap(ref_seq, text_seq, ref_bert, text_bert, ssl_content)
        p_fs = out_dir / "_tmp_t2s_fsdec.onnx"
        torch.onnx.export(
            fs_wrap, (x, prompts), str(p_fs),
            input_names=["x", "prompts"],
            output_names=["logits", "k", "v", "y_emb", "x_example"],
            dynamic_axes={
                "x": {1: "x_len"}, "prompts": {1: "prompt_len"},
                "k": {1: "kv_len"}, "v": {1: "kv_len"}, "y_emb": {1: "prompt_len"}, "x_example": {1: "x_len"},
            },
            opset_version=16, do_constant_folding=True, dynamo=False,
        )
        paths["t2s_fsdec"] = p_fs

        p_sd = out_dir / "_tmp_t2s_sdec.onnx"
        cur_x = torch.randn(1, 1, 512)
        kc = torch.zeros(24, MAX_CACHE, 512)
        vc = torch.zeros(24, MAX_CACHE, 512)
        mask = torch.zeros(1, 1, 1, MAX_CACHE + 1)
        torch.onnx.export(
            sd_wrap, (cur_x, kc, vc, mask), str(p_sd),
            input_names=["cur_x", "k_cache", "v_cache", "attn_mask"],
            output_names=["logits", "k_new", "v_new"],
            opset_version=16, do_constant_folding=True, dynamo=False,
        )
        paths["t2s_sdec"] = p_sd

        p_vp = out_dir / "_tmp_vits_pre.onnx"
        sem = torch.randint(0, 1024, (1, 1, 24), dtype=torch.long)
        rspec = torch.randn(1, 704, 150)
        rnd48 = torch.randn(1, 192, 48)
        torch.onnx.export(
            vpre_wrap, (text_seq, sem, rspec, rnd48), str(p_vp),
            input_names=["text_seq", "pred_semantic", "refer_spec", "rnd"],
            output_names=["z", "g_cond"],
            dynamic_axes={"text_seq": {1: "text_len"}, "pred_semantic": {2: "sem_len"}, "refer_spec": {2: "spec_len"}, "rnd": {2: "rnd_len"}, "z": {2: "z_len"}},
            opset_version=17, do_constant_folding=True, dynamo=False,
        )
        paths["vits_pre"] = p_vp

        z48 = torch.randn(1, 192, 48)
        gc = torch.randn(1, 512, 1)
        p_vd = out_dir / "_tmp_vits_dec.onnx"
        torch.onnx.export(
            vdec_wrap, (z48, gc), str(p_vd),
            input_names=["z", "g_cond"], output_names=["audio"],
            opset_version=17, do_constant_folding=True, dynamo=False,
        )
        paths["vits_dec"] = p_vd

    return paths


def main():
    print("=== Step 1: Exporting GPT-SoVITS v2 external-data templates (seed=12345) ===")
    t2s, vq, hps, raw_sd = build_randomized_models(seed=12345)
    recipes = build_candidate_recipes(raw_sd, hps["model"]["upsample_rates"], hps["model"]["upsample_kernel_sizes"])

    # Verify pos_pe helper parity against PyTorch SinePositionalEmbedding
    rng_y = torch.randint(0, 1025, (1, 7), dtype=torch.long)
    with torch.no_grad():
        emb_ref = t2s.ar_audio_embedding(rng_y)
        pos_ref = t2s.ar_audio_position(emb_ref)[0, -1].numpy()
    emb_tbl = raw_sd["gpt:ar_audio_embedding.word_embeddings.weight"]
    alpha_val = float(raw_sd["gpt:ar_audio_position.alpha"].reshape(-1)[0])
    pe_tbl = build_pos_pe_numpy(alpha_val)
    pos_np = emb_tbl[int(rng_y[0, -1])] + pe_tbl[7 - 1]
    pe_diff = float(np.max(np.abs(pos_ref - pos_np)))
    print(f"pos_pe parity check (alpha={alpha_val:.4f}): max_abs_diff={pe_diff:.2e}")
    assert pe_diff < 1e-6

    raw_paths = export_raw_onnx_suite(t2s, vq, TPL_OUT)

    # Check zero ConvTranspose in vits_dec_subpix_T48
    m_dec_check = onnx.load(str(raw_paths["vits_dec"]))
    dec_ops = sorted({n.op_type for n in m_dec_check.graph.node})
    print(f"vits_dec_subpix ops: {dec_ops}")
    assert "ConvTranspose" not in dec_ops, "ConvTranspose found in vits_dec_subpix!"

    enc_pool = SharedBinPool("t2s_enc_weights.bin")
    t2s_pool = SharedBinPool("t2s_weights.bin")
    vpre_pool = SharedBinPool("vits_pre_weights.bin")
    vdec_pool = SharedBinPool("vits_dec_weights.bin")

    externalize_fp32_model(raw_paths["t2s_encoder"], TPL_OUT / "t2s_encoder_tpl.onnx", enc_pool, recipes)
    externalize_quantized_t2s_model(raw_paths["t2s_fsdec"], TPL_OUT / "t2s_fsdec_tpl.onnx", t2s_pool, recipes)
    externalize_quantized_t2s_model(raw_paths["t2s_sdec"], TPL_OUT / "t2s_sdec_static_int8_tpl.onnx", t2s_pool, recipes)
    externalize_fp32_model(raw_paths["vits_pre"], TPL_OUT / "vits_pre_tpl.onnx", vpre_pool, recipes)
    externalize_fp32_model(raw_paths["vits_dec"], TPL_OUT / "vits_dec_subpix_T48_tpl.onnx", vdec_pool, recipes)

    for p in raw_paths.values():
        p.unlink(missing_ok=True)

    meta = {
        "version": "v2",
        "sampling_rate": int(hps["data"]["sampling_rate"]),
        "static_kv_max_cache": MAX_CACHE,
        "vits_win_frames": 48,
        "bins": {
            "t2s_enc_weights.bin": {"total_bytes": align16(enc_pool.offset), "entries": enc_pool.entry_list()},
            "t2s_weights.bin": {"total_bytes": align16(t2s_pool.offset), "entries": t2s_pool.entry_list()},
            "vits_pre_weights.bin": {"total_bytes": align16(vpre_pool.offset), "entries": vpre_pool.entry_list()},
            "vits_dec_weights.bin": {"total_bytes": align16(vdec_pool.offset), "entries": vdec_pool.entry_list()},
        },
        "aux_tables": {
            "t2s_audio_emb.bin": {"key": "gpt:ar_audio_embedding.word_embeddings.weight", "shape": [1025, 512]},
            "t2s_pos_pe.bin": {"alpha_key": "gpt:ar_audio_position.alpha", "max_pos": 1024, "dim": 512},
        },
    }
    wmap_path = TPL_OUT / "weight_map.json"
    wmap_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")

    tpl_total_bytes = sum(p.stat().st_size for p in TPL_OUT.iterdir() if p.is_file())
    print(f"\nTemplates + weight_map.json total: {tpl_total_bytes / 1e6:.2f} MB")
    for bname, binfo in meta["bins"].items():
        print(f"  {bname}: {binfo['total_bytes'] / 1e6:.2f} MB ({len(binfo['entries'])} entries)")
    assert tpl_total_bytes < 3_000_000, f"Template dir too big: {tpl_total_bytes}"

    # -----------------------------------------------------------------------
    # Step 2: Zero-PyTorch end-to-end verification with completely distinct seed=99999
    # -----------------------------------------------------------------------
    print("\n=== Step 2: Zero-PyTorch verification with independent seed=99999 ===")
    verify_dir = TPL_OUT / "_verify_99999"
    verify_dir.mkdir(exist_ok=True)
    t2s_v, vq_v, _, raw_sd_v = build_randomized_models(seed=99999)

    for bname, binfo in meta["bins"].items():
        pack_bin_pure_numpy(binfo["entries"], binfo["total_bytes"], raw_sd_v, verify_dir / bname)

    for tpl_name in (
        "t2s_encoder_tpl.onnx",
        "t2s_fsdec_tpl.onnx",
        "t2s_sdec_static_int8_tpl.onnx",
        "vits_pre_tpl.onnx",
        "vits_dec_subpix_T48_tpl.onnx",
    ):
        (verify_dir / tpl_name).write_bytes((TPL_OUT / tpl_name).read_bytes())

    ref_paths = export_raw_onnx_suite(t2s_v, vq_v, verify_dir)
    # Quantize reference t2s_fsdec & t2s_sdec with exact same quantize_dynamic options
    ref_fs_q = verify_dir / "_ref_t2s_fsdec_q.onnx"
    ref_sd_q = verify_dir / "_ref_t2s_sdec_q.onnx"
    quantize_dynamic(str(ref_paths["t2s_fsdec"]), str(ref_fs_q), weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul", "Gemm"], per_channel=False, reduce_range=False)
    quantize_dynamic(str(ref_paths["t2s_sdec"]), str(ref_sd_q), weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul", "Gemm"], per_channel=False, reduce_range=False)

    np_rng = np.random.default_rng(777)
    in_enc = {
        "ref_seq": np_rng.integers(1, 200, (1, 15), dtype=np.int64),
        "text_seq": np_rng.integers(1, 200, (1, 12), dtype=np.int64),
        "ref_bert": np_rng.standard_normal((15, 1024), dtype=np.float32),
        "text_bert": np_rng.standard_normal((12, 1024), dtype=np.float32),
        "ssl_content": np_rng.standard_normal((1, 768, 60), dtype=np.float32),
    }

    def check_pair(label: str, ref_p: Path, tpl_p: Path, feeds: dict):
        s_ref = ort.InferenceSession(str(ref_p), providers=["CPUExecutionProvider"])
        s_tpl = ort.InferenceSession(str(tpl_p), providers=["CPUExecutionProvider"])
        out_r = s_ref.run(None, feeds)
        out_t = s_tpl.run(None, feeds)
        diffs = [float(np.max(np.abs(a.astype(np.float32) - b.astype(np.float32)))) for a, b in zip(out_r, out_t)]
        mx = max(diffs)
        print(f"  [Verify] {label}: max_abs_diff = {mx:.3e} (all={diffs})")
        assert mx < 1e-4, f"{label} parity failed: max_abs_diff={mx}"
        return out_r

    enc_out = check_pair("t2s_encoder", ref_paths["t2s_encoder"], verify_dir / "t2s_encoder_tpl.onnx", in_enc)
    in_fs = {"x": enc_out[0], "prompts": enc_out[1]}
    check_pair("t2s_fsdec_int8", ref_fs_q, verify_dir / "t2s_fsdec_tpl.onnx", in_fs)

    in_sd = {
        "cur_x": np_rng.standard_normal((1, 1, 512), dtype=np.float32),
        "k_cache": np_rng.standard_normal((24, MAX_CACHE, 512), dtype=np.float32) * 0.1,
        "v_cache": np_rng.standard_normal((24, MAX_CACHE, 512), dtype=np.float32) * 0.1,
        "attn_mask": np.concatenate([np.zeros((1, 1, 1, 40), np.float32), np.full((1, 1, 1, MAX_CACHE - 40), -10000.0, np.float32), np.zeros((1, 1, 1, 1), np.float32)], axis=-1),
    }
    check_pair("t2s_sdec_static_int8", ref_sd_q, verify_dir / "t2s_sdec_static_int8_tpl.onnx", in_sd)

    in_vp = {
        "text_seq": in_enc["text_seq"],
        "pred_semantic": np_rng.integers(0, 1024, (1, 1, 24), dtype=np.int64),
        "refer_spec": np_rng.standard_normal((1, 704, 140), dtype=np.float32),
        "rnd": np_rng.standard_normal((1, 192, 48), dtype=np.float32),
    }
    vp_out = check_pair("vits_pre", ref_paths["vits_pre"], verify_dir / "vits_pre_tpl.onnx", in_vp)
    check_pair("vits_dec_subpix_T48", ref_paths["vits_dec"], verify_dir / "vits_dec_subpix_T48_tpl.onnx", {"z": vp_out[0], "g_cond": vp_out[1]})

    import shutil
    shutil.rmtree(verify_dir, ignore_errors=True)
    print("\nALL 5 GPT-SoVITS v2 TEMPLATES VERIFIED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
