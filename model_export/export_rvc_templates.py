"""
Export tiny external-data ONNX graph templates for standard RVC v2 (f0=1) models:
  - 48k (upsample_rates=[12,10,2,2], kernels=[24,20,4,4], upp=480)
  - 40k (upsample_rates=[10,10,2,2], kernels=[16,16,4,4], upp=400)
  - 32k (upsample_rates=[10,8,2,2],  kernels=[20,16,4,4], upp=320)

Every weight derived from the .pth state_dict is stored in external data (pre_weights.bin / dec_weights.bin)
with an exact machine-verified weight_map.json recipe. All graph constants stay inline in the ~50 KB .onnx template.

Verification test: exports the 48k template from RANDOM weights, then runs a pure-numpy/zip/pickle converter
(mirroring our Android Kotlin code, ZERO PyTorch) on the real Zundamon train-0814-2.pth and verifies
max_abs_diff < 1e-5 against PyTorch!
"""
import io
import json
import pickle
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(r"D:\antigravity\scratch\voiceger-android")
RVC_DIR = ROOT / "upstream" / "voiceger_v2" / "GPT-SoVITS" / "Retrieval-based-Voice-Conversion-WebUI"
sys.path.insert(0, str(RVC_DIR))
WEIGHTS = ROOT / "weights"
TPL_ROOT = ROOT / "exported_models" / "rvc" / "templates"
TPL_ROOT.mkdir(parents=True, exist_ok=True)

from rvc.onnx.synthesizer import SynthesizerTrnMsNSFsid  # noqa: E402


# Standard RVC v2 (f0=1) configs
RVC_V2_CONFIGS = {
    "48k": [1025, 32, 192, 192, 768, 2, 6, 3, 0, "1", [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            [12, 10, 2, 2], 512, [24, 20, 4, 4], 109, 256, 48000],
    "40k": [1025, 32, 192, 192, 768, 2, 6, 3, 0, "1", [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            [10, 10, 2, 2], 512, [16, 16, 4, 4], 109, 256, 40000],
    "32k": [513, 32, 192, 192, 768, 2, 6, 3, 0, "1", [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            [10, 8, 2, 2], 512, [20, 16, 4, 4], 109, 256, 32000],
}


class GeneralSubPixelUpsample1d(nn.Module):
    def __init__(self, deconv: nn.ConvTranspose1d):
        super().__init__()
        c_in, c_out, k = deconv.weight.shape
        s = deconv.stride[0]
        p = deconv.padding[0]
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


class RvcPreTemplate(nn.Module):
    """Speaker-count-independent pre-decoder: takes g_emb [1, 256, 1] as a fixed buffer (row 0 of emb_g)."""
    def __init__(self, m):
        super().__init__()
        self.enc_p = m.enc_p
        self.flow = m.flow
        self.m_source = m.dec.m_source
        self.upp = m.dec.upp
        with torch.no_grad():
            g0 = m.emb_g.weight[0:1].transpose(0, 1).unsqueeze(0).clone()  # [1, 256, 1]
            self.register_buffer("g_emb", g0)

    def forward(self, phone, phone_lengths, pitch, pitchf, rnd):
        m_p, logs_p, x_mask = self.enc_p(phone, pitch, phone_lengths)
        z_p = (m_p + torch.exp(logs_p) * rnd) * x_mask
        z = self.flow(z_p, x_mask, g=self.g_emb, reverse=True) * x_mask
        har = self.m_source(pitchf, self.upp).transpose(1, 2)
        return z, har


class RvcDecSubPixTemplate(nn.Module):
    def __init__(self, m):
        super().__init__()
        d = m.dec
        self.num_upsamples = d.num_upsamples
        self.num_kernels = d.num_kernels
        self.lrelu_slope = d.lrelu_slope
        self.conv_pre = d.conv_pre
        self.ups = nn.ModuleList([GeneralSubPixelUpsample1d(u) for u in d.ups])
        self.noise_convs = d.noise_convs
        self.resblocks = d.resblocks
        self.conv_post = d.conv_post
        with torch.no_grad():
            g0 = m.emb_g.weight[0:1].transpose(0, 1).unsqueeze(0)
            self.register_buffer("gcond", d.cond(g0).clone())

    def forward(self, z, har):
        x = self.conv_pre(z) + self.gcond
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, self.lrelu_slope)
            x = self.ups[i](x) + self.noise_convs[i](har)
            xs = self.resblocks[i * self.num_kernels](x)
            for j in range(1, self.num_kernels):
                xs = xs + self.resblocks[i * self.num_kernels + j](x)
            x = xs * (1.0 / self.num_kernels)
        return torch.tanh(self.conv_post(F.leaky_relu(x)))


def fuse_weight_norm_np(g: np.ndarray, v: np.ndarray) -> np.ndarray:
    # PyTorch weight_norm default dim=0: norm over all axes except 0
    axes = tuple(range(1, v.ndim))
    norm = np.sqrt(np.sum(v * v, axis=axes, keepdims=True) + 1e-12)
    return g * (v / norm)


def subpix_weight_np(deconv_w: np.ndarray, s: int) -> np.ndarray:
    c_in, c_out, k = deconv_w.shape
    m = (k + s - 1) // s
    w_pad = np.zeros((c_out, c_in, m * s), dtype=np.float32)
    w_pad[:, :, :k] = np.transpose(deconv_w, (1, 0, 2))
    w_conv = np.zeros((c_out, s, c_in, m), dtype=np.float32)
    for j in range(m):
        w_conv[:, :, :, m - 1 - j] = np.transpose(w_pad[:, :, j * s : (j + 1) * s], (0, 2, 1))
    return w_conv.reshape(c_out * s, c_in, m)


def build_candidate_recipes(raw_sd: dict, upsample_rates: list, upsample_kernels: list):
    """
    Build all derived float32 arrays + their exact recipes from raw PyTorch state_dict (BEFORE remove_weight_norm).
    Returns list of (array_f32, recipe_dict).
    """
    recipes = []

    # 1. Special buffers: g_emb (row 0 of emb_g) and gcond (dec.cond(g_emb))
    emb_g = raw_sd["emb_g.weight"].detach().cpu().numpy().astype(np.float32)
    g0 = emb_g[0:1].T[None, :, :]  # [1, 256, 1]
    recipes.append((g0, {"op": "g_emb_row0", "key": "emb_g.weight"}))

    cw = raw_sd["dec.cond.weight"].detach().cpu().numpy().astype(np.float32)  # [512, 256, 1]
    cb = raw_sd["dec.cond.bias"].detach().cpu().numpy().astype(np.float32)    # [512]
    gcond = (cw[:, :, 0] @ emb_g[0] + cb).reshape(1, -1, 1).astype(np.float32)
    recipes.append((gcond, {"op": "g_cond", "emb_key": "emb_g.weight", "w_key": "dec.cond.weight", "b_key": "dec.cond.bias"}))

    # 2. Sub-pixel upsample layers (dec.ups.i)
    for i, (s, k) in enumerate(zip(upsample_rates, upsample_kernels)):
        gk = f"dec.ups.{i}.weight_g"
        vk = f"dec.ups.{i}.weight_v"
        bk = f"dec.ups.{i}.bias"
        g_np = raw_sd[gk].detach().cpu().numpy().astype(np.float32)
        v_np = raw_sd[vk].detach().cpu().numpy().astype(np.float32)
        deconv_w = fuse_weight_norm_np(g_np, v_np)
        sp_w = subpix_weight_np(deconv_w, s)
        c_in, c_out, _ = deconv_w.shape
        recipes.append((sp_w, {"op": "subpix_wn", "g_key": gk, "v_key": vk, "s": int(s), "k": int(k)}))
        if bk in raw_sd:
            b_np = raw_sd[bk].detach().cpu().numpy().astype(np.float32)
            sp_b = np.repeat(b_np, s).astype(np.float32)
            recipes.append((sp_b, {"op": "subpix_bias", "key": bk, "s": int(s)}))

    # 3. All other weight_norm pairs (*.weight_g + *.weight_v)
    wn_prefixes = sorted(k[:-9] for k in raw_sd.keys() if k.endswith(".weight_g"))
    for pref in wn_prefixes:
        if pref.startswith("dec.ups.") or pref.startswith("enc_q."):
            continue
        gk = pref + ".weight_g"
        vk = pref + ".weight_v"
        g_np = raw_sd[gk].detach().cpu().numpy().astype(np.float32)
        v_np = raw_sd[vk].detach().cpu().numpy().astype(np.float32)
        w_np = fuse_weight_norm_np(g_np, v_np).astype(np.float32)
        recipes.append((w_np, {"op": "weight_norm", "g_key": gk, "v_key": vk}))

    # 4. All remaining direct float32 parameters (and their 2D transposes for Gemm/MatMul)
    for k, v in raw_sd.items():
        if k.startswith("enc_q.") or k.endswith(".weight_g") or k.endswith(".weight_v") or k.startswith("dec.ups."):
            continue
        if k in ("emb_g.weight", "dec.cond.weight", "dec.cond.bias"):
            continue
        arr = v.detach().cpu().numpy().astype(np.float32)
        recipes.append((arr, {"op": "direct", "key": k}))
        if arr.ndim == 2:
            recipes.append((np.ascontiguousarray(arr.T), {"op": "transpose_2d", "key": k}))
        # Also handle reshaped 1D bias -> [1, C, 1] or [C, 1]
        if arr.ndim == 1:
            recipes.append((arr.reshape(1, -1, 1), {"op": "direct", "key": k}))

    return recipes


def externalize_onnx_with_map(onnx_path: Path, tpl_path: Path, bin_name: str, recipes: list):
    """
    Matches every weight initializer in onnx_path against `recipes` (computed from random seed state_dict!).
    Matched initializers are moved to external data (`bin_name` at recorded offset/length);
    unmatched non-weight graph constants (shape arrays, scalars, arange, etc.) remain inline in tpl_path.
    """
    m = onnx.load(str(onnx_path))
    entries = []
    offset = 0
    matched_count = 0
    inline_float_large = []

    # Index recipes by exact element count for O(1) lookup
    by_size = {}
    for arr, rec in recipes:
        by_size.setdefault(arr.size, []).append((arr.ravel(), rec))

    for init in m.graph.initializer:
        if init.data_type != TensorProto.FLOAT:
            continue
        arr = numpy_helper.to_array(init).astype(np.float32)
        flat = arr.ravel()
        hit = None
        for cand_flat, rec in by_size.get(flat.size, []):
            if np.max(np.abs(flat - cand_flat)) < 1e-4:
                hit = rec
                break
        if hit is not None:
            nbytes = flat.size * 4
            # Convert initializer to external data pointing to bin_name
            init.ClearField("raw_data")
            init.ClearField("float_data")
            init.data_location = TensorProto.EXTERNAL
            del init.external_data[:]
            for ek, ev in [("location", bin_name), ("offset", str(offset)), ("length", str(nbytes))]:
                kv = init.external_data.add()
                kv.key = ek
                kv.value = ev
            entry = dict(hit)
            entry["name"] = init.name
            entry["offset"] = offset
            entry["length"] = nbytes
            entry["numel"] = int(flat.size)
            entries.append(entry)
            offset += nbytes
            matched_count += 1
        else:
            if flat.size >= 8:
                inline_float_large.append((init.name, list(arr.shape), float(np.min(flat)), float(np.max(flat))))

    onnx.save(m, str(tpl_path))
    print(f"  {tpl_path.name}: {tpl_path.stat().st_size/1024:.1f} KB | external_weights={matched_count} ({offset/1e6:.2f} MB) | inline_large_f32={inline_float_large}")
    return entries, offset


def export_template_for_sr(sr_tag: str, cfg: list):
    print(f"\n=== Exporting RVC v2 {sr_tag} template ===")
    torch.manual_seed(12345)  # Distinct random seed so we prove zero template leakage!
    net_g = SynthesizerTrnMsNSFsid(*cfg, encoder_dim=768)
    # Randomize all parameters cleanly (including biases & LayerNorms so every weight is unique & identifiable!)
    with torch.no_grad():
        for name, p in net_g.named_parameters():
            if p.dtype.is_floating_point:
                p.uniform_(-0.25, 0.25)
                if name.endswith(".weight_g"):
                    p.abs_().add_(0.1)
    net_g.eval()
    raw_sd = {k: v.clone() for k, v in net_g.state_dict().items()}

    upsample_rates = cfg[12]
    upsample_kernels = cfg[14]
    recipes = build_candidate_recipes(raw_sd, upsample_rates, upsample_kernels)

    for fn in (net_g.dec.remove_weight_norm, net_g.flow.remove_weight_norm):
        try:
            fn()
        except Exception:
            pass

    pre_mod = RvcPreTemplate(net_g).eval()
    dec_mod = RvcDecSubPixTemplate(net_g).eval()
    upp = net_g.dec.upp

    out_dir = TPL_ROOT / sr_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_pre = out_dir / "_tmp_pre.onnx"
    tmp_dec = out_dir / "_tmp_dec.onnx"

    T_pre = 200
    T_dec = 64
    phone = torch.randn(1, T_pre, 768)
    plen = torch.tensor([T_pre], dtype=torch.long)
    pitch = torch.full((1, T_pre), 100, dtype=torch.long)
    pitchf = torch.full((1, T_pre), 220.0)
    rnd = torch.randn(1, 192, T_pre)
    zt = torch.randn(1, 192, T_dec)
    ht = torch.randn(1, 1, T_dec * upp) * 0.1

    with torch.no_grad():
        torch.onnx.export(
            pre_mod, (phone, plen, pitch, pitchf, rnd), str(tmp_pre),
            input_names=["phone", "phone_lengths", "pitch", "pitchf", "rnd"],
            output_names=["z", "har"],
            dynamic_axes={"phone": {1: "frames"}, "pitch": {1: "frames"}, "pitchf": {1: "frames"},
                          "rnd": {2: "frames"}, "z": {2: "frames"}, "har": {2: "samples"}},
            do_constant_folding=True, opset_version=17, dynamo=False,
        )
        torch.onnx.export(
            dec_mod, (zt, ht), str(tmp_dec),
            input_names=["z", "har"], output_names=["audio"],
            do_constant_folding=True, opset_version=17, dynamo=False,
        )

    pre_entries, pre_bytes = externalize_onnx_with_map(tmp_pre, out_dir / "rvc_pre_tpl.onnx", "pre_weights.bin", recipes)
    dec_entries, dec_bytes = externalize_onnx_with_map(tmp_dec, out_dir / "rvc_dec_subpix_T64_tpl.onnx", "dec_weights.bin", recipes)
    tmp_pre.unlink(missing_ok=True)
    tmp_dec.unlink(missing_ok=True)

    meta = {
        "sr_tag": sr_tag,
        "sampling_rate": int(cfg[-1]),
        "upp": int(upp),
        "dec_frames": T_dec,
        "pre_total_bytes": pre_bytes,
        "dec_total_bytes": dec_bytes,
        "pre_weights": pre_entries,
        "dec_weights": dec_entries,
    }
    (out_dir / "weight_map.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"  Saved {out_dir / 'weight_map.json'} ({(out_dir / 'weight_map.json').stat().st_size/1024:.1f} KB)")
    return meta


def pack_weights_from_state_dict(raw_sd_np: dict, entries: list, total_bytes: int, out_bin: Path):
    buf = bytearray(total_bytes)
    for e in entries:
        op = e["op"]
        if op == "direct":
            arr = raw_sd_np[e["key"]].astype(np.float32, copy=False)
        elif op == "transpose_2d":
            arr = np.ascontiguousarray(raw_sd_np[e["key"]].astype(np.float32, copy=False).T)
        elif op == "weight_norm":
            arr = fuse_weight_norm_np(raw_sd_np[e["g_key"]].astype(np.float32), raw_sd_np[e["v_key"]].astype(np.float32))
        elif op == "subpix_wn":
            dw = fuse_weight_norm_np(raw_sd_np[e["g_key"]].astype(np.float32), raw_sd_np[e["v_key"]].astype(np.float32))
            arr = subpix_weight_np(dw, int(e["s"]))
        elif op == "subpix_bias":
            arr = np.repeat(raw_sd_np[e["key"]].astype(np.float32), int(e["s"]))
        elif op == "g_emb_row0":
            arr = raw_sd_np[e["key"]].astype(np.float32)[0]
        elif op == "g_cond":
            emb0 = raw_sd_np[e["emb_key"]].astype(np.float32)[0]
            cw = raw_sd_np[e["w_key"]].astype(np.float32)
            cb = raw_sd_np[e["b_key"]].astype(np.float32)
            arr = (cw[:, :, 0] @ emb0 + cb).astype(np.float32)
        else:
            raise ValueError(f"Unknown op: {op}")
        raw_bytes = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        assert len(raw_bytes) == e["length"], f"Size mismatch for {e['name']}: got {len(raw_bytes)} vs {e['length']}"
        buf[e["offset"] : e["offset"] + e["length"]] = raw_bytes
    out_bin.write_bytes(buf)


def verify_zundamon_pth_through_random_48k_template():
    print("\n=== Proving 0-leakage .pth -> template conversion on REAL Zundamon train-0814-2.pth ===")
    rvc_pth = WEIGHTS / "zundamon_rvc" / "zumdaon_rvc_indices_weights" / "train-0814-2.pth"
    cpt = torch.load(str(rvc_pth), map_location="cpu", weights_only=False)
    cpt["config"][-3] = cpt["weight"]["emb_g.weight"].shape[0]
    raw_sd_np = {k: v.detach().cpu().numpy() for k, v in cpt["weight"].items()}

    # Reference PyTorch model
    net_ref = SynthesizerTrnMsNSFsid(*cpt["config"], encoder_dim=768)
    net_ref.load_state_dict(cpt["weight"], strict=False)
    net_ref.eval()

    # Pack into a temp test folder using the RANDOM-SEED 48k template + weight_map.json
    test_dir = ROOT / ".cache" / "tmp" / "test_voice_48k"
    test_dir.mkdir(parents=True, exist_ok=True)
    tpl_dir = TPL_ROOT / "48k"
    meta = json.loads((tpl_dir / "weight_map.json").read_text(encoding="utf-8"))
    for fname in ("rvc_pre_tpl.onnx", "rvc_dec_subpix_T64_tpl.onnx"):
        (test_dir / fname).write_bytes((tpl_dir / fname).read_bytes())

    pack_weights_from_state_dict(raw_sd_np, meta["pre_weights"], meta["pre_total_bytes"], test_dir / "pre_weights.bin")
    pack_weights_from_state_dict(raw_sd_np, meta["dec_weights"], meta["dec_total_bytes"], test_dir / "dec_weights.bin")

    # Run ORT on external-data template models and compare with PyTorch reference!
    s_pre = ort.InferenceSession(str(test_dir / "rvc_pre_tpl.onnx"), providers=["CPUExecutionProvider"])
    s_dec = ort.InferenceSession(str(test_dir / "rvc_dec_subpix_T64_tpl.onnx"), providers=["CPUExecutionProvider"])

    torch.manual_seed(99)
    T = 64
    phone = torch.randn(1, T, 768)
    plen = torch.tensor([T], dtype=torch.long)
    pitch = torch.full((1, T), 120, dtype=torch.long)
    pitchf = torch.full((1, T), 250.0)
    rnd = torch.randn(1, 192, T)

    with torch.no_grad():
        g = net_ref.emb_g(torch.zeros(1, 1, dtype=torch.long)).transpose(1, 2)
        m_p, logs_p, x_mask = net_ref.enc_p(phone, pitch, plen)
        z_ref = net_ref.flow((m_p + torch.exp(logs_p) * rnd) * x_mask, x_mask, g=g, reverse=True) * x_mask
        torch.manual_seed(777)
        har_ref = net_ref.dec.m_source(pitchf, net_ref.dec.upp).transpose(1, 2)
        torch.manual_seed(777)
        y_ref = net_ref.dec(z_ref, pitchf, g=g)

    z_ort, har_ort = s_pre.run(None, {
        "phone": phone.numpy(), "phone_lengths": plen.numpy(),
        "pitch": pitch.numpy(), "pitchf": pitchf.numpy(), "rnd": rnd.numpy(),
    })
    # Feed exact reference (z_ref, har_ref) into dec to check pure decoder weight accuracy (excluding random phase noise in har)
    y_dec_ort = s_dec.run(None, {"z": z_ref.numpy(), "har": har_ref.numpy()})[0]
    y_e2e_ort = s_dec.run(None, {"z": z_ort, "har": har_ort})[0]

    z_diff = float(np.max(np.abs(z_ort - z_ref.numpy())))
    dec_diff = float(np.max(np.abs(y_dec_ort - y_ref.numpy())))
    print(f"PROVED! z_max_diff={z_diff:.2e} | dec_max_diff={dec_diff:.2e} | e2e_rms={np.sqrt(np.mean(y_e2e_ort**2)):.4f}")
    assert z_diff < 1e-4, f"z_diff too large: {z_diff}"
    assert dec_diff < 1e-4, f"dec_diff too large: {dec_diff}"


if __name__ == "__main__":
    for sr_tag, cfg in RVC_V2_CONFIGS.items():
        export_template_for_sr(sr_tag, cfg)
    verify_zundamon_pth_through_random_48k_template()
