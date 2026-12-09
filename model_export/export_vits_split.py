"""
Split GPT-SoVITS v2 SynthesizerTrn (vits.onnx) into:
1. vits_pre.onnx (CPU, dynamic lengths): ref_enc + quantizer + enc_p + flow + dec.cond -> z [1,192,T_z], g_cond [1,512,1]
2. vits_dec_subpix_T48.onnx (static NPU/NNAPI/XNNPACK): pure-Conv Sub-Pixel 32kHz HiFi-GAN vocoder
   (T=48 * 640 = 30,720 < 32,768 HTP signed-16-bit & VTCM SRAM limit, zero ConvTranspose ops).
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(r"D:\antigravity\scratch\voiceger-android")
UPSTREAM = ROOT / "upstream" / "voiceger_v2"
SOVITS_DIR = UPSTREAM / "GPT-SoVITS"
GPT_SOVITS_PKG = SOVITS_DIR / "GPT_SoVITS"
sys.path.insert(0, str(SOVITS_DIR))
sys.path.insert(0, str(GPT_SOVITS_PKG))

WEIGHTS = ROOT / "weights"
OUT = ROOT / "exported_models" / "tts"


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


from module.models_onnx import SynthesizerTrn  # noqa: E402
from module import modules as sovits_modules   # noqa: E402

vits_path = WEIGHTS / "zundamon_tts" / "SoVITS_weights_v2" / "zudamon_style_1_e8_s96.pth"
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
try:
    vq_model.dec.remove_weight_norm()
except Exception as e:
    print("dec.remove_weight_norm note:", e)
for m in vq_model.modules():
    try:
        torch.nn.utils.remove_weight_norm(m)
    except Exception:
        pass

UPP = int(math.prod(hps.model.upsample_rates))
print(f"SoVITS v2 loaded: sr={hps.data.sampling_rate}, hop={hps.data.hop_length}, "
      f"upsample_rates={list(hps.model.upsample_rates)}, kernels={list(hps.model.upsample_kernel_sizes)}, UPP={UPP}")


class GeneralSubPixelUpsample1d(nn.Module):
    """
    Exact Conv1d equivalent of ANY ConvTranspose1d(C_in, C_out, K, stride=S, padding=P)
    with dilation=1, groups=1. Supports arbitrary K >= S (not just K == 2*S).
    """
    def __init__(self, deconv: nn.ConvTranspose1d):
        super().__init__()
        c_in, c_out, k = deconv.weight.shape
        s = deconv.stride[0]
        p = deconv.padding[0]
        assert deconv.dilation[0] == 1 and deconv.groups == 1
        m = (k + s - 1) // s  # ceil(K / S)
        self.c_out = c_out
        self.s = s
        self.p = p
        self.m = m
        self.conv = nn.Conv1d(
            c_in, c_out * s, kernel_size=m, stride=1, padding=m - 1, bias=deconv.bias is not None
        )
        with torch.no_grad():
            w_pad = torch.zeros(c_out, c_in, m * s, dtype=deconv.weight.dtype)
            w_pad[:, :, :k] = deconv.weight.permute(1, 0, 2)  # [c_out, c_in, k]
            w_conv = torch.zeros(c_out, s, c_in, m, dtype=deconv.weight.dtype)
            # Output at block n in [0..T+m-2], phase r in [0..s-1]:
            #   y[n*s + r] = sum_{j=0..m-1} x[n - j] * w_pad[:, :, r + j*s]
            # In Conv1d with padding=m-1, output index n reads input window x[n - (m - 1) + t] for t in [0..m-1],
            # so t = m - 1 - j => j = m - 1 - t.
            for j in range(m):
                t_idx = m - 1 - j
                w_conv[:, :, :, t_idx] = w_pad[:, :, j * s : (j + 1) * s].permute(0, 2, 1)
            self.conv.weight.copy_(w_conv.reshape(c_out * s, c_in, m))
            if deconv.bias is not None:
                b = deconv.bias.view(c_out, 1).expand(c_out, s).reshape(c_out * s)
                self.conv.bias.copy_(b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t_in = x.shape[-1]
        t_conv = t_in + self.m - 1
        y = self.conv(x)  # [1, c_out * s, t_conv]
        y = y.view(1, self.c_out, self.s, t_conv).transpose(2, 3).reshape(1, self.c_out, t_conv * self.s)
        return y[:, :, self.p : self.p + t_in * self.s]


class VitsFullRef(nn.Module):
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
        z = self.vq.flow(z_p, y_mask, g=ge, reverse=True)
        o = self.vq.dec((z * y_mask)[:, :, :], g=ge)
        return o[0, 0]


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
        g_cond = self.vq.dec.cond(ge)  # [1, 512, 1]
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


full_ref = VitsFullRef(vq_model).eval()
vits_pre = VitsPre(vq_model).eval()
vits_dec = VitsDecSubPix(vq_model).eval()

# 1. Verify exact bit-level equivalence of VitsPre + VitsDecSubPix vs VitsFullRef at T_z=48
torch.manual_seed(7)
dummy_text = torch.randint(1, 100, (1, 20), dtype=torch.long)
dummy_sem24 = torch.randint(0, 1024, (1, 1, 24), dtype=torch.long)  # 24 * 2 = 48 z-frames
dummy_spec = torch.randn(1, 704, 180)
dummy_rnd48 = torch.randn(1, 192, 48)

with torch.no_grad():
    y_ref48 = full_ref(dummy_text, dummy_sem24, dummy_spec, dummy_rnd48)
    z48, gc48 = vits_pre(dummy_text, dummy_sem24, dummy_spec, dummy_rnd48)
    y_sub48 = vits_dec(z48, gc48)[0, 0]
max_diff_48 = (y_ref48 - y_sub48).abs().max().item()
print(f"Exact T=48 SubPixel vs Full VITS max abs diff: {max_diff_48:.2e} (out len={y_sub48.numel()})")
assert max_diff_48 < 1e-4

# 2. Verify sliding T=48 (core=32, pad=8) across a long sentence (sem=120 -> T_z=240 frames = 4.8s = 153,600 samples)
dummy_sem120 = torch.randint(0, 1024, (1, 1, 120), dtype=torch.long)
dummy_rnd240 = torch.randn(1, 192, 240)
with torch.no_grad():
    y_ref_long = full_ref(dummy_text, dummy_sem120, dummy_spec, dummy_rnd240)
    z_long, gc_long = vits_pre(dummy_text, dummy_sem120, dummy_spec, dummy_rnd240)
    WIN_T = 48
    PAD = 8
    CORE = WIN_T - 2 * PAD  # 32
    total_z = z_long.shape[-1]
    # Zero-pad z_long by PAD on left and enough on right so every window has PAD context frames
    z_padded = F.pad(z_long, (PAD, PAD + CORE))
    pieces = []
    pos = 0
    while pos < total_z:
        valid = min(CORE, total_z - pos)
        z_win = z_padded[:, :, pos : pos + WIN_T]
        y_win = vits_dec(z_win, gc_long)[0, 0]
        pieces.append(y_win[PAD * UPP : (PAD + valid) * UPP])
        pos += valid
    y_slide = torch.cat(pieces, dim=0)
    snr_db = 10 * torch.log10(y_ref_long.pow(2).sum() / ((y_ref_long - y_slide).pow(2).sum() + 1e-12)).item()
    diff_all = (y_ref_long - y_slide).abs()
    print(f"Sliding T=48 (core=32, pad=8) vs full T=240: SNR={snr_db:.2f} dB, max_diff={diff_all.max().item():.2e}, mean_diff={diff_all.mean().item():.2e}")

# 3. Export vits_pre.onnx and vits_dec_subpix_T48.onnx
pre_path = OUT / "vits_pre.onnx"
dec_path = OUT / "vits_dec_subpix_T48.onnx"

with torch.no_grad():
    torch.onnx.export(
        vits_pre,
        (dummy_text, dummy_sem120, dummy_spec, dummy_rnd240),
        str(pre_path),
        input_names=["text_seq", "pred_semantic", "refer_spec", "rnd"],
        output_names=["z", "g_cond"],
        dynamic_axes={
            "text_seq": {1: "text_len"},
            "pred_semantic": {2: "sem_len"},
            "refer_spec": {2: "spec_len"},
            "rnd": {2: "rnd_len"},
            "z": {2: "z_len"},
        },
        do_constant_folding=True,
        opset_version=17,
        dynamo=False,
    )
    torch.onnx.export(
        vits_dec,
        (z48, gc48),
        str(dec_path),
        input_names=["z", "g_cond"],
        output_names=["audio"],
        do_constant_folding=True,
        opset_version=17,
        dynamo=False,
    )

m_dec = onnx.load(str(dec_path))
ops_dec = sorted({n.op_type for n in m_dec.graph.node})
print(f"Exported {pre_path.name}: {pre_path.stat().st_size / 1e6:.2f} MB")
print(f"Exported {dec_path.name}: {dec_path.stat().st_size / 1e6:.2f} MB | ops={ops_dec}")
print(f"Combined size: {(pre_path.stat().st_size + dec_path.stat().st_size) / 1e6:.2f} MB (old vits.onnx = {(OUT / 'vits.onnx').stat().st_size / 1e6:.2f} MB)")

# 4. Verify ONNX Runtime outputs & PC timing
so = ort.SessionOptions()
so.intra_op_num_threads = 8
s_pre = ort.InferenceSession(str(pre_path), so, providers=["CPUExecutionProvider"])
s_dec = ort.InferenceSession(str(dec_path), so, providers=["CPUExecutionProvider"])

t0 = time.time()
z_ort, gc_ort = s_pre.run(None, {
    "text_seq": dummy_text.numpy(),
    "pred_semantic": dummy_sem120.numpy(),
    "refer_spec": dummy_spec.numpy(),
    "rnd": dummy_rnd240.numpy(),
})
pre_ms = (time.time() - t0) * 1000

s_dec.run(None, {"z": z48.numpy(), "g_cond": gc48.numpy()})
t0 = time.time()
o_ort = s_dec.run(None, {"z": z48.numpy(), "g_cond": gc48.numpy()})[0]
dec_ms = (time.time() - t0) * 1000
print(f"ORT verification: pre(4.8s)={pre_ms:.1f}ms, dec(0.96s)={dec_ms:.1f}ms, dec_ort_vs_torch_maxdiff={np.abs(o_ort[0,0] - y_sub48.numpy()).max():.2e}")
