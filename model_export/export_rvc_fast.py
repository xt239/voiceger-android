"""
Export NPU-compatible & XNNPACK-accelerated HiFi-GAN decoders for Zundamon RVC v2:
1. Exact Sub-Pixel Convolution rewrite: replaces all 4 ConvTranspose1d(K=2S, stride=S, pad=S//2)
   with dense Conv1d(C_in, C_out*S, kernel_size=2, stride=1, padding=1) + Reshape/Transpose/Slice.
   Zero ConvTranspose ops, 100% mathematically equivalent (< 1e-6 max diff).
2. Exports T=64 (30,720 samples < 32,768 HTP signed-16-bit limit) and T=128 (61,440 < 65,535)
   to test which compiles onto Qualcomm Hexagon HTP v81 NPU and measure speed.
"""
import time
import sys
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(r"D:\antigravity\scratch\voiceger-android")
RVC_DIR = ROOT / "upstream" / "voiceger_v2" / "GPT-SoVITS" / "Retrieval-based-Voice-Conversion-WebUI"
sys.path.insert(0, str(RVC_DIR))
OUT = ROOT / "exported_models" / "rvc"
WEIGHTS = ROOT / "weights"

from rvc.onnx.synthesizer import SynthesizerTrnMsNSFsid

cpt = torch.load(
    str(WEIGHTS / "zundamon_rvc" / "zumdaon_rvc_indices_weights" / "train-0814-2.pth"),
    map_location="cpu",
    weights_only=False,
)
cpt["config"][-3] = cpt["weight"]["emb_g.weight"].shape[0]
net_g = SynthesizerTrnMsNSFsid(*cpt["config"], encoder_dim=768)
net_g.load_state_dict(cpt["weight"], strict=False)
net_g.eval()
for fn in (net_g.dec.remove_weight_norm, net_g.flow.remove_weight_norm):
    try:
        fn()
    except Exception:
        pass

UPP = net_g.dec.upp


class SubPixelUpsample1d(nn.Module):
    """Exact Conv1d equivalent of ConvTranspose1d(C_in, C_out, K=2*S, stride=S, padding=P)."""
    def __init__(self, deconv: nn.ConvTranspose1d):
        super().__init__()
        c_in, c_out, k = deconv.weight.shape
        s = deconv.stride[0]
        p = deconv.padding[0]
        assert k == 2 * s, f"Expected K=2*S, got K={k}, S={s}"
        self.c_out = c_out
        self.s = s
        self.p = p
        self.conv = nn.Conv1d(c_in, c_out * s, kernel_size=2, stride=1, padding=1, bias=deconv.bias is not None)
        with torch.no_grad():
            # deconv.weight: [c_in, c_out, 2*s]
            # At output m*s + r (m in 0..T, r in 0..s-1):
            #   y[:, m*s + r] = sum_cin x[cin, m-1] * W_deconv[cin, cout, r + s] + x[cin, m] * W_deconv[cin, cout, r]
            w = torch.zeros(c_out * s, c_in, 2, dtype=deconv.weight.dtype)
            # Pack channel order as [c_out, s] so reshape [1, c_out, s, T+1] -> transpose(2,3) -> [1, c_out, (T+1)*s]
            w_deconv = deconv.weight.permute(1, 0, 2)  # [c_out, c_in, 2*s]
            w_reshaped = w.view(c_out, s, c_in, 2)
            w_reshaped[:, :, :, 0] = w_deconv[:, :, s:2*s].permute(0, 2, 1)  # tap m-1
            w_reshaped[:, :, :, 1] = w_deconv[:, :, 0:s].permute(0, 2, 1)    # tap m
            self.conv.weight.copy_(w)
            if deconv.bias is not None:
                b = deconv.bias.view(c_out, 1).expand(c_out, s).reshape(c_out * s)
                self.conv.bias.copy_(b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [1, C_in, T]
        t_in = x.shape[-1]
        y = self.conv(x)  # [1, c_out * s, T + 1]
        y = y.view(1, self.c_out, self.s, t_in + 1).transpose(2, 3).reshape(1, self.c_out, (t_in + 1) * self.s)
        return y[:, :, self.p : self.p + t_in * self.s]


class DecOrig(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.d = m.dec
        with torch.no_grad():
            g = m.emb_g(torch.zeros(1, 1, dtype=torch.long)).transpose(1, 2)
            self.register_buffer("gcond", self.d.cond(g))

    def forward(self, z, har):
        d = self.d
        x = d.conv_pre(z) + self.gcond
        for i in range(d.num_upsamples):
            x = F.leaky_relu(x, d.lrelu_slope)
            x = d.ups[i](x) + d.noise_convs[i](har)
            xs = d.resblocks[i * d.num_kernels](x)
            for j in range(1, d.num_kernels):
                xs = xs + d.resblocks[i * d.num_kernels + j](x)
            x = xs * (1.0 / d.num_kernels)
        return torch.tanh(d.conv_post(F.leaky_relu(x)))


class DecSubPix(nn.Module):
    def __init__(self, m):
        super().__init__()
        d = m.dec
        self.num_upsamples = d.num_upsamples
        self.num_kernels = d.num_kernels
        self.lrelu_slope = d.lrelu_slope
        self.conv_pre = d.conv_pre
        self.ups = nn.ModuleList([SubPixelUpsample1d(u) for u in d.ups])
        self.noise_convs = d.noise_convs
        self.resblocks = d.resblocks
        self.conv_post = d.conv_post
        with torch.no_grad():
            g = m.emb_g(torch.zeros(1, 1, dtype=torch.long)).transpose(1, 2)
            self.register_buffer("gcond", d.cond(g))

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


orig = DecOrig(net_g).eval()
subpix = DecSubPix(net_g).eval()

torch.manual_seed(42)
z_test = torch.randn(1, 192, 64)
h_test = torch.randn(1, 1, 64 * UPP) * 0.1
with torch.no_grad():
    y_orig = orig(z_test, h_test)
    y_sub = subpix(z_test, h_test)
print(f"SubPixel vs ConvTranspose max abs diff (T=64): {(y_orig - y_sub).abs().max().item():.2e}")
assert (y_orig - y_sub).abs().max().item() < 1e-4

# Also verify sliding-window receptive field equivalence:
# Compare full T=300 output vs stitched T=64 windows (core=48, pad=8 on each side)!
z_300 = torch.randn(1, 192, 300)
h_300 = torch.randn(1, 1, 300 * UPP) * 0.1
with torch.no_grad():
    y_full = orig(z_300, h_300)
    CORE = 48
    PAD = 8  # 48 + 2*8 = 64
    chunks = []
    pos = 0
    while pos < 300:
        core_len = min(CORE, 300 - pos)
        z_win = torch.zeros(1, 192, 64)
        h_win = torch.zeros(1, 1, 64 * UPP)
        # Fill with boundary clamping / valid slices
        for i in range(64):
            src_f = pos - PAD + i
            if 0 <= src_f < 300:
                z_win[:, :, i] = z_300[:, :, src_f]
                h_win[:, :, i * UPP : (i + 1) * UPP] = h_300[:, :, src_f * UPP : (src_f + 1) * UPP]
        y_win = subpix(z_win, h_win)
        chunks.append(y_win[:, :, PAD * UPP : (PAD + core_len) * UPP])
        pos += core_len
    y_stitched = torch.cat(chunks, dim=-1)
    interior_diff = (y_full[:, :, 8*UPP : -8*UPP] - y_stitched[:, :, 8*UPP : -8*UPP]).abs()
    snr_db = 10 * torch.log10(y_full.pow(2).sum() / ((y_full - y_stitched).pow(2).sum() + 1e-12)).item()
    print(f"Sliding T=64 (core=48, pad=8) vs full T=300: SNR={snr_db:.2f} dB, interior max_diff={interior_diff.max().item():.2e}, mean_diff={interior_diff.mean().item():.2e}")

so = ort.SessionOptions()
so.intra_op_num_threads = 8

for name, mod, ts in [
    ("rvc_dec_T64.onnx", orig, 64),
    ("rvc_dec_subpix_T64.onnx", subpix, 64),
    ("rvc_dec_subpix_T128.onnx", subpix, 128),
    ("rvc_dec_subpix_T300.onnx", subpix, 300),
]:
    p = OUT / name
    zt = torch.randn(1, 192, ts)
    ht = torch.randn(1, 1, ts * UPP) * 0.1
    with torch.no_grad():
        torch.onnx.export(
            mod, (zt, ht), str(p),
            input_names=["z", "har"], output_names=["audio"],
            do_constant_folding=True, opset_version=17, dynamo=False,
        )
    m = onnx.load(str(p))
    ops = sorted({n.op_type for n in m.graph.node})
    s = ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])
    # Warmup + time
    s.run(None, {"z": zt.numpy(), "har": ht.numpy()})
    t0 = time.time()
    for _ in range(3):
        s.run(None, {"z": zt.numpy(), "har": ht.numpy()})
    dt = (time.time() - t0) * 1000 / 3
    print(f"{name:28s} | {p.stat().st_size/1e6:5.1f} MB | ops={ops} | pc_cpu={dt:6.1f} ms ({dt/(ts*10):.2f}x RTF)")
