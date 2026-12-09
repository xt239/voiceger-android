"""
Split Zundamon RVC v2 synthesizer into:
  rvc_pre.onnx  (CPU, dynamic frames): enc_p + flow + NSF sine source  -> z [1,192,T], har [1,1,T*480]
  rvc_dec_T{T}.onnx (static, NPU-friendly): pure Conv/ConvTranspose/LeakyRelu/Tanh HiFi-GAN decoder
Speaker embedding (sid=0) is baked into the decoder as a constant bias.
"""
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
RVC_DIR = ROOT / "upstream" / "voiceger_v2" / "GPT-SoVITS" / "Retrieval-based-Voice-Conversion-WebUI"
sys.path.insert(0, str(RVC_DIR))
OUT = ROOT / "exported_models" / "rvc"
WEIGHTS = ROOT / "weights"

from rvc.onnx.synthesizer import SynthesizerTrnMsNSFsid  # noqa: E402

STATIC_TS = [int(x) for x in (sys.argv[1:] or ["300", "500"])]

cpt = torch.load(str(WEIGHTS / "zundamon_rvc" / "zumdaon_rvc_indices_weights" / "train-0814-2.pth"),
                 map_location="cpu", weights_only=False)
cpt["config"][-3] = cpt["weight"]["emb_g.weight"].shape[0]
net_g = SynthesizerTrnMsNSFsid(*cpt["config"], encoder_dim=768)
net_g.load_state_dict(cpt["weight"], strict=False)
net_g.eval()
for fn in (net_g.dec.remove_weight_norm, net_g.flow.remove_weight_norm):
    try:
        fn()
    except Exception as e:  # already removed
        print("remove_weight_norm skipped:", e)
print("config:", cpt["config"])
UPP = net_g.dec.upp
print("upp =", UPP)


class Pre(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, phone, phone_lengths, pitch, pitchf, rnd):
        g = self.m.emb_g(torch.zeros(1, 1, dtype=torch.long)).transpose(1, 2)
        m_p, logs_p, x_mask = self.m.enc_p(phone, pitch, phone_lengths)
        z_p = (m_p + torch.exp(logs_p) * rnd) * x_mask
        z = self.m.flow(z_p, x_mask, g=g, reverse=True)
        z = z * x_mask
        har = self.m.dec.m_source(pitchf, self.m.dec.upp).transpose(1, 2)
        return z, har


class Dec(nn.Module):
    def __init__(self, m):
        super().__init__()
        d = m.dec
        self.d = d
        with torch.no_grad():
            g = m.emb_g(torch.zeros(1, 1, dtype=torch.long)).transpose(1, 2)
            self.register_buffer("gcond", d.cond(g))

    def forward(self, z, har):
        d = self.d
        x = d.conv_pre(z) + self.gcond
        for i in range(d.num_upsamples):
            x = F.leaky_relu(x, d.lrelu_slope)
            x = d.ups[i](x)
            x = x + d.noise_convs[i](har)
            xs = None
            for j in range(d.num_kernels):
                r = d.resblocks[i * d.num_kernels + j](x)
                xs = r if xs is None else xs + r
            x = xs / d.num_kernels
        x = F.leaky_relu(x)
        x = d.conv_post(x)
        return torch.tanh(x)


pre = Pre(net_g).eval()
dec = Dec(net_g).eval()

# ---------------- Equivalence check in torch ----------------
T = 300
torch.manual_seed(0)
phone = torch.randn(1, T, 768)
plen = torch.tensor([T])
pitchf = torch.full((1, T), 220.0)
pitchf[:, 100:130] = 0.0
pitch = torch.full((1, T), 120, dtype=torch.long)
rnd = torch.randn(1, 192, T)
with torch.no_grad():
    torch.manual_seed(123)
    ref = net_g(phone, plen, pitch, pitchf, torch.LongTensor([0]), rnd)
    torch.manual_seed(123)
    z, har = pre(phone, plen, pitch, pitchf, rnd)
    out = dec(z, har)
print("torch split vs full max diff:", (ref - out).abs().max().item(), "shape", tuple(out.shape))

# ---------------- Export pre ----------------
pre_path = OUT / "rvc_pre.onnx"
with torch.no_grad():
    torch.onnx.export(
        pre, (phone, plen, pitch, pitchf, rnd), str(pre_path),
        input_names=["phone", "phone_lengths", "pitch", "pitchf", "rnd"],
        output_names=["z", "har"],
        dynamic_axes={"phone": {1: "frames"}, "pitch": {1: "frames"}, "pitchf": {1: "frames"},
                      "rnd": {2: "frames"}, "z": {2: "frames"}, "har": {2: "samples"}},
        do_constant_folding=True, opset_version=17, dynamo=False,
    )
print(f"Exported {pre_path} ({pre_path.stat().st_size / 1e6:.1f} MB)")

so = ort.SessionOptions()
so.intra_op_num_threads = 8
s_pre = ort.InferenceSession(str(pre_path), so, providers=["CPUExecutionProvider"])
z_o, har_o = s_pre.run(None, {"phone": phone.numpy(), "phone_lengths": plen.numpy(), "pitch": pitch.numpy(),
                              "pitchf": pitchf.numpy(), "rnd": rnd.numpy()})
print("ONNX pre z max diff:", np.abs(z_o - z.numpy()).max(),
      "| har corr:", np.corrcoef(har_o.ravel(), har.numpy().ravel())[0, 1])

# ---------------- Export static decoders ----------------
for TS in STATIC_TS:
    dec_path = OUT / f"rvc_dec_T{TS}.onnx"
    zt = torch.randn(1, 192, TS)
    ht = torch.randn(1, 1, TS * UPP) * 0.1
    with torch.no_grad():
        torch.onnx.export(dec, (zt, ht), str(dec_path), input_names=["z", "har"], output_names=["audio"],
                          do_constant_folding=True, opset_version=17, dynamo=False)
        ref_d = dec(zt, ht).numpy()
    m = onnx.load(str(dec_path))
    ops = sorted({n.op_type for n in m.graph.node})
    s = ort.InferenceSession(str(dec_path), so, providers=["CPUExecutionProvider"])
    t0 = time.time()
    o = s.run(None, {"z": zt.numpy(), "har": ht.numpy()})[0]
    dt = (time.time() - t0) * 1000
    print(f"Exported {dec_path.name} ({dec_path.stat().st_size / 1e6:.1f} MB) ops={ops} "
          f"out={o.shape} maxdiff={np.abs(o - ref_d).max():.2e} pc_cpu={dt:.0f}ms")

# Reference timing of the old monolithic model
old = ort.InferenceSession(str(OUT / "zundamon_rvc.onnx"), so, providers=["CPUExecutionProvider"])
t0 = time.time()
old.run(None, {"phone": phone.numpy(), "phone_lengths": plen.numpy(), "pitch": pitch.numpy(),
               "pitchf": pitchf.numpy(), "ds": np.array([0], dtype=np.int64), "rnd": rnd.numpy()})
print(f"old monolithic T=300 pc_cpu={(time.time() - t0) * 1000:.0f}ms")
t0 = time.time()
s_pre.run(None, {"phone": phone.numpy(), "phone_lengths": plen.numpy(), "pitch": pitch.numpy(),
                 "pitchf": pitchf.numpy(), "rnd": rnd.numpy()})
print(f"pre T=300 pc_cpu={(time.time() - t0) * 1000:.0f}ms")
