import hashlib
import json
import os
import urllib.request
from pathlib import Path
import onnx
import onnxruntime as ort
import numpy as np

ROOT = Path(r"D:\antigravity\scratch\voiceger-android")
OUT_DIR = ROOT / "exported_models" / "rvc"
CACHE_DIR = ROOT / ".cache" / "mdx"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Try fetching UVR official model_data.json or aaatmy manifest to verify exact STFT parameters
MANIFEST_URLS = [
    ("aaatmy_manifest", "https://huggingface.co/aaatmy/uvr-mdx-net-onnx/resolve/main/manifest.json"),
    ("uvr_model_data", "https://raw.githubusercontent.com/TRvlvr/application_data/main/mdx_model_data/model_data.json"),
]

manifests = {}
for name, url in MANIFEST_URLS:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            manifests[name] = data
            (CACHE_DIR / f"{name}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Fetched {name} successfully ({len(data)} entries)")
    except Exception as e:
        print(f"Warn: failed to fetch {name} from {url}: {e}")

# Download Kim_Vocal_2.onnx (known top-tier UVR MDX-Net vocal model, ~66 MB)
MODEL_URLS = [
    "https://huggingface.co/Politrees/UVR_resources/resolve/main/MDXNet_models/Kim_Vocal_2.onnx",
    "https://huggingface.co/aaatmy/uvr-mdx-net-onnx/resolve/main/Kim_Vocal_2.onnx",
    "https://huggingface.co/seanghay/uvr_models/resolve/main/Kim_Vocal_2.onnx",
]

raw_model_path = CACHE_DIR / "Kim_Vocal_2.onnx"
if not raw_model_path.exists() or raw_model_path.stat().st_size < 10_000_000:
    for url in MODEL_URLS:
        try:
            print(f"Downloading Kim_Vocal_2.onnx from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(raw_model_path, "wb") as f:
                total = int(resp.headers.get("Content-Length", 0))
                written = 0
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    written += len(chunk)
                    if total > 0 and (written % (16 * 1024 * 1024) < 1024 * 1024 or written == total):
                        print(f"  {written / 1e6:.1f} / {total / 1e6:.1f} MB")
            if raw_model_path.stat().st_size > 10_000_000:
                print(f"Downloaded successfully: {raw_model_path} ({raw_model_path.stat().st_size / 1e6:.2f} MB)")
                break
        except Exception as e:
            print(f"Download failed from {url}: {e}")

assert raw_model_path.exists() and raw_model_path.stat().st_size > 10_000_000, "Failed to download Kim_Vocal_2.onnx"

# Compute UVR MD5 hash (last 10 MB of model file, per UVR5 convention!)
with open(raw_model_path, "rb") as f:
    f.seek(-10000 * 1024, os.SEEK_END)
    uvr_hash = hashlib.md5(f.read()).hexdigest()
full_md5 = hashlib.md5(raw_model_path.read_bytes()).hexdigest()
print(f"UVR tail-10MB MD5: {uvr_hash}")
print(f"Full MD5:          {full_md5}")

if "uvr_model_data" in manifests:
    entry = manifests["uvr_model_data"].get(uvr_hash) or manifests["uvr_model_data"].get(full_md5)
    print("UVR model_data.json entry:", json.dumps(entry, indent=2, ensure_ascii=False))
if "aaatmy_manifest" in manifests:
    print("aaatmy manifest preview:", json.dumps(manifests["aaatmy_manifest"], indent=2, ensure_ascii=False)[:1500])

# Inspect ONNX graph inputs/outputs/opset/ops
m = onnx.load(str(raw_model_path))
print("Opset imports:", [(o.domain, o.version) for o in m.opset_import])
for inp in m.graph.input:
    dims = [d.dim_value if d.dim_value > 0 else d.dim_param for d in inp.type.tensor_type.shape.dim]
    print(f"  Input:  {inp.name} dtype={inp.type.tensor_type.elem_type} shape={dims}")
for out in m.graph.output:
    dims = [d.dim_value if d.dim_value > 0 else d.dim_param for d in out.type.tensor_type.shape.dim]
    print(f"  Output: {out.name} dtype={out.type.tensor_type.elem_type} shape={dims}")
ops = sorted(set(n.op_type for n in m.graph.node))
print(f"  Nodes: {len(m.graph.node)}, unique ops ({len(ops)}): {ops}")

# Test ORT CPU inference with static shape [1, 4, dim_f, dim_t]
sess = ort.InferenceSession(str(raw_model_path), providers=["CPUExecutionProvider"])
inp_meta = sess.get_inputs()[0]
print("ORT input:", inp_meta.name, inp_meta.shape, inp_meta.type)
dim_f = inp_meta.shape[2] if isinstance(inp_meta.shape[2], int) else 3072
dim_t = inp_meta.shape[3] if isinstance(inp_meta.shape[3], int) else 256
x = np.random.randn(1, 4, dim_f, dim_t).astype(np.float32) * 0.01
import time
t0 = time.time()
y = sess.run(None, {inp_meta.name: x})[0]
t1 = time.time()
print(f"ORT CPU test: output shape={y.shape}, dtype={y.dtype}, time={(t1-t0)*1000:.1f} ms, finite={np.isfinite(y).all()}")
