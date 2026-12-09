import zipfile
from pathlib import Path

ROOT = Path(r"D:\antigravity\scratch\voiceger-android")
SRC = ROOT / "exported_models"
OUT_ZIP = ROOT / "android" / "app" / "src" / "main" / "assets" / "Voiceger-Models-v2.zip"
OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)

# Exclude unused g2pw (635MB), legacy dynamic t2s_sdec.onnx, Snapdragon-only FP16 t2s_sdec_static.onnx,
# legacy monolithic zundamon_rvc.onnx, and intermediate benchmark RVC decoder variants.
EXCLUDED_NAMES = {
    "t2s_sdec.onnx",
    "t2s_sdec_static.onnx",
    "vits.onnx",
    "zundamon_rvc.onnx",
    "rvc_dec_T64.onnx",
    "rvc_dec_T300.onnx",
    "rvc_dec_T500.onnx",
    "rvc_dec_subpix_T128.onnx",
    "rvc_dec_subpix_T300.onnx",
}

files = []
for p in sorted(SRC.rglob("*")):
    if not p.is_file():
        continue
    rel = p.relative_to(SRC).as_posix()
    if rel.startswith("tts/frontend/g2pw/") or "g2pW" in rel:
        continue
    if p.name in EXCLUDED_NAMES:
        continue
    files.append((p, rel))

print(f"Packing {len(files)} universal model files -> {OUT_ZIP}")
with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
    for p, rel in files:
        zf.write(p, rel)
        if p.stat().st_size > 20_000_000:
            print(f"  + {rel} ({p.stat().st_size / 1e6:.1f} MB)")

print(f"Done: {OUT_ZIP} = {OUT_ZIP.stat().st_size / (1024*1024):.2f} MB")
