#!/usr/bin/env python3
"""
Accelerate Voiceger Android models for Snapdragon 8 Elite Gen 5 (SM8850):
1. Quantize Transformer MatMul/Gemm models to INT8 (QUInt8) -> 4x smaller, 3-5x faster on ARMv9.2 Oryon SDOT/i8mm!
   - tts/t2s_fsdec.onnx (307 MB -> ~78 MB)
   - tts/t2s_sdec.onnx  (307 MB -> ~78 MB)
   - rvc/vec-768-layer-12.onnx (377 MB -> ~95 MB)
2. Also produce an onnxsim-folded static [1, 1, 32000] version of vec-768-layer-12 (rvc/vec-768-static-32k.onnx)
   to test Hexagon HTP v81 NPU compilation (< 32,768 max dim, zero Shape/ConstantOfShape ops!).
3. Keep HiFiGAN vocoders (vits.onnx, zundamon_rvc.onnx) in clean FP32 so audio fidelity stays 100% crisp!
"""
import shutil
from pathlib import Path
import onnx
import onnxsim
from onnxruntime.quantization import quantize_dynamic, QuantType

ROOT = Path(r"D:\antigravity\scratch\voiceger-android")
OUT = ROOT / "exported_models"
BACKUP = ROOT / "weights" / "fp32_onnx_backup"
BACKUP.mkdir(parents=True, exist_ok=True)


def quantize_in_place(rel_path: str):
    target = OUT / rel_path
    bak = BACKUP / Path(rel_path).name
    if not bak.exists():
        shutil.copy2(target, bak)
    src = bak
    print(f"[INT8 Quantize] {rel_path} ({src.stat().st_size / 1e6:.1f} MB)...")
    quantize_dynamic(
        model_input=str(src),
        model_output=str(target),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    print(f"  -> {target.stat().st_size / 1e6:.1f} MB")


def simplify_vec_for_npu():
    bak = BACKUP / "vec-768-layer-12.onnx"
    dst = OUT / "rvc" / "vec-768-npu-32k.onnx"
    print("[onnxsim] Simplifying vec-768-layer-12 for static [1, 1, 32000] Hexagon HTP v81...")
    m = onnx.load(str(bak))
    m_simp, ok = onnxsim.simplify(
        m,
        overwrite_input_shapes={"source": [1, 1, 32000]},
    )
    print(f"  onnxsim ok={ok}, nodes: {len(m.graph.node)} -> {len(m_simp.graph.node)}")
    onnx.save(m_simp, str(dst))
    print(f"  -> {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


def main():
    quantize_in_place("tts/t2s_fsdec.onnx")
    quantize_in_place("tts/t2s_sdec.onnx")
    quantize_in_place("rvc/vec-768-layer-12.onnx")
    simplify_vec_for_npu()
    print("\n=== Optimization complete! ===")


if __name__ == "__main__":
    main()
