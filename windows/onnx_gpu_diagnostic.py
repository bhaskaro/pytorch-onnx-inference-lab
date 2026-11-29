"""Optional GTX 950M experiment; requires separately installed onnxruntime-gpu."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import onnxruntime as ort
from shared.utils.paths import DYNAMIC_ONNX

if __name__ == "__main__":
    print("Available providers:", ort.get_available_providers())
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise SystemExit("CUDAExecutionProvider unavailable; ONNX GPU is optional and unsupported on GTX 950M with ORT GPU 1.18.0")
    session = ort.InferenceSession(str(DYNAMIC_ONNX), providers=["CUDAExecutionProvider"])
    session.disable_fallback()
    if "CUDAExecutionProvider" not in session.get_providers():
        raise SystemExit("CUDAExecutionProvider failed to initialize")
    result = session.run(None, {session.get_inputs()[0].name: np.zeros((32, 1, 28, 28), dtype=np.float32)})[0]
    print("Output shape:", result.shape)
