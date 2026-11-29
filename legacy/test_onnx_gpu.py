import numpy as np
import onnxruntime as ort

import os
import ctypes

import torch
from pathlib import Path
torch_lib = str(Path(torch.__file__).resolve().parent / "lib")

# Make PyTorch's CUDA libraries discoverable
dll_handle = os.add_dll_directory(torch_lib)

# Explicitly load required libraries
dlls = [
    "cudart64_110.dll",
    "cublas64_11.dll",
    "cublasLt64_11.dll",
    "zlibwapi.dll",
    "cudnn64_8.dll",
]

for dll in dlls:
    path = os.path.join(torch_lib, dll)

    try:
        ctypes.WinDLL(path)
        print(f"Loaded: {dll}")
    except OSError as e:
        print(f"Failed: {dll} - {e}")
        raise

import numpy as np
import onnxruntime as ort


print("ONNX Runtime:", ort.__version__)
print("Available providers:", ort.get_available_providers())

session = ort.InferenceSession(
    "digit_classifier_dynamic.onnx",
    providers=["CUDAExecutionProvider"]
)

print("Session providers:", session.get_providers())

if "CUDAExecutionProvider" not in session.get_providers():
    raise RuntimeError("CUDA provider failed to initialize")

input_data = np.random.rand(32, 1, 28, 28).astype(np.float32)

output = session.run(
    None,
    {"input": input_data}
)

print("Output shape:", output[0].shape)
print("ONNX GPU inference completed")
