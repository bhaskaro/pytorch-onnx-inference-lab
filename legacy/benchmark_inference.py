import time
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort

from predict_custom_v2 import preprocess_image


class DigitClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.network(x)


# Load models
cpu_model = DigitClassifier()
cpu_model.load_state_dict(
    torch.load("digit_classifier.pth", map_location="cpu")
)
cpu_model.eval()

gpu_model = DigitClassifier().cuda()
gpu_model.load_state_dict(
    torch.load("digit_classifier.pth", map_location="cuda")
)
gpu_model.eval()

onnx_session = ort.InferenceSession(
    "digit_classifier.onnx",
    providers=["CPUExecutionProvider"]
)

# Use the same preprocessed image
_, input_tensor = preprocess_image("data/digit_nine.png")

cpu_input = input_tensor.cpu()
gpu_input = input_tensor.cuda()
onnx_input = cpu_input.numpy().astype(np.float32)


def benchmark(name, fn, iterations=1000, synchronize=False):

    # Warm-up
    for _ in range(100):
        fn()

    if synchronize:
        torch.cuda.synchronize()

    start = time.perf_counter()

    for _ in range(iterations):
        fn()

    if synchronize:
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    latency = elapsed / iterations * 1000

    print(f"{name}: {latency:.4f} ms")

    return latency


with torch.inference_mode():

    cpu_latency = benchmark(
        "PyTorch CPU",
        lambda: cpu_model(cpu_input)
    )

    gpu_latency = benchmark(
        "PyTorch CUDA",
        lambda: gpu_model(gpu_input),
        synchronize=True
    )

    onnx_latency = benchmark(
        "ONNX Runtime CPU",
        lambda: onnx_session.run(
            None,
            {"input": onnx_input}
        )
    )

print()
print(
    f"ONNX vs PyTorch CPU speedup: "
    f"{cpu_latency / onnx_latency:.2f}x"
)

print(
    f"PyTorch CUDA vs CPU speedup: "
    f"{cpu_latency / gpu_latency:.2f}x"
)
