import time
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort


# Neural network architecture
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


# Load PyTorch CPU model
cpu_model = DigitClassifier()

cpu_model.load_state_dict(
    torch.load(
        "digit_classifier.pth",
        map_location="cpu"
    )
)

cpu_model.eval()


# Load PyTorch GPU model
gpu_model = DigitClassifier().cuda()

gpu_model.load_state_dict(
    torch.load(
        "digit_classifier.pth",
        map_location="cuda"
    )
)

gpu_model.eval()


# Load ONNX Runtime model
onnx_session = ort.InferenceSession(
    "digit_classifier_dynamic.onnx",
    providers=["CPUExecutionProvider"]
)


def benchmark(fn, iterations=200, warmup=30, cuda=False):

    with torch.inference_mode():

        # Warm-up
        for _ in range(warmup):
            fn()

        if cuda:
            torch.cuda.synchronize()

        start = time.perf_counter()

        for _ in range(iterations):
            fn()

        if cuda:
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

    return elapsed * 1000 / iterations


batch_sizes = [1, 32, 128, 512, 1024]

print("\nBatch inference benchmark")
print("=" * 78)

print(
    f"{'Batch':<8}"
    f"{'CPU (ms)':<14}"
    f"{'GPU (ms)':<14}"
    f"{'ONNX (ms)':<14}"
    f"{'GPU speedup':<14}"
)

print("-" * 78)

for batch_size in batch_sizes:

    # Generate same input values for all runtimes
    cpu_input = torch.randn(
        batch_size, 1, 28, 28
    )

    gpu_input = cpu_input.cuda()

    onnx_input = (
        cpu_input.numpy().astype(np.float32)
    )

    cpu_latency = benchmark(
        lambda: cpu_model(cpu_input)
    )

    gpu_latency = benchmark(
        lambda: gpu_model(gpu_input),
        cuda=True
    )

    onnx_latency = benchmark(
        lambda: onnx_session.run(
            None,
            {"input": onnx_input}
        )
    )

    gpu_speedup = cpu_latency / gpu_latency

    print(
        f"{batch_size:<8}"
        f"{cpu_latency:<14.4f}"
        f"{gpu_latency:<14.4f}"
        f"{onnx_latency:<14.4f}"
        f"{gpu_speedup:<14.2f}"
    )

print("=" * 78)
