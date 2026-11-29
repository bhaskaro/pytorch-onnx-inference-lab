import torch
import time

def benchmark(device, size=1000, iterations=100):
    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)

    # Warm-up
    for _ in range(10):
        torch.matmul(a, b)

    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    for _ in range(iterations):
        result = torch.matmul(a, b)

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    return elapsed * 1000 / iterations


cpu_latency = benchmark(torch.device("cpu"))
gpu_latency = benchmark(torch.device("cuda"))

print(f"CPU latency: {cpu_latency:.3f} ms")
print(f"GPU latency: {gpu_latency:.3f} ms")
print(f"GPU speedup: {cpu_latency / gpu_latency:.2f}x")