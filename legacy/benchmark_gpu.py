import torch
import time

device = torch.device("cuda")

a = torch.randn(1000, 1000, device=device)
b = torch.randn(1000, 1000, device=device)

# GPU warm-up
for _ in range(10):
    torch.matmul(a, b)

torch.cuda.synchronize()

iterations = 100

start = time.perf_counter()

for _ in range(iterations):
    c = torch.matmul(a, b)

torch.cuda.synchronize()

elapsed = time.perf_counter() - start

print("GPU:", torch.cuda.get_device_name(0))
print(f"Average latency: {elapsed / iterations * 1000:.3f} ms")
print(f"Operations/sec: {iterations / elapsed:.2f}")
