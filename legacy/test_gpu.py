import torch
import time

device = torch.device("cuda")

print("GPU:", torch.cuda.get_device_name(0))

a = torch.randn(1000, 1000, device=device)
b = torch.randn(1000, 1000, device=device)

start = time.perf_counter()

c = torch.matmul(a, b)

torch.cuda.synchronize()

elapsed = (time.perf_counter() - start) * 1000

print("Matrix multiplication successful!")
print("Result shape:", c.shape)
print(f"Execution time: {elapsed:.3f} ms")