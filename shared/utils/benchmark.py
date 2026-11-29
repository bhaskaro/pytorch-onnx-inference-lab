"""Inference-only benchmark using one seeded input for every engine."""
import argparse
import csv
import time

import numpy as np
import torch

from shared.models import load_model
from shared.utils.paths import DYNAMIC_ONNX, ROOT, WEIGHTS
from shared.utils.runtime import device_for, onnx_session

BATCH_SIZES = (1, 32, 128, 512, 1024)


def measure(fn, synchronize, iterations, warmup):
    for _ in range(warmup):
        fn()
    synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        fn()
    synchronize()
    return (time.perf_counter() - start) * 1000 / iterations


def benchmark_main(platform):
    parser = argparse.ArgumentParser(description="Benchmark preloaded MNIST inference")
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--csv", default=str(ROOT / "benchmark_results.csv"))
    args = parser.parse_args()
    if args.iterations < 1 or args.warmup < 0:
        parser.error("iterations must be positive and warmup nonnegative")
    gpu = "cuda" if platform == "windows" else "mps"
    engines = ["pytorch-cpu", f"pytorch-{gpu}", "onnx-cpu"]
    if platform == "mac":
        engines.append("onnx-coreml")

    cpu_model = load_model(WEIGHTS)
    gpu_model = None
    try:
        gpu_model = load_model(WEIGHTS, device_for(gpu))
    except RuntimeError as exc:
        print(f"Skipping PyTorch {gpu}: {exc}")
        engines.remove(f"pytorch-{gpu}")
    cpu_session = onnx_session(DYNAMIC_ONNX, "CPUExecutionProvider")
    coreml_session = None
    if platform == "mac":
        try:
            coreml_session = onnx_session(DYNAMIC_ONNX, "CoreMLExecutionProvider")
            print("CoreML EP initialized; ONNX Runtime may place nodes on CPU, GPU, or Neural Engine")
        except Exception as exc:
            print(f"Skipping CoreML EP: {exc}")
            engines.remove("onnx-coreml")

    generator = torch.Generator().manual_seed(1234)
    rows = []
    with torch.inference_mode():
        for batch in BATCH_SIZES:
            # CPU tensor is shared with ORT; device copy occurs before timing.
            cpu_input = torch.rand(batch, 1, 28, 28, generator=generator)
            numpy_input = cpu_input.numpy()
            gpu_input = cpu_input.to(gpu) if gpu_model is not None else None
            runs = {
                "pytorch-cpu": (lambda: cpu_model(cpu_input), lambda: None),
                "onnx-cpu": (lambda: cpu_session.run(None, {cpu_session.get_inputs()[0].name: numpy_input})[0], lambda: None),
            }
            if gpu_model is not None:
                sync = torch.cuda.synchronize if gpu == "cuda" else torch.mps.synchronize
                runs[f"pytorch-{gpu}"] = (lambda: gpu_model(gpu_input), sync)
            if coreml_session is not None:
                runs["onnx-coreml"] = (lambda: coreml_session.run(None, {coreml_session.get_inputs()[0].name: numpy_input})[0], lambda: None)
            latencies = {}
            for engine in engines:
                fn, sync = runs[engine]
                output = fn()
                if tuple(output.shape) != (batch, 10):
                    raise ValueError(f"{engine} produced {output.shape}, expected {(batch, 10)}")
                latency = measure(fn, sync, args.iterations, args.warmup)
                latencies[engine] = latency
                rows.append({"batch_size": batch, "engine": engine, "latency_ms": f"{latency:.6f}", "images_per_second": f"{batch * 1000 / latency:.2f}", "speedup_vs_pytorch_cpu": ""})
            for row in rows:
                if row["batch_size"] == batch:
                    row["speedup_vs_pytorch_cpu"] = f"{latencies['pytorch-cpu'] / float(row['latency_ms']):.2f}"
                    print(f"batch={batch:4d} {row['engine']:15s} {row['latency_ms']:>12s} ms {row['images_per_second']:>12s} img/s {row['speedup_vs_pytorch_cpu']}x")
    with open(args.csv, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {args.csv}; model loading, preprocessing, and PyTorch device transfers excluded")
