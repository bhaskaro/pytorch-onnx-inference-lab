# PyTorch and ONNX inference lab

One trained MNIST digit classifier, shared preprocessing, and separate Windows and Mac commands for training, ONNX export, prediction, and inference benchmarking. The original scripts are retained in `legacy/` for reference; new commands use the same network and the working handwritten-image preprocessing. The included weights were not retrained.

## Repository

| Path | Purpose |
| --- | --- |
| `windows/`, `mac/` | Platform commands, dependency pins, setup instructions |
| `shared/models/` | 784 → 128 → 64 → 10 PyTorch model |
| `shared/preprocessing/` | Grayscale, optional inversion, crop, resize, center, float32 `[0,1]` input |
| `shared/utils/` | Paths, engine checks, training, export, prediction, benchmark |
| `models/` | Existing state dictionary and static/dynamic ONNX graphs |
| `data/samples/` | Original handwritten nine |
| `tests/`, `docs/`, `legacy/` | Checks, explanations, original scripts |

The model uses `Flatten → Linear(784,128) → ReLU → Linear(128,64) → ReLU → Linear(64,10)`. Training uses MNIST pixels scaled to `[0,1]`, Adam, and cross entropy. Inference applies the same scaling to the centered handwritten image. The existing run reported about 97.16% MNIST test accuracy; this repository does not claim that figure was reproduced.

## Compatibility

| Engine | Windows 10, GTX 950M | Mac mini M4 |
| --- | --- | --- |
| PyTorch CPU | Supported | Supported |
| PyTorch CUDA | PyTorch 2.0.1+cu117 | Not applicable |
| PyTorch MPS | Not applicable | Supported when `torch.backends.mps.is_available()` |
| ONNX Runtime CPU | Supported | Supported |
| ONNX Runtime CoreML EP | Not applicable | Available when installed provider reports it |
| ONNX Runtime CUDA EP | Optional diagnostic; observed `cudaErrorNoKernelImageForDevice` with GPU 1.18.0 | Not applicable |

Technologies: Python, PyTorch, torchvision MNIST, ONNX opset 14, ONNX Runtime, Pillow, NumPy, pytest. See [Windows setup](windows/README.md) and [Mac mini M4 setup](mac/README.md).

## Quick start

After following the platform setup, run from the repository root:

```text
python windows/predict.py --engine cpu
python windows/predict.py --engine cuda
python windows/predict.py --engine onnx-cpu
python windows/benchmark.py --iterations 200 --warmup 30
```

On Mac, replace `windows` with `mac` and select `cpu`, `mps`, `onnx-cpu`, or `coreml` for prediction. The default sample is `data/samples/digit_nine.png` and should predict 9. Paths resolve from the script location, so commands also work from another working directory.

## Conversion and benchmarking

`python windows/export_onnx.py --kind both` or `python mac/export_onnx.py --kind both` loads the existing state dictionary, exports static batch 1 and dynamic batch ONNX graphs, checks each graph, and compares ONNX Runtime CPU logits against PyTorch. Training is a separate command. If retraining, export again so the ONNX files match the new weights.

Benchmarks use batches 1, 32, 128, 512, and 1024 with identical seeded input values for each runtime. Each run validates the `(batch,10)` output shape, warms up, and reports mean milliseconds per inference, images per second, and speedup relative to PyTorch CPU. CSV is written to `benchmark_results.csv` by default. Model loading, image preprocessing, and PyTorch CPU-to-device transfers occur outside timing. ONNX Runtime receives a prebuilt NumPy input; its `session.run` time can include provider-internal copies and synchronization. Timings use wall-clock time over repeated calls, so they are comparative measurements for this environment rather than isolated kernel times. CPU load, thermal state, provider partitioning, and small batches affect results.

CoreML may use CPU, GPU, or Apple Neural Engine. A registered CoreML provider does not prove that every ONNX node runs on an accelerator. TensorRT requires supported NVIDIA hardware and a compatible software stack; it does not run on Apple Silicon, and the GTX 950M is outside this project's supported TensorRT workflow. No TensorRT installation is performed.

Read [technical notes](docs/architecture.md) for training, portability, devices, and batch behavior.
