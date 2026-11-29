# Mac mini M4 / Apple Silicon

Clone the repository after creating it on GitHub, replacing `YOUR_ACCOUNT` with your actual account name:

```sh
git clone https://github.com/YOUR_ACCOUNT/pytorch-onnx-inference-lab.git
cd pytorch-onnx-inference-lab
```

Use macOS 14 or later and native ARM64 Python 3.11 (from python.org or Homebrew). Confirm `python3.11 -c 'import platform; print(platform.machine())'` prints `arm64`, not `x86_64` under Rosetta. The pinned ARM64 PyTorch/torchvision and ONNX/ONNX Runtime wheels are listed in `requirements.txt`; PyTorch and ONNX Runtime publish compatible Mac wheels. See [PyTorch install](https://docs.pytorch.org/get-started/), [PyTorch MPS](https://docs.pytorch.org/docs/stable/notes/mps.html), and [ONNX Runtime CoreML](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html).

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r mac/requirements.txt
python -c 'import torch; print(torch.__version__, torch.backends.mps.is_available())'
python -c 'import onnxruntime as ort; print(ort.__version__, ort.get_available_providers())'
```

The MPS check must print `True` for Apple GPU training and inference. `CoreMLExecutionProvider` must appear in the provider list for the CoreML commands. The program reports a diagnostic and skips CoreML benchmarking if unavailable.

```sh
python mac/predict.py --engine cpu
python mac/predict.py --engine mps
python mac/predict.py --engine onnx-cpu
python mac/predict.py --engine coreml
python mac/predict.py --engine mps --image data/samples/digit_nine.png
python mac/benchmark.py --iterations 200 --warmup 30 --csv benchmark_results.csv
python -m pytest tests
```

The included weights and ONNX files are ready for prediction; retraining is unnecessary. To train new weights and export matching ONNX graphs:

```sh
python mac/train.py --device mps --epochs 5
python mac/export_onnx.py --kind both
```

If MPS is unavailable, check native ARM64 Python, macOS version, and the PyTorch MPS check. CPU commands remain usable. If CoreML is missing, inspect `ort.get_available_providers()` and reinstall the official macOS `onnxruntime` wheel in the ARM64 environment. CoreML may schedule work on CPU, GPU, or Neural Engine; initialization alone does not show node placement or prove accelerator use. Benchmark output has one row per batch and available engine, with latency, throughput, and speedup relative to PyTorch CPU. Mac M4 execution remains to be validated on the actual device.
