# Windows 10 / GTX 950M

Use 64-bit Python 3.10 and a compatible NVIDIA driver. The verified local environment used PyTorch `2.0.1+cu117`, torchvision `0.15.2+cu117`, and a CUDA-capable GTX 950M. Run commands from the repository root in PowerShell.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.0.1+cu117 torchvision==0.15.2+cu117 --index-url https://download.pytorch.org/whl/cu117
python -m pip install -r windows/requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

The normal installation uses `onnxruntime` CPU only. Train only when you want to replace the included weights:

```powershell
python windows/train.py --device cuda --epochs 5
python windows/export_onnx.py --kind both
python windows/predict.py --engine cpu
python windows/predict.py --engine cuda
python windows/predict.py --engine onnx-cpu
python windows/predict.py --engine cuda --image data/samples/digit_nine.png
python windows/benchmark.py --iterations 200 --warmup 30 --csv benchmark_results.csv
python -m pytest tests
```

Prediction output resembles `Engine: cuda; predicted digit: 9; confidence: 95.00%` (confidence varies). Benchmark rows show batch, engine, milliseconds, images/s, and speedup, with matching CSV columns. A missing CUDA device is reported explicitly; CUDA timings are omitted rather than mislabeled.

The GTX 950M has compute capability 5.0. The retained optional ONNX Runtime GPU experiment is in `windows/onnx_gpu_diagnostic.py` and `legacy/test_onnx_gpu.py`. ONNX Runtime GPU 1.18.0 previously failed with `cudaErrorNoKernelImageForDevice`; installing it is not part of setup. If experimenting, use a separate environment, inspect `onnxruntime.get_available_providers()`, and do not interpret provider registration as successful inference. TensorRT is not configured and is not a supported path for this device.
