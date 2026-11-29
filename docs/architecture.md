# Model and execution notes

Training updates the `DigitClassifier` parameters using batches of labeled MNIST images, cross entropy, and Adam. Inference loads the saved state dictionary and runs a forward pass without gradients. The architecture is shared across platforms; only the selected PyTorch device changes.

ONNX export converts that inference graph to opset 14. Static ONNX accepts batch 1; dynamic ONNX names the leading batch dimension and supports the benchmark sizes. The ONNX files contain trained parameters and can be run without PyTorch, but they should be regenerated after retraining. Export validates graph structure and compares logits against PyTorch on a sample input.

CPU inference executes locally without an accelerator. CUDA targets NVIDIA GPUs and MPS targets Apple Silicon GPUs. ONNX Runtime CPU uses CPU kernels; its CoreML Execution Provider offers Apple platform integration and may schedule supported work on CPU, GPU, or Neural Engine. Provider availability and session initialization are not proof of full graph acceleration. The GTX 950M's CUDA path uses the existing PyTorch CUDA 11.7 build; the optional ONNX GPU 1.18.0 experiment failed with `cudaErrorNoKernelImageForDevice`.

Latency is time per inference call; throughput is batch size divided by that time. Larger batches can amortize dispatch overhead and improve throughput while increasing per-call latency. Small GPU batches can be slower than CPU because launch and transfer costs overwhelm the tiny network's compute. This benchmark preloads data onto PyTorch devices and excludes explicit transfers; ONNX Runtime may perform internal copies. It warms up, synchronizes CUDA/MPS at timing boundaries, and reports averages. Hardware, thermal state, other processes, and CoreML graph partitioning affect results.

TensorRT compiles for supported NVIDIA GPU hardware and software stacks. Apple M4 has no NVIDIA GPU, and this project does not configure TensorRT for the GTX 950M. Use the supported CUDA/MPS/CoreML and CPU paths to compare the same model.
