import onnxruntime as ort
import torch


def device_for(name):
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if name == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    raise RuntimeError(f"PyTorch {name} is unavailable on this machine")


def onnx_session(path, provider):
    available = ort.get_available_providers()
    if provider not in available:
        raise RuntimeError(f"{provider} unavailable; installed ONNX Runtime providers: {available}")
    # Disable ORT's implicit CPU fallback for unsupported CoreML nodes.
    session = ort.InferenceSession(str(path), providers=[provider])
    session.disable_fallback()
    if provider not in session.get_providers():
        raise RuntimeError(f"{provider} failed to initialize: {session.get_providers()}")
    return session
