from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "models" / "digit_classifier.pth"
STATIC_ONNX = ROOT / "models" / "digit_classifier.onnx"
DYNAMIC_ONNX = ROOT / "models" / "digit_classifier_dynamic.onnx"
SAMPLE = ROOT / "data" / "samples" / "digit_nine.png"
