import argparse
import inspect
import numpy as np
import torch

from shared.models import load_model
from shared.preprocessing import preprocess_image
from shared.utils.paths import DYNAMIC_ONNX, SAMPLE, STATIC_ONNX, WEIGHTS
from shared.utils.runtime import device_for, onnx_session


def predict_main(platform):
    parser = argparse.ArgumentParser(description="Predict a handwritten digit")
    parser.add_argument("--image", default=SAMPLE, type=str)
    parser.add_argument("--engine", choices=["cpu", "cuda", "mps", "onnx-cpu", "coreml"], default="cpu")
    args = parser.parse_args()
    allowed = {"cpu", "cuda", "onnx-cpu"} if platform == "windows" else {"cpu", "mps", "onnx-cpu", "coreml"}
    if args.engine not in allowed:
        parser.error(f"{args.engine} is not a {platform} engine")
    _, input_tensor = preprocess_image(args.image)
    if args.engine in ("onnx-cpu", "coreml"):
        provider = "CPUExecutionProvider" if args.engine == "onnx-cpu" else "CoreMLExecutionProvider"
        session = onnx_session(STATIC_ONNX, provider)
        output = session.run(None, {session.get_inputs()[0].name: input_tensor.numpy()})[0]
        logits = torch.from_numpy(np.asarray(output))
        if args.engine == "coreml":
            print("CoreML provider initialized; per-node hardware placement is not guaranteed")
    else:
        device = device_for(args.engine)
        model = load_model(WEIGHTS, device)
        with torch.inference_mode():
            logits = model(input_tensor.to(device)).cpu()
    probabilities = torch.softmax(logits, dim=1)[0]
    print(f"Engine: {args.engine}; predicted digit: {probabilities.argmax().item()}; confidence: {probabilities.max().item() * 100:.2f}%")


def export_main():
    import onnx

    parser = argparse.ArgumentParser(description="Export existing weights without training")
    parser.add_argument("--kind", choices=["static", "dynamic", "both"], default="both")
    args = parser.parse_args()
    model = load_model(WEIGHTS)
    example = torch.zeros(1, 1, 28, 28)
    for kind, path in (("static", STATIC_ONNX), ("dynamic", DYNAMIC_ONNX)):
        if args.kind not in (kind, "both"):
            continue
        axes = {"input": {0: "batch_size"}, "output": {0: "batch_size"}} if kind == "dynamic" else None
        export_options = dict(input_names=["input"], output_names=["output"], dynamic_axes=axes, opset_version=14)
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            export_options["dynamo"] = False  # Keep the same exporter as PyTorch 2.0.1.
        torch.onnx.export(model, example, str(path), **export_options)
        onnx.checker.check_model(onnx.load(str(path)))
        session = onnx_session(path, "CPUExecutionProvider")
        with torch.inference_mode():
            expected = model(example).numpy()
        actual = session.run(None, {session.get_inputs()[0].name: example.numpy()})[0]
        np.testing.assert_allclose(expected, actual, rtol=1e-4, atol=1e-5)
        print(f"Validated {path}")


def train_main(platform):
    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader
    from shared.models import DigitClassifier
    from shared.utils.paths import ROOT

    parser = argparse.ArgumentParser(description="Train the original MNIST architecture")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cuda" if platform == "windows" else "mps")
    args = parser.parse_args()
    device = device_for(args.device)
    train = datasets.MNIST(root=ROOT / "data", train=True, download=True, transform=transforms.ToTensor())
    test = datasets.MNIST(root=ROOT / "data", train=False, download=True, transform=transforms.ToTensor())
    model = DigitClassifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = torch.nn.CrossEntropyLoss()
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for images, labels in DataLoader(train, batch_size=64, shuffle=True):
            optimizer.zero_grad()
            loss = loss_fn(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch + 1}/{args.epochs}: loss {total_loss / ((len(train) + 63) // 64):.4f}")
    model.eval()
    correct = 0
    with torch.inference_mode():
        for images, labels in DataLoader(test, batch_size=64):
            correct += (model(images.to(device)).argmax(1) == labels.to(device)).sum().item()
    print(f"Test accuracy: {100 * correct / len(test):.2f}%")
    torch.save(model.cpu().state_dict(), WEIGHTS)
    print(f"Saved {WEIGHTS}; re-export ONNX before using the new weights")
