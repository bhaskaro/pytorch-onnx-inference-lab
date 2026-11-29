import torch
import torch.nn as nn

class DigitClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.network(x)


model = DigitClassifier()

model.load_state_dict(
    torch.load(
        "digit_classifier.pth",
        map_location="cpu"
    )
)

model.eval()

dummy_input = torch.randn(1, 1, 28, 28)

# torch.onnx.export(
#     model,
#     dummy_input,
#     "digit_classifier.onnx",
#     input_names=["input"],
#     output_names=["output"],
#     opset_version=14
# )

torch.onnx.export(
    model,
    dummy_input,
    "digit_classifier_dynamic.onnx",
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={
        "input": {0: "batch_size"},
        "output": {0: "batch_size"}
    },
    opset_version=14
)

print("ONNX model exported successfully")