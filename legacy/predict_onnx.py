import sys
import numpy as np
import onnxruntime as ort

from predict_custom_v2 import preprocess_image

image_path = sys.argv[1]

session = ort.InferenceSession(
    "digit_classifier.onnx",
    providers=["CPUExecutionProvider"]
)

_, input_tensor = preprocess_image(image_path)

# Convert PyTorch tensor into NumPy array
input_data = (
    input_tensor.detach()
    .cpu()
    .numpy()
    .astype(np.float32)
)

outputs = session.run(
    ["output"],
    {"input": input_data}
)

predicted_digit = np.argmax(outputs[0])

print("ONNX predicted digit:", predicted_digit)