import sys
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image, ImageOps
from torchvision import transforms


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Same architecture used during training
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


def preprocess_image(image_path):

    image = Image.open(image_path).convert("L")

    # Detect white background using border pixels
    pixels = np.array(image)
    border = np.concatenate([
        pixels[0, :],
        pixels[-1, :],
        pixels[:, 0],
        pixels[:, -1]
    ])

    if np.median(border) > 127:
        image = ImageOps.invert(image)

    # Remove faint background noise
    image = image.point(
        lambda p: 0 if p < 40 else p
    )

    # Find bounding box around digit
    bbox = image.getbbox()

    if bbox is None:
        raise ValueError("No digit detected in image")

    image = image.crop(bbox)

    # Resize while preserving aspect ratio
    width, height = image.size
    scale = 20.0 / max(width, height)

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    # Center on 28x28 black canvas
    canvas = Image.new("L", (28, 28), 0)

    left = (28 - new_width) // 2
    top = (28 - new_height) // 2

    canvas.paste(image, (left, top))

    # Convert to tensor
    tensor = transforms.ToTensor()(canvas)
    tensor = tensor.unsqueeze(0).to(device)

    return canvas, tensor


def main():

    if len(sys.argv) < 2:
        print("Usage: python predict_custom_v2.py image.png")
        return

    image_path = sys.argv[1]

    model = DigitClassifier().to(device)

    model.load_state_dict(
        torch.load(
            "digit_classifier.pth",
            map_location=device
        )
    )

    model.eval()

    processed_image, input_tensor = preprocess_image(
        image_path
    )

    with torch.inference_mode():
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1)[0]

    predicted_digit = probabilities.argmax().item()
    confidence = probabilities.max().item() * 100

    print("\nPredicted digit:", predicted_digit)
    print(f"Confidence: {confidence:.2f}%")

    print("\nAll digit probabilities:")

    for digit, probability in enumerate(probabilities):
        print(
            f"Digit {digit}: "
            f"{probability.item() * 100:.2f}%"
        )

    # Save the actual image sent to the model
    processed_image.save("data/processed_digit.png")

    plt.figure(figsize=(5, 3))

    plt.subplot(1, 2, 1)
    plt.imshow(
        Image.open(image_path).convert("L"),
        cmap="gray",
        vmin=0,
        vmax=255
    )
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(
        processed_image,
        cmap="gray",
        vmin=0,
        vmax=255
    )
    plt.title(f"Prediction: {predicted_digit}")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
