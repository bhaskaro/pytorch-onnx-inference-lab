import torch
import torch.nn as nn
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


# Load trained model
model = DigitClassifier().to(device)

model.load_state_dict(
    torch.load(
        "digit_classifier.pth",
        map_location=device
    )
)

model.eval()

# Load custom image
image = Image.open("data\digit_nine.png").convert("L")

# Automatically invert if background is white
corners = [
    image.getpixel((0, 0)),
    image.getpixel((image.width - 1, 0)),
    image.getpixel((0, image.height - 1)),
    image.getpixel((image.width - 1, image.height - 1))
]

if sum(corners) / len(corners) > 127:
    image = ImageOps.invert(image)

# Resize to MNIST dimensions
image = image.resize(
    (28, 28),
    Image.Resampling.LANCZOS
)

# Convert image to tensor
transform = transforms.ToTensor()

input_tensor = transform(image).unsqueeze(0).to(device)

# Predict
with torch.inference_mode():

    output = model(input_tensor)

    probabilities = torch.softmax(output, dim=1)

    predicted_digit = probabilities.argmax(dim=1).item()

    confidence = probabilities.max().item() * 100

print("Predicted digit:", predicted_digit)
print(f"Confidence: {confidence:.2f}%")

# Display processed image
plt.imshow(image, cmap="gray")
plt.title(
    f"Prediction: {predicted_digit} "
    f"({confidence:.2f}%)"
)
plt.axis("off")
plt.show()
