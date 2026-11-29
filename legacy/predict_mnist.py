import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
import random

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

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

# Load one test image
test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=False,
    transform=transforms.ToTensor()
)

index = random.randint(0, len(test_dataset) - 1)
image, actual_digit = test_dataset[index]

# image, actual_digit = test_dataset[0] # test_dataset[0]  contains the number 7, so we can use it to test our model

input_tensor = image.unsqueeze(0).to(device)

# Perform inference
with torch.inference_mode():
    output = model(input_tensor)
    probabilities = torch.softmax(output, dim=1)

    predicted_digit = probabilities.argmax(dim=1).item()
    confidence = probabilities.max().item() * 100

print("Actual digit:", actual_digit)
print("Predicted digit:", predicted_digit)
print(f"Confidence: {confidence:.2f}%")

# Display image
plt.imshow(image.squeeze(), cmap="gray")
plt.title(f"Predicted: {predicted_digit}")
plt.show()