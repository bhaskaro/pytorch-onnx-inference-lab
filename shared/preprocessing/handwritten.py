"""Preprocessing retained from the working predict_custom_v2.py script."""
import numpy as np
import torch
from PIL import Image, ImageOps


def preprocess_image(path):
    """Return the centered image and a float32 [1,1,28,28] tensor in [0,1]."""
    with Image.open(path) as source:
        image = source.convert("L")
    pixels = np.asarray(image)
    border = np.concatenate((pixels[0, :], pixels[-1, :], pixels[:, 0], pixels[:, -1]))
    if np.median(border) > 127:
        image = ImageOps.invert(image)
    image = image.point(lambda p: 0 if p < 40 else p)
    bbox = image.getbbox()
    if bbox is None:
        raise ValueError("No digit detected in image")
    image = image.crop(bbox)
    width, height = image.size
    scale = 20.0 / max(width, height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(image, ((28 - new_width) // 2, (28 - new_height) // 2))
    array = np.asarray(canvas, dtype=np.float32).copy() / 255.0
    return canvas, torch.from_numpy(array).unsqueeze(0).unsqueeze(0)
