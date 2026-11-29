import numpy as np
import onnx
import pytest
import torch
from PIL import Image

from shared.models import DigitClassifier, load_model
from shared.preprocessing import preprocess_image
from shared.utils.paths import DYNAMIC_ONNX, SAMPLE, STATIC_ONNX, WEIGHTS
from shared.utils.runtime import onnx_session


def test_preprocessing_and_sample_prediction(tmp_path):
    canvas, tensor = preprocess_image(SAMPLE)
    assert canvas.size == (28, 28)
    assert tensor.shape == (1, 1, 28, 28)
    assert tensor.dtype == torch.float32
    assert 0 <= tensor.min() <= tensor.max() <= 1
    with torch.inference_mode():
        assert load_model(WEIGHTS)(tensor).argmax(1).item() == 9
    blank = tmp_path / "blank.png"
    Image.new("L", (28, 28), 255).save(blank)
    with pytest.raises(ValueError, match="No digit"):
        preprocess_image(blank)


def test_model_output_shapes():
    model = DigitClassifier().eval()
    with torch.inference_mode():
        for batch in (1, 32, 1024):
            assert model(torch.zeros(batch, 1, 28, 28)).shape == (batch, 10)


@pytest.mark.parametrize("path,batches", [(STATIC_ONNX, (1,)), (DYNAMIC_ONNX, (1, 32, 128))])
def test_onnx_matches_existing_weights(path, batches):
    onnx.checker.check_model(onnx.load(str(path)))
    session = onnx_session(path, "CPUExecutionProvider")
    model = load_model(WEIGHTS)
    _, sample = preprocess_image(SAMPLE)
    with torch.inference_mode():
        for batch in batches:
            inputs = sample.repeat(batch, 1, 1, 1)
            result = session.run(None, {session.get_inputs()[0].name: inputs.numpy()})[0]
            assert result.shape == (batch, 10)
            np.testing.assert_allclose(result, model(inputs).numpy(), rtol=1e-4, atol=1e-5)
            assert result.argmax(axis=1).tolist() == [9] * batch
