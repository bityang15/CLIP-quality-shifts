import random
from io import BytesIO

import numpy as np
import pytest
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

from course_eval.common import REPO, read_json
from course_eval.corruptions import (SEVERITIES, corrupt, image_seed, parameters,
                                     quantize, standard_noise)
from course_eval.preprocessing import CourseTransform, historical_transform

CONDITIONS = [(name, level) for name in SEVERITIES for level in (1, 2, 3)]


@pytest.fixture
def rgb():
    return np.random.Generator(np.random.PCG64(123)).integers(0, 256, (224, 224, 3), dtype=np.uint8)


@pytest.mark.parametrize("corruption,level", [("clean", 0)] + CONDITIONS)
def test_uint8_rgb_contract_and_determinism(rgb, corruption, level):
    original = rgb.copy()
    first = corrupt(rgb, corruption, level, dataset="dtd", image_id="dtd/images/test.jpg")
    second = corrupt(rgb, corruption, level, dataset="dtd", image_id="dtd/images/test.jpg")
    assert first.shape == (224, 224, 3)
    assert first.dtype == np.uint8
    assert first.flags.c_contiguous
    assert first.tobytes() == second.tobytes()
    np.testing.assert_array_equal(rgb, original)


@pytest.mark.parametrize("corruption,level", CONDITIONS)
def test_same_pixels_for_all_methods_and_seeds(rgb, corruption, level):
    expected = corrupt(rgb, corruption, level, dataset="dtd", image_id="test.jpg")
    for method in ("clip", "maple", "tcpt", "promptsrc"):
        for seed in (1, 2, 3):
            actual = corrupt(rgb, corruption, level, dataset="dtd", image_id="test.jpg")
            assert actual.tobytes() == expected.tobytes(), (method, seed)


def test_noise_reuses_standard_normal_field(rgb):
    field = standard_noise(rgb.shape, "dtd", "test.jpg")
    for level, std in enumerate(SEVERITIES["gaussian_noise"], 1):
        expected = quantize(rgb.astype(np.float64) / 255.0 + std * field)
        actual = corrupt(rgb, "gaussian_noise", level, dataset="dtd", image_id="test.jpg")
        np.testing.assert_array_equal(actual, expected)
    assert image_seed("dtd", "test.jpg") != image_seed("dtd", "other.jpg")
    assert image_seed("dtd", "test.jpg") != image_seed("oxford_flowers", "test.jpg")
    assert image_seed("dtd", "test.jpg") != image_seed("dtd", "test.jpg", "gaussian_blur")


def test_noise_does_not_touch_global_random_states(rgb):
    numpy_before = np.random.get_state()
    python_before = random.getstate()
    torch_before = torch.get_rng_state().clone()
    for level in (1, 2, 3):
        corrupt(rgb, "gaussian_noise", level, dataset="dtd", image_id="test.jpg")
    numpy_after = np.random.get_state()
    assert numpy_before[0] == numpy_after[0]
    np.testing.assert_array_equal(numpy_before[1], numpy_after[1])
    assert numpy_before[2:] == numpy_after[2:]
    assert python_before == random.getstate()
    assert torch.equal(torch_before, torch.get_rng_state())


@pytest.mark.parametrize("level", (1, 2, 3))
def test_blur_is_spatial_only_with_fixed_boundary(level):
    image = np.zeros((224, 224, 3), dtype=np.uint8)
    image[0, 0, 0] = 255
    sigma = SEVERITIES["gaussian_blur"][level - 1]
    actual = corrupt(image, "gaussian_blur", level, dataset="dtd", image_id="test.jpg")
    expected = quantize(gaussian_filter(image.astype(np.float64) / 255.0,
                                        sigma=(sigma, sigma, 0), mode="reflect", truncate=4.0))
    np.testing.assert_array_equal(actual, expected)
    assert not actual[:, :, 1:].any()


@pytest.mark.parametrize("level", (1, 2, 3))
def test_gamma_formula(rgb, level):
    gamma = SEVERITIES["gamma_darkening"][level - 1]
    actual = corrupt(rgb, "gamma_darkening", level, dataset="dtd", image_id="test.jpg")
    np.testing.assert_array_equal(actual, quantize((rgb.astype(np.float64) / 255.0) ** gamma))
    assert np.all(actual <= rgb)


@pytest.mark.parametrize("level", (1, 2, 3))
def test_jpeg_matches_one_pillow_round_trip(rgb, level):
    with BytesIO() as stream:
        Image.fromarray(rgb).save(stream, format="JPEG", quality=SEVERITIES["jpeg_compression"][level - 1],
                                  subsampling=2, optimize=False, progressive=False)
        stream.seek(0)
        with Image.open(stream) as image:
            expected = np.array(image.convert("RGB"))
    actual = corrupt(rgb, "jpeg_compression", level, dataset="dtd", image_id="test.jpg")
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("shape", [(333, 501), (501, 333), (224, 224), (17, 29), (225, 224)])
def test_clean_is_exact_historical_preprocessing(shape):
    generator = np.random.Generator(np.random.PCG64(3))
    image = Image.fromarray(generator.integers(0, 256, (*shape, 3), dtype=np.uint8))
    reference = historical_transform()(image)
    actual = CourseTransform("dtd")(image, "test.jpg")
    assert torch.equal(actual, reference)
    assert actual.dtype == torch.float32 and tuple(actual.shape) == (3, 224, 224)


@pytest.mark.parametrize("corruption,level", CONDITIONS)
def test_corruption_is_after_crop_before_tensor_and_normalize(rgb, corruption, level):
    image = Image.fromarray(np.pad(rgb, ((11, 33), (51, 17), (0, 0)), mode="reflect"))
    transform = CourseTransform("dtd", corruption, level)
    cropped = np.array(transform.spatial(image))
    degraded = corrupt(cropped, corruption, level, dataset="dtd", image_id="test.jpg")
    expected = transform.tensor(Image.fromarray(degraded))
    assert torch.equal(transform(image, "test.jpg"), expected)


@pytest.mark.parametrize("image", [np.zeros((224, 224, 3), dtype=np.float32),
                                   np.zeros((224, 224), dtype=np.uint8),
                                   np.zeros((224, 224, 4), dtype=np.uint8)])
def test_rejects_wrong_input(image):
    with pytest.raises((TypeError, ValueError)):
        corrupt(image, "gaussian_noise", 1, dataset="dtd", image_id="test.jpg")


@pytest.mark.parametrize("name,level", [("clean", 1), ("gaussian_noise", 0),
                                        ("gaussian_noise", 4), ("unknown", 1)])
def test_rejects_invalid_condition(name, level):
    with pytest.raises(ValueError):
        parameters(name, level)


def test_protocol_matches_implementation():
    protocol = read_json(REPO / "course_eval" / "protocol_v1.json")
    assert protocol["corruptions"] == {name: list(values) for name, values in SEVERITIES.items()}
