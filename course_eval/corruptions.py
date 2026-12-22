"""Versioned RGB uint8 corruptions shared by every model and experiment seed."""

import hashlib
import json
from io import BytesIO

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from . import PROTOCOL_VERSION

SEVERITIES = {
    "gaussian_noise": (0.08, 0.18, 0.38),
    "gaussian_blur": (1, 3, 6),
    "gamma_darkening": (1.3, 1.8, 2.5),
    "jpeg_compression": (70, 40, 15),
}


def validate_rgb(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise TypeError("Corruption input must be a NumPy uint8 array")
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1:
        raise ValueError("Corruption input must have shape (height, width, 3)")


def parameters(corruption, level):
    if corruption == "clean" and level == 0:
        return {}
    if corruption not in SEVERITIES or type(level) is not int or level not in (1, 2, 3):
        raise ValueError("Expected clean/L0 or a registered corruption/L1-L3")
    strength = SEVERITIES[corruption][level - 1]
    definitions = {
        "gaussian_noise": {"std": strength, "mean": 0.0, "rng": "PCG64",
                           "shared_standard_normal_across_levels": True},
        "gaussian_blur": {"sigma": [strength, strength, 0], "mode": "reflect",
                          "truncate": 4.0},
        "gamma_darkening": {"gamma": strength},
        "jpeg_compression": {"quality": strength, "subsampling": 2,
                             "optimize": False, "progressive": False, "round_trips": 1},
    }
    return definitions[corruption]


def image_seed(dataset, image_id, corruption="gaussian_noise"):
    """Exclude model, experiment seed and severity from the noise identity."""
    if not dataset or not image_id or "\\" in image_id:
        raise ValueError("Use a dataset key and a nonempty POSIX image_id")
    identity = ["clip-course-robustness", PROTOCOL_VERSION, dataset, image_id, corruption]
    payload = json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def standard_noise(shape, dataset, image_id):
    generator = np.random.Generator(np.random.PCG64(image_seed(dataset, image_id)))
    return generator.standard_normal(shape, dtype=np.float64)


def quantize(image):
    """Clip to [0, 1], round to nearest integer (ties to even), then uint8."""
    return np.ascontiguousarray(np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8))


def corrupt(image, corruption, level, *, dataset, image_id):
    validate_rgb(image)
    settings = parameters(corruption, level)
    if corruption == "clean":
        return image.copy()
    if corruption == "jpeg_compression":
        with BytesIO() as stream:
            Image.fromarray(image).save(
                stream, format="JPEG", quality=settings["quality"], subsampling=2,
                optimize=False, progressive=False,
            )
            stream.seek(0)
            with Image.open(stream) as decoded:
                return np.array(decoded.convert("RGB"), dtype=np.uint8, copy=True)
    normalized = image.astype(np.float64) / 255.0
    if corruption == "gaussian_noise":
        normalized = normalized + settings["std"] * standard_noise(image.shape, dataset, image_id)
    elif corruption == "gaussian_blur":
        normalized = gaussian_filter(normalized, sigma=settings["sigma"],
                                     mode="reflect", truncate=4.0)
    else:
        normalized = normalized ** settings["gamma"]
    return quantize(normalized)
