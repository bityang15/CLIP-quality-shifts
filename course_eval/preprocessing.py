"""Insert corruptions between the archived spatial and tensor transforms."""

import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image

from .common import REPO
from .corruptions import corrupt, parameters


def historical_transform(cfg=None):
    sys.path.insert(0, str(REPO / "code" / "Dassl.pytorch"))
    from dassl.data.transforms import build_transform
    if cfg is None:
        cfg = SimpleNamespace(INPUT=SimpleNamespace(
            NO_TRANSFORM=False, TRANSFORMS=["normalize"], SIZE=[224, 224],
            INTERPOLATION="bicubic", PIXEL_MEAN=[0.48145466, 0.4578275, 0.40821073],
            PIXEL_STD=[0.26862954, 0.26130258, 0.27577711],
        ))
    transform = build_transform(cfg, is_train=False)
    names = [type(item).__name__ for item in transform.transforms]
    if names != ["Resize", "CenterCrop", "ToTensor", "Normalize"]:
        raise ValueError(f"Unexpected historical test pipeline: {names}")
    return transform


class CourseTransform:
    def __init__(self, dataset, corruption="clean", level=0, cfg=None):
        from torchvision.transforms import Compose
        parameters(corruption, level)
        self.dataset = dataset
        self.corruption = corruption
        self.level = level
        self.original = historical_transform(cfg)
        self.spatial = Compose(self.original.transforms[:2])
        self.tensor = Compose(self.original.transforms[2:])

    def rgb(self, image, image_id):
        if image.mode != "RGB":
            raise ValueError("Decode to RGB before the archived preprocessing pipeline")
        resized = np.array(self.spatial(image), dtype=np.uint8, copy=True)
        return corrupt(resized, self.corruption, self.level,
                       dataset=self.dataset, image_id=image_id)

    def __call__(self, image, image_id):
        if image.mode != "RGB":
            raise ValueError("Decode to RGB before the archived preprocessing pipeline")
        if self.corruption == "clean":
            return self.original(image)
        return self.tensor(Image.fromarray(self.rgb(image, image_id)))
