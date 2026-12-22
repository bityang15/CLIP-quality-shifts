"""Recreate Figure D inputs with the frozen CPU corruption implementation.

Run using env/course-v1/Scripts/python.exe. This script performs image operations.
The accepted formal metadata provides the authoritative pixel hashes.
"""

import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import PIL
import scipy
from PIL import Image
from PIL import features

from course_eval.corruptions import SEVERITIES, corrupt, parameters
from course_eval.common import read_json, sha256

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
ASSETS = OUT / "assets"


def main():
    ASSETS.mkdir(exist_ok=True)
    previous = read_json(ASSETS / "provenance.json") if (ASSETS / "provenance.json").exists() else None
    records = []
    for dataset, carrier_name in (("dtd", "dtd_sample1.png"), ("oxford_flowers", "oxford_flowers_sample1.png")):
        base = ROOT / "outputs/course_robustness_v1/formal-v1-confirmed-01/predictions" / dataset / "clip/seed1/base"
        metadata = read_json(base / "clean_L0/metadata.json")
        sample = metadata["sample_records"][0]
        asset = ASSETS / f"{dataset}_clean_L0.png"
        if asset.exists():
            with Image.open(asset) as image:
                crop = np.array(image.convert("RGB"), dtype=np.uint8)
        else:
            with Image.open(ROOT / "env/grid-preview" / carrier_name) as image:
                crop = np.array(image.convert("RGB").crop((0, 70, 224, 294)), dtype=np.uint8)
        assert crop.shape == (224, 224, 3)
        assert hashlib.sha256(crop.tobytes()).hexdigest() == sample["rgb_uint8_sha256"]
        with np.load(base / "clean_L0/predictions.npz", allow_pickle=False) as data:
            classname = str(data["classnames"][int(data["labels"][0])])
        carrier = ROOT / "env/grid-preview" / carrier_name
        carrier_sha = sha256(carrier) if carrier.exists() else next(
            row["carrier_sha256"] for row in previous["checks"] if row["dataset"] == dataset)
        conditions = [("clean", 0)] + [(name, level) for name in SEVERITIES for level in (1, 2, 3)]
        for corruption, level in conditions:
            rgb = corrupt(crop, corruption, level, dataset=dataset, image_id=sample["image_id"])
            formal_metadata_path = base / f"{corruption}_L{level}/metadata.json"
            formal = read_json(formal_metadata_path)
            expected = next(row for row in formal["sample_records"] if row["image_id"] == sample["image_id"])
            digest = hashlib.sha256(rgb.tobytes()).hexdigest()
            assert digest == expected["rgb_uint8_sha256"], (dataset, corruption, level)
            path = ASSETS / f"{dataset}_{corruption}_L{level}.png"
            Image.fromarray(rgb).save(path, format="PNG")
            records.append(dict(dataset=dataset, classname=classname, image_id=sample["image_id"],
                corruption=corruption, level=level, parameters=parameters(corruption, level),
                formal_metadata_path=formal_metadata_path.relative_to(ROOT).as_posix(),
                formal_metadata_sha256=sha256(formal_metadata_path), formal_predictions_sha256=formal["predictions_sha256"],
                formal_source_sha256=expected["source_sha256"], formal_rgb_uint8_sha256=digest,
                carrier_path=carrier.relative_to(ROOT).as_posix(), carrier_sha256=carrier_sha,
                recovered_clean_crop_box=[0, 70, 224, 294], asset=path.relative_to(OUT).as_posix(),
                asset_file_sha256=sha256(path)))
    record = dict(passed=True, source_run="formal-v1-confirmed-01", checked_images=len(records),
        selected_samples="First Base test image in the formal clip/seed1 export for each dataset",
        source="Bit-exact post-Resize/CenterCrop RGB restored from a lossless carrier, validated against formal metadata",
        operations="Frozen V1.0 corruptions on RGB uint8, before ToTensor/Normalize",
        software=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                      pillow=PIL.__version__, jpeg=features.version("jpg"),
                      libjpeg_turbo=features.version("libjpeg_turbo")),
        corruption_source_sha256=sha256(ROOT / "course_eval/corruptions.py"),
        checks=records)
    (ASSETS / "provenance.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Verified", len(records), "formal RGB hashes")


if __name__ == "__main__":
    main()
