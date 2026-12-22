"""Read-only archive access and exclusive writes in the course namespace."""

import hashlib
import importlib.metadata
import json
import platform
import re
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
WORK = REPO / "code" / "PromptSRC_expB"
DATASETS = ("dtd", "oxford_flowers")
METHODS = ("clip", "maple", "tcpt", "promptsrc")
GROUPS = ("base", "new")
SEEDS = (1, 2, 3)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def new_run(run_id, repo=REPO):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", run_id):
        raise ValueError("run-id must be a single ASCII filename component")
    repo = Path(repo).resolve()
    namespace = repo / "outputs" / "course_robustness_v1"
    destination = namespace / run_id
    if not destination.resolve().is_relative_to(repo / "outputs" / "course_robustness_v1"):
        raise ValueError("Output escapes the course namespace")
    destination.mkdir(parents=True, exist_ok=False)
    return destination


def versions():
    result = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "scipy", "Pillow", "torch", "torchvision", "yacs", "ftfy"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    try:
        from PIL import features
        result["libjpeg"] = features.version("jpg")
        result["libjpeg_turbo"] = features.version("libjpeg_turbo")
    except ImportError:
        pass
    try:
        import torch
        result["cuda_runtime"] = torch.version.cuda
        result["cudnn"] = torch.backends.cudnn.version()
    except ImportError:
        pass
    return result


def source_hashes():
    files = list((REPO / "course_eval").rglob("*.py"))
    files += list(WORK.rglob("*.py"))
    files += list((REPO / "code" / "Dassl.pytorch" / "dassl").rglob("*.py"))
    files += [REPO / "course_eval" / "protocol_v1.json"]
    return {path.relative_to(REPO).as_posix(): sha256(path) for path in sorted(files)}


def historical_prediction(dataset, method, seed, group):
    if method == "clip":
        return REPO / "outputs" / "B" / "clip_reference" / dataset / group / "predictions"
    return (REPO / "outputs" / "B" / dataset / method / f"seed{seed}" / "attempt01"
            / "predictions" / f"test_{group}")


def sample_manifest(dataset, seed, group):
    path = REPO / "records" / "manifests" / dataset / f"seed{seed}" / f"test_{group}.json"
    return path, read_json(path)


def classnames(dataset, group):
    mapping = read_json(REPO / "records" / "manifests" / dataset / "classes.json")[group]
    if [row["label"] for row in mapping] != list(range(len(mapping))):
        raise ValueError("Archived candidate labels are not contiguous")
    return [row["classname"] for row in mapping]


def load_predictions(directory, verify=True):
    directory = Path(directory)
    metadata = read_json(directory / "metadata.json")
    path = directory / "predictions.npz"
    if verify and sha256(path) != metadata["predictions_sha256"]:
        raise ValueError(f"Prediction hash mismatch: {path}")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    logits, labels = arrays["logits"], arrays["labels"]
    if logits.dtype != np.float32 or logits.shape != (metadata["n"], metadata["classes"]):
        raise ValueError("Invalid logits dtype or shape")
    if labels.dtype != np.int64 or labels.shape != (len(logits),):
        raise ValueError("Invalid labels dtype or shape")
    if arrays["classnames"].tolist() != metadata["classnames"]:
        raise ValueError("Candidate class order differs from metadata")
    if len(set(arrays["image_ids"].tolist())) != len(labels):
        raise ValueError("Duplicate image_id")
    return arrays, metadata
