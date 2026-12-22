"""Inference harness using archived models, checkpoint loaders and raw exporter.

Trainer construction is deliberately bypassed. No optimizer, scheduler, training
loader or training entry point is created by this module.
"""

import contextlib
import hashlib
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .common import (REPO, WORK, classnames, historical_prediction, read_json,
                     sample_manifest, sha256, versions, write_json)
from .corruptions import image_seed, parameters
from .metrics import metrics
from .preprocessing import CourseTransform


def historical_modules():
    for path in (REPO / "code" / "Dassl.pytorch", WORK):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import experiment
    from trainers import maple, promptsrc, zsclip
    experiment.ROOT = REPO
    return experiment, {"maple": maple, "tcpt": maple, "promptsrc": promptsrc, "clip": zsclip}


def configuration(dataset, method, seed, group, output):
    import yaml
    from yacs.config import CfgNode
    history = historical_prediction(dataset, method, seed, group)
    reference = read_json(history / "metadata.json")
    config_path = (history.parent / "config.yaml" if method == "clip" else
                   history.parent.parent / f"eval_test_{group}" / "config.yaml")
    if sha256(config_path) != reference["config_sha256"]:
        raise ValueError(f"Archived config hash mismatch: {config_path}")
    cfg = CfgNode(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    cfg.DATASET.ROOT = str(REPO / "datasets")
    cfg.DATASET.SUBSAMPLE_CLASSES = group
    cfg.SEED = seed
    cfg.OUTPUT_DIR = str(output)
    cfg.EXPERIMENT.EXPORT_DIR = str(output)
    cfg.DATALOADER.NUM_WORKERS = 0
    cfg.freeze()
    return cfg, reference, config_path


def checkpoint_path(dataset, method, seed, reference):
    if method == "clip":
        path = REPO / "weights" / "ViT-B-16.pt"
    else:
        candidates = [item for item in read_json(REPO / "records" / "checkpoints.json")
                      if item["path"].startswith(f"outputs/B/{dataset}/{method}/seed{seed}/")]
        if len(candidates) != 1:
            raise ValueError("Expected exactly one fixed historical checkpoint")
        path = REPO / candidates[0]["path"]
    if sha256(path) != reference["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash mismatch: {path}")
    return path


class InferenceHarness:
    def __init__(self, dataset, method, seed, group, output, device="cuda:0"):
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required for historical FP16 consistency checks")
        self.cfg, self.reference, self.historical_config = configuration(dataset, method, seed, group, output)
        self.dataset_key, self.method = dataset, method
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.dm = SimpleNamespace(dataset=SimpleNamespace(classnames=classnames(dataset, group)))
        self.config_sha256 = hashlib.sha256(self.cfg.dump().encode("utf-8")).hexdigest()
        self.checkpoint = checkpoint_path(dataset, method, seed, self.reference)
        self.experiment_checkpoint = self.checkpoint if method != "clip" else None
        self.experiment, modules = historical_modules()
        self.module = modules[method]
        pretrained = REPO / "weights" / "ViT-B-16.pt"
        expected_pretrained = read_json(REPO / "records" / "config_manifest.json")["pretrained_sha256"]
        if sha256(pretrained) != expected_pretrained:
            raise ValueError("Pretrained ViT-B/16 hash mismatch")
        from clip import clip
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        # Existing model constructors load this verified local weight file.
        # The patch lives only within this construction and never downloads.
        with torch.no_grad(), patch.object(clip, "_download", return_value=str(pretrained)):
            if method == "clip":
                self.module.ZeroshotCLIP.build_model(self)
                self._models = {"CLIP": self.model}
            else:
                backbone = self.module.load_clip_to_cpu(self.cfg)
                self.model = self.module.CustomCLIP(self.cfg, self.dm.dataset.classnames, backbone).to(self.device)
                name = "VLPromptLearner" if method == "promptsrc" else "MultiModalPromptLearner"
                self._models = {name: self.model}
                trainer = self.module.PromptSRC if method == "promptsrc" else self.module.MaPLe
                trainer.load_model(self, str(self.checkpoint.parent.parent), epoch=self.cfg.OPTIM.MAX_EPOCH)
        self.model.eval().requires_grad_(False)
        from dassl.evaluation.evaluator import Classification
        self.evaluator = Classification(self.cfg)
        torch.cuda.synchronize()
        self.initialization_seconds = time.perf_counter() - started
        self.initialization_peak_memory_gib = torch.cuda.max_memory_allocated() / 1024**3

    def get_model_names(self):
        return list(self._models)

    def set_model_mode(self, mode="eval", names=None):
        if mode != "eval":
            raise ValueError("The course harness only supports evaluation mode")
        self.model.eval()

    def parse_batch_test(self, batch):
        return batch["img"].to(self.device), batch["label"].to(self.device)

    def model_inference(self, images):
        if self.method == "clip":
            return self.module.ZeroshotCLIP.model_inference(self, images)
        return self.model(images)


class ManifestImages(Dataset):
    def __init__(self, dataset, rows, corruption, level, cfg, data_root=None):
        self.dataset = dataset
        self.rows = rows
        self.root = Path(data_root) if data_root else REPO / "datasets"
        self.transform = CourseTransform(dataset, corruption, level, cfg)
        self.input_records = []
        self.source_images = read_json(REPO / "records" / "data_manifest.json")["datasets"][dataset]["images"]
        self.input_hashes = {}
        for row in rows:
            path = (self.root / row["image_id"]).resolve()
            if not path.is_relative_to(self.root.resolve()):
                raise ValueError("image_id escapes dataset root")
            digest = sha256(path)
            if digest != self.source_images[row["image_id"]]["sha256"]:
                raise ValueError(f"Source image hash mismatch: {row['image_id']}")
            self.input_hashes[row["image_id"]] = digest

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from dassl.utils import read_image
        row = self.rows[index]
        path = self.root / row["image_id"]
        image = read_image(str(path))
        rgb = self.transform.rgb(image, row["image_id"])
        if self.transform.corruption == "clean":
            tensor = self.transform(image, row["image_id"])
        else:
            from PIL import Image
            tensor = self.transform.tensor(Image.fromarray(rgb))
        self.input_records.append({
            "image_id": row["image_id"], "source_sha256": self.input_hashes[row["image_id"]],
            "rgb_uint8_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
            "tensor_sha256": hashlib.sha256(tensor.numpy().tobytes()).hexdigest(),
            "noise_seed": (image_seed(self.dataset, row["image_id"])
                           if self.transform.corruption == "gaussian_noise" else None),
        })
        return {"img": tensor, "label": row["label"], "impath": str(path)}


def export(harness, output, corruption, level, *, rows=None, data_root=None):
    """Full exports call ExperimentMixin.test unchanged, then add course metadata.

    Bounded pilot exports retain the historical NPZ schema and metric functions.
    """
    started = time.perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest_path, full_rows = sample_manifest(harness.dataset_key, harness.cfg.SEED,
                                               harness.cfg.DATASET.SUBSAMPLE_CLASSES)
    full = rows is None
    selected = full_rows if full else rows
    dataset = ManifestImages(harness.dataset_key, selected, corruption, level, harness.cfg, data_root)
    cfg = harness.cfg.clone()
    cfg.defrost()
    cfg.EXPERIMENT.EXPORT_DIR = str(output)
    cfg.OUTPUT_DIR = str(output)
    cfg.DATASET.ROOT = str(dataset.root)
    cfg.freeze()
    harness.cfg = cfg
    harness.config_sha256 = hashlib.sha256(cfg.dump().encode("utf-8")).hexdigest()
    harness.test_loader = DataLoader(dataset, batch_size=cfg.DATALOADER.TEST.BATCH_SIZE,
                                    shuffle=False, num_workers=0, drop_last=False)
    harness.val_loader = None
    with torch.no_grad():
        if full:
            harness.experiment.ExperimentMixin.test(harness)
            historical_metadata = read_json(output / "metadata.json")
        else:
            historical_metadata = export_subset(harness, output)
    additions = dict(
        protocol_version="1.0", corruption=corruption, level=level,
        parameters=parameters(corruption, level), software=versions(),
        historical_config_sha256=sha256(harness.historical_config),
        historical_config_path=harness.historical_config.relative_to(REPO).as_posix(),
        sample_scope="full" if full else "subset", sample_manifest_sha256=sha256(manifest_path),
        initialization_seconds=harness.initialization_seconds,
        initialization_peak_memory_gib=harness.initialization_peak_memory_gib,
        export_wall_seconds=time.perf_counter() - started,
        peak_reserved_memory_gib=torch.cuda.max_memory_reserved() / 1024**3,
        sample_records=dataset.input_records,
    )
    combined = {**historical_metadata, **additions}
    # Keep the original exporter metadata and make the enriched file the public index.
    (output / "metadata.json").rename(output / "historical_export_metadata.json")
    write_json(output / "metadata.json", combined)
    with (output / "effective_config.yaml").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(cfg.dump())
    return combined


def export_subset(harness, output):
    predictions, labels, image_ids = [], [], []
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    for batch in harness.test_loader:
        images, target = harness.parse_batch_test(batch)
        logits = harness.model_inference(images).float()
        if not torch.isfinite(logits).all().item():
            raise ValueError("Non-finite logits")
        predictions.append(logits.cpu().numpy())
        labels.append(target.cpu().numpy())
        image_ids.extend(Path(path).relative_to(harness.cfg.DATASET.ROOT).as_posix()
                         for path in batch["impath"])
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    logits = np.concatenate(predictions).astype(np.float32)
    labels = np.concatenate(labels).astype(np.int64)
    names = harness.dm.dataset.classnames
    offline = metrics(logits, labels)
    logits64 = torch.tensor(logits, dtype=torch.float64)
    targets = torch.tensor(labels, dtype=torch.int64)
    confidence, predicted = logits64.softmax(1).max(1)
    bins = torch.clamp(torch.ceil(confidence * 10).long() - 1, 0, 9)
    confidence_sum = torch.bincount(bins, weights=confidence, minlength=10)
    correct_sum = torch.bincount(bins, weights=(predicted == targets).double(), minlength=10)
    online = dict(accuracy=100.0 * float((predicted == targets).double().mean()),
                  nll=torch.nn.functional.cross_entropy(logits64, targets).item(),
                  ece=100.0 * float((correct_sum - confidence_sum).abs().sum()) / len(targets))
    if any(abs(online[field] - offline[field]) > 1e-8 for field in ("accuracy", "ece", "nll")):
        raise ValueError("Pilot online/offline metric mismatch")
    with (output / "predictions.npz").open("xb") as stream:
        np.savez_compressed(stream, logits=logits, labels=labels,
                            image_ids=np.asarray(image_ids, dtype=np.str_),
                            classnames=np.asarray(names, dtype=np.str_))
    result = dict(
        dataset=harness.dataset_key, method=harness.method, seed=harness.cfg.SEED,
        run_id=(str(harness.checkpoint.parent.parent.relative_to(REPO))
                if harness.method != "clip" else "frozen_clip"),
        candidate_group=harness.cfg.DATASET.SUBSAMPLE_CLASSES, split="test",
        checkpoint=str(harness.checkpoint), checkpoint_sha256=sha256(harness.checkpoint),
        config_sha256=harness.config_sha256, classnames=names, n=len(labels), classes=len(names),
        raw_logit_scale=True, logits_dtype="float32", evaluation_seconds=elapsed,
        peak_memory_gib=torch.cuda.max_memory_allocated() / 1024**3,
        peak_reserved_memory_gib=torch.cuda.max_memory_reserved() / 1024**3,
        text_template=(harness.module.CUSTOM_TEMPLATES[harness.cfg.DATASET.NAME]
                       if harness.method == "clip" else None),
        online=online, offline=offline, online_offline_check=True,
        predictions_sha256=sha256(output / "predictions.npz"),
        data_manifest_sha256=sha256(REPO / "records" / "data_manifest.json"),
    )
    write_json(output / "metadata.json", result)
    return result


@contextlib.contextmanager
def restored_model(*args, **kwargs):
    harness = None
    try:
        harness = InferenceHarness(*args, **kwargs)
        yield harness
    finally:
        del harness
        torch.cuda.empty_cache()
