"""Sprint 04 interfaces for the VisDrone engineering smoke test."""

from __future__ import annotations

import hashlib
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import DeformableDetrConfig, DeformableDetrForObjectDetection

from src.datasets.visdrone_resize import resized_shape

WEIGHTS_SHA256 = "773525d5821de224f8f30c33377b7a795d7863e08522698200d3217d3f2a41bb"
WEIGHTS_REVISION = "767268603ca0cb0bfe326fa87277f19c419566ef"
BACKBONE = "resnet50.a1_in1k"
NUM_CLASSES = 10


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _check_ids(labels: torch.Tensor, first: int) -> None:
    if labels.dtype != torch.int64 or labels.ndim != 1:
        raise TypeError("Expected a vector of int64 foreground labels")
    if ((labels < first) | (labels >= first + NUM_CLASSES)).any():
        raise ValueError(f"Foreground IDs must be in [{first}, {first + 9}]")


def to_model(category_ids: torch.Tensor) -> torch.Tensor:
    _check_ids(category_ids, 1)
    return category_ids - 1


def to_visdrone(labels: torch.Tensor) -> torch.Tensor:
    _check_ids(labels, 0)
    return labels + 1


def smoke_indices(images: list[dict], seed: int) -> list[int]:
    """Random order, sampled without replacement from stable COCO image IDs."""
    order = sorted(range(len(images)), key=lambda i: images[i]["id"])
    return random.Random(seed).sample(order, math.ceil(len(order) / 20))


def prepare(image, target, longest: int):
    """Resize once. Keep ignored regions out of the foreground criterion."""
    if image.ndim != 3 or image.shape[0] != 3 or not image.is_floating_point():
        raise ValueError("Expected a floating-point RGB tensor in CHW order")
    _, height, width = image.shape
    if target["orig_size"].tolist() != [height, width]:
        raise ValueError("Image was transformed without updating target geometry")
    w, h = resized_shape(width, height, longest)
    pixels = F.interpolate(
        image[None], (h, w), mode="bilinear", align_corners=False, antialias=True
    )
    mean = pixels.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = pixels.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    xyxy = target["boxes"]
    if xyxy.ndim != 2 or xyxy.shape[1] != 4 or not xyxy.is_floating_point():
        raise ValueError("Expected floating-point XYXY boxes of shape (N, 4)")
    scale = xyxy.new_tensor([w / width, h / height] * 2)
    scaled = xyxy * scale
    lo, hi = scaled.chunk(2, dim=-1)
    if not torch.isfinite(scaled).all() or (hi <= lo).any():
        raise ValueError("Invalid positive boxes")
    boxes = torch.cat([(lo + hi) / 2, hi - lo], dim=-1)
    labels = to_model(target["labels"])
    if len(labels) != len(boxes):
        raise ValueError("Expected one class per box")
    return (pixels - mean) / std, {
        "class_labels": labels,
        "boxes": boxes / boxes.new_tensor([w, h, w, h]),
    }


def decode(logits, boxes, original_hw):
    """Return one top-scoring foreground class per query for diagnostics only."""
    if logits.ndim != 2 or logits.shape[1] != NUM_CLASSES:
        raise ValueError("Expected ten foreground logits per query")
    if boxes.shape != (len(logits), 4):
        raise ValueError("Expected one CXCYWH box per query")
    if not torch.isfinite(logits).all() or not torch.isfinite(boxes).all():
        raise FloatingPointError("Non-finite prediction")
    scores, labels = logits.float().sigmoid().max(dim=-1)
    h, w = original_hw
    center, size = boxes.float().chunk(2, dim=-1)
    xyxy = torch.cat((center - size / 2, center + size / 2), dim=-1)
    xyxy = xyxy.clamp(0, 1) * boxes.new_tensor([w, h, w, h], dtype=torch.float32)
    return scores, to_visdrone(labels), xyxy


def build_detector(weights: Path, queries: int):
    """Install verified weights *after* the detector's initialization pass."""
    if sha256(weights) != WEIGHTS_SHA256:
        raise ValueError("Unexpected ResNet-50 checkpoint SHA-256")
    config = DeformableDetrConfig(
        backbone=BACKBONE,
        use_timm_backbone=True,
        use_pretrained_backbone=False,  # Load offline below after post_init.
        num_labels=NUM_CLASSES,
        num_queries=queries,
        num_feature_levels=4,
        encoder_layers=3,
        decoder_layers=3,
        d_model=128,
        encoder_ffn_dim=512,
        decoder_ffn_dim=512,
        disable_custom_kernels=True,
        auxiliary_loss=False,
    )
    model = DeformableDetrForObjectDetection(config)
    backbone = model.model.backbone.conv_encoder.model
    with safe_open(weights, framework="pt", device="cpu") as source:
        expected = {key: source.get_tensor(key) for key in backbone.state_dict()}
        backbone.load_state_dict(expected, strict=True)
        if not all(
            torch.equal(t, expected[k]) for k, t in backbone.state_dict().items()
        ):
            raise RuntimeError("Backbone tensors differ from the pinned weights")
    return model, len(expected)
