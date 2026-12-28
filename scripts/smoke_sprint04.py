"""Run a single VisDrone epoch on a fixed 5% sample, then evaluate and profile."""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import statistics
import sys
import time
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import try_to_load_from_cache
from torch.utils.tensorboard import SummaryWriter
from transformers.loss.loss_deformable_detr import DeformableDetrForObjectDetectionLoss

# VS Code's "Run Python File" places scripts/ on sys.path instead of the repo.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.visdrone import VisDroneCocoDataset
from src.sprint04 import (
    BACKBONE,
    WEIGHTS_REVISION,
    WEIGHTS_SHA256,
    build_detector,
    decode,
    prepare,
    sha256,
    smoke_indices,
)
from src.utils.profile import profile_after_eval

ROOT = Path(__file__).resolve().parents[1]
SEED = 2025
QUERIES = 320
ACCUM = 4
LR = 0.0002
HASHES = {
    "train": "dabbcb80b9ea6da0a92109139832f2ac2d673c4bd8220d82c2b74a5f49f307f0",
    "val": "8a34c6136a674d5ba2ad405ecb5694429dfad09196494d60d03f35b43645e386",
}


def record(file: Path, data: dict):
    file.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def dataset(root, split):
    path = root / "coco_final" / "annotations" / f"instances_visdrone_{split}.json"
    if sha256(path) != HASHES[split]:
        raise ValueError(f"Unexpected {split} JSON. Check the Sprint 03 conversion.")
    ds = VisDroneCocoDataset(path, root / f"VisDrone2019-DET-{split}" / "images")
    indices = smoke_indices(ds.images, SEED)
    counts = [len(ds.annotations_by_image[ds.images[i]["id"]]) for i in indices]
    if max(counts) > QUERIES:
        raise ValueError("More positives than queries in this smoke subset")
    print(split, "images", len(indices), "positives", sum(counts), "max", max(counts))
    return ds, indices


def batch(ds, idx, longest):
    image, target = ds[idx]
    x, y = prepare(image, target, longest)
    return x.cuda(), [{key: tensor.cuda() for key, tensor in y.items()}], target


def forward(model, x, targets):
    with torch.autocast("cuda", dtype=torch.float16):
        out = model(pixel_values=x)
    # Keep the Hungarian log costs, GIoU and focal loss in FP32.
    loss, parts, _ = DeformableDetrForObjectDetectionLoss(
        out.logits.float(), targets, x.device, out.pred_boxes.float(), model.config
    )
    if not torch.isfinite(loss).item():
        raise FloatingPointError("Non-finite detection loss")
    return loss, parts, out


def peaks():
    torch.cuda.synchronize()
    return {
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def train(model, subset, longest, output, writer, deadline):
    ds, indices = subset
    groups = [[], []]
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            groups[int(name.startswith("model.backbone."))].append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": groups[0], "lr": LR}, {"params": groups[1], "lr": LR / 10}],
        weight_decay=1e-4,
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    loss_trace = []
    updates = 0
    with (output / "train.csv").open("x", newline="", encoding="utf8") as stream:
        log = csv.writer(stream)
        log.writerow(
            [
                "step",
                "image_id",
                "height",
                "width",
                "targets",
                "loss",
                "ce",
                "bbox",
                "giou",
                "updates",
                "scale",
                "elapsed_s",
            ]
        )
        for step, idx in enumerate(indices, 1):
            if time.perf_counter() >= deadline:
                raise TimeoutError("Sprint 04 GPU time limit")
            x, target, info = batch(ds, idx, longest)
            loss, parts, out = forward(model, x, target)
            del out
            group_size = min(ACCUM, len(indices) - ((step - 1) // ACCUM) * ACCUM)
            scaler.scale(loss / group_size).backward()
            if step % ACCUM == 0 or step == len(indices):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
                before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                updates += int(scaler.get_scale() >= before)
                optimizer.zero_grad(set_to_none=True)
            value = loss.item()
            loss_trace.append(value)
            writer.add_scalar("train/loss", value, step)
            log.writerow(
                [
                    step,
                    info["image_id"].item(),
                    *x.shape[-2:],
                    len(target[0]["boxes"]),
                    value,
                    parts["loss_ce"].item(),
                    parts["loss_bbox"].item(),
                    parts["loss_giou"].item(),
                    updates,
                    scaler.get_scale(),
                    time.perf_counter() - started,
                ]
            )
            if step == 1 or step % 20 == 0 or step == len(indices):
                stream.flush()
                print(
                    "step",
                    step,
                    "mean_last_20",
                    round(statistics.mean(loss_trace[-20:]), 4),
                    "updates",
                    updates,
                    "peak_MiB",
                    torch.cuda.max_memory_allocated() // 2**20,
                )
    metrics = peaks()
    first, last = [
        statistics.mean(chunk) for chunk in (loss_trace[:50], loss_trace[-50:])
    ]
    metrics.update(
        images=len(indices),
        updates=updates,
        seconds=time.perf_counter() - started,
        mean_loss=statistics.mean(loss_trace),
        first50=first,
        last50=last,
        first50_median=statistics.median(loss_trace[:50]),
        last50_median=statistics.median(loss_trace[-50:]),
        loss_decreased=last < first,
        skipped_updates=math.ceil(len(indices) / ACCUM) - updates,
    )
    return metrics


@torch.no_grad()
def evaluate(model, subset, longest, output, writer, deadline):
    """Diagnostic eval loss and top prediction per image. No official AP."""
    ds, indices = subset
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    losses = []
    with (output / "eval.csv").open("x", newline="", encoding="utf8") as stream:
        log = csv.writer(stream)
        log.writerow(
            [
                "image_id",
                "targets",
                "loss",
                "top_category_id",
                "top_score",
                "x1",
                "y1",
                "x2",
                "y2",
            ]
        )
        for idx in indices:
            if time.perf_counter() >= deadline:
                raise TimeoutError("Sprint 04 GPU time limit")
            x, target, info = batch(ds, idx, longest)
            if not losses:
                example = x
                example_id = info["image_id"].item()
            loss, _, out = forward(model, x, target)
            scores, labels, boxes = decode(
                out.logits[0], out.pred_boxes[0], info["orig_size"].tolist()
            )
            top = scores.argmax()
            losses.append(loss.item())
            log.writerow(
                [
                    info["image_id"].item(),
                    len(target[0]["boxes"]),
                    loss.item(),
                    labels[top].item(),
                    scores[top].item(),
                    *boxes[top].tolist(),
                ]
            )
            del out
    metrics = peaks()
    metrics.update(
        images=len(indices),
        seconds=time.perf_counter() - started,
        mean_loss=statistics.mean(losses),
        profile_image_id=example_id,
    )
    writer.add_scalar("val/loss", metrics["mean_loss"], 1)
    record(output / "eval.json", metrics)
    if time.perf_counter() >= deadline:
        raise TimeoutError("Sprint 04 GPU time limit before profiling")
    profile = profile_after_eval(
        model, example, output / "profile.csv", run_id=output.name, epoch=1
    )
    return metrics, profile


def run(args, output):
    start = time.perf_counter()
    deadline = start + 12 * 3600
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this GPU feasibility test")
    if version("transformers") != "4.57.6":
        raise RuntimeError("Use the reviewed Transformers implementation")
    if find_spec("kernels") is not None:
        raise RuntimeError("Use an environment without optional Hub kernels")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    free, total = torch.cuda.mem_get_info()
    print("free MiB:", free // 2**20, "total MiB:", total // 2**20)
    if free < 4 * 2**30:
        raise RuntimeError("Insufficient free VRAM. Check other GPU users.")
    weights = args.weights or try_to_load_from_cache(
        f"timm/{BACKBONE}", "model.safetensors", revision=WEIGHTS_REVISION
    )
    if not isinstance(weights, str | Path) or not Path(weights).is_file():
        raise FileNotFoundError("Pass --weights for the pinned local safetensors file")
    model, matched = build_detector(Path(weights), QUERIES)
    print("verified pretrained backbone tensors:", matched)
    config = {
        "seed": SEED,
        "longest": args.longest,
        "batch": 1,
        "accumulation": ACCUM,
        "train_fraction": 0.05,
        "val_fraction": 0.05,
        "epochs": 1,
        "amp": "fp16",
        "optimizer": "AdamW",
        "lr": LR,
        "backbone_lr": LR / 10,
        "weight_decay": 1e-4,
        "clip_norm": 0.1,
        "initial_grad_scale": 1024,
        "device": torch.cuda.get_device_name(),
        "total_bytes": total,
        "free_at_start_bytes": free,
        "python": platform.python_version(),
        "packages": {
            p: version(p)
            for p in (
                "torch",
                "torchvision",
                "timm",
                "transformers",
                "numpy",
                "scipy",
                "safetensors",
                "pillow",
                "tensorboard",
            )
        },
        "cuda": torch.version.cuda,
        "json_sha256": HASHES,
        "backbone_loaded_after_init": BACKBONE,
        "backbone_sha256": WEIGHTS_SHA256,
        "weight_revision": WEIGHTS_REVISION,
        "source_sha256": {
            path: sha256(ROOT / path)
            for path in (
                "scripts/smoke_sprint04.py",
                "src/sprint04.py",
                "src/datasets/visdrone.py",
                "src/datasets/visdrone_resize.py",
                "src/utils/profile.py",
            )
        },
        "verified_tensors": matched,
        "hub_kernels_available": False,
        "model_backend": "Transformers 4.57.6 PyTorch grid_sample",
        "detector": model.config.to_dict(),
    }
    record(output / "config.json", config)
    train_set = dataset(args.data_root, "train")
    val_set = dataset(args.data_root, "val")
    model.cuda()
    with SummaryWriter(str(output / "tensorboard")) as writer:
        metrics = train(model, train_set, args.longest, output, writer, deadline)
        print("train", metrics)
        record(output / "train.json", metrics)
        validation, profile = evaluate(
            model, val_set, args.longest, output, writer, deadline
        )
        print("eval", validation, "profile", profile)
    observed = profile["unsupported_operators"] + "|" + profile["counted_operators"]
    success = (
        metrics["loss_decreased"]
        and metrics["images"] == 324
        and validation["images"] == 28
        and metrics["updates"] == 81
        and profile["counted_flops"] > 0
        and profile["latency_ms"] > 0
        and "aten.grid_sampler_2d" in observed.split("|")
    )
    elapsed = time.perf_counter() - start
    success = success and elapsed < 12 * 3600
    record(
        output / "summary.json",
        {
            "smoke_pass": success,
            "train": metrics,
            "eval": validation,
            "wall_seconds": elapsed,
            "profile": profile,
        },
    )
    if not success:
        raise RuntimeError("Smoke acceptance failed. Inspect the saved loss trace.")
    print("Smoke PASS, elapsed seconds", elapsed)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "From the repository root: python -m scripts.smoke_sprint04 "
            "--data-root ../khai-tiny-object/data/VisDrone2019-DET --run-id smoke_new"
        ),
    )
    parser.add_argument(
        "--data-root", type=Path, required=True, help="VisDrone root with coco_final/"
    )
    parser.add_argument("--weights", type=Path, help="Local pinned model.safetensors")
    parser.add_argument("--longest", type=int, choices=(640, 512), default=640)
    parser.add_argument("--run-id", help="New results directory name (no overwrite)")
    if len(sys.argv) == 1:
        parser.print_help()
        return
    args = parser.parse_args()
    if args.run_id is None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        args.run_id = f"smoke_{args.longest}_seed{SEED}_{stamp}"
    if not args.run_id or not all(c.isalnum() or c in "-_" for c in args.run_id):
        parser.error("Choose a single, fresh run name")
    output = ROOT / "results" / "sprint04" / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    try:
        run(args, output)
    except Exception as exc:
        record(output / "failure.json", {"type": type(exc).__name__, "error": str(exc)})
        raise


if __name__ == "__main__":
    main()
