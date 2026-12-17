"""Validate a trained detector on a single- or multi-channel dataset.

Run from the ``detection/`` directory, for example:

    python val.py --model configs/models/mgds_mec.yaml \
                  --weights runs/detect/train/weights/best.pt \
                  --data configs/datasets/dual_exposure.yaml \
                  --imgsz 512 --batch 16 --device 0
"""

from __future__ import annotations

import argparse

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate a trained detector.")
    p.add_argument("--model", default="configs/models/mgds_mec.yaml", help="Model YAML config or .pt weights.")
    p.add_argument("--weights", default=None, help="Weights (.pt) to load into --model.")
    p.add_argument("--data", default="configs/datasets/dual_exposure.yaml", help="Dataset YAML config.")
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0", help="CUDA device id(s), or 'cpu'.")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--project", default="runs/detect", help="Output project directory.")
    p.add_argument("--name", default="val", help="Run name.")
    p.add_argument("--plots", action="store_true", help="Save evaluation plots.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.weights:
        if args.model.lower().endswith((".yaml", ".yml")):
            model = YOLO(args.model, task="detect").load(args.weights)
        else:
            model = YOLO(args.weights, task="detect")
    else:
        model = YOLO(args.model, task="detect")

    model.val(
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        plots=args.plots,
    )


if __name__ == "__main__":
    main()
