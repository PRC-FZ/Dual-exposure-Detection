"""Train a single- or multi-channel detector.

Run from the ``detection/`` directory, for example:

    python train.py --model configs/models/mgds_mec.yaml \
                    --data configs/datasets/dual_exposure.yaml \
                    --imgsz 512 --batch 16 --device 0

Notes:
  * The model YAML ``channels`` entry must match the total number of input
    channels defined by the data YAML (``sum(modality_channels)`` or
    ``channels``). If ``channels`` is omitted from the model YAML, the value
    from the data YAML is used automatically.
  * Optional ``--weights`` loads existing weights into the configured model
    for fine-tuning.
"""

from __future__ import annotations

import argparse

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a multi-channel / multi-modal detector.")
    p.add_argument("--model", default="configs/models/mgds_mec.yaml", help="Model YAML config.")
    p.add_argument("--weights", default=None, help="Optional pretrained weights (.pt) for fine-tuning.")
    p.add_argument("--data", default="configs/datasets/dual_exposure.yaml", help="Dataset YAML config.")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0", help="CUDA device id(s) such as '0' or '0,1', or 'cpu'.")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate.")
    p.add_argument("--patience", type=int, default=10, help="Early-stopping patience in epochs.")
    p.add_argument("--project", default="runs/detect", help="Output project directory.")
    p.add_argument("--name", default="train", help="Run name.")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    model_spec = args.model.lower()
    if args.weights:
        if model_spec.endswith((".yaml", ".yml")):
            model = YOLO(args.model, task="detect").load(args.weights)
        else:
            model = YOLO(args.weights, task="detect")
    else:
        model = YOLO(args.model, task="detect")

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        lr0=args.lr0,
        patience=args.patience,
        project=args.project,
        name=args.name,
        seed=args.seed,
        pretrained=False,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
