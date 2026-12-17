"""Run inference on single-source or multi-source inputs.

Examples (run from the ``detection/`` directory):

    # Single source, one channel or three channels
    python predict.py --model configs/models/mgds_mec.yaml --weights runs/detect/train/weights/best.pt \
        --source path/to/images --channels 1 --save

    # Two aligned sources (for example short + long exposure)
    python predict.py --model configs/models/mgds_mec.yaml --weights runs/detect/train/weights/best.pt \
        --source path/to/short path/to/long --channels 1 1 --save

    # Three sources with different channel counts (for example visible + infrared + depth)
    python predict.py --model configs/models/generic_multimodal.yaml --weights runs/detect/train/weights/best.pt \
        --source path/to/vis path/to/ir path/to/depth --channels 3 1 1 --save

``--channels`` accepts a space-separated list, a comma-separated list, or one integer.
When it is omitted, the model runs with its default single three-channel input.
"""

from __future__ import annotations

import argparse
import re

from ultralytics import YOLO as YOLO_MODEL


def parse_channels(text: str | None):
    if text is None:
        return None
    values = [v for v in re.split(r"[\s,]+", text.strip()) if v]
    if len(values) == 1:
        return int(values[0])
    return [int(v) for v in values]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run inference with a multi-channel detector.")
    p.add_argument("--model", default="configs/models/mgds_mec.yaml", help="Model YAML config or .pt weights.")
    p.add_argument("--weights", default=None, help="Weights (.pt) to load into --model.")
    p.add_argument("--source", nargs="+", required=True, help="One source path, or one path per modality.")
    p.add_argument("--channels", nargs="+", default=None, help="Channel counts, e.g. '1 1' or '3,1,1'.")
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--device", default="0", help="CUDA device id(s), or 'cpu'.")
    p.add_argument("--save", action="store_true", help="Save plotted predictions.")
    p.add_argument("--show", action="store_true", help="Display predictions in a window.")
    p.add_argument("--project", default="runs/predict", help="Output project directory.")
    p.add_argument("--name", default="predict", help="Run name.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.weights:
        if args.model.lower().endswith((".yaml", ".yml")):
            model = YOLO_MODEL(args.model, task="detect").load(args.weights)
        else:
            model = YOLO_MODEL(args.weights, task="detect")
    else:
        model = YOLO_MODEL(args.model, task="detect")

    source = args.source[0] if len(args.source) == 1 else args.source
    channels = parse_channels(" ".join(args.channels) if args.channels else None)

    kwargs = dict(
        source=source,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        save=args.save,
        show=args.show,
        project=args.project,
        name=args.name,
    )
    if channels is not None:
        kwargs["channels"] = channels

    results = model.predict(**kwargs)
    print(f"Processed {len(results)} image(s).")


if __name__ == "__main__":
    main()
