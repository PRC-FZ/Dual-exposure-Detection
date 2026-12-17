"""Generate a paired short/long exposure detection dataset.

The generator produces YOLO-format annotations, segmentation masks, motion
annotated long-exposure labels and a dataset YAML for the multi-channel
detector. Run from the release root so that relative paths resolve to
``./datasets/...``, for example:

    python data_generation/benchmark_pairs/generate_dataset.py \
        --out ./datasets/debris_sim --train 2000 --val 1000

Output layout:
    {out}/
      dual_datasets.yaml
      train/
        images/                  short exposure (modality 0, 1 channel)
        long_images/             long exposure (modality 1, 1 channel)
        labels/                  detection labels (short exposure)
        long_labels/             long-exposure labels
        masks/, long_masks/      segmentation masks
        labels_segment/, long_labels_segment/
      val/
        (same structure as train)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generator import DebrisSimConfig, SpaceDebrisDataGenerator  # noqa: E402


def batch_generate(num_train: int = 2000, num_val: int = 1000, num_test: int = 0,
                   save_dir: str = "./datasets/debris_sim", seed: int = 42,
                   short_confusion_scale: float = 0.8, **config_overrides) -> None:
    cfg = DebrisSimConfig(save_dir=save_dir, seed=seed, short_confusion_scale=short_confusion_scale,
                          **config_overrides)
    gen = SpaceDebrisDataGenerator(cfg)
    root = cfg.save_dir
    os.makedirs(root, exist_ok=True)

    splits = {}
    if num_train > 0:
        splits["train"] = num_train
    if num_val > 0:
        splits["val"] = num_val
    if num_test > 0:
        splits["test"] = num_test

    for split, count in splits.items():
        split_dir = os.path.join(root, split)
        for i in tqdm(range(count), desc=f"Generating {split}"):
            s_img, l_img, s_mask, l_mask, anns = gen.generate()
            gen.save_to_dir(s_img, l_img, s_mask, l_mask, anns, split_dir, i)

    yaml_path = os.path.join(root, "dual_datasets.yaml")
    yaml_config = {
        "path": str(Path(root).resolve()),
        "modality_channels": [1, 1],
        "train": ["train/images", "train/long_images"],
        "val": ["val/images", "val/long_images"],
        "names": {0: "star", 1: "debris"},
    }
    if num_test > 0:
        yaml_config["infer"] = ["test/images", "test/long_images"]
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(yaml_config, f, default_flow_style=False, allow_unicode=True)
    print(f"Config saved: {yaml_path}")

    for split, count in splits.items():
        img_dir = os.path.join(root, split, "images")
        n = len(os.listdir(img_dir)) if os.path.isdir(img_dir) else 0
        print(f"  {split}/ : {n} pairs")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate paired short/long exposure dataset.")
    p.add_argument("--out", default="./datasets/debris_sim", help="Output dataset directory.")
    p.add_argument("--train", type=int, default=2000, help="Number of training pairs.")
    p.add_argument("--val", type=int, default=1000, help="Number of validation pairs.")
    p.add_argument("--test", type=int, default=0, help="Number of test pairs (0 to skip).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--confusion", type=float, default=0.8,
                   help="Short-exposure appearance confusion scale in [0, 1].")
    p.add_argument("--bg-noise-min", type=float, default=None, help="Lower bound of background-noise sigma.")
    p.add_argument("--bg-noise-max", type=float, default=None, help="Upper bound of background-noise sigma.")
    p.add_argument("--bg-gray-min", type=float, default=None, help="Lower bound of mean background level.")
    p.add_argument("--bg-gray-max", type=float, default=None, help="Upper bound of mean background level.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    overrides = {}
    if args.bg_noise_min is not None and args.bg_noise_max is not None:
        overrides["bg_noise_sigma_range"] = (args.bg_noise_min, args.bg_noise_max)
    if args.bg_gray_min is not None and args.bg_gray_max is not None:
        overrides["bg_gray_range"] = (args.bg_gray_min, args.bg_gray_max)
    batch_generate(args.train, args.val, args.test, args.out, args.seed, args.confusion, **overrides)
