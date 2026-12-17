"""Generate a high-noise validation set paired with the nominal validation set.

The benchmark generator draws the 2000 training scenes and then the 1000
validation scenes from one RNG stream (seed 42). To keep the same scenes and
object positions while changing only the background noise amplitude, this
script first advances the generator through the training scenes, then raises
``bg_noise_sigma_range`` from (0.008, 0.015) to (0.02, 0.04) and regenerates
the 1000 validation scenes.

Example (run from the release root):

    python data_generation/benchmark_pairs/generate_highnoise_validation.py \
        --out ./datasets/debris_sim_highnoise_paired
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generator import DebrisSimConfig, SpaceDebrisDataGenerator  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Generate a paired high-noise validation set.")
    p.add_argument("--out", default="./datasets/debris_sim_highnoise_paired", help="Output directory.")
    p.add_argument("--skip-train", type=int, default=2000, help="Number of training scenes to skip in the RNG stream.")
    p.add_argument("--num-val", type=int, default=1000, help="Number of paired validation scenes.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--noise-min", type=float, default=0.02)
    p.add_argument("--noise-max", type=float, default=0.04)
    p.add_argument("--nominal-root", default="./datasets/debris_sim",
                   help="Optional nominal dataset root for the consistency check (skipped if missing).")
    args = p.parse_args()

    t0 = time.time()
    out = Path(args.out)
    cfg = DebrisSimConfig(width=512, height=512, num_debris=(8, 18), num_stars=(5, 20),
                          seed=args.seed, save_dir=str(out), short_confusion_scale=0.8)
    gen = SpaceDebrisDataGenerator(cfg)

    print(f"Advancing RNG through {args.skip_train} training scenes ...", flush=True)
    for i in range(args.skip_train):
        gen.generate()
        if (i + 1) % 500 == 0:
            print(f"  skipped {i + 1}", flush=True)

    cfg.bg_noise_sigma_range = (args.noise_min, args.noise_max)

    val_dir = out / "val"
    for sub in ["images", "long_images", "labels", "long_labels"]:
        (val_dir / sub).mkdir(parents=True, exist_ok=True)

    print(f"Generating {args.num_val} paired high-noise validation pairs ...", flush=True)
    for i in range(args.num_val):
        short_img, long_img, _, _, anns = gen.generate()
        sid = f"{i:04d}"
        W, H = cfg.width, cfg.height
        Image.fromarray((short_img * 255).astype(np.uint8)).save(val_dir / "images" / f"{sid}.png")
        Image.fromarray((long_img * 255).astype(np.uint8)).save(val_dir / "long_images" / f"{sid}.png")

        det_lines = [SpaceDebrisDataGenerator._bbox_to_yolo_det(det["bbox"], W, H, det["class_id"])
                     for det in anns["short_detections"]]
        with open(val_dir / "labels" / f"{sid}.txt", "w") as f:
            f.write("\n".join(det_lines) + "\n" if det_lines else "")

        long_det = [f"{traj['class_id']} "
                    f"{(traj['bbox'][0] + traj['bbox'][2]) / 2 / W:.6f} "
                    f"{(traj['bbox'][1] + traj['bbox'][3]) / 2 / H:.6f} "
                    f"{(traj['bbox'][2] - traj['bbox'][0]) / W:.6f} "
                    f"{(traj['bbox'][3] - traj['bbox'][1]) / H:.6f}"
                    for traj in anns["long_trajectories"]]
        with open(val_dir / "long_labels" / f"{sid}.txt", "w") as f:
            f.write("\n".join(long_det) + "\n" if long_det else "")

        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{args.num_val}  ({time.time() - t0:.0f}s)", flush=True)

    (val_dir / "meta.txt").write_text(
        f"paired_with=nominal validation scenes (same RNG stream, {args.skip_train} training scenes skipped)\n"
        f"seed={args.seed}\nbg_noise_sigma_range=({args.noise_min}, {args.noise_max})\n"
        f"nominal range was (0.008, 0.015)\nn={args.num_val}\n"
    )
    print("Done ->", out, flush=True)

    nominal_labels = Path(args.nominal_root) / "val" / "labels" / "0000.txt"
    if nominal_labels.exists():
        for name, path in [("nominal", nominal_labels), ("paired_highnoise", val_dir / "labels" / "0000.txt")]:
            rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
            print(name, "n=", len(rows), "first:", rows[0] if rows else None, flush=True)


if __name__ == "__main__":
    main()
