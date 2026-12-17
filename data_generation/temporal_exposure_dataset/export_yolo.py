"""Export matching short and long views for a single K. YOLO labels per view."""

from pathlib import Path
from PIL import Image
import argparse
import json
import numpy as np


def export(root, out, k, stride=1):
    root, out = Path(root), Path(out)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8-sig"))
    if k not in cfg["windows"] or stride < 1:
        raise ValueError("Check K and stride")
    out.mkdir(parents=True)
    for split in ("train", "val"):
        for seq in sorted((root / split).glob("seq_*")):
            raw = np.load(seq / "raw.npy", mmap_mode="r")
            for folder, prefix in [("short", ""), (f"long_{k:03}", "long_")]:
                images = out / (prefix + "images") / split
                labels = out / (prefix + "labels") / split
                for d in (images, labels):
                    d.mkdir(parents=True, exist_ok=True)
                with (seq / folder / "tracks.jsonl").open() as f:
                    for row in map(json.loads, f):
                        t = row["end"]
                        if t < k - 1 or (t - k + 1) % stride:
                            continue
                        a = raw[row["start"] : t + 1].mean(axis=0, dtype="f")
                        lo, hi = cfg["display_e"]
                        png = np.uint8(
                            255
                            * np.clip((a * cfg["gain_e_dn"] - lo) / (hi - lo), 0, 1)
                            ** 0.69
                        )
                        key = f"{seq.name}_{t:06}"
                        Image.fromarray(png.squeeze()).save(images / (key + ".png"))
                        (labels / (key + ".txt")).write_text(
                            "".join(
                                str(o["cls"])
                                + " "
                                + " ".join(f"{v:.9f}" for v in o["box"])
                                + "\n"
                                for o in row["objects"]
                                if o["visible"]
                            )
                        )
    for p in ("", "long_"):
        (out / (p + "data.yaml")).write_text(
            f"path: {json.dumps(out.resolve().as_posix())}\ntrain: {p}images/train\nval: {p}images/val\nnames: [star, debris]\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("out")
    p.add_argument("--window", type=int, default=36)
    p.add_argument("--stride", type=int, default=1)
    a = p.parse_args()
    export(a.root, a.out, a.window, a.stride)
