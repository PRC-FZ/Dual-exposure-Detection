"""Sequence-safe PyTorch training inputs. No MP4 decoding."""

from pathlib import Path
import json
import torch
import numpy as np
from temporal import mec


class ExposureDataset(torch.utils.data.Dataset):
    def __init__(self, root, split="train", window=36, stride=1, clip=False):
        self.root = Path(root)
        self.cfg = json.loads(
            (self.root / "config.json").read_text(encoding="utf-8-sig")
        )
        if window not in self.cfg["windows"] or stride < 1:
            raise ValueError("Check window and stride")
        self.k = window
        self.clip = clip
        self.items = []
        self._key = None
        self._raw = None
        for seq in sorted((self.root / split).glob("seq_*")):
            if not (seq / "raw.npy").exists():
                raise FileNotFoundError("Enable save_raw")

            def offsets(folder):
                result = []
                with (seq / folder / "tracks.jsonl").open("rb") as fp:
                    while True:
                        pos = fp.tell()
                        if not fp.readline():
                            break
                        result.append(pos)
                return result

            short = offsets("short")
            long = offsets(f"long_{window:03}")
            if len(short) != self.cfg["frames"] or len(long) != len(short) - window + 1:
                raise ValueError(f"Incomplete sequence: {seq}")
            for t in range(window - 1, len(short), stride):
                self.items.append((seq, t, short[t], long[t - window + 1]))
        if not self.items:
            raise ValueError(f"No sequences in {split}")

    def __getstate__(self):
        return dict(vars(self), _key=None, _raw=None)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        seq, t, so, lo = self.items[index]

        def read(folder, pos, start):
            with (seq / folder / "tracks.jsonl").open("rb") as fp:
                fp.seek(pos)
                row = json.loads(fp.readline())
            if row["start"] != start or row["end"] != t:
                raise ValueError("Misaligned labels")
            return row

        s = read("short", so, t)
        long = read(f"long_{self.k:03}", lo, t - self.k + 1)
        if seq != self._key:
            self._raw = np.load(seq / "raw.npy", mmap_mode="r")
            self._key = seq
        w = self._raw[t - self.k + 1 : t + 1]

        def labels(row):
            vis = [o for o in row["objects"] if o["visible"]]
            return (
                torch.tensor(
                    [[o["cls"], *o["box"]] for o in vis], dtype=torch.float32
                ).reshape(-1, 5),
                torch.tensor([o["id"] for o in vis], dtype=torch.long),
            )

        sb, si = labels(s)
        lb, li = labels(long)
        x = np.moveaxis(w.astype("f"), -1, 1) if self.clip else mec(w)
        return dict(
            image=torch.from_numpy(x / 4095.0),
            short_boxes=sb,
            long_boxes=lb,
            short_ids=si,
            long_ids=li,
            seq=seq.name,
            end=t,
        )


def collate(samples):
    return {
        k: torch.stack([s[k] for s in samples])
        if k == "image"
        else [s[k] for s in samples]
        for k in samples[0]
    }
