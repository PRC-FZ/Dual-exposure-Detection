import tempfile
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from loader import ExposureDataset, collate
from generate import generate
from export_yolo import export
from temporal import encode


def run():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "test"
        cfg = json.loads(Path(__file__).with_name("generate.json").read_text())
        cfg.update(
            size=96,
            frames=12,
            windows=[4, 8],
            save_images=True,
            save_encodings=True,
            mode="rgb",
        )
        generate(cfg, root)
        ds = ExposureDataset(root, window=8)
        assert len(ds) == 10 and ds[4]["seq"] != ds[5]["seq"]
        assert len(ExposureDataset(root, "val", 8)) == 5
        assert ExposureDataset(root, window=4, clip=True)[0]["image"].shape == (
            4,
            3,
            96,
            96,
        )
        export(root, root / "pairs", 8)
        for sample in ds:
            seq = root / "train" / sample["seq"]
            t = sample["end"]
            raw = np.load(seq / "raw.npy", mmap_mode="r")[t - 7 : t + 1]
            a = encode(raw)
            assert np.allclose(a["long"], raw.mean((0, 3)))
            assert np.allclose(a["short"], raw[-1].mean(-1))
            assert np.allclose(a["windows"].mean(0), a["long"])
            assert np.allclose(a["coded"], raw[[0, 6, 7]].mean((0, 3)))
            z = np.load(seq / "long_008/encodings" / f"{t:06}.npz")
            for field in ("short", "long", "difference", "ratio", "coded", "windows"):
                np.testing.assert_allclose(z[field], a[field])
            for pre, folder in [("", "short"), ("long_", "long_008")]:
                key = f"{seq.name}_{t:06}"
                target = root / "pairs" / (pre + "labels") / "train" / (key + ".txt")
                assert (
                    target.read_bytes()
                    == (seq / folder / "labels" / f"{t:06}.txt").read_bytes()
                )
                img = root / "pairs" / (pre + "images") / "train" / (key + ".png")
                assert np.array_equal(
                    Image.open(img), Image.open(seq / folder / "images" / f"{t:06}.png")
                )
        batch = next(
            iter(torch.utils.data.DataLoader(ds, batch_size=2, collate_fn=collate))
        )
        x = batch["image"]
        assert x.shape == (2, 3, 96, 96)
        assert torch.allclose(x[:, 2], abs(x[:, 0] - x[:, 1]))
        model = torch.nn.Conv2d(3, 4, 3)
        model(x).square().mean().backward()
        assert torch.isfinite(model.weight.grad).all()
        cfg.update(save_images=False, save_encodings=False, mode="gray")
        cfg["scene"].update(stars=[0, 0], debris=[0, 0])
        generate(cfg, root / "compact")
        assert ExposureDataset(root / "compact", window=4)[0]["short_boxes"].shape == (
            0,
            5,
        )
        z.close()
        del ds, raw
        print("OK: clips, pairs, labels, encodings, gradients, empty frames")


if __name__ == "__main__":
    run()
