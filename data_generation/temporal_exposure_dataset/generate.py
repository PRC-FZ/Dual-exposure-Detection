"""Generate paired short/long exposures. Run python generate.py --out NEW_DIR"""

from pathlib import Path
import argparse
import json
import numpy as np
from scipy.special import ndtr
from scipy.ndimage import gaussian_filter
from PIL import Image


def check(c):
    for k in ("frames", "size", "train", "val", "seed"):
        if not (type(c[k]) is int and c[k] >= 0):
            raise ValueError("type(c[k]) is int and c[k]>=0")
    if not (c["train"] + c["val"] > 0 and c["size"] >= 64):
        raise ValueError("c['train']+c['val']>0 and c['size']>=64")
    if not (
        c["windows"]
        and all(type(k) is int and 1 < k <= c["frames"] for k in c["windows"])
        and len(set(c["windows"])) == len(c["windows"])
        and c["size"] % 2 == 0
    ):
        raise ValueError(
            "c['windows'] and all(type(k)==int and 1<k<=c['frames'] for k in c['windows']) and len(set(c['windows']))==len(c['windows']) and c['size']%2==0"
        )
    if not (c["fps"] > 0 and c["mode"] in ("rgb", "gray")):
        raise ValueError("c['fps']>0 and c['mode'] in ('rgb','gray')")
    if not (
        c["display_e"][1] > c["display_e"][0]
        and min(c["gain_e_dn"], c["event_threshold"], c["labels"]["sigma_radius"]) > 0
    ):
        raise ValueError(
            "c['display_e'][1]>c['display_e'][0] and min(c['gain_e_dn'],c['event_threshold'],c['labels']['sigma_radius'])>0"
        )
    if not (c["labels"]["min_snr"] >= 0 and isinstance(c["scene"]["shot_noise"], bool)):
        raise ValueError(
            "c['labels']['min_snr']>=0 and isinstance(c['scene']['shot_noise'],bool)"
        )
    for section in ("scene", "star", "fragment"):
        for k, v in c[section].items():
            if k == "shot_noise":
                continue
            if k == "rgb":
                if not (len(v) == 3):
                    raise ValueError(k)
            for a, b in v if k == "rgb" else [v]:
                if not (np.isfinite([a, b]).all() and a <= b):
                    raise ValueError("np.isfinite([a,b]).all() and a<=b")
                if k not in ("angle_deg", "phase_deg"):
                    if not (a >= 0):
                        raise ValueError(k)
                if k in ("period_s", "sigma_px", "texture_scale_px", "rgb"):
                    if not (a > 0):
                        raise ValueError(k)
                if k in ("blink_probability", "depth", "halo"):
                    if not (b <= 1):
                        raise ValueError(k)
                if k in ("stars", "debris"):
                    if not (type(a) is type(b) is int):
                        raise ValueError(k)

    for key, rows in c["mixtures"].items():
        if not np.isclose(sum(a[0] for a in rows), 1, rtol=0, atol=1e-9) or not all(
            p >= 0 and 0 <= lo <= hi and (key != "depth" or hi <= 1)
            for p, lo, hi in rows
        ):
            raise ValueError(key)


def offset(sc, obj, sec):
    u = np.asarray(sec)[..., None]
    return 0.5 * u * u * np.array(obj["accel"]) + sc["jitter_px"] * np.sin(
        u * sc["jitter_hz"] * np.array([6.2831853, 4.43]) + sc["phase"]
    )


def scene(c, seed):
    r = np.random.default_rng(seed)

    def draw(v):
        return float(r.uniform(*v))

    sc = {
        k: (
            v
            if k == "shot_noise"
            else int(r.integers(v[0], v[1] + 1))
            if k in ("stars", "debris")
            else draw(v)
        )
        for k, v in c["scene"].items()
    }
    W, F, H = c["size"], c["frames"], c["fps"]
    drift = r.uniform(0, 2 * np.pi)
    common = sc["drift_px_s"] * np.array([np.cos(drift), np.sin(drift)]) / H
    sc["phase"] = r.uniform(0, 2 * np.pi, 2).tolist()

    def mixture(key):
        rows = c["mixtures"][key]
        j = int(r.choice(len(rows), p=[a[0] for a in rows]))
        return j, draw(rows[j][1:])

    objects = []
    for cls, key, count in [(0, "star", "stars"), (1, "fragment", "debris")]:
        for _ in range(sc[count]):
            obj = {k: draw(v) for k, v in c[key].items() if k != "rgb"}
            color = np.array([draw(v) for v in c[key]["rgb"]])
            obj["flux_group"], obj["flux_e"] = mixture(
                "debris_flux" if cls else "star_flux"
            )
            obj["accel"] = [0, 0]
            if cls:
                for k, target in [
                    ("depth", "depth"),
                    ("glint", "glint_gain"),
                    ("speed", "relative_px_s"),
                    ("accel_px_s2", "acceleration"),
                ]:
                    obj[k + "_group"], obj[target] = mixture(k)
                alpha = r.uniform(0, 2 * np.pi)
                obj["accel"] = (
                    obj["acceleration"] * np.array([np.cos(alpha), np.sin(alpha)])
                ).tolist()
                obj["wobble"] = r.uniform(0.05, 0.42)
                obj["phase2"] = r.uniform(0, 2 * np.pi)
            obj.update(
                id=len(objects),
                cls=cls,
                color=(color / color.mean()).tolist(),
                blink=bool(cls and obj["depth"] > 0),
            )
            theta = np.deg2rad(obj.get("angle_deg", 0))
            vel = (
                common
                + obj.get("relative_px_s", 0)
                * np.array([np.cos(theta), np.sin(theta)])
                / H
            )
            radius = int(np.ceil(7 * obj["sigma_px"])) + 1
            margin = (
                radius
                + 2
                + abs(vel) * F / 2
                + sc["jitter_px"]
                + 0.5 * np.abs(obj["accel"]) * (F / (2 * H)) ** 2
            )
            if max(margin) * 2 >= W:
                raise ValueError(
                    "Motion exceeds field. Reduce frames/speed or enlarge size."
                )
            obj.update(
                radius=radius,
                mid=r.uniform(margin, W - margin).tolist(),
                velocity=vel.tolist(),
            )
            objects.append(obj)
    sc["drift_xy_frame"] = common.tolist()
    return sc, objects


def brightness(o, u, fps):
    if not o["blink"]:
        return np.ones_like(u)
    th = 2 * np.pi * u / (fps * o["period_s"]) + np.deg2rad(o["phase_deg"])
    th = th + o["wobble"] * np.sin(0.71 * th + o["phase2"])
    m = np.sin(th)
    f = (
        np.maximum(m, 0) ** 2
        + 0.62 * np.maximum(-m, 0) ** 2
        + 0.18 * np.maximum(np.sin(th + 0.56), 0) ** 2
    )
    return (
        1
        - o["depth"]
        + o["depth"] * (f + o["glint_gain"] * np.maximum(np.cos(th + 1.21), 0) ** 54)
    )


def write_scene(c, out, split, seed):
    W, F, H, K = c["size"], c["frames"], c["fps"], max(c["windows"])
    C = 3 if c["mode"] == "rgb" else 1
    gain = c["gain_e_dn"]
    sc, objs = scene(c, seed)
    r = np.random.default_rng([seed, 731])
    root = out / split / f"seq_{seed:06}"
    root.mkdir(parents=True)

    def path(folder, file):
        d = root / folder
        d.mkdir(parents=True, exist_ok=True)
        return d / file

    sky = gaussian_filter(r.normal(size=(W, W)), sc["texture_scale_px"])
    sky = sc["sky_e"] + sc["dark_e"] + sky / max(sky.std(), 1e-9) * sc["texture_rms_e"]
    base = np.maximum(
        sky[:, :, None] + r.normal(0, sc["fixed_pattern_rms_e"], (W, W, C)), 0
    ).astype("f")
    hot = r.random((W, W, 1)) < sc["hot_ppm"] * 1e-6
    base += hot * sc["hot_e"]
    sc["hot_yx"] = np.argwhere(hot[:, :, 0]).tolist()
    import subprocess

    lengths = [1] + sorted(c["windows"])
    ring = np.empty((K, W, W, C), dtype=np.uint16)
    sums = {
        n: np.zeros((W, W, C), dtype="f8")
        for n in lengths
        if n > 1 and c["save_images"]
    }
    if c["save_raw"]:
        video = np.lib.format.open_memmap(
            root / "raw.npy", "w+", np.uint16, (F, W, W, C)
        )
    if c["save_encodings"]:
        clean = np.empty((K, W, W), dtype="f")

    def name(n):
        return "short" if n == 1 else f"long_{n:03d}"

    for n in lengths:
        (root / name(n)).mkdir()
        if not c["save_images"]:
            continue
        for sub in ("images", "labels"):
            (root / name(n) / sub).mkdir(parents=True)
    for o in objs:
        o.update(frame_flux=[], frame_xy=[], bounds=[])
    for t in range(F):
        img = base.copy()
        for o in objs:
            m = 6 if o["cls"] else 2
            times = t + (np.arange(m) + 0.5) / m
            flux = o["flux_e"] * brightness(o, times, H)
            o["frame_flux"].append(float(flux.mean()))
            weights = np.array(o["color"]) if C == 3 else np.ones(1)
            R = o["radius"]
            e = np.arange(-R, R + 2) - 0.5
            xy = (
                np.array(o["mid"])
                + np.array(o["velocity"]) * (times[:, None] - F / 2)
                + offset(sc, o, (times - F / 2) / H)
            )
            o["frame_xy"].append(xy.mean(0).tolist())
            o["bounds"].append([xy.min(0).tolist(), xy.max(0).tolist()])
            for (x, y), f in zip(xy, flux):
                i, j = int(x), int(y)

                def psf(s):
                    return np.outer(
                        np.diff(ndtr((e + j - y) / s)), np.diff(ndtr((e + i - x) / s))
                    )

                h = o["halo"]
                s = o["sigma_px"]
                patch = (1 - h) * psf(s) + h * psf(2.35 * s)
                img[j - R : j + R + 1, i - R : i + R + 1] += (
                    patch[:, :, None] * weights * f / m
                )
        if c["save_encodings"]:
            clean[t % K] = img.mean(-1)
        noisy = r.poisson(img) if sc["shot_noise"] else img
        noisy = noisy + r.normal(0, sc["row_rms_e"], (W, 1, C))
        noisy += (r.random((W, W, 1)) < sc["transient_ppm"] * 1e-6) * sc["transient_e"]
        frame = np.clip(
            np.rint((noisy + r.normal(0, sc["read_rms_e"], img.shape)) / gain), 0, 4095
        ).astype(np.uint16)
        if c["save_raw"]:
            video[t] = frame
        for n, total in sums.items():
            if t >= n:
                total -= ring[(t - n) % K]
            total += frame
        ring[t % K] = frame
        for n in lengths:
            start = t - n + 1
            if start < 0:
                continue
            folder = root / name(n)
            key = f"{t:06d}"
            info = []
            if c["save_images"]:
                a = frame if n == 1 else sums[n] / n
                lo, hi = c["display_e"]
                png = np.uint8(
                    255 * np.clip((a.astype("f") * gain - lo) / (hi - lo), 0, 1) ** 0.69
                )
                Image.fromarray(png.squeeze()).save(folder / "images" / (key + ".png"))
            lines = []

            for o in objs:
                sig = sum(o["frame_flux"][-n:])
                area = 4 * np.pi * o["sigma_px"] ** 2 * (1 + o["halo"]) ** 2
                noise = (
                    area
                    * n
                    * (
                        sc["read_rms_e"] ** 2
                        + sc["row_rms_e"] ** 2
                        + gain**2 / 12
                        + n * sc["fixed_pattern_rms_e"] ** 2
                    )
                )
                if sc["shot_noise"]:
                    noise += sig + area * n * (sc["sky_e"] + sc["dark_e"])
                snr = float(sig * np.sqrt(C / noise))
                b = np.array(o["bounds"][-n:])
                low = b[:, 0].min(0)
                high = b[:, 1].max(0)
                center = 0.5 + (low + high) / 2
                half = c["labels"]["sigma_radius"] * o["sigma_px"] + (high - low) / 2
                left = np.clip(center - half, 0, W)
                right = np.clip(center + half, 0, W)
                box = np.r_[(left + right) / 2, right - left] / W
                keep = snr >= c["labels"]["min_snr"]
                info.append(
                    dict(
                        id=o["id"],
                        cls=o["cls"],
                        exposure=name(n),
                        snr_proxy=snr,
                        visible=keep,
                        box=box.tolist(),
                        line=len(lines) if keep else None,
                    )
                )
                if keep:
                    lines.append(
                        str(o["cls"]) + " " + " ".join(f"{b:.9f}" for b in box)
                    )
            if c["save_images"]:
                (folder / "labels" / (key + ".txt")).write_text(
                    "".join(line + "\n" for line in lines)
                )
            with (folder / "tracks.jsonl").open("a") as fp:
                fp.write(
                    json.dumps(
                        dict(
                            video_frame=t - n + 1,
                            source_frame=t,
                            start=start,
                            end=t,
                            time_s=(t + 1) / H,
                            objects=info,
                        )
                    )
                    + "\n"
                )
            if c["save_encodings"] and n > 1:
                ids = np.arange(start, t + 1) % K
                from temporal import encode

                z = encode(ring[ids], clean[ids], c["event_threshold"])
                np.savez_compressed(path(name(n) + "/encodings", key + ".npz"), **z)
    if c["save_raw"]:
        video.flush()
    (root / "scene.json").write_text(
        json.dumps(dict(seed=seed, scene=sc, objects=objs), indent=2)
    )
    for n in lengths:
        folder = root / name(n)
        if not c["save_video"]:
            continue
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-framerate",
                str(H),
                "-start_number",
                str(n - 1),
                "-i",
                str(folder / "images" / "%06d.png"),
                "-c:v",
                "libx264",
                "-crf",
                "7",
                "-pix_fmt",
                "yuv420p",
                str(folder / "video.mp4"),
            ],
            check=True,
        )


def generate(c, out):
    check(c)
    if not (c["save_images"] or c["save_raw"]):
        raise ValueError("Enable raw or images")
    if c["save_video"] and not c["save_images"]:
        raise ValueError("Video requires save_images")
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    (out / "config.json").write_text(json.dumps(c, indent=2))
    for i in range(c["train"] + c["val"]):
        write_scene(c, out, "train" if i < c["train"] else "val", c["seed"] + i)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path(__file__).with_suffix(".json"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    generate(json.loads(a.config.read_text(encoding="utf-8-sig")), a.out)
