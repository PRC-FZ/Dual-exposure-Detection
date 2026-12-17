"""Time-resolved dual-exposure simulator + exposure-encoding generator.

Physics model
-------------
A continuous scene (static stars + moving debris) is sampled as a video of
short-exposure frames I_s(t_m).  The long exposure is the sliding-window
temporal integral of that video:

    I_l(t_m) = (1/K) * sum_{j=m-K/2}^{m+K/2-1} I_s(t_j)          (window mean)

which equals, up to sub-sampling, the continuous integral of the scene over
the window.  ``validate_long_exposure`` checks this numerically.

The same window of frames yields every construction listed in Table 1 of
the paper:

    difference   |I_l - I_s|
    ratio        I_l / (I_s + eps)                  (log10 shown)
    N exposures  the K short frames themselves
    coded shutter sum_k c_k I_s(t_k) / sum_k c_k    (c_k in {0,1})
    events       sum_k [log I_s(t_k) - log I_s(t_{k-1})]
    prediction   |I_l - I_hat_l|, I_hat_l = background (star-only) prediction

Short exposure appearance follows the paper's class-confusion design: the
debris uses the same brightness / size distribution as the stars, so a single
short frame does not reveal it.

CLI
---
    python encoding_sim.py demo    --out demo_dir
    python encoding_sim.py dataset --out data_dir --n 100 [--save-video]
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


@dataclass
class SimConfig:
    size: int = 256
    n_stars: int = 55
    n_debris: int = 1
    n_frames: int = 32          # length of the video
    K: int = 16                 # frames in one long-exposure window
    center: int = 16            # short-frame index; window is [center-K/2, center+K/2)
    speed_px: float | None = None   # target displacement over one window
    angle_deg: float | None = None
    drift_px: float = 0.0       # common stellar drift over one window
    drift_angle_deg: float = 0.0
    bg_noise: tuple[float, float] = (0.008, 0.015)
    short_confusion: float = 0.8
    same_appearance: bool = True    # target sampled from the star appearance law
    seed: int = 31
    psf_sigma_base: float = 0.45
    n_sub: int = 4              # sub-steps inside one short exposure
    star_fake_debris_prob: float = 0.0   # stars given a fake trail (class confusion)
    debris_fake_star_prob: float = 0.0   # debris rendered stationary (class confusion)
    n_faint_stars: int = 0               # unresolved faint stars in the background
    bg_texture: float = 0.0              # low-frequency background variation amplitude


# ----------------------------------------------------------------- utilities
def _psf(xx, yy, cx, cy, sigma):
    return np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma ** 2))


def _sample_star(rng, sconf):
    size = rng.uniform(1.0, 4.0)
    lo = max(0.05, 0.6 - sconf * 0.25)
    bri = float(np.clip(rng.normal(0.75, 0.12), lo, 0.95))
    color = float(np.clip(1.0 - sconf * rng.uniform(0.0, 0.25)
                          + sconf * rng.uniform(-0.05, 0.05), 0.8, 1.0))
    return size, bri, color


def _sample_debris(rng, sconf, same_appearance=False):
    if same_appearance:
        return _sample_star(rng, sconf)
    size = float(np.clip(rng.exponential(2.0) + 1.0, 1.0, 5.0))
    loc = 0.75 + 0.04 * size
    hi = min(0.95 + sconf * 0.04, 1.0)
    bri = float(np.clip(rng.normal(loc, 0.12), 0.7, hi))
    color = 1.0
    return size, bri, color


def sample_scene(cfg: SimConfig, rng: np.random.Generator):
    H = W = cfg.size
    objects = []
    drift_v = 0.0
    if cfg.drift_px:
        d = np.deg2rad(cfg.drift_angle_deg)
        drift_v = (cfg.drift_px / cfg.K) * np.array([np.cos(d), np.sin(d)])

    star_appearances = []
    for _ in range(cfg.n_stars):
        size, bri, color = _sample_star(rng, cfg.short_confusion)
        star_appearances.append((size, bri, color))
        dx0 = float(drift_v[0]) if cfg.drift_px else 0.0
        dy0 = float(drift_v[1]) if cfg.drift_px else 0.0
        fake = bool(rng.random() < cfg.star_fake_debris_prob)
        if fake:
            sp = float(rng.uniform(0.2, 9.0)); an = float(rng.uniform(0, 360))
            vv = (sp / cfg.K) * np.array([np.cos(np.deg2rad(an)), np.sin(np.deg2rad(an))])
            vx, vy = dx0 + vv[0], dy0 + vv[1]
        else:
            vx, vy = dx0, dy0
        objects.append({
            "cls": 0, "x": float(rng.uniform(8, W - 8)), "y": float(rng.uniform(8, H - 8)),
            "vx": float(vx), "vy": float(vy),
            "size": size, "brightness": bri, "color": color,
            "fake_debris": fake,
        })

    for _ in range(cfg.n_faint_stars):
        objects.append({
            "cls": 0, "x": float(rng.uniform(4, W - 4)), "y": float(rng.uniform(4, H - 4)),
            "vx": float(drift_v[0]) if cfg.drift_px else 0.0,
            "vy": float(drift_v[1]) if cfg.drift_px else 0.0,
            "size": float(rng.uniform(0.8, 1.6)), "brightness": float(rng.uniform(0.04, 0.16)),
            "color": float(rng.uniform(0.85, 1.0)), "faint": True,
        })

    for _ in range(cfg.n_debris):
        if cfg.same_appearance and star_appearances:
            size, bri, color = star_appearances[int(rng.integers(len(star_appearances)))]
        else:
            size, bri, color = _sample_debris(rng, cfg.short_confusion, cfg.same_appearance)
        fake_star = bool(rng.random() < cfg.debris_fake_star_prob)
        if fake_star:
            v = np.zeros(2)
        else:
            speed = cfg.speed_px if cfg.speed_px is not None else float(rng.uniform(0.2, 9.0))
            ang = cfg.angle_deg if cfg.angle_deg is not None else float(rng.uniform(0, 360))
            v = (speed / cfg.K) * np.array([np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))])
        # keep the whole window trajectory inside the frame
        margin = abs(v[0]) * cfg.K / 2 + abs(v[1]) * cfg.K / 2 + 12
        objects.append({
            "cls": 1,
            "x": float(rng.uniform(margin, W - margin)),
            "y": float(rng.uniform(margin, H - margin)),
            "vx": float(v[0] + (drift_v[0] if cfg.drift_px else 0.0)),
            "vy": float(v[1] + (drift_v[1] if cfg.drift_px else 0.0)),
            "size": size, "brightness": bri, "color": color,
            "rel_vx": float(v[0]), "rel_vy": float(v[1]),
            "fake_star": fake_star,
        })

    bg_gray = float(rng.uniform(0.01, 0.06))
    if cfg.bg_texture > 0:
        tex = gaussian_filter(rng.normal(0, 1, (H, W)).astype(np.float32), sigma=18)
        tex = tex / (tex.std() + 1e-6)
        yy, xx = np.mgrid[0:H, 0:W]
        grad = (xx / W + yy / H) - 1.0
        bg_gray = np.clip(bg_gray + cfg.bg_texture * (0.7 * tex + 0.5 * grad), 0.0, 1.0).astype(np.float32)
    noise_sigma = float(rng.uniform(*cfg.bg_noise))
    return objects, {"bg_gray": bg_gray, "noise_sigma": noise_sigma}


def render_frame(cfg: SimConfig, objects, bg_gray, noise_sigma, u, rng,
                 n_sub=None, add_noise=True):
    """Short exposure covering frame time [u, u+1] (u in frame units)."""
    H = W = cfg.size
    n_sub = n_sub or cfg.n_sub
    acc = np.zeros((H, W), np.float32)
    for s in range(n_sub):
        uu = u + (s + 0.5) / n_sub
        frame = np.array(np.broadcast_to(bg_gray, (H, W)), dtype=np.float32).copy()
        for ob in objects:
            cx = ob["x"] + ob["vx"] * (uu - cfg.center)
            cy = ob["y"] + ob["vy"] * (uu - cfg.center)
            sigma = ob.get("psf_sigma", max(cfg.psf_sigma_base, ob["size"] * 0.25))
            half = int(np.ceil(4.0 * sigma)) + 1
            x0, x1 = max(0, int(cx) - half), min(W, int(cx) + half + 1)
            y0, y1 = max(0, int(cy) - half), min(H, int(cy) + half + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            amp = ob["brightness"] * ob["color"]
            psf = (amp * _psf(xx, yy, cx, cy, sigma)).astype(np.float32)
            np.maximum(frame[y0:y1, x0:x1], psf, out=frame[y0:y1, x0:x1])
        acc += frame
    img = acc / n_sub
    if add_noise and noise_sigma > 0:
        img = img + rng.normal(0.0, noise_sigma, img.shape).astype(np.float32)
    return img


def render_window_direct(cfg: SimConfig, objects, bg_gray, noise_sigma, u0, u1,
                         rng, n_sub_total=64, add_noise=False):
    """Continuous integral over [u0, u1] used to validate the frame fusion."""
    H = W = cfg.size
    acc = np.zeros((H, W), np.float32)
    for s in range(n_sub_total):
        uu = u0 + (s + 0.5) * (u1 - u0) / n_sub_total
        frame = np.array(np.broadcast_to(bg_gray, (H, W)), dtype=np.float32).copy()
        for ob in objects:
            cx = ob["x"] + ob["vx"] * (uu - cfg.center)
            cy = ob["y"] + ob["vy"] * (uu - cfg.center)
            sigma = ob.get("psf_sigma", max(cfg.psf_sigma_base, ob["size"] * 0.25))
            half = int(np.ceil(4.0 * sigma)) + 1
            x0, x1 = max(0, int(cx) - half), min(W, int(cx) + half + 1)
            y0, y1 = max(0, int(cy) - half), min(H, int(cy) + half + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            amp = ob["brightness"] * ob["color"]
            psf = (amp * _psf(xx, yy, cx, cy, sigma)).astype(np.float32)
            np.maximum(frame[y0:y1, x0:x1], psf, out=frame[y0:y1, x0:x1])
        acc += frame
    img = acc / n_sub_total
    if add_noise and noise_sigma > 0:
        img = img + rng.normal(0.0, noise_sigma, img.shape).astype(np.float32)
    return img


def simulate_video(cfg: SimConfig, seed: int | None = None, objects=None, meta=None):
    """Return clean/noisy short-exposure frames for the whole video."""
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    if objects is None:
        objects, meta = sample_scene(cfg, rng)
    frames_clean = np.stack([
        render_frame(cfg, objects, meta["bg_gray"], meta["noise_sigma"], u, rng,
                     add_noise=False)
        for u in range(cfg.n_frames)
    ])
    frames_noisy = np.stack([
        render_frame(cfg, objects, meta["bg_gray"], meta["noise_sigma"], u, rng,
                     add_noise=True)
        for u in range(cfg.n_frames)
    ])
    return frames_clean, frames_noisy, objects, meta


def window_indices(cfg: SimConfig):
    c = cfg.center
    lo = c - cfg.K // 2
    return list(range(lo, lo + cfg.K))


def make_encodings(cfg: SimConfig, frames_noisy, frames_clean, center=None,
                   background_clean=None):
    """Compute every Table-1 construction on the sliding window."""
    c = cfg.center if center is None else center
    idx = window_indices(cfg)
    win = frames_noisy[idx]
    win_c = frames_clean[idx]
    short = frames_noisy[c]
    long_ = win.mean(0)
    eps = 1e-2
    out = {
        "frame_indices": idx,
        "short": short,
        "long": long_,
        "difference": np.abs(long_ - short),
        "ratio": np.log10((np.clip(long_, 0, None) + eps) /
                          (np.clip(short, 0, None) + eps)),
    }
    # N exposures: four sub-frames across the window
    picks = [idx[0], idx[len(idx) // 3], idx[2 * len(idx) // 3], idx[-1]]
    out["n_exposures"] = (frames_noisy[picks], picks)
    # coded shutter: block code
    code = np.zeros(len(idx), np.float32)
    for s in range(0, len(idx), 8):
        code[s:s + 4] = 1.0
    out["coded_shutter"] = (win * code[:, None, None]).sum(0) / code.sum()
    out["code"] = code
    # events: signed log change between consecutive frames (noise-free)
    dlog = np.log(np.clip(win_c[1:], 0, None) + eps) - np.log(np.clip(win_c[:-1], 0, None) + eps)
    out["events"] = dlog.sum(0)
    # prediction: residual against a background (star-only) prediction
    if background_clean is not None:
        pred = background_clean[idx].mean(0)
        out["background_prediction"] = pred
        out["prediction_residual"] = np.abs(long_ - pred)
    else:
        out["prediction_residual"] = np.abs(long_ - short)
    return out


def render_star_only(cfg, objects, meta, rng):
    stars = [ob for ob in objects if ob["cls"] == 0]
    frames = np.stack([
        render_frame(cfg, stars, meta["bg_gray"], meta["noise_sigma"], u, rng,
                     add_noise=False)
        for u in range(cfg.n_frames)
    ])
    return frames


def validate_long_exposure(cfg: SimConfig, seed: int | None = None):
    """Compare window mean of noise-free short frames with a direct integral."""
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    objects, meta = sample_scene(cfg, rng)
    frames_clean, _, _, _ = simulate_video(cfg, seed=cfg.seed if seed is None else seed,
                                           objects=objects, meta=meta)
    idx = window_indices(cfg)
    accum = frames_clean[idx].mean(0)
    direct = render_window_direct(cfg, objects, meta["bg_gray"], meta["noise_sigma"],
                                  idx[0], idx[-1] + 1, rng, n_sub_total=cfg.K * cfg.n_sub)
    diff = np.abs(accum - direct)
    return float(diff.max()), float(diff.mean())


# ------------------------------------------------------------------- labels
def _yolo(cls, x1, y1, x2, y2, W, H):
    return (f"{cls} {((x1 + x2) / 2) / W:.6f} {((y1 + y2) / 2) / H:.6f} "
            f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")


def labels_for(cfg, objects):
    W = H = cfg.size
    short_lines, long_lines = [], []
    for ob in objects:
        sigma = ob.get("psf_sigma", max(cfg.psf_sigma_base, ob["size"] * 0.25))
        r = max(1.5, 2.0 * sigma)
        sx, sy = ob["x"], ob["y"]
        short_lines.append(_yolo(ob["cls"], sx - r, sy - r, sx + r, sy + r, W, H))
        half_x = abs(ob["vx"]) * cfg.K / 2 + r
        half_y = abs(ob["vy"]) * cfg.K / 2 + r
        long_lines.append(_yolo(ob["cls"], sx - half_x, sy - half_y,
                                sx + half_x, sy + half_y, W, H))
    return short_lines, long_lines


# -------------------------------------------------------------------- saving
def _save8(img, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.clip(img, 0, 1)
    Image.fromarray((a * 255).astype(np.uint8)).save(path)


def save_scene(out: Path, cfg: SimConfig, seed: int, save_video=False,
               save_encodings=True):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    objects, meta = sample_scene(cfg, rng)
    frames_clean, frames_noisy, objects, meta = simulate_video(cfg, seed=seed,
                                                               objects=objects, meta=meta)
    idx = window_indices(cfg)
    short = frames_noisy[cfg.center]
    long_ = frames_noisy[idx].mean(0)
    _save8(short, out / "short" / f"{seed:04d}.png")
    _save8(long_, out / "long" / f"{seed:04d}.png")
    s_lines, l_lines = labels_for(cfg, objects)
    (out / "labels").mkdir(exist_ok=True)
    (out / "labels" / f"{seed:04d}.txt").write_text("\n".join(s_lines) + "\n")
    (out / "long_labels").mkdir(exist_ok=True)
    (out / "long_labels" / f"{seed:04d}.txt").write_text("\n".join(l_lines) + "\n")
    if save_video:
        for m in range(cfg.n_frames):
            _save8(frames_noisy[m], out / "video" / f"{seed:04d}" / f"{m:02d}.png")
    if save_encodings:
        stars = [ob for ob in objects if ob["cls"] == 0]
        bg_clean = np.stack([
            render_frame(cfg, stars, meta["bg_gray"], meta["noise_sigma"], u, rng,
                         add_noise=False)
            for u in range(cfg.n_frames)
        ])
        enc = make_encodings(cfg, frames_noisy, frames_clean,
                             background_clean=bg_clean)
        ep = out / "encodings" / f"{seed:04d}"
        _save8(enc["difference"], ep / "difference.png")
        r = enc["ratio"]
        v = np.percentile(np.abs(r), 99.5)
        _save8((r / max(v, 1e-6) + 1) / 2, ep / "ratio.png")
        _save8(enc["coded_shutter"], ep / "coded_shutter.png")
        e = enc["events"]
        ve = np.percentile(np.abs(e), 99.5)
        _save8((e / max(ve, 1e-6) + 1) / 2, ep / "events.png")
        _save8(enc["prediction_residual"], ep / "prediction_residual.png")
    return objects, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["demo", "dataset"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--confusion", action="store_true",
                    help="enable 30%% fake-trail stars and 30%% stationary debris")
    args = ap.parse_args()

    cfg = SimConfig(K=args.K, n_frames=args.frames, center=args.frames // 2)
    if args.confusion:
        cfg.star_fake_debris_prob = 0.3
        cfg.debris_fake_star_prob = 0.3
    if args.mode == "demo":
        cfg.bg_noise = (0.014, 0.020)
        cfg.n_faint_stars = 120
        cfg.bg_texture = 0.012
    out = Path(args.out)
    if args.mode == "demo":
        err_max, err_mean = validate_long_exposure(cfg, seed=cfg.seed)
        print(f"long-exposure validation: max|accum-direct|={err_max:.2e} mean={err_mean:.2e}")
        save_scene(out, cfg, seed=cfg.seed, save_video=args.save_video, save_encodings=True)
        print(f"demo written to {out}")
    else:
        for i in range(args.n):
            save_scene(out, cfg, seed=1000 + i, save_video=args.save_video,
                       save_encodings=True)
        print(f"dataset ({args.n} scenes) written to {out}")


if __name__ == "__main__":
    main()
