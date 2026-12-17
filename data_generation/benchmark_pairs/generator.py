import numpy as np
from PIL import Image
import cv2
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple, Union

@dataclass
class DebrisSimConfig:
    width: int = 512                           # 图像宽度 (px)
    height: int = 512                          # 图像高度 (px)
    num_debris: Union[int, Tuple[int, int]] = (8, 18)    # 每图碎片数量范围（均匀随机）
    num_stars: Union[int, Tuple[int, int]] = (5, 20)     # 每图恒星数量范围（均匀随机）
    seed: int = 42                             # 全局随机种子

    # ---- 背景 ----
    bg_gray_range: Tuple[float, float] = (0.01, 0.06)                 # mean background level [0,1]
    bg_noise_sigma_range: Tuple[float, float] = (0.008, 0.015)       # per-exposure Gaussian background noise sigma
    bg_gradient_amplitude_range: Tuple[float, float] = (0.0, 0.025)  # optional linear sky gradient amplitude
    bg_texture_rms_range: Tuple[float, float] = (0.0, 0.008)         # optional low-frequency background texture rms
    bg_texture_scale: float = 24.0                                   # pixels, Gaussian smoothing scale of the texture

    # ---- PSF (点扩散函数) ----
    psf_sigma_base: float = 0.35                        # lower bound for core PSF sigma (px)
    psf_sigma_range: Tuple[float, float] = (0.35, 1.80) # per-object core PSF sigma range, log-uniform
    psf_halo_prob: float = 0.35                         # fraction of objects with a diffuse halo
    psf_halo_weight_range: Tuple[float, float] = (0.05, 0.25)
    psf_halo_scale_range: Tuple[float, float] = (2.0, 4.5)  # halo sigma relative to core sigma

    # ---- 曝光与轨迹 ----
    short_snapshot_t_range: Tuple[float, float] = (0.3, 0.7)   # short exposure sampling time within the window
    trail_samples: int = 80                    # samples along the long-exposure trajectory

    # ---- 掩码 ----
    mask_radius_scale: float = 1.6             # mask radius = object.size * this factor

    # ---- 恒星亮度与尺寸 ----
    star_bri_range: Tuple[float, float] = (0.03, 1.0)   # wide brightness range: faint to saturated
    star_bri_dist: str = "loguniform"                   # "loguniform" or "uniform"
    star_size_range: Tuple[float, float] = (1.0, 4.0)

    # ---- 碎片亮度 ----
    debris_bri_range: Tuple[float, float] = (0.03, 0.95)
    debris_bri_dist: str = "loguniform"

    # ---- 碎片尺寸 ----
    debris_size_min: float = 1.0
    debris_size_max: float = 5.0
    debris_size_exp_scale: float = 2.0

    # ---- 碎片运动与光变 ----
    speed_range: Tuple[float, float] = (0.2, 9.0)
    tumbling_freq_range: Tuple[float, float] = (0.5, 4.0)           # cycles per exposure window
    tumbling_modulation_range: Tuple[float, float] = (0.15, 0.65)   # sinusoidal modulation depth
    glint_prob_range: Tuple[float, float] = (0.02, 0.08)            # per-sample glint probability
    glint_gain_range: Tuple[float, float] = (1.5, 5.0)
    fade_prob_range: Tuple[float, float] = (0.01, 0.04)             # per-sample fade probability
    fade_factor_range: Tuple[float, float] = (0.0, 0.08)            # residual brightness during a fade
    fade_window_prob: float = 0.35                                  # probability of a contiguous fade interval
    fade_window_len_range: Tuple[float, float] = (0.08, 0.35)       # interval length, fraction of exposure
    flare_window_prob: float = 0.35                                 # probability of a contiguous bright interval
    flare_window_len_range: Tuple[float, float] = (0.02, 0.12)
    flare_gain_range: Tuple[float, float] = (2.0, 6.0)

    # ---- 类别混淆（增加检测难度） ----
    star_fake_debris_prob: float = 0.3     # 恒星伪装成碎片的比例：恒星获得伪造运动轨迹
    debris_fake_star_prob: float = 0.3     # 碎片伪装成恒星的比例：碎片失去运动变为静止点源

    # ---- 短曝光外观混淆（迫使网络依赖长曝光运动信息） ----
    short_confusion_scale: float = 0.8     # 0=原始外观区分, 1=短曝光下恒星与碎片外观完全相同
                                           # 碎片颜色向白色插值，恒星亮度范围向下扩展

    save_dir: str = "./datasets/debris_sim"                # 数据保存根目录


class SpaceDebrisDataGenerator:
    def __init__(self, cfg: DebrisSimConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        
    def _sample_scene_params(self) -> Dict:
        # 如果参数是元组，则随机选择一个值；如果是整数，则直接使用
        if isinstance(self.cfg.num_stars, tuple):
            num_stars = self.rng.integers(self.cfg.num_stars[0], self.cfg.num_stars[1] + 1)
        else:
            num_stars = self.cfg.num_stars

        if isinstance(self.cfg.num_debris, tuple):
            num_debris = self.rng.integers(self.cfg.num_debris[0], self.cfg.num_debris[1] + 1)
        else:
            num_debris = self.cfg.num_debris

        return {
            "bg_gray": self.rng.uniform(*self.cfg.bg_gray_range),
            "bg_noise_sigma": self.rng.uniform(*self.cfg.bg_noise_sigma_range),
            "bg_gradient_amp": self.rng.uniform(*self.cfg.bg_gradient_amplitude_range),
            "bg_texture_rms": self.rng.uniform(*self.cfg.bg_texture_rms_range),
            "bg_texture_scale": self.cfg.bg_texture_scale,
            "short_t": self.rng.uniform(*self.cfg.short_snapshot_t_range),
            "glint_p": self.rng.uniform(*self.cfg.glint_prob_range),
            "fade_p": self.rng.uniform(*self.cfg.fade_prob_range),
            "num_stars": num_stars,
            "num_debris": num_debris,
        }

    def _make_background_base(self, scene_params: Dict):
        """Shared sky background: mean level + optional gradient and low-frequency texture."""
        H, W = self.cfg.height, self.cfg.width
        base = np.full((H, W, 3), scene_params["bg_gray"], dtype=np.float32)
        amp = scene_params["bg_gradient_amp"]
        if amp > 0:
            gy = np.linspace(-1.0, 1.0, H, dtype=np.float32)[:, None]
            gx = np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, :]
            base += amp * (0.6 * gy + 0.4 * gx)[:, :, None]
        rms = scene_params["bg_texture_rms"]
        if rms > 0:
            tex = self.rng.normal(0.0, 1.0, (H, W)).astype(np.float32)
            tex = cv2.GaussianBlur(tex, (0, 0), sigmaX=scene_params["bg_texture_scale"])
            tex /= max(float(tex.std()), 1e-6)
            base += rms * tex[:, :, None]
        return base

    def _generate_background(self, scene_params: Dict, base=None):
        H, W = self.cfg.height, self.cfg.width
        if base is None:
            base = self._make_background_base(scene_params)
        noise = self.rng.normal(0, scene_params["bg_noise_sigma"], (H, W, 3))
        bg_img = np.clip(base + noise, 0.0, 1.0).astype(np.float32)
        return bg_img, np.zeros((H, W), dtype=np.uint8)

    def _sample_size(self, obj_type: str) -> float:
        """采样目标尺寸 (px)。恒星均匀采样；碎片用指数分布（偏小目标）。"""
        if obj_type == "star":
            return float(self.rng.uniform(*self.cfg.star_size_range))
        raw = self.rng.exponential(scale=self.cfg.debris_size_exp_scale)
        return float(np.clip(raw + self.cfg.debris_size_min, self.cfg.debris_size_min, self.cfg.debris_size_max))

    def _sample_brightness(self, obj_type: str, size: float) -> float:
        """Sample source brightness from a wide faint-to-bright distribution."""
        if obj_type == "star":
            lo, hi = self.cfg.star_bri_range
            mode = self.cfg.star_bri_dist
        else:
            lo, hi = self.cfg.debris_bri_range
            mode = self.cfg.debris_bri_dist
        if mode == "loguniform":
            return float(np.exp(self.rng.uniform(np.log(lo), np.log(hi))))
        return float(self.rng.uniform(lo, hi))

    def _sample_psf(self) -> Dict[str, float]:
        """Per-object PSF parameters: core width and optional diffuse halo (soft edges)."""
        lo, hi = self.cfg.psf_sigma_range
        sigma = float(np.exp(self.rng.uniform(np.log(lo), np.log(hi))))
        sigma = max(sigma, self.cfg.psf_sigma_base)
        if self.rng.random() < self.cfg.psf_halo_prob:
            halo_w = float(self.rng.uniform(*self.cfg.psf_halo_weight_range))
            halo_s = float(self.rng.uniform(*self.cfg.psf_halo_scale_range))
        else:
            halo_w, halo_s = 0.0, 3.0
        return {"psf_sigma": sigma, "psf_halo_weight": halo_w, "psf_halo_scale": halo_s}

    def _make_light_curve(self, base_I: float, scene_params: Dict) -> np.ndarray:
        """Tumbling light curve: sinusoidal modulation, deep fade intervals, bright flares and glints."""
        n = self.cfg.trail_samples
        t = np.linspace(0.0, 1.0, n)
        freq = self.rng.uniform(*self.cfg.tumbling_freq_range)
        amp = self.rng.uniform(*self.cfg.tumbling_modulation_range)
        phase = self.rng.uniform(0, 2 * np.pi)
        phase2 = self.rng.uniform(0, 2 * np.pi)
        curve = base_I * (
            1.0
            + amp * np.sin(2 * np.pi * freq * t + phase)
            + 0.35 * amp * np.sin(4 * np.pi * freq * t + phase2)
        )

        def smooth_window(center: float, length: float) -> np.ndarray:
            w = np.clip(1.0 - np.abs(t - center) / (max(length, 1e-3) / 2.0), 0.0, 1.0)
            return 0.5 - 0.5 * np.cos(np.pi * w)

        # contiguous fade interval: object almost disappears for part of the exposure
        if self.rng.random() < self.cfg.fade_window_prob:
            length = self.rng.uniform(*self.cfg.fade_window_len_range)
            center = self.rng.uniform(0.0, 1.0)
            residual = self.rng.uniform(*self.cfg.fade_factor_range)
            curve *= 1.0 - (1.0 - residual) * smooth_window(center, length)

        # contiguous bright flare interval: object becomes much brighter (can saturate)
        if self.rng.random() < self.cfg.flare_window_prob:
            length = self.rng.uniform(*self.cfg.flare_window_len_range)
            center = self.rng.uniform(0.0, 1.0)
            gain = self.rng.uniform(*self.cfg.flare_gain_range)
            curve *= 1.0 + (gain - 1.0) * smooth_window(center, length)

        # short per-sample glints and deep fades
        gl = self.rng.random(n) < scene_params["glint_p"]
        if gl.any():
            curve[gl] *= self.rng.uniform(*self.cfg.glint_gain_range, size=int(gl.sum()))
        fd = self.rng.random(n) < scene_params["fade_p"]
        if fd.any():
            curve[fd] *= self.rng.uniform(*self.cfg.fade_factor_range, size=int(fd.sum()))
        return np.clip(curve, 0.0, 1.0)

    def _init_objects(self, scene_params: Dict) -> List[Dict]:
        objects = []
        num_stars = scene_params["num_stars"]
        num_debris = scene_params["num_debris"]

        # ---- 生成恒星 ----
        sconf = self.cfg.short_confusion_scale
        for _ in range(num_stars):
            size = self._sample_size("star")
            psf = self._sample_psf()
            # Under confusion, stars can be dimmer and off-white (more debris-like)
            star_color_shift = sconf * self.rng.uniform(0, 0.25)
            tint = sconf * self.rng.uniform(-0.05, 0.05, 3)
            star_color = np.clip(np.full(3, 1.0 - star_color_shift) + tint, 0.8, 1.0)
            obj = {
                "id": len(objects), "class": "star", "class_id": 0,
                "x": self.rng.uniform(10, self.cfg.width-10), "y": self.rng.uniform(10, self.cfg.height-10),
                "size": size, "dx": 0.0, "dy": 0.0, "color": star_color,
                "brightness": self._sample_brightness("star", size), "light_curve": None,
                "fake_debris": False,
                **psf,
            }
            # 恒星伪装碎片：获得伪造运动轨迹，长曝光中产生拖尾
            if self.rng.random() < self.cfg.star_fake_debris_prob:
                obj["fake_debris"] = True
                fake_speed = self.rng.uniform(*self.cfg.speed_range)
                fake_angle = self.rng.uniform(0, 2 * np.pi)
                obj["dx"] = fake_speed * np.cos(fake_angle)
                obj["dy"] = fake_speed * np.sin(fake_angle)
                obj["light_curve"] = self._make_light_curve(obj["brightness"], scene_params)
            objects.append(obj)

        # ---- 生成碎片 ----
        for _ in range(num_debris):
            size = self._sample_size("debris")
            psf = self._sample_psf()
            base_I = self._sample_brightness("debris", size)
            speed = self.rng.uniform(*self.cfg.speed_range)
            angle = self.rng.uniform(0, 2 * np.pi)
            curve = self._make_light_curve(base_I, scene_params)
            # short_confusion_scale: lerp debris color toward white [1,1,1]
            # scale=0 -> original bluish [0.65,0.70,0.75]; scale=1 -> white [1,1,1]
            debris_color = np.array([0.65, 0.70, 0.75]) + sconf * (np.array([1.0, 1.0, 1.0]) - np.array([0.65, 0.70, 0.75]))
            debris_color = np.clip(debris_color + self.rng.uniform(-0.04, 0.04, 3), 0.5, 1.0)
            obj = {
                "id": len(objects), "class": "debris", "class_id": 1,
                "x": self.rng.uniform(30, self.cfg.width-30), "y": self.rng.uniform(30, self.cfg.height-30),
                "size": size, "dx": speed * np.cos(angle), "dy": speed * np.sin(angle),
                "color": debris_color,
                "light_curve": curve, "fake_star": False,
                **psf,
            }
            # 碎片伪装恒星：失去运动，长曝光中无拖尾，仅见静止点源
            if self.rng.random() < self.cfg.debris_fake_star_prob:
                obj["fake_star"] = True
                obj["dx"] = 0.0
                obj["dy"] = 0.0
            objects.append(obj)

        return objects

    def _render_psf(self, img, mask, cx, cy, radius, intensity, color, class_id,
                    sigma_core=None, halo_weight=0.0, halo_scale=3.0):
        """Render a Gaussian PSF core plus an optional diffuse halo (soft edges).

        Radius is the object size used for mask/bounding-box scale; sigma_core
        sets the core width (falls back to the legacy size-based width).
        """
        H, W = img.shape[:2]
        if sigma_core is None:
            sigma_core = max(self.cfg.psf_sigma_base, radius * 0.25)
        sigma_core = max(float(sigma_core), self.cfg.psf_sigma_base)
        sigma_halo = sigma_core * max(halo_scale, 1.0)
        half_w = int(np.ceil(4.0 * max(sigma_core, sigma_halo if halo_weight > 0 else sigma_core)))
        y_min, y_max = max(0, int(cy)-half_w), min(H, int(cy)+half_w+1)
        x_min, x_max = max(0, int(cx)-half_w), min(W, int(cx)+half_w+1)
        if y_min >= y_max or x_min >= x_max: return
        yy, xx = np.mgrid[y_min:y_max, x_min:x_max]
        dist2 = (xx - cx)**2 + (yy - cy)**2
        psf = np.exp(-dist2 / (2 * sigma_core**2))
        if halo_weight > 0:
            psf = (1.0 - halo_weight) * psf + halo_weight * np.exp(-dist2 / (2 * sigma_halo**2))
        psf /= psf.max()
        img[y_min:y_max, x_min:x_max] = np.maximum(img[y_min:y_max, x_min:x_max], (color * intensity * psf[:, :, None]).astype(np.float32))
        mask_radius = max(radius * self.cfg.mask_radius_scale, 1.0)
        mask[y_min:y_max, x_min:x_max][dist2 <= mask_radius**2] = class_id + 1

    def _render_trail(self, img, mask, obj, light_curve):
        for i, t in enumerate(np.linspace(0, 1, self.cfg.trail_samples)):
            self._render_psf(img, mask, obj["x"] + obj["dx"]*(t-0.5), obj["y"] + obj["dy"]*(t-0.5),
                             obj["size"], light_curve[i], obj["color"], obj["class_id"],
                             sigma_core=obj["psf_sigma"], halo_weight=obj["psf_halo_weight"],
                             halo_scale=obj["psf_halo_scale"])

    def generate(self):
        scene_params = self._sample_scene_params()
        objects = self._init_objects(scene_params)
        base_bg = self._make_background_base(scene_params)
        short_img, short_mask = self._generate_background(scene_params, base_bg)
        long_img, long_mask = self._generate_background(scene_params, base_bg)
        short_t = scene_params["short_t"]
        for obj in objects:
            if obj["class"] == "star":
                for img, mask in ((short_img, short_mask), (long_img, long_mask)):
                    self._render_psf(img, mask, obj["x"], obj["y"], obj["size"], obj["brightness"],
                                     obj["color"], obj["class_id"], sigma_core=obj["psf_sigma"],
                                     halo_weight=obj["psf_halo_weight"], halo_scale=obj["psf_halo_scale"])
            else:
                snap_idx = int(short_t * (self.cfg.trail_samples - 1))
                sx, sy = obj["x"] + obj["dx"]*(short_t-0.5), obj["y"] + obj["dy"]*(short_t-0.5)
                # short exposure: debris rendered at actual size (snapshot, no trail)
                self._render_psf(short_img, short_mask, sx, sy, obj["size"], obj["light_curve"][snap_idx],
                                 obj["color"], obj["class_id"], sigma_core=obj["psf_sigma"],
                                 halo_weight=obj["psf_halo_weight"], halo_scale=obj["psf_halo_scale"])
                self._render_trail(long_img, long_mask, obj, obj["light_curve"])
        return short_img, long_img, short_mask, long_mask, self._gen_anns(objects, scene_params)

    def _gen_anns(self, objects, scene_params):
        short_anns, long_anns = [], []
        short_t = scene_params["short_t"]
        bg_th = scene_params["bg_gray"] + 3.0 * scene_params["bg_noise_sigma"]
        for obj in objects:
            sx, sy = obj["x"] + obj["dx"]*(short_t-0.5), obj["y"] + obj["dy"]*(short_t-0.5)
            # bbox = 实际可见半径：从峰值亮度沿 PSF 衰减到背景阈值处的距离
            # 可见条件: peak * exp(-r²/(2σ²)) > bg_th → r = σ * sqrt(2*ln(peak/bg_th))
            psf_sigma = obj["psf_sigma"]
            if obj["class"] == "star":
                peak = obj["brightness"] * obj["color"].max()
            else:
                snap_idx = int(short_t * (self.cfg.trail_samples - 1))
                peak = obj["light_curve"][snap_idx] * obj["color"].max()
            if peak > bg_th:
                r_visible = psf_sigma * np.sqrt(2 * np.log(peak / bg_th))
            else:
                r_visible = 0.0
            r_box = max(r_visible, 1.5)  # 最小 1.5px，保证极小目标也有框
            short_anns.append({"id": obj["id"], "class": obj["class"], "class_id": obj["class_id"],
                "center": [float(sx), float(sy)], "bbox": [float(sx-r_box), float(sy-r_box), float(sx+r_box), float(sy+r_box)],
                "instant_intensity": float(obj["light_curve"][int(short_t*(self.cfg.trail_samples-1))]) if obj["class"]=="debris" else float(obj["brightness"])})
            if obj["class"] == "star":
                pts = [[float(obj["x"]), float(obj["y"])]]; traj_len, ar = 0.0, 1.0
                ls = {"mean": float(obj["brightness"]), "std": 0.0, "discontinuity_count": 0}
            else:
                t_steps = np.linspace(0, 1, self.cfg.trail_samples)
                pts = [[float(obj["x"]+obj["dx"]*(t-0.5)), float(obj["y"]+obj["dy"]*(t-0.5))] for t in t_steps]
                pa = np.array(pts); traj_len = float(np.sum(np.sqrt(np.sum(np.diff(pa, axis=0)**2, axis=1))))
                dx_r, dy_r = pa[:,0].max()-pa[:,0].min(), pa[:,1].max()-pa[:,1].min()
                ar = float(max(dx_r, dy_r)/(min(dx_r, dy_r)+1e-3))
                ls = {"mean": float(np.mean(obj["light_curve"])), "std": float(np.std(obj["light_curve"])),
                      "max": float(np.max(obj["light_curve"])), "discontinuity_count": int(np.sum(np.diff(obj["light_curve"]) < -0.25))}
            xs, ys = zip(*pts); margin = max(obj["size"] * self.cfg.mask_radius_scale, 1.0)
            long_anns.append({"id": obj["id"], "class": obj["class"], "class_id": obj["class_id"],
                "polyline": pts, "bbox": [float(min(xs)-margin), float(min(ys)-margin), float(max(xs)+margin), float(max(ys)+margin)],
                "motion_vector": [float(obj["dx"]), float(obj["dy"])], "trajectory_length": traj_len, "aspect_ratio": ar,
                "cross_exposure_offset": float(np.sqrt((sx-obj["x"])**2+(sy-obj["y"])**2)), "light_variability": ls,
                "fake_debris": obj.get("fake_debris", False), "fake_star": obj.get("fake_star", False)})
        return {"short_detections": short_anns, "long_trajectories": long_anns}

    # ── YOLO format helpers ────────────────────────────────────────

    @staticmethod
    def _bbox_to_yolo_det(bbox, img_w, img_h, class_id):
        """Convert [x1,y1,x2,y2] pixel → YOLO detection: cls cx cy w h (normalised).
        YOLO class 0-indexed: 0=star, 1=debris."""
        yolo_cls = class_id
        cx = (bbox[0] + bbox[2]) / 2.0 / img_w
        cy = (bbox[1] + bbox[3]) / 2.0 / img_h
        w = (bbox[2] - bbox[0]) / img_w
        h = (bbox[3] - bbox[1]) / img_h
        return f"{yolo_cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"

    @staticmethod
    def _mask_to_yolo_seg(mask, class_id, img_w, img_h, epsilon=0.5):
        """Extract contours from mask → YOLO segmentation polygon string.
        class_id: YOLO class (0=star, 1=debris).
        mask values: 0=bg, 1=star, 2=debris."""
        mask_value = class_id + 1  # convert YOLO class to mask value
        binary = (mask == mask_value).astype(np.uint8) * 255
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        lines = []
        for cnt in contours:
            if len(cnt) < 3:
                continue
            cnt = cnt.squeeze(1).astype(np.float32)
            cnt[:, 0] /= img_w
            cnt[:, 1] /= img_h
            pts = cnt.flatten()
            lines.append(f"{class_id} " + " ".join(f"{p:.6f}" for p in pts))
        return lines

    @staticmethod
    def _obj_to_long_label(obj, short_t, trail_samples, img_w, img_h):
        """Generate long-exposure label with bbox + motion vector + trajectory info."""
        cls_id = obj["class_id"]
        dx, dy = obj["dx"], obj["dy"]
        # centre in normalised coords
        cx = obj["x"] / img_w
        cy = obj["y"] / img_h
        # motion direction + speed
        speed = np.sqrt(dx**2 + dy**2)
        angle = float(np.arctan2(dy, dx))
        # bbox over full trail
        trail_margin = max(obj["size"] * 2.0, 3.0)
        if obj["class"] == "star":
            x1 = obj["x"] - trail_margin; y1 = obj["y"] - trail_margin
            x2 = obj["x"] + trail_margin; y2 = obj["y"] + trail_margin
        else:
            t_steps = np.linspace(0, 1, trail_samples)
            pts_x = [obj["x"] + dx * (t - 0.5) for t in t_steps]
            pts_y = [obj["y"] + dy * (t - 0.5) for t in t_steps]
            x1, y1 = min(pts_x) - trail_margin, min(pts_y) - trail_margin
            x2, y2 = max(pts_x) + trail_margin, max(pts_y) + trail_margin
        bx = (x1 + x2) / 2.0 / img_w
        by = (y1 + y2) / 2.0 / img_h
        bw = (x2 - x1) / img_w
        bh = (y2 - y1) / img_h
        return f"{cls_id} {bx:.6f} {by:.6f} {bw:.6f} {bh:.6f} {dx:.3f} {dy:.3f} {speed:.3f} {angle:.4f}"

    def save_to_dir(self, short_img, long_img, short_mask, long_mask, anns, save_dir, idx):
        """Save in YOLO-compatible directory structure."""
        sid = f"{idx:04d}"
        W, H = self.cfg.width, self.cfg.height
        short_t = 0.5  # default; actual per-sample t not stored, use centre

        # dirs
        for sub in ["images", "long_images", "masks", "long_masks",
                     "labels", "long_labels", "labels_segment", "long_labels_segment"]:
            os.makedirs(os.path.join(save_dir, sub), exist_ok=True)

        # images (PNG)
        Image.fromarray((short_img * 255).astype(np.uint8)).save(
            os.path.join(save_dir, "images", f"{sid}.png"))
        Image.fromarray((long_img * 255).astype(np.uint8)).save(
            os.path.join(save_dir, "long_images", f"{sid}.png"))

        # masks (PNG, 0/1/2 values)
        Image.fromarray(short_mask.astype(np.uint8)).save(
            os.path.join(save_dir, "masks", f"{sid}.png"))
        Image.fromarray(long_mask.astype(np.uint8)).save(
            os.path.join(save_dir, "long_masks", f"{sid}.png"))

        # detection labels (YOLO format, short exposure snapshot)
        det_lines = []
        for det in anns["short_detections"]:
            det_lines.append(self._bbox_to_yolo_det(det["bbox"], W, H, det["class_id"]))
        with open(os.path.join(save_dir, "labels", f"{sid}.txt"), "w") as f:
            f.write("\n".join(det_lines) + "\n" if det_lines else "")

        # segmentation labels — extract contours, fall back to bbox rectangle
        seg_short = self._gen_seg_with_fallback(short_mask, anns["short_detections"], W, H)
        with open(os.path.join(save_dir, "labels_segment", f"{sid}.txt"), "w") as f:
            f.write("\n".join(seg_short) + "\n" if seg_short else "")

        # long exposure labels: YOLO 5-field + motion + fake-status as comment
        long_det = []
        for traj in anns["long_trajectories"]:
            extra = []
            if traj.get("fake_debris"):
                extra.append("FAKE_DEBRIS")
            if traj.get("fake_star"):
                extra.append("FAKE_STAR")
            tag = " [" + ",".join(extra) + "]" if extra else ""
            long_det.append(f"{traj['class_id']} "
                            f"{(traj['bbox'][0]+traj['bbox'][2])/2/W:.6f} "
                            f"{(traj['bbox'][1]+traj['bbox'][3])/2/H:.6f} "
                            f"{(traj['bbox'][2]-traj['bbox'][0])/W:.6f} "
                            f"{(traj['bbox'][3]-traj['bbox'][1])/H:.6f}"
                            # f" dx={traj['motion_vector'][0]:.3f} dy={traj['motion_vector'][1]:.3f}"
                            # f" len={traj['trajectory_length']:.2f} ar={traj['aspect_ratio']:.2f}{tag}"
                            )
        with open(os.path.join(save_dir, "long_labels", f"{sid}.txt"), "w") as f:
            f.write("\n".join(long_det) + "\n" if long_det else "")

        # long segmentation — extract contours, fall back to bbox
        long_seg = self._gen_seg_with_fallback(long_mask, anns["long_trajectories"], W, H)
        with open(os.path.join(save_dir, "long_labels_segment", f"{sid}.txt"), "w") as f:
            f.write("\n".join(long_seg) + "\n" if long_seg else "")

    def _gen_seg_with_fallback(self, mask, detections, W, H):
        """Extract contours per class; if none found, use bbox rectangle instead."""
        lines = []
        done_classes = set()
        for det in detections:
            cls_id = det["class_id"]
            if cls_id in done_classes:
                continue
            done_classes.add(cls_id)

            seg_lines = self._mask_to_yolo_seg(mask, cls_id, W, H)
            if seg_lines:
                lines.extend(seg_lines)
            else:
                # fallback: use bbox as rectangle polygon
                bbox = det["bbox"]
                x1, y1 = bbox[0] / W, bbox[1] / H
                x2, y2 = bbox[2] / W, bbox[3] / H
                rect = f"{cls_id} {x1:.6f} {y1:.6f} {x2:.6f} {y1:.6f} {x2:.6f} {y2:.6f} {x1:.6f} {y2:.6f}"
                lines.append(rect)
        return lines


# if __name__ == "__main__":
#     cfg = DebrisSimConfig(
#         width=512, height=512,
#         num_debris=(8, 18),
#         num_stars=(5, 20),
#         seed=42,
#         save_dir="./datasets/debris_sim",
#     )

#     gen = SpaceDebrisDataGenerator(cfg)

#     train_samples = 4000
#     val_samples = 1000

#     for split, n in [("train", train_samples), ("val", val_samples)]:
#         split_dir = os.path.join(cfg.save_dir, split)
#         for sub in ["images", "long_images", "labels", "long_labels"]:
#             os.makedirs(os.path.join(split_dir, sub), exist_ok=True)

#         print(f"Generating {split} set ({n} images)...")
#         for i in range(n):
#             short_img, long_img, _, _, anns = gen.generate()
#             sid = f"{i:04d}"
#             W, H = cfg.width, cfg.height

#             Image.fromarray((short_img * 255).astype(np.uint8)).save(
#                 os.path.join(split_dir, "images", f"{sid}.png"))
#             Image.fromarray((long_img * 255).astype(np.uint8)).save(
#                 os.path.join(split_dir, "long_images", f"{sid}.png"))

#             # Short-exposure labels (YOLO detection format)
#             det_lines = []
#             for det in anns["short_detections"]:
#                 det_lines.append(SpaceDebrisDataGenerator._bbox_to_yolo_det(
#                     det["bbox"], W, H, det["class_id"]))
#             with open(os.path.join(split_dir, "labels", f"{sid}.txt"), "w") as f:
#                 f.write("\n".join(det_lines) + "\n" if det_lines else "")

#             # Long-exposure labels
#             long_det = []
#             for traj in anns["long_trajectories"]:
#                 long_det.append(f"{traj['class_id']} "
#                                 f"{(traj['bbox'][0]+traj['bbox'][2])/2/W:.6f} "
#                                 f"{(traj['bbox'][1]+traj['bbox'][3])/2/H:.6f} "
#                                 f"{(traj['bbox'][2]-traj['bbox'][0])/W:.6f} "
#                                 f"{(traj['bbox'][3]-traj['bbox'][1])/H:.6f}")
#             with open(os.path.join(split_dir, "long_labels", f"{sid}.txt"), "w") as f:
#                 f.write("\n".join(long_det) + "\n" if long_det else "")

#             if (i + 1) % 500 == 0:
#                 print(f"  {split}: {i+1}/{n}")

#     print(f"Done. Data saved to {cfg.save_dir}/")
#     print(f"  train/: {train_samples} images")
#     print(f"  val/:   {val_samples} images")