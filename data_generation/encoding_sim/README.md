# Time-resolved dual-exposure simulator and exposure-encoding generator

`encoding_sim.py` renders a short-exposure video of a star field with moving
debris, then derives the long exposure and several exposure encodings from the
same temporal window.

## Model

- A continuous scene (static stars + moving debris) is rendered as a sequence
  of short-exposure frames `I_s(t_m)`.
- The long exposure is the sliding-window mean of the video:

  `I_l(t_m) = (1/K) * sum_{j=m-K/2}^{m+K/2-1} I_s(t_j)`

  which approximates the continuous integral of the scene over the window.
  `validate_long_exposure()` checks this numerically.
- The short exposure follows the class-confusion design: by default the debris
  is sampled from the same brightness/size distribution as the stars, so a
  single short frame does not reveal it. `--confusion` additionally enables
  heuristic star/debris appearance mixing.

## Encodings

From the same temporal window the simulator builds:

| Name | Construction |
|---|---|
| difference | `abs(I_l - I_s)` |
| ratio | `log10(I_l / (I_s + eps))` |
| N exposures | the K short frames in the window |
| coded shutter | `sum_k c_k I_s(t_k) / sum_k c_k` |
| events | `sum_k [log I_s(t_k) - log I_s(t_{k-1})]` |
| prediction | `abs(I_l - I_hat_l)`, where `I_hat_l` is a star-only background prediction |

## Usage

```bash
# One demo scene (frames, short/long, labels, encodings)
python encoding_sim.py demo --out demo_dir

# A dataset of N scenes (optionally save the short-exposure video frames)
python encoding_sim.py dataset --out data_dir --n 100 --save-video --confusion
```

Outputs per scene `<sid>`:

```
short/<sid>.png
long/<sid>.png
labels/<sid>.txt
long_labels/<sid>.txt
video/<sid>/00.png ...          (with --save-video)
encodings/<sid>/difference.png
encodings/<sid>/ratio.png
encodings/<sid>/coded_shutter.png
encodings/<sid>/events.png
encodings/<sid>/prediction_residual.png
```

## Key parameters (`SimConfig`)

- `size` (default 256), `n_stars` (55), `n_debris` (1)
- `n_frames` (32), `K` (16 frames per long window), `center` (16, short frame)
- `speed_px` (target displacement over one window), `angle_deg`
- `drift_px` (common platform drift over one window; default 0 = aligned pair)
- `same_appearance` (True by default)
- `short_confusion`, `star_fake_debris_prob`, `debris_fake_star_prob`
- `n_faint_stars`, `bg_texture`
- per-object `psf_sigma`
