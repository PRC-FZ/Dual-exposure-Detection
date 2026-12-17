# Paired benchmark dataset generator

`generator.py` implements `SpaceDebrisDataGenerator` and `DebrisSimConfig`,
which render synthetic star fields containing stars and debris with paired
short/long exposures and YOLO-format annotations.

## Simulation model

- **Scene.** A `512 × 512` three-channel visible-light image pair is generated
  for each sample, with a dark space background, noise, point-spread functions,
  and a pool of stars and debris.
- **Sources / brightness variation.** Stars and debris are sampled from a wide
  faint-to-bright, log-uniform brightness distribution (`star_bri_range`,
  `debris_bri_range`; can also be set to `uniform`). Some sources are near the
  noise floor while others are bright or saturate, instead of all targets
  having similar brightness.
- **PSF / edge softness.** Every object receives a random core PSF width
  (`psf_sigma_range`, log-uniform) and can carry a diffuse halo
  (`psf_halo_prob`, `psf_halo_weight_range`, `psf_halo_scale_range`), so
  sources range from sharp point-like spots to softer, extended profiles.
- **Short exposure.** Targets are rendered at a single instant within the
  exposure window at their instantaneous brightness.
- **Long exposure.** Moving debris are rendered along their trajectory with
  maximum-response projection at each pixel; stationary targets remain
  point-like.
- **Tumbling light curve.** Debris brightness varies with an irregular
  tumbling curve (multiple harmonics), including:
  - contiguous fade intervals in which the object almost disappears
    (`fade_window_prob`, `fade_window_len_range`, `fade_factor_range`);
  - contiguous bright flare intervals (`flare_window_prob`,
    `flare_window_len_range`, `flare_gain_range`);
  - individual glints and deep fades along the trajectory
    (`glint_prob_range`, `glint_gain_range`, `fade_prob_range`);
  - clipping to `[0, 1]`, so some samples fade to near zero and others
    saturate.
- **Background parameters.** Background is generated from a shared sky base
  (for short and long exposures) plus independent per-exposure Gaussian noise:
  - `bg_gray_range`: mean background level;
  - `bg_noise_sigma_range`: per-exposure noise standard deviation (also
    exposed via `--bg-noise-min/--bg-noise-max` in `generate_dataset.py`);
  - `bg_gradient_amplitude_range`: optional linear sky gradient;
  - `bg_texture_rms_range`, `bg_texture_scale`: optional low-frequency
    background texture.
- **Class overlap.** Part of the debris is rendered as stationary point
  sources, and brightness, size and color distributions overlap between the
  two classes; debris color is shifted toward white.
- **Outputs.** For each split (`train`, `val`, optional `test`) the generator
  writes:
  - `images/`, `long_images/` — short and long exposure PNGs;
  - `labels/` — YOLO detection labels for the short exposure;
  - `long_labels/` — YOLO labels derived from the long-exposure trajectory;
  - `masks/`, `long_masks/` — segmentation masks;
  - `labels_segment/`, `long_labels_segment/` — YOLO segmentation labels.

`generate_dataset.py` writes a dataset YAML with `modality_channels: [1, 1]`
so the multi-channel detector can load both exposures as two aligned inputs.

## Scripts

- `generate_dataset.py`: generate the paired dataset and dataset YAML
  (background noise/gray range can be overridden on the command line).
- `generate_highnoise_validation.py`: build a validation set paired with the
  nominal validation set (same scenes and positions) while raising only the
  background-noise range, preserving the generator's RNG stream.

## Usage

Run from the release root:

```bash
python data_generation/benchmark_pairs/generate_dataset.py \
    --out ./datasets/debris_sim --train 2000 --val 1000

# Optionally override background-noise range (sigma) and mean background level
python data_generation/benchmark_pairs/generate_dataset.py \
    --out ./datasets/debris_sim --train 2000 --val 1000 \
    --bg-noise-min 0.02 --bg-noise-max 0.04 --bg-gray-min 0.01 --bg-gray-max 0.06

python data_generation/benchmark_pairs/generate_highnoise_validation.py \
    --out ./datasets/debris_sim_highnoise_paired
```

The resulting folder is expected at `./datasets/debris_sim`, matching
`detection/configs/datasets/dual_exposure.yaml`. YAML files for single-exposure
or paired high-noise evaluation are also provided under
`detection/configs/datasets/`.

## Notes

- All parameters (object counts, brightness ranges and distribution, PSF
  width/halo, motion speed, tumbling/fade/flare/glint settings, background
  gradient/texture/noise, confusion probabilities, random seed) are exposed in
  `DebrisSimConfig` in `generator.py`.
- Noise, brightness and background values are simulation parameters, not
  calibrated sensor measurements.
