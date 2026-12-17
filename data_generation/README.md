# Data generation code

Simulation tools for exposure-based space-debris detection. Everything here is
simulation-only: it renders synthetic star fields, moving debris, paired or
time-resolved exposures, labels and exposure encodings.

## Subfolders

### `benchmark_pairs/` — paired short/long exposure dataset

- `generator.py`: `SpaceDebrisDataGenerator` / `DebrisSimConfig`. Renders a
  `512 × 512` three-channel scene pair: short exposure at one instant, long
  exposure along the target trajectory (maximum-response projection). Includes
  wide faint-to-bright brightness ranges, per-object PSF width and diffuse
  halo, tumbling light curves with fade/flare/glint intervals, background
  gradient/texture parameters, per-exposure Gaussian noise and deliberate
  class overlap.
- `generate_dataset.py`: generates the paired dataset (short/long images,
  YOLO labels, long-exposure labels, masks, segmentation labels, dataset YAML)
  for `train` / `val` / optional `test` splits.
- `generate_highnoise_validation.py`: regenerates the validation scenes with
  raised background noise using the same RNG stream, producing a paired
  high-noise validation set.

### `temporal_exposure_dataset/` — short-exposure video + sliding-window long exposures + encodings

The new JSSE exposure-pipeline code:

- `generate.py` (+ `generate.json`): renders continuous short-exposure video
  sequences with a photon/sensor noise model, then derives long exposures as
  sliding-window temporal means for one or more window lengths. It writes raw
  sequences (`raw.npy`), per-frame short images, long-window images, YOLO
  labels, tracks, and preview videos.
- `temporal.py`: temporal operators; `encode()` returns
  `short`, `long`, `difference`, `ratio`, `events`, `coded` shutter and
  `N`-exposure `windows`, and `mec()` returns `[short, mean, |mean − short|]`.
- `export_yolo.py`: exports matching short/long YOLO images and labels for a
  chosen window length and stride.
- `loader.py`: sequence-safe PyTorch `ExposureDataset` / `collate` returning
  three-channel `[short, window mean, difference]` inputs and annotations.
- `verify_dataset.py`, `test_pipeline.py`: frame/label/encoding consistency
  checks and pipeline smoke test.
- `video.json`, `VIDEO.md`: video generation configuration and validation
  instructions.

### `encoding_sim/` — time-resolved exposure-encoding simulator

- `encoding_sim.py`: renders a short-exposure video of a star field and
  derives the long exposure plus six exposure encodings:
  difference, ratio, N exposures, coded shutter, events and prediction.
- Command-line modes: `demo` (single demo scene with images and encodings)
  and `dataset` (a directory of scenes, optional video frames).

### `exposure_example/` — exposure-encoding illustration

- `exposure_simulator.py` + `fig_encoding_design.py`: compact standalone
  sliding-window example that produces the six exposure representations and
  draws the design-space figure.

## Typical commands

```bash
# 1) Paired benchmark dataset (from repository root)
python data_generation/benchmark_pairs/generate_dataset.py \
    --out ./datasets/debris_sim --train 2000 --val 1000

# 2) Paired high-noise validation set
python data_generation/benchmark_pairs/generate_highnoise_validation.py \
    --out ./datasets/debris_sim_highnoise_paired

# 3) Sliding-window video dataset and encodings
cd data_generation/temporal_exposure_dataset
python generate.py --config generate.json --out data
python export_yolo.py data yolo36 --window 36 --stride 2
python test_pipeline.py

# 4) Video demo generation and verification
python generate.py --config video.json --out demo
python verify_dataset.py demo/train/seq_000031

# 5) Six exposure encodings demo
cd ../encoding_sim
python encoding_sim.py demo --out demo_dir

# 6) Exposure-encoding figure example
cd ../exposure_example
python fig_encoding_design.py
```

## Dependencies

- `benchmark_pairs/`: `numpy`, `Pillow`, `opencv-python`, `tqdm`, `PyYAML`.
- `temporal_exposure_dataset/`: see `requirements.txt` (`numpy`, `scipy`,
  `Pillow`, `torch`); optional video preview needs `ffmpeg` and `ffprobe` in
  `PATH`.
- `encoding_sim/` and `exposure_example/`: `numpy`, `scipy`, `Pillow`,
  `matplotlib`.

See each subfolder's `README.md` (and `VIDEO.md`) for parameter details.
