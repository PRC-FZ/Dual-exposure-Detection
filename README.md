# Multi-Channel Detection Code and Exposure Data Generation

This repository contains two self-contained parts:

```
Dual-exposure-Detection/
├── detection/          # arbitrary multi-channel / multi-source detection code
├── data_generation/    # paired-exposure, temporal-video and exposure-encoding simulators
├── LICENSE             # AGPL-3.0 (inherited from the base YOLO package)
└── README.md
```

---

## `detection/`: multi-source / temporal / hyperspectral detection

`detection/` is a detection codebase (modified from Ultralytics YOLO) whose
input is **not restricted to three-channel RGB**. Input sources are declared in
the dataset YAML and concatenated along the channel dimension, while the
model, data loader, augmentation, inference preprocessing and GFLOPs/summary
utilities all support the resulting arbitrary input channel count.

The core configuration entry is `modality_channels`: a list giving the channel
count of each input source. Source folders are paired by filename and merged
into one multi-channel sample.

Examples of supported scenarios:

| Scenario                                 | Dataset YAML                                              | Source folders (same filenames)               |
| ---------------------------------------- | --------------------------------------------------------- | --------------------------------------------- |
| Multi-source: visible + infrared         | `modality_channels: [3, 1]`                               | `images_vis/`, `images_ir/`                   |
| Multi-source: visible + infrared + depth | `modality_channels: [3, 1, 1]`                            | `images_vis/`, `images_ir/`, `images_depth/`  |
| Temporal: short + long exposure pair     | `modality_channels: [1, 1]`                               | `images/`, `long_images/`                     |
| Temporal: N frames / N time windows      | `modality_channels: [1, 1, 1, ...]`                       | one folder per frame or per temporal encoding |
| Multispectral / hyperspectral bands      | `modality_channels: [1, 1, 1, ...]` or `[3, 3, ...]`      | one folder per band or per three-band group   |
| Multi-dataset pooling                    | nested `train` lists, optionally with `modality_channels` | several datasets jointly trained              |

- Each source is loaded as 1-channel grayscale (`1`) or 3-channel color (`3`);
  the number of sources and the total channel count (the sum) are arbitrary.
- Multi-source inference accepts a source list and a matching channel list:
  `model.predict(source=[path0, path1, ...], channels=[c0, c1, ...])`.
- Model YAML `channels` must equal the total input channels (if omitted, the
  dataset YAML value is used). Any standard YOLO backbone/head can be combined
  with the multi-channel input path.
- Ready-made dataset templates are in
  `detection/ultralytics/cfg/datasets/` (`example-dual-modal.yaml`,
  `example-multi-modal.yaml`, `example-multi-dataset.yaml`,
  `example-multi-dataset-pool.yaml`, etc.).

Minimal multi-source dataset YAML:

```yaml
path: /path/to/dataset
modality_channels: [3, 1]        # visible + infrared
train:
  - train/images_vis
  - train/images_ir
val:
  - val/images_vis
  - val/images_ir
names:
  0: target
```

See [`detection/README.md`](detection/README.md) for installation, training,
validation and inference commands, and `detection/configs/` for example model
and dataset configurations. The example configs also include the dual-exposure
detector variants used in the paper "Exposure-Based Temporal Encoding for
Lightweight Space Debris Detection in Star Fields".

---

## `data_generation/`: exposure pairs, short-exposure videos and multiple encodings

`data_generation/` contains three generations of simulation tools:

1. **`benchmark_pairs/`** — original paired short/long exposure dataset
   generator. Each sample contains a short-exposure image, a long-exposure
   image, YOLO labels, long-exposure labels, segmentation masks and a dataset
   YAML. Includes a paired high-noise validation-set generator.

2. **`temporal_exposure_dataset/`** — new sliding-window video-based generator
   from the JSSE exposure study:
   - renders a continuous sequence of short-exposure frames with a
     photon/sensor noise model;
   - derives long exposures as sliding-window temporal means for several
     window lengths (`windows` in `generate.json`);
   - exports raw sequences (`raw.npy`), short/long frames, per-frame YOLO
     labels, preview videos (`video.json`, `VIDEO.md`) and YOLO export folders;
   - provides `temporal.py` with temporal operators and multi-encoding
     outputs: `short`, `long`, `difference`, `ratio`, `events`, `coded`
     shutter and `N`-exposure `windows` (plus the three-channel `mec` stack);
   - includes a PyTorch sequence-safe dataset loader (`loader.py`),
     verification tools (`verify_dataset.py`, `test_pipeline.py`) and
     documentation (`README.md`, `VIDEO.md`).

3. **`encoding_sim/` + `exposure_example/`** — time-resolved exposure-encoding
   simulator from the same study:
   - `encoding_sim.py` produces a short-exposure video window and six exposure
     encodings: difference, ratio, N exposures, coded shutter, events and
     prediction, with `demo` and `dataset` command-line modes;
   - `exposure_example/` is a compact sliding-window example that draws the
     exposure-encoding design-space figure.

Typical commands (from the repository root):

```bash
# Paired benchmark dataset
python data_generation/benchmark_pairs/generate_dataset.py \
    --out ./datasets/debris_sim --train 2000 --val 1000

# Short-exposure video + sliding-window long exposures + encodings
cd data_generation/temporal_exposure_dataset
python generate.py --config generate.json --out data
python export_yolo.py data yolo36 --window 36 --stride 2
python test_pipeline.py

# Six exposure encodings demo
cd ../encoding_sim
python encoding_sim.py demo --out demo_dir
```

See [`data_generation/README.md`](data_generation/README.md) and each
subfolder's README for details.

---
