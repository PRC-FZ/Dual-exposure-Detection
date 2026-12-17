# Detection code

A multi-channel object detection codebase (modified from Ultralytics YOLO) that
supports arbitrary input sources and channel layouts. It can be used for
multi-source, temporal, multispectral, hyperspectral and other custom projects,
and includes the dual-exposure detector variants from the paper
"Exposure-Based Temporal Encoding for Lightweight Space Debris Detection in
Star Fields".

## Core capability: arbitrary multi-channel input

Detection is not restricted to three-channel RGB. Input sources are declared
in the dataset YAML via `modality_channels`, a list giving the channel count of
each source. The loader reads every source with its own channel setting
(1 = grayscale, 3 = color), pairs files by filename and concatenates the
sources along the channel dimension. The model input layer, data loader,
augmentation, inference preprocessing, GFLOPs calculation and model summary
all follow the resulting total channel count.

| Scenario | `modality_channels` | Notes |
|---|---|---|
| Multi-source: visible + infrared | `[3, 1]` | two aligned folders |
| Multi-source: visible + infrared + depth | `[3, 1, 1]` | three aligned folders |
| Temporal: short + long exposure | `[1, 1]` | exposure pair |
| Temporal: N frames or N encoded windows | `[1, 1, 1, ...]` | one folder per time sample / encoding |
| Multispectral / hyperspectral | `[1, 1, 1, ...]` or `[3, 3, ...]` | one folder per band or per three-band group |
| Multi-dataset pooling | nested `train` lists | optionally combined with `modality_channels` |

- The number of sources is arbitrary; total input channels = sum of
  `modality_channels`.
- Files across source folders are matched by identical relative path and
  filename.
- Labels are read from the `labels/` folder next to the parent of the first
  source path (for example `train/images` → `train/labels`; `images_vis` under
  a dataset root → `labels/` under that root).
- Model YAML `channels` must match the total input channels; if `channels` is
  omitted from the model YAML, the dataset YAML value is used automatically.
- Single-modality datasets can use `channels: 1` or `channels: 3` directly.

### Dataset YAML example

```yaml
path: ../datasets/debris_sim
modality_channels: [1, 1]
train:
  - train/images
  - train/long_images
val:
  - val/images
  - val/long_images
names:
  0: star
  1: debris
```

More ready-made templates are in `configs/datasets/examples/`
(`multisource_vis_ir.yaml`, `multisource_vis_ir_depth.yaml`,
`temporal_multi_frame.yaml`, `multispectral_bands.yaml`) and in
`ultralytics/cfg/datasets/` (`example-dual-modal.yaml`,
`example-multi-modal.yaml`, `example-multi-dataset.yaml`,
`example-multi-dataset-pool.yaml`, `example-grayscale.yaml`,
`example-rgb.yaml`).

For hyperspectral or multispectral data, organize each band (or three-band
group) in a separate folder with identical filenames and list the source
channel counts in `modality_channels`; the network then receives the full band
stack as one input tensor.

## Usage

Run commands from this `detection/` folder. The local `ultralytics` package is
imported directly from this directory, so an additional `pip install
ultralytics` is not required (and should be avoided if it would shadow the
local package).

```bash
pip install -r requirements.txt
```

### Train

```bash
python train.py \
  --model configs/models/mgds-mec.yaml \
  --data configs/datasets/dual_exposure.yaml \
  --imgsz 512 --batch 16 --device 0
```

Use any model YAML whose `channels` matches the dataset's total channels, or
omit `channels` in the model YAML to inherit it from the dataset YAML.
`--weights` optionally loads existing weights for fine-tuning.

### Validate

```bash
python val.py --model configs/models/mgds-mec.yaml \
  --weights runs/detect/train/weights/best.pt \
  --data configs/datasets/dual_exposure.yaml
```

### Predict (single or multiple sources)

```bash
# Two aligned sources: short + long exposure
python predict.py --model configs/models/mgds-mec.yaml \
  --weights runs/detect/train/weights/best.pt \
  --source ./datasets/debris_sim/val/images/0000.png \
           ./datasets/debris_sim/val/long_images/0000.png \
  --channels 1 1 --save

# Three sources: visible + infrared + depth
python predict.py --model configs/models/<model>.yaml \
  --weights path/to/weights.pt \
  --source path/to/vis path/to/ir path/to/depth \
  --channels 3 1 1 --save
```

`--channels` accepts space-separated or comma-separated integers, or a single
integer for one source. Video streams and image folders are handled by the
underlying predictor as well.

## Directory structure

```
detection/
├── train.py                    # training entry point
├── val.py                      # validation entry point
├── predict.py                  # single-/multi-source inference
├── requirements.txt
├── configs/
│   ├── models/                 # model YAML definitions
│   └── datasets/               # dataset YAML examples
├── docs/
│   └── MODIFICATIONS.md        # changes relative to the base YOLO package
└── ultralytics/                # modified detection package
```

## Model configs

`configs/models/` contains the model definitions used in the study, which can
be used directly or adapted as examples of custom multi-channel architectures:

| Config | Purpose |
|---|---|
| `mgds-mec.yaml` | Dual-exposure detector example with first-layer difference encoding |
| `naive-concat-lite.yaml`, `naive-concat.yaml` | Two-channel concatenation variants |
| `single-short.yaml`, `single-long.yaml` | Single-exposure baselines |
| `mgds-mg-v2.yaml`, `mgds-v2-fast.yaml` | Gating-based two-channel variants |
| `mgds-fast.yaml`, `mgds-fast-nodual.yaml`, `mgds-nogate.yaml`, `mgds-nomb.yaml`, `mgds-ca.yaml`, `mgds.yaml` | Architecture variants |
| `abl-dc.yaml`, `abl-dc-mg.yaml`, `abl-dc-ca.yaml`, `abl-dc-mg-mb.yaml` | Component ablation variants |

Custom modules such as `MotionEnhancedConv`, `MotionGate`,
`MotionChannelConcat`, `DualConv`, `SplitStream`, `CrossAttention`,
`CrossAttentionLGA`, `DualFusion` and `MultiBranch` are registered in
`ultralytics/nn/modules/dual_stream.py`, `ultralytics/nn/modules/__init__.py`
and `ultralytics/nn/tasks.py`, and can be referenced by name in any model YAML.
New multi-channel models can be created by editing a YAML file and setting
`channels` to the required total input channel count.

## License and acknowledgement

This folder contains a modified copy of the Ultralytics YOLO package, which is
distributed under the GNU Affero General Public License v3.0 (AGPL-3.0). The
license text is provided in `../LICENSE`. Original source-file license headers
are retained; upstream documentation, examples, metadata and branding files
are not included in this release.
