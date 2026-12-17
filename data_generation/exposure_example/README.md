# Exposure-encoding example

`exposure_simulator.py` is a compact standalone sliding-window simulator: it
renders a sequence of short-exposure frames of a star field with a moving
target and produces the corresponding long exposure, difference, ratio,
N-exposure, coded-shutter, event and prediction panels.

`fig_encoding_design.py` uses this simulator to draw the example figure of the
exposure-encoding design space and writes `fig_encoding_design.pdf` / `.png`
under `../figures/` relative to this folder.

## Usage

Requires `numpy`, `scipy`, `Pillow`, `matplotlib`:

```bash
python fig_encoding_design.py
```

The script uses a fixed demo scene defined at the top of
`fig_encoding_design.py`; edit the `Namespace(...)` values to change the
scene, target speed, brightness, PSF size, drift or other parameters.
