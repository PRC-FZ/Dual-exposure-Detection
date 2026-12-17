"""Temporal operators on chronological arrays, in linear DN."""

import numpy as np


def gray(frames):
    x = np.asarray(frames)
    if x.ndim == 4:
        return x.mean(-1, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError("Expected T,H,W[,C]")
    return x.astype(np.float32, copy=False)


def mec(frames):
    """Channels [latest short, causal mean, absolute difference]."""
    w = gray(frames)
    s = w[-1]
    mean_frame = w.mean(0)
    return np.stack([s, mean_frame, np.abs(mean_frame - s)])


def encode(frames, event_source=None, threshold=0.18, code=None, parts=4):
    w = gray(frames)
    n = len(w)
    if not n or threshold <= 0 or parts < 1:
        raise ValueError("Invalid temporal settings")
    s, mean_frame, d = mec(w)
    mask = np.asarray(
        code
        if code is not None
        else (np.arange(n) < max(1, n // 6)) | (np.arange(n) >= n - n // 3),
        dtype=np.float32,
    )
    if (
        mask.shape != (n,)
        or not np.isfinite(mask).all()
        or mask.min() < 0
        or mask.sum() == 0
    ):
        raise ValueError("Expected K nonnegative shutter weights with positive sum")
    c = w if event_source is None else gray(event_source)
    if c.shape != w.shape:
        raise ValueError("Event input must align with frames")
    ref = np.log(c[0] + 1e-5)
    events = np.zeros_like(s)
    for image in c[1:]:
        step = np.trunc((np.log(image + 1e-5) - ref) / threshold)
        ref += step * threshold
        events += step
    return dict(
        short=s,
        long=mean_frame,
        difference=d,
        ratio=(mean_frame + 1) / (s + 1),
        events=events,
        coded=np.average(w, axis=0, weights=mask),
        windows=np.stack([a.mean(0) for a in np.array_split(w, min(n, parts))]),
    )
