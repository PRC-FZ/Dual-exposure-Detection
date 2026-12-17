# Ultralytics AGPL-3.0 License - https://ultralytics.com/license

"""Multi-stream modules for multi-modal detection.

Designed for paired inputs like long-exposure + short-exposure grayscale images.
Supports N independent streams with separate conv weights, rich cross-modal
interaction (self + cross attention), and adaptive fusion.

Modules:
    SplitStream    - Split input into N streams with per-stream 1x1 conv
    DualConv       - N-stream convolution with independent weights per stream
    CrossAttention - Self-attention + cross-attention for rich feature interaction
    DualFusion     - Adaptive fusion of N streams into a single feature map
"""

import torch
import torch.nn as nn

from ultralytics.nn.modules.conv import Conv

__all__ = ["CrossAttentionLGA", "DualConv", "CrossAttention", "DualFusion", "MultiBranch", "SplitStream",
           "MotionChannelConcat", "MotionGate", "MotionEnhancedConv"]


class SplitStream(nn.Module):
    """Split input into N streams, each with its own 1x1 conv.

    Args:
        c1: Total input channels.
        c2: Total output channels (split evenly across streams).
        splits: Per-stream input channel counts, must sum to c1.
            e.g. [1, 1] for two grayscale inputs, [3, 1] for vis+ir.
    """

    def __init__(self, c1: int, c2: int, splits: list[int] | None = None):
        super().__init__()
        if splits is None:
            n = max(2, c1)
            base = c1 // n
            splits = [base + (1 if i < c1 % n else 0) for i in range(n)]
        assert sum(splits) == c1, (
            f"SplitStream: splits {splits} sum to {sum(splits)}, but input has {c1} channels. "
            f"Pass ch={sum(splits)} to DetectionModel(), e.g. DetectionModel('cfg.yaml', ch={sum(splits)})."
        )
        self.splits = splits
        per_out = c2 // len(splits)
        self.convs = nn.ModuleList([Conv(ch, per_out, 1, 1) for ch in splits])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts, offset = [], 0
        for i, ch in enumerate(self.splits):
            parts.append(self.convs[i](x[:, offset : offset + ch]))
            offset += ch
        return torch.cat(parts, dim=1)


class DualConv(nn.Module):
    """N-stream convolution with independent Conv2d-BN-SiLU weights per stream.

    Input is split evenly into `streams` parts along the channel dimension.
    Total output channels c2 is also split evenly.

    Args:
        c1: Total input channels (all streams combined). Must be divisible by streams.
        c2: Total output channels (all streams combined). Must be divisible by streams.
        k: Kernel size.
        s: Stride.
        p: Padding (auto-computed if None).
        g: Groups per stream conv.
        streams: Number of independent streams (default 2; supports 3, 4, etc.).
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 1,
        s: int = 1,
        p: int | None = None,
        g: int = 1,
        streams: int = 2,
    ):
        super().__init__()
        if c1 % streams != 0 or c2 % streams != 0:
            raise ValueError(
                f"DualConv: c1={c1}, c2={c2} must be divisible by streams={streams}. "
                f"Set ch to a multiple of {streams} in DetectionModel(..., ch=...)."
            )
        self.streams = streams
        per_in = c1 // streams
        per_out = c2 // streams
        self.convs = nn.ModuleList([Conv(per_in, per_out, k, s, p, g) for _ in range(streams)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        per = x.shape[1] // self.streams
        return torch.cat([self.convs[i](x[:, i * per : (i + 1) * per]) for i in range(self.streams)], dim=1)


class CrossAttention(nn.Module):
    """Rich multi-modal interaction: self-attention per stream + cross-attention.

    For each stream:
      - Self gate:   pool(stream_i) -> FC -> sigmoid -> gate stream_i
      - Cross gate:  pool(all streams) -> FC -> sigmoid -> gate stream_i
      - Output:      stream_i * (self_gate + cross_gate) / 2

    This preserves each modality's own features (self) while incorporating
    information from the other modality (cross), reducing interference.

    Args:
        c1: Total input channels (all streams combined, must be even for 2 streams).
        c2: Ignored, for YAML compatibility.
        streams: Number of streams (default 2).
    """

    def __init__(self, c1: int, c2: int = 0, streams: int = 2, gate_alpha: bool = False):
        super().__init__()
        self.streams = streams
        self.gate_alpha = gate_alpha
        per_ch = c1 // streams
        self.self_gates = nn.ModuleList([
            nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(per_ch, per_ch, 1), nn.Sigmoid())
            for _ in range(streams)
        ])
        self.cross_gates = nn.ModuleList([
            nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c1, per_ch, 1), nn.Sigmoid())
            for _ in range(streams)
        ])
        if gate_alpha:
            self.alpha = nn.Parameter(torch.ones(streams) * 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        per = x.shape[1] // self.streams
        outputs = []
        for i in range(self.streams):
            xi = x[:, i * per : (i + 1) * per]
            s = xi * self.self_gates[i](xi)
            c = xi * self.cross_gates[i](x)
            if getattr(self, 'gate_alpha', False):
                a = self.alpha[i].sigmoid()
                outputs.append(s * a + c * (1 - a))
            else:
                outputs.append((s + c) / 2.0)
        return torch.cat(outputs, dim=1)


class CrossAttentionLGA(CrossAttention):
    """CrossAttention with Learnable Gate Alpha per stream.

    Instead of fixed 0.5/0.5 averaging, each stream learns its own
    self-vs-cross weight via sigmoid-gated alpha parameter.
    """
    def __init__(self, c1: int, c2: int = 0, streams: int = 2):
        super().__init__(c1, c2, streams, gate_alpha=True)


class DualFusion(nn.Module):
    """Adaptive fusion of N streams into a single feature map.

    1x1 conv merges all streams, followed by SE-style channel attention
    to adaptively weight the fused features.

    Args:
        c1: Total input channels (all streams combined).
        c2: Output channels (single stream).
    """

    def __init__(self, c1: int, c2: int):
        super().__init__()
        self.fuse = Conv(c1, c2, 1, 1)
        squeeze = max(4, c2 // 16)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c2, squeeze, 1),
            nn.SiLU(),
            nn.Conv2d(squeeze, c2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fused = self.fuse(x)
        return fused * self.se(fused)


class MultiBranch(nn.Module):
    """Multi-scale feature extraction with parallel branches.

    Combines regular conv, maxpool+conv, and dilated convs to capture
    targets at multiple scales. Designed for small point targets (space
    debris/stars) where both fine details and larger context matter.

    Branches (each outputs c2 // 4 channels):
      - Conv 1x1 → Conv 3x3              (local fine detail)
      - MaxPool → Conv 3x3 → Upsample    (regional context)
      - Dilated Conv 3x3, dilation=2     (medium context)
      - Dilated Conv 3x3, dilation=4     (large context, debris trails)

    All branches are concatenated then compressed back to c2 via 1x1 conv.
    A residual connection adds the original input.

    Args:
        c1: Input channels.
        c2: Output channels (same as c1 for residual, or different).
        shortcut: If True, add residual connection.
    """

    def __init__(self, c1: int, c2: int, shortcut: bool = True):
        super().__init__()
        ch = max(c2 // 4, 8)  # per-branch channels

        # Branch 1: local detail
        self.b1 = nn.Sequential(Conv(c1, ch, 1), Conv(ch, ch, 3, p=1))

        # Branch 2: regional context via pooling
        self.b2 = nn.Sequential(
            nn.MaxPool2d(2, 2),
            Conv(c1, ch, 3, p=1),
            nn.Upsample(scale_factor=2, mode="nearest"),
        )

        # Branch 3: medium dilated context
        self.b3 = Conv(c1, ch, 3, p=2, d=2)

        # Branch 4: large dilated context (debris trails)
        self.b4 = Conv(c1, ch, 3, p=4, d=4)

        # Fusion
        self.fuse = Conv(ch * 4, c2, 1)
        self.shortcut = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)
        out = self.fuse(out)
        return out + x if self.shortcut else out


class MotionChannelConcat(nn.Module):
    """Add explicit motion-difference channel to dual-exposure input.

    Input:  [B, 2, H, W]  where ch0=short_exposure, ch1=long_exposure
    Output: [B, c2, H, W] where first 3ch are short+long+|diff|,
            zero-padded to match c2 when width scale inflates channels.

    The motion channel explicitly encodes where trailing occurred in long
    exposure, giving the backbone a direct cue for motion-based detection.
    """

    def __init__(self, c1: int = 2, c2: int = 3):
        super().__init__()
        self.c2 = c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        short = x[:, 0:1, :, :]
        long_ = x[:, 1:2, :, :]
        motion = (long_ - short).abs()
        out = torch.cat([short, long_, motion], dim=1)  # 3ch
        if out.shape[1] < self.c2:
            pad = torch.zeros(out.shape[0], self.c2 - out.shape[1],
                              *out.shape[2:], device=out.device)
            out = torch.cat([out, pad], dim=1)
        elif out.shape[1] > self.c2:
            out = out[:, :self.c2]
        return out


class MotionGate(nn.Module):
    """Asymmetric cross-modal gating: long-exposure gates short-exposure features.

    Unlike CrossAttention (symmetric self+cross), MotionGate is asymmetric:
    - Long-exposure stream → generates spatial + channel gates
    - Short-exposure stream → gated (enhanced/suppressed by motion cues)

    This preserves short-exposure features (primary for detection) while
    allowing long-exposure motion information to modulate them.

    Args:
        c1: Total input channels (all streams combined).
        c2: Ignored, for YAML compatibility.
        streams: Number of streams (default 2).
    """

    def __init__(self, c1: int, c2: int = 0, streams: int = 2):
        super().__init__()
        c_ = c1 // streams
        self.c2 = c2 if c2 > 0 else c1
        # Spatial gate: WHERE motion occurs (trails in long exposure)
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(c_, c_, 3, padding=1, groups=c_),
            nn.Conv2d(c_, 1, 1),
            nn.Sigmoid(),
        )
        # Channel gate: WHICH features to enhance based on motion patterns
        squeeze = max(4, c_ // 16)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_, squeeze, 1),
            nn.SiLU(),
            nn.Conv2d(squeeze, c_, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        short, long = x.chunk(2, dim=1)
        gate_s = self.spatial_gate(long)
        gate_c = self.channel_gate(long)
        enhanced = short * (1.0 + gate_s) * gate_c
        out = torch.cat([enhanced, long], dim=1)
        if out.shape[1] != self.c2:
            if out.shape[1] < self.c2:
                pad = torch.zeros(out.shape[0], self.c2 - out.shape[1],
                                  *out.shape[2:], device=out.device)
                out = torch.cat([out, pad], dim=1)
            else:
                out = out[:, :self.c2]
        return out


class MotionEnhancedConv(nn.Module):
    """First-layer replacement: compute motion channel then conv.

    Input:  [B, 2, H, W]  where ch0=short_exposure, ch1=long_exposure
    Output: [B, c2, H/s, W/s]

    Internally computes |long - short| as explicit motion channel,
    concatenates to form 3ch input, then applies standard Conv.
    Fuses motion encoding + spatial downsampling into one efficient op.

    Args:
        c1: Input channels (should be 2).
        c2: Output channels.
        k: Kernel size.
        s: Stride.
    """

    def __init__(self, c1: int = 2, c2: int = 64, k: int = 3, s: int = 2):
        super().__init__()
        self.conv = Conv(c1 + 1, c2, k, s)  # +1 for motion diff channel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        short = x[:, 0:1, :, :]
        long_ = x[:, 1:2, :, :]
        motion = (long_ - short).abs()
        return self.conv(torch.cat([x, motion], dim=1))
