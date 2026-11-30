"""
YOLO11 Complete Model — unified implementation from scratch.

Contains:
- Utility functions (autopad, make_anchors, dist2bbox, bbox2dist)
- Basic blocks (Conv, DWConv, Bottleneck, C3k, C3k2, SPPF)
- Attention blocks (Attention, PSABlock, C2PSA)
- Backbone (multi-scale feature extraction P3, P4, P5)
- Neck (FPN top-down + PAN bottom-up feature fusion)
- Detection Head (anchor-free decoupled head with DFL)
- Complete YOLO11 model, factory builder (build_yolo11), and YOLO11Detector
"""
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ══════════════════════════════════════════════
# Utility Functions
# ══════════════════════════════════════════════

def autopad(k, p=None, d=1):
    """Auto-compute padding for 'same' output size."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


def make_anchors(feats, strides, grid_cell_offset=0.5):
    """
    Generate anchor points and stride tensors for all feature map scales.

    Args:
        feats: list of feature maps [(B,C,H,W), ...]
        strides: list of stride values [8, 16, 32]
        grid_cell_offset: offset for grid cell center (0.5 = center)

    Returns:
        anchor_points: (total_anchors, 2) center xy coordinates
        stride_tensor: (total_anchors, 1) stride for each anchor
    """
    anchor_points, stride_tensor = [], []
    assert feats is not None
    dtype, device = feats[0].dtype, feats[0].device

    for i, stride in enumerate(strides):
        _, _, h, w = feats[i].shape
        sx = torch.arange(end=w, device=device, dtype=dtype) + grid_cell_offset
        sy = torch.arange(end=h, device=device, dtype=dtype) + grid_cell_offset
        sy, sx = torch.meshgrid(sy, sx, indexing='ij')
        anchor_points.append(torch.stack((sx, sy), -1).view(-1, 2))
        stride_tensor.append(torch.full((h * w, 1), float(stride), dtype=dtype, device=device))

    return torch.cat(anchor_points), torch.cat(stride_tensor)


def dist2bbox(distance, anchor_points, xywh=True, dim=-1):
    """
    Transform distance predictions (ltrb) to bounding boxes.

    Args:
        distance: (batch, 4, num_anchors) predicted distances [left, top, right, bottom]
        anchor_points: (num_anchors, 2) center xy coordinates
        xywh: if True return [cx, cy, w, h], else [x1, y1, x2, y2]

    Returns:
        bboxes: (batch, 4, num_anchors)
    """
    lt, rb = distance.chunk(2, dim)
    # anchor_points shape: (num_anchors, 2) -> transpose to (2, num_anchors)
    ap = anchor_points.transpose(0, 1).unsqueeze(0)  # (1, 2, num_anchors)
    x1y1 = ap - lt
    x2y2 = ap + rb
    if xywh:
        c_xy = (x1y1 + x2y2) / 2
        wh = x2y2 - x1y1
        return torch.cat((c_xy, wh), dim)
    return torch.cat((x1y1, x2y2), dim)


def bbox2dist(anchor_points, bbox, reg_max):
    """
    Transform bounding boxes to distance predictions (ltrb).

    Args:
        anchor_points: (num_anchors, 2)
        bbox: (batch, num_anchors, 4) in xyxy format
        reg_max: maximum distribution value

    Returns:
        distances: (batch, num_anchors, 4) clamped to [0, reg_max-0.01]
    """
    x1y1, x2y2 = bbox.chunk(2, -1)
    ap = anchor_points.unsqueeze(0)  # (1, num_anchors, 2)
    return torch.cat((ap - x1y1, x2y2 - ap), -1).clamp_(0, reg_max - 0.01)


# ══════════════════════════════════════════════
# Basic Blocks
# ══════════════════════════════════════════════

class Conv(nn.Module):
    """Standard Conv + BatchNorm + SiLU activation."""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True) if act is True else (act if isinstance(act, nn.Module) else nn.Identity())

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Forward pass without BN (for fused model)."""
        return self.act(self.conv(x))


class DWConv(Conv):
    """Depth-wise convolution."""

    def __init__(self, c1, c2, k=1, s=1, d=1, act=True):
        super().__init__(c1, c2, k, s, g=math.gcd(c1, c2), d=d, act=act)


class Bottleneck(nn.Module):
    """Standard bottleneck block."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C3k(nn.Module):
    """CSP Bottleneck with 3 convolutions and custom kernel size."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = nn.Sequential(
            *(Bottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n))
        )

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class C3k2(nn.Module):
    """
    Faster C3k variant with 2 splits — key YOLO11 building block.
    Uses either Bottleneck or C3k sub-blocks depending on c3k flag.
    """

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        if c3k:
            self.m = nn.ModuleList(
                C3k(self.c, self.c, 2, shortcut, g) for _ in range(n)
            )
        else:
            self.m = nn.ModuleList(
                Bottleneck(self.c, self.c, shortcut, g) for _ in range(n)
            )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) layer."""

    def __init__(self, c1, c2, k=5):
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        return self.cv2(torch.cat((x, y1, y2, self.m(y2)), 1))


# ══════════════════════════════════════════════
# Attention Blocks
# ══════════════════════════════════════════════

class Attention(nn.Module):
    """Multi-head self-attention module for C2PSA."""

    def __init__(self, dim, num_heads=8, attn_ratio=0.5):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim ** -0.5

        nh_kd = self.key_dim * num_heads
        h = dim + nh_kd * 2
        self.qkv = Conv(dim, h, 1, act=False)
        self.proj = Conv(dim, dim, 1, act=False)
        self.pe = Conv(dim, dim, 3, 1, g=dim, act=False)

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W
        qkv = self.qkv(x)
        q, k, v = qkv.split(
            [self.key_dim * self.num_heads, self.key_dim * self.num_heads, C], dim=1
        )

        q = q.view(B, self.num_heads, self.key_dim, N).transpose(-1, -2)
        k = k.view(B, self.num_heads, self.key_dim, N).transpose(-1, -2)
        v = v.view(B, self.num_heads, self.head_dim, N).transpose(-1, -2)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        x = (attn @ v).transpose(-1, -2).reshape(B, C, H, W) + self.pe(v.transpose(-1, -2).reshape(B, C, H, W))
        x = self.proj(x)
        return x


class PSABlock(nn.Module):
    """Partial Self-Attention block used in C2PSA."""

    def __init__(self, c, attn_ratio=0.5, num_heads=4):
        super().__init__()
        self.attn = Attention(c, num_heads=num_heads, attn_ratio=attn_ratio)
        self.ffn = nn.Sequential(
            Conv(c, c * 2, 1),
            Conv(c * 2, c, 1, act=False)
        )

    def forward(self, x):
        x = x + self.attn(x)
        x = x + self.ffn(x)
        return x


class C2PSA(nn.Module):
    """
    CSP with Partial Self-Attention — key YOLO11 innovation.
    Applies attention on a portion of channels for efficiency.
    """

    def __init__(self, c1, c2, n=1, e=0.5):
        super().__init__()
        assert c1 == c2, f"C2PSA requires c1==c2, got {c1} vs {c2}"
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c2, 1)
        self.m = nn.Sequential(*(PSABlock(self.c, attn_ratio=0.5, num_heads=self.c // 64) for _ in range(n)))

    def forward(self, x):
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), 1))


# ══════════════════════════════════════════════
# Backbone
# ══════════════════════════════════════════════

class Backbone(nn.Module):
    """
    YOLO11 Backbone.
    Returns multi-scale features P3, P4, P5 for FPN/PAN neck.

    Architecture (YOLO11s, width_mult=0.5, depth_mult=0.33):
      Input (3) -> Conv(64,3,2) -> Conv(128,3,2) -> C3k2(128,n=1)
      -> Conv(256,3,2) -> C3k2(256,n=1) -> Conv(512,3,2) -> C3k2(512,n=1)
      -> Conv(512,3,2) -> C3k2(512,n=1) -> SPPF(512) -> C2PSA(512,n=1)
    """

    def __init__(self, in_channels=3, width_mult=0.5, depth_mult=0.33):
        super().__init__()

        def ch(x):
            """Scale channel count by width multiplier, round to nearest 8."""
            return max(8, int(x * width_mult + 4) // 8 * 8)

        def depth(x):
            """Scale depth by depth multiplier, minimum 1."""
            return max(1, round(x * depth_mult))

        # Stage 0: Stem
        c0 = ch(64)
        self.stem = Conv(in_channels, c0, 3, 2)  # /2

        # Stage 1:
        c1 = ch(128)
        self.stage1 = nn.Sequential(
            Conv(c0, c1, 3, 2),  # /4
            C3k2(c1, c1, n=depth(2), c3k=False, e=0.25, shortcut=True),
        )

        # Stage 2: -> P3
        c2 = ch(256)
        self.stage2 = nn.Sequential(
            Conv(c1, c2, 3, 2),  # /8
            C3k2(c2, c2, n=depth(2), c3k=False, e=0.25, shortcut=True),
        )

        # Stage 3: -> P4
        c3 = ch(512)
        self.stage3 = nn.Sequential(
            Conv(c2, c3, 3, 2),  # /16
            C3k2(c3, c3, n=depth(2), c3k=True, e=0.5, shortcut=True),
        )

        # Stage 4: -> P5
        c4 = ch(1024)
        self.stage4 = nn.Sequential(
            Conv(c3, c4, 3, 2),  # /32
            C3k2(c4, c4, n=depth(2), c3k=True, e=0.5, shortcut=True),
            SPPF(c4, c4, k=5),
            C2PSA(c4, c4, n=depth(2)),
        )

        # Store output channels for neck
        self.out_channels = (c2, c3, c4)  # P3, P4, P5

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)       # /2
        x = self.stage1(x)     # /4
        p3 = self.stage2(x)    # /8
        p4 = self.stage3(p3)   # /16
        p5 = self.stage4(p4)   # /32
        return p3, p4, p5


# ══════════════════════════════════════════════
# Neck (FPN + PAN)
# ══════════════════════════════════════════════

class Neck(nn.Module):
    """
    YOLO11 Feature Pyramid Network + Path Aggregation Network.

    Takes P3, P4, P5 from backbone and produces fused multi-scale features.

    Top-down (FPN):
      P5 -> upsample -> concat(P4) -> C3k2 -> N4
      N4 -> upsample -> concat(P3) -> C3k2 -> N3

    Bottom-up (PAN):
      N3 -> Conv(s=2) -> concat(N4) -> C3k2 -> O4
      O4 -> Conv(s=2) -> concat(P5) -> C3k2 -> O5

    Output: (N3, O4, O5) at strides (8, 16, 32)
    """

    def __init__(self, in_channels, width_mult=0.5, depth_mult=0.33):
        """
        Args:
            in_channels: tuple of (P3_ch, P4_ch, P5_ch) from backbone
            width_mult: width scaling factor
            depth_mult: depth scaling factor
        """
        super().__init__()

        c3_ch, c4_ch, c5_ch = in_channels

        def ch(x):
            return max(8, int(x * width_mult + 4) // 8 * 8)

        def depth(x):
            return max(1, round(x * depth_mult))

        n3_ch = ch(256)
        n4_ch = ch(512)
        n5_ch = ch(512)

        # --- Top-down pathway (FPN) ---
        # P5 -> upsample & concat with P4
        self.up1 = nn.Upsample(scale_factor=2, mode='nearest')
        self.lateral1 = C3k2(c5_ch + c4_ch, n4_ch, n=depth(2), c3k=False, e=0.5, shortcut=False)

        # N4 -> upsample & concat with P3
        self.up2 = nn.Upsample(scale_factor=2, mode='nearest')
        self.lateral2 = C3k2(n4_ch + c3_ch, n3_ch, n=depth(2), c3k=False, e=0.5, shortcut=False)

        # --- Bottom-up pathway (PAN) ---
        # N3 -> downsample & concat with N4
        self.down1 = Conv(n3_ch, n3_ch, 3, 2)
        self.pan1 = C3k2(n3_ch + n4_ch, n4_ch, n=depth(2), c3k=True, e=0.5, shortcut=False)

        # O4 -> downsample & concat with P5_processed
        self.down2 = Conv(n4_ch, n4_ch, 3, 2)
        self.pan2 = C3k2(n4_ch + c5_ch, n5_ch, n=depth(2), c3k=True, e=0.5, shortcut=False)

        # Store output channels
        self.out_channels = (n3_ch, n4_ch, n5_ch)

    def forward(self, features):
        """
        Args:
            features: tuple of (P3, P4, P5) from backbone
        Returns:
            tuple of (N3, O4, O5) fused features at strides (8, 16, 32)
        """
        p3, p4, p5 = features

        # Top-down
        up5 = self.up1(p5)
        # Handle size mismatch from rounding
        if up5.shape[2:] != p4.shape[2:]:
            up5 = F.interpolate(up5, size=p4.shape[2:], mode='nearest')
        n4 = self.lateral1(torch.cat([up5, p4], 1))

        up4 = self.up2(n4)
        if up4.shape[2:] != p3.shape[2:]:
            up4 = F.interpolate(up4, size=p3.shape[2:], mode='nearest')
        n3 = self.lateral2(torch.cat([up4, p3], 1))

        # Bottom-up
        d3 = self.down1(n3)
        if d3.shape[2:] != n4.shape[2:]:
            d3 = F.interpolate(d3, size=n4.shape[2:], mode='nearest')
        o4 = self.pan1(torch.cat([d3, n4], 1))

        d4 = self.down2(o4)
        if d4.shape[2:] != p5.shape[2:]:
            d4 = F.interpolate(d4, size=p5.shape[2:], mode='nearest')
        o5 = self.pan2(torch.cat([d4, p5], 1))

        return n3, o4, o5


# ══════════════════════════════════════════════
# Detection Head
# ══════════════════════════════════════════════

class DFL(nn.Module):
    """
    Distribution Focal Loss (DFL) module.
    Converts discrete distribution predictions to continuous bbox coordinates.

    Instead of directly predicting bbox offsets, DFL predicts a probability
    distribution over reg_max discrete values, then computes the expectation
    as the final coordinate value.
    """

    def __init__(self, c1=16):
        """
        Args:
            c1: number of discrete distribution bins (reg_max)
        """
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1

    def forward(self, x):
        """
        Args:
            x: (batch, 4*reg_max, num_anchors) or (batch, num_anchors, 4*reg_max)
        Returns:
            (batch, 4, num_anchors) continuous bbox coordinates
        """
        b, _, a = x.shape
        # Reshape to (b, 4, reg_max, a) -> transpose to (b, reg_max, 4, a) -> softmax over reg_max -> conv -> (b, 4, a)
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)


class DetectionHead(nn.Module):
    """
    YOLO11 Anchor-free Decoupled Detection Head.

    Features:
      - Separate classification and regression branches
      - Distribution Focal Loss (DFL) for precise bbox regression
      - Multi-scale predictions (3 scales: P3/P4/P5)
    """

    # Shared across instances for stride configuration
    stride = None  # Will be set during model build

    def __init__(self, nc=6, ch=(128, 256, 512), reg_max=16):
        """
        Args:
            nc: number of classes
            ch: tuple of input channels from neck for each scale
            reg_max: max value for DFL distribution (default 16)
        """
        super().__init__()
        self.nc = nc  # number of classes
        self.nl = len(ch)  # number of detection layers (scales)
        self.reg_max = reg_max
        self.no = nc + reg_max * 4  # number of outputs per anchor
        self.stride = None  # will be computed

        # Regression branch
        c2 = max(16, ch[0] // 4, reg_max * 4)
        self.cv2 = nn.ModuleList(
            nn.Sequential(
                Conv(x, c2, 3),
                Conv(c2, c2, 3),
                nn.Conv2d(c2, 4 * reg_max, 1)
            ) for x in ch
        )

        # Classification branch
        c3 = max(ch[0], min(nc, 100))
        self.cv3 = nn.ModuleList(
            nn.Sequential(
                Conv(x, c3, 3),
                Conv(c3, c3, 3),
                nn.Conv2d(c3, nc, 1)
            ) for x in ch
        )

        self.dfl = DFL(reg_max) if reg_max > 1 else nn.Identity()

        self._initialize_biases()

    def _initialize_biases(self):
        """Initialize classification bias for stable training."""
        for a, s in zip(self.cv3, self.stride if self.stride is not None else [8, 16, 32]):
            # Set initial bias such that foreground probability ~= 0.01
            b = a[-1].bias.view(-1)
            b.data[:] = math.log(5 / self.nc / (640 / int(s)) ** 2)
            a[-1].bias = nn.Parameter(b, requires_grad=True)

        for a in self.cv2:
            # Initialize regression bias to small values
            b = a[-1].bias.view(-1)
            b.data[:] = 1.0
            a[-1].bias = nn.Parameter(b, requires_grad=True)

    def forward(self, x):
        """
        Args:
            x: list of feature maps from neck [(B,C,H,W), ...] for each scale

        Returns:
            if training:
                (raw_cls_list, raw_reg_list): separate lists for loss computation
            if eval:
                predictions: (batch, num_total_anchors, 4+nc) [x1,y1,x2,y2, cls_scores...]
        """
        reg_preds = []
        cls_preds = []

        for i in range(self.nl):
            reg_preds.append(self.cv2[i](x[i]))  # (B, 4*reg_max, Hi, Wi)
            cls_preds.append(self.cv3[i](x[i]))   # (B, nc, Hi, Wi)

        if self.training:
            return cls_preds, reg_preds

        # Inference: decode predictions
        return self._inference(cls_preds, reg_preds, x)

    def _inference(self, cls_preds, reg_preds, feats):
        """Decode predictions for inference."""
        shape = reg_preds[0].shape  # (B, 4*reg_max, H, W)

        # Flatten predictions from all scales
        # reg: (B, 4*reg_max, Hi*Wi) for each scale
        # cls: (B, nc, Hi*Wi) for each scale
        reg_cat = torch.cat([xi.view(shape[0], self.reg_max * 4, -1) for xi in reg_preds], 2)
        cls_cat = torch.cat([xi.view(shape[0], self.nc, -1) for xi in cls_preds], 2)

        # Generate anchors
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # Decode bboxes via DFL
        # dfl input: (B, 4*reg_max, total_anchors) -> output: (B, 4, total_anchors)
        dbox = dist2bbox(self.dfl(reg_cat), anchor_points, xywh=False, dim=1)
        # Scale to pixel coordinates
        dbox *= stride_tensor.transpose(0, 1).unsqueeze(0)

        # Combine: (B, 4+nc, total_anchors)
        y = torch.cat((dbox, cls_cat.sigmoid()), 1)

        # Transpose to (B, total_anchors, 4+nc) for NMS
        return y.permute(0, 2, 1)


# ══════════════════════════════════════════════
# YOLO11 Model, Builder & Inference Wrapper
# ══════════════════════════════════════════════

class YOLO11(nn.Module):
    """
    Complete YOLO11 object detection model.

    Architecture:
      Backbone (C3k2 + SPPF + C2PSA) -> Neck (FPN + PAN) -> Head (Decoupled, DFL)
    """

    def __init__(self, nc=6, width_mult=0.5, depth_mult=0.33, reg_max=16, in_channels=3):
        """
        Args:
            nc: number of classes
            width_mult: channel width multiplier (0.25=nano, 0.5=small, 1.0=medium)
            depth_mult: depth multiplier (0.33=nano/small, 0.67=medium)
            reg_max: DFL distribution bins
            in_channels: input image channels
        """
        super().__init__()
        self.nc = nc
        self.reg_max = reg_max
        self.width_mult = width_mult
        self.depth_mult = depth_mult

        # Build backbone
        self.backbone = Backbone(in_channels=in_channels, width_mult=width_mult, depth_mult=depth_mult)

        # Build neck
        self.neck = Neck(self.backbone.out_channels, width_mult=width_mult, depth_mult=depth_mult)

        # Build detection head
        self.head = DetectionHead(nc=nc, ch=self.neck.out_channels, reg_max=reg_max)

        # Set strides
        self.head.stride = self._compute_strides()
        self.stride = self.head.stride

        # Initialize head biases after stride is set
        self.head._initialize_biases()

    def _compute_strides(self):
        """Compute strides by running a dummy input through backbone+neck."""
        dummy = torch.zeros(1, 3, 640, 640)
        with torch.no_grad():
            features = self.backbone(dummy)
            neck_out = self.neck(features)
        strides = torch.tensor([640 / x.shape[-1] for x in neck_out])
        return strides

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: (B, 3, H, W) input images

        Returns:
            Training: (cls_preds_list, reg_preds_list) for loss computation
            Inference: (B, num_anchors, 4+nc) decoded predictions
        """
        features = self.backbone(x)
        neck_out = self.neck(features)
        return self.head(neck_out)

    def save(self, path):
        """Save model weights and config."""
        ckpt = {
            'model_state_dict': self.state_dict(),
            'nc': self.nc,
            'width_mult': self.width_mult,
            'depth_mult': self.depth_mult,
            'reg_max': self.reg_max,
        }
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        torch.save(ckpt, path)
        print(f"[YOLO11] Model saved to {path}")

    def load_pretrained(self, path, strict=False):
        """Load pretrained weights."""
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        if 'model_state_dict' in ckpt:
            self.load_state_dict(ckpt['model_state_dict'], strict=strict)
        elif 'model' in ckpt:
            self.load_state_dict(ckpt['model'], strict=strict)
        else:
            self.load_state_dict(ckpt, strict=strict)
        print(f"[YOLO11] Loaded weights from {path}")

    def info(self):
        """Print model summary."""
        n_params = sum(p.numel() for p in self.parameters())
        n_grads = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"YOLO11 (w={self.width_mult}, d={self.depth_mult})")
        print(f"  Classes: {self.nc}")
        print(f"  Parameters: {n_params:,}")
        print(f"  Gradients: {n_grads:,}")
        print(f"  Strides: {self.stride.tolist()}")
        return n_params


# ── Model Variants ──────────────────────────────────────────────

YOLO11_CONFIGS = {
    'n': {'width_mult': 0.25, 'depth_mult': 0.33},  # Nano ~2.6M params
    's': {'width_mult': 0.50, 'depth_mult': 0.33},  # Small ~9M params
    'm': {'width_mult': 0.75, 'depth_mult': 0.67},  # Medium ~20M params
    'l': {'width_mult': 1.00, 'depth_mult': 1.00},  # Large ~43M params
}


def build_yolo11(variant='s', nc=6, reg_max=16, weights_path=None, device='cpu'):
    """
    Factory function to build YOLO11 model.

    Args:
        variant: 'n' (nano), 's' (small), 'm' (medium), 'l' (large)
        nc: number of classes
        reg_max: DFL distribution bins
        weights_path: path to pretrained weights (optional)
        device: target device

    Returns:
        YOLO11 model instance
    """
    if variant not in YOLO11_CONFIGS:
        raise ValueError(f"Unknown variant '{variant}'. Choose from {list(YOLO11_CONFIGS.keys())}")

    cfg = YOLO11_CONFIGS[variant]
    model = YOLO11(nc=nc, reg_max=reg_max, **cfg)

    if weights_path and os.path.exists(weights_path):
        model.load_pretrained(weights_path)

    model = model.to(device)
    return model


# ── Inference Wrapper ───────────────────────────────────────────

class YOLO11Detector:
    """
    High-level inference wrapper for YOLO11.
    Handles preprocessing, inference, and postprocessing.
    """

    CLASS_NAMES = {
        0: "Blue Basket",
        1: "Blue Panel",
        2: "Brown Table",
        3: "Brown Tray",
        4: "Orange Cone",
        5: "Part",
    }

    def __init__(self, weights_path=None, variant='s', nc=6, device='auto',
                 conf_thres=0.25, iou_thres=0.45, img_size=640):
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.img_size = img_size
        self.nc = nc
        self.class_names = self.CLASS_NAMES

        # Determine device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
            if self.device.type == 'cuda' and not torch.cuda.is_available():
                raise RuntimeError("CUDA device requested, but CUDA is not available on this system.")

        # Auto-detect variant / nc / class names from checkpoint if available
        if weights_path and os.path.exists(weights_path):
            try:
                ckpt = torch.load(weights_path, map_location='cpu', weights_only=False)
                if isinstance(ckpt, dict):
                    if 'variant' in ckpt and ckpt['variant'] in YOLO11_CONFIGS:
                        variant = ckpt['variant']
                    if 'nc' in ckpt:
                        self.nc = int(ckpt['nc'])
                    if 'names' in ckpt and isinstance(ckpt['names'], dict):
                        self.class_names = {int(k): str(v) for k, v in ckpt['names'].items()}
                    state_dict = ckpt.get('model_state_dict', ckpt.get('model', ckpt))
                    if isinstance(state_dict, dict) and 'backbone.stem.conv.weight' in state_dict:
                        stem_ch = state_dict['backbone.stem.conv.weight'].shape[0]
                        ch_to_variant = {16: 'n', 32: 's', 48: 'm', 64: 'l'}
                        if stem_ch in ch_to_variant:
                            variant = ch_to_variant[stem_ch]
            except Exception as e:
                print(f"[YOLO11Detector] Note: Could not inspect checkpoint metadata: {e}")

        # Build and load model
        self.model = build_yolo11(variant=variant, nc=self.nc, device=self.device)
        if weights_path and os.path.exists(weights_path):
            self.model.load_pretrained(weights_path)
        self.model.eval()
        self.model_name = f"YOLO11{variant}"

    def predict(self, image, conf_thres=None, iou_thres=None, imgsz=None):
        """
        Run detection on a single image.

        Args:
            image: numpy array (H, W, 3) BGR
            conf_thres: confidence threshold override
            iou_thres: IoU threshold override
            imgsz: optional inference image size override

        Returns:
            np.ndarray of shape (N, 6): [x1, y1, x2, y2, score, class_id]
        """
        from utils import letterbox, non_max_suppression, scale_boxes

        conf = self.conf_thres if conf_thres is None else conf_thres
        iou = self.iou_thres if iou_thres is None else iou_thres
        target_size = self.img_size if imgsz is None else int(imgsz)

        h0, w0 = image.shape[:2]

        # Preprocess
        img, ratio, (dw, dh) = letterbox(image, new_shape=target_size, auto=False)
        img = img.transpose((2, 0, 1))[::-1]  # BGR to RGB, HWC to CHW
        img = np.ascontiguousarray(img)
        img_tensor = torch.from_numpy(img).to(self.device).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0)

        # Inference
        with torch.no_grad():
            preds = self.model(img_tensor)

        # NMS
        dets = non_max_suppression(preds, conf, iou)

        if len(dets) > 0 and len(dets[0]) > 0:
            det = dets[0]
            if isinstance(det, torch.Tensor):
                det = det.cpu().numpy()
            # Scale boxes back to original image
            det[:, :4] = scale_boxes(
                (target_size, target_size), det[:, :4], (h0, w0)
            )
            return det.astype(np.float32)

        return np.zeros((0, 6), dtype=np.float32)

    def __call__(self, *args, **kwargs):
        return self.predict(*args, **kwargs)
