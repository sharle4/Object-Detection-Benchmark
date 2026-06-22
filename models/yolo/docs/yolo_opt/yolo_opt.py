"""
yolo_opt.py — the architecture proposed in DESIGN.md.

Read DESIGN.md first. Every block here is justified there with a profiling
finding and a paper. Code is kept linear and dependency-free (only torch +
torch.nn) so the symbolic_trace path used by ptq_torch_ao.py works without
the Ultralytics monkey-patches.

Two graphs share weights:
  * `train()` mode → 3-branch RepConv blocks + dual head (one-to-many AND
    one-to-one). Used for backprop.
  * after `model.fuse()` → single-branch RepConv blocks + one-to-one head
    only. Used for export, INT8 calibration, and inference.

The training-graph → deploy-graph transformation is `reparam.py::fuse_model`.
"""
from __future__ import annotations
import math
from typing import Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# 1. Building blocks                                                          #
# --------------------------------------------------------------------------- #

def _conv_bn(c_in: int, c_out: int, k: int, s: int = 1, g: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, k, s, padding=k // 2, groups=g, bias=False),
        nn.BatchNorm2d(c_out),
    )


class RepConv(nn.Module):
    """Re-parameterised 3×3 conv. Train: 3 branches. Deploy: 1 fused 3×3.

    See DESIGN.md §`Convolution`. Fusion code lives in reparam.py."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1, act: nn.Module | None = None):
        super().__init__()
        self.c_in, self.c_out, self.stride = c_in, c_out, stride
        self.act = act or nn.ReLU6(inplace=True)

        # Training branches
        self.branch_3x3 = _conv_bn(c_in, c_out, 3, stride)
        self.branch_1x1 = _conv_bn(c_in, c_out, 1, stride)
        self.branch_id  = nn.BatchNorm2d(c_in) if (stride == 1 and c_in == c_out) else None

        # Deploy branch (populated by reparam.fuse_model)
        self.fused_conv: nn.Conv2d | None = None

    def forward(self, x):
        if self.fused_conv is not None:
            return self.act(self.fused_conv(x))
        y = self.branch_3x3(x) + self.branch_1x1(x)
        if self.branch_id is not None:
            y = y + self.branch_id(x)
        return self.act(y)


class RepBlock(nn.Module):
    """Lean stack of RepConvs with a pre/post 1×1 mix. No concat, no split.

    DESIGN.md §`Block`. Equivalent to the "single-path CSP" idea but with
    re-parameterised convs so the residual disappears at deploy time."""

    def __init__(self, c: int, n: int):
        super().__init__()
        self.pre  = _conv_bn(c, c, 1)
        self.body = nn.Sequential(*[RepConv(c, c, stride=1) for _ in range(n)])
        self.post = _conv_bn(c, c, 1)
        self.act  = nn.ReLU6(inplace=True)

    def forward(self, x):
        return self.act(self.post(self.body(self.act(self.pre(x)))))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling-Fast (Ultralytics). Cheap, INT8-friendly."""

    def __init__(self, c: int, k: int = 5):
        super().__init__()
        c_ = c // 2
        self.cv1 = _conv_bn(c, c_, 1)
        self.cv2 = _conv_bn(c_ * 4, c, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x):
        x = self.act(self.cv1(x))
        y1 = self.m(x); y2 = self.m(y1); y3 = self.m(y2)
        return self.act(self.cv2(torch.cat([x, y1, y2, y3], 1)))


class SE(nn.Module):
    """Squeeze-and-Excitation, applied once at P5. DESIGN.md §`Attention`."""

    def __init__(self, c: int, r: int = 16):
        super().__init__()
        self.fc1 = nn.Conv2d(c, c // r, 1)
        self.fc2 = nn.Conv2d(c // r, c, 1)

    def forward(self, x):
        s = F.adaptive_avg_pool2d(x, 1)
        s = F.relu(self.fc1(s), inplace=True)
        s = torch.sigmoid(self.fc2(s))
        return x * s


# --------------------------------------------------------------------------- #
# 2. Backbone                                                                 #
# --------------------------------------------------------------------------- #

class Backbone(nn.Module):
    """5-stage trunk. Outputs P3/P4/P5 at strides 8/16/32."""

    def __init__(self, base: int = 32):
        super().__init__()
        c1, c2, c3, c4, c5 = base, base * 2, base * 4, base * 8, base * 16
        # Stem
        self.stem = RepConv(3,  c1, stride=2)
        # S1
        self.s1_down = RepConv(c1, c2, stride=2)
        self.s1      = RepBlock(c2, n=2)
        # S2 → P3
        self.s2_down = RepConv(c2, c3, stride=2)
        self.s2      = RepBlock(c3, n=4)
        # S3 → P4
        self.s3_down = RepConv(c3, c4, stride=2)
        self.s3      = RepBlock(c4, n=4)
        # S4 → P5 + SPPF + SE
        self.s4_down = RepConv(c4, c5, stride=2)
        self.sppf    = SPPF(c5)
        self.s4      = RepBlock(c5, n=2)
        self.se      = SE(c5)
        self.out_ch  = (c3, c4, c5)

    def forward(self, x):
        x = self.stem(x)
        x = self.s1(self.s1_down(x))
        p3 = self.s2(self.s2_down(x))
        p4 = self.s3(self.s3_down(p3))
        p5 = self.se(self.s4(self.sppf(self.s4_down(p4))))
        return p3, p4, p5


# --------------------------------------------------------------------------- #
# 3. Neck (PAN)                                                               #
# --------------------------------------------------------------------------- #

class PAN(nn.Module):
    """Top-down + bottom-up. RepBlock at every junction; no BiFPN weights."""

    def __init__(self, ch: tuple[int, int, int]):
        super().__init__()
        c3, c4, c5 = ch
        # top-down
        self.lat5 = _conv_bn(c5, c4, 1)
        self.td4  = RepBlock(c4, n=2)
        self.lat4 = _conv_bn(c4, c3, 1)
        self.td3  = RepBlock(c3, n=2)
        # bottom-up
        self.bu3  = RepConv(c3, c3, stride=2)
        self.bu4  = RepBlock(c4, n=2)
        self.bu_  = RepConv(c4, c4, stride=2)
        self.bu5  = RepBlock(c5, n=2)
        self.up   = nn.Upsample(scale_factor=2, mode="nearest")
        self.out_ch = (c3, c4, c5)

    def forward(self, p3, p4, p5):
        # top-down
        x5  = self.lat5(p5)
        p4_ = self.td4(p4 + self.up(x5))
        x4  = self.lat4(p4_)
        p3_ = self.td3(p3 + self.up(x4))
        # bottom-up
        p4__ = self.bu4(p4_ + self.bu3(p3_))
        p5__ = self.bu5(p5 + self.bu_(p4__))
        return p3_, p4__, p5__


# --------------------------------------------------------------------------- #
# 4. Head — dual assignment, NMS-free at deploy                                #
# --------------------------------------------------------------------------- #

class DetectHead(nn.Module):
    """Per-scale classification + DFL regression. Shared across o2m and o2o."""

    def __init__(self, c_in: int, nc: int, reg_max: int = 8):
        super().__init__()
        self.nc, self.reg_max = nc, reg_max
        c = max(c_in, 64)
        # cls: depthwise-separable to save FLOPs
        self.cls = nn.Sequential(
            nn.Conv2d(c_in, c_in, 3, padding=1, groups=c_in, bias=False),
            nn.BatchNorm2d(c_in), nn.Hardswish(inplace=True),
            nn.Conv2d(c_in, c, 1, bias=False),
            nn.BatchNorm2d(c), nn.Hardswish(inplace=True),
            nn.Conv2d(c, nc, 1),
        )
        # reg: standard convs (bbox accuracy matters more)
        self.reg = nn.Sequential(
            nn.Conv2d(c_in, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c), nn.Hardswish(inplace=True),
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c), nn.Hardswish(inplace=True),
            nn.Conv2d(c, 4 * (reg_max + 1), 1),
        )

    def forward(self, x):
        return self.cls(x), self.reg(x)


class Detect(nn.Module):
    """Dual head: o2m (training only) + o2o (training + inference)."""

    def __init__(self, ch: tuple[int, int, int], nc: int = 80, reg_max: int = 8):
        super().__init__()
        self.nc, self.reg_max = nc, reg_max
        self.strides = (8, 16, 32)
        self.heads_o2o = nn.ModuleList([DetectHead(c, nc, reg_max) for c in ch])
        self.heads_o2m = nn.ModuleList([DetectHead(c, nc, reg_max) for c in ch])
        # DFL projection vector (frozen) — Li et al. NeurIPS 2020 eq. 9
        self.register_buffer("dfl_proj",
                             torch.arange(reg_max + 1, dtype=torch.float32).view(1, 1, -1, 1, 1))
        self._deploy = False

    def deploy(self):
        """Switch to inference-only graph. Drops the o2m branch entirely."""
        del self.heads_o2m
        self.heads_o2m = nn.ModuleList()
        self._deploy = True
        return self

    def _decode(self, cls_logits, reg_logits, stride):
        b, _, h, w = cls_logits.shape
        # Distribution Focal Loss decoding
        reg = reg_logits.view(b, 4, self.reg_max + 1, h, w)
        reg = F.softmax(reg, dim=2)
        reg = (reg * self.dfl_proj).sum(2)              # (B, 4, H, W) — (l, t, r, b)
        # anchor centres
        ys, xs = torch.meshgrid(
            torch.arange(h, device=reg.device),
            torch.arange(w, device=reg.device), indexing="ij")
        cx = (xs + 0.5) * stride
        cy = (ys + 0.5) * stride
        l, t, r, btm = reg.unbind(1)
        x1 = cx - l * stride; y1 = cy - t * stride
        x2 = cx + r * stride; y2 = cy + btm * stride
        boxes = torch.stack([x1, y1, x2, y2], 1)        # (B, 4, H, W)
        scores = cls_logits.sigmoid()                   # (B, nc, H, W)
        return boxes, scores

    def forward(self, feats: Sequence[torch.Tensor], top_k: int = 300):
        if self.training:
            o2o = [h(f) for h, f in zip(self.heads_o2o, feats)]
            o2m = [h(f) for h, f in zip(self.heads_o2m, feats)]
            return {"o2o": o2o, "o2m": o2m}

        # inference: o2o only, decode + top-K, no NMS
        all_boxes, all_scores = [], []
        for f, head, s in zip(feats, self.heads_o2o, self.strides):
            cls, reg = head(f)
            boxes, scores = self._decode(cls, reg, s)
            b, c, h, w = scores.shape
            all_boxes.append(boxes.permute(0, 2, 3, 1).reshape(b, -1, 4))
            all_scores.append(scores.permute(0, 2, 3, 1).reshape(b, -1, c))
        boxes  = torch.cat(all_boxes,  1)               # (B, N, 4)
        scores = torch.cat(all_scores, 1)               # (B, N, nc)

        # one-to-one already produces non-overlapping outputs (v10 §3.1) →
        # just top-K by max class score.
        max_scores, cls_idx = scores.max(-1)
        k = min(top_k, max_scores.shape[1])
        topv, topi = max_scores.topk(k, dim=1)
        sel_boxes  = torch.gather(boxes,  1, topi.unsqueeze(-1).expand(-1, -1, 4))
        sel_cls    = torch.gather(cls_idx, 1, topi)
        return sel_boxes, topv, sel_cls                  # (B, k, 4), (B, k), (B, k)


# --------------------------------------------------------------------------- #
# 5. Full model                                                               #
# --------------------------------------------------------------------------- #

class YOLOOpt(nn.Module):
    def __init__(self, nc: int = 80, base: int = 32, reg_max: int = 8):
        super().__init__()
        self.backbone = Backbone(base=base)
        self.neck     = PAN(self.backbone.out_ch)
        self.head     = Detect(self.neck.out_ch, nc=nc, reg_max=reg_max)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
        # cls bias prior — focal-loss init (Lin et al. ICCV 2017 §3.3)
        for h in self.head.heads_o2o:
            nn.init.constant_(h.cls[-1].bias, -math.log((1 - 0.01) / 0.01))
        for h in self.head.heads_o2m:
            nn.init.constant_(h.cls[-1].bias, -math.log((1 - 0.01) / 0.01))

    def forward(self, x):
        feats = self.neck(*self.backbone(x))
        return self.head(feats)

    @torch.no_grad()
    def fuse(self):
        from reparam import fuse_model
        fuse_model(self)
        self.head.deploy()
        return self


# Factory helpers used by models.py
def yoloopt_s(nc: int = 80) -> YOLOOpt:
    """Small variant — comparable params to YOLOv8s (~11M)."""
    return YOLOOpt(nc=nc, base=32, reg_max=8)


def yoloopt_n(nc: int = 80) -> YOLOOpt:
    """Nano variant — for edge devices."""
    return YOLOOpt(nc=nc, base=16, reg_max=8)


if __name__ == "__main__":
    m = yoloopt_s().eval()
    x = torch.randn(1, 3, 640, 640)
    boxes, scores, cls = m(x)
    n_params = sum(p.numel() for p in m.parameters()) / 1e6
    print(f"YOLOOpt-S: {n_params:.2f} M params")
    print(f"  output: boxes {tuple(boxes.shape)}, scores {tuple(scores.shape)}, cls {tuple(cls.shape)}")
    m.fuse()
    n_fused = sum(p.numel() for p in m.parameters()) / 1e6
    print(f"YOLOOpt-S (fused): {n_fused:.2f} M params  (drop: {n_params-n_fused:.2f} M)")
    boxes, scores, cls = m(x)
    print(f"  fused output: {tuple(boxes.shape)}")
