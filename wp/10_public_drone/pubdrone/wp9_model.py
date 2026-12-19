# Copied unchanged (except this header) from WP9, wp/9_drone_fusion/fusion/model.py,
# worktree state of 2026-12-18 on top of commit db8317b (branch wp/9_drone_fusion; that file had uncommitted edits). Do not edit here; re-copy.
"""Drone segmentation models that can take a coarse satellite map as a second input.

FusionUNet     ResNet18 encoder (ImageNet) with a U-Net decoder: the quick backbone of all comparison runs.
FusionSegFormer  SegFormer (MiT) for the headline pair.

Both take (image [B, 3, H, W], aux [B, C, H/32, W/32]) and return mangrove logits [B, 1, H, W].
aux is the satellite input sampled at the centres of the encoder's stride-32 cells (3.2 m at
0.1 m imagery). With aux_ch = 0 the model is the plain drone-only network.

fusion:
  bottleneck  aux -> 1x1 conv -> concatenated with the deepest feature map -> 3x3 conv, added back
              as a residual. (Not zero-initialised: with the residual's BatchNorm scale at zero the
              convolution behind it gets no gradient and the injection barely trains.)
  film        aux averaged over the tile -> MLP -> per-channel scale and offset of the deepest
              feature map (starts as identity). Uses no within-tile position at all.
  early       aux upsampled to the image grid and concatenated to RGB at the first convolution
              (new input weights start at zero).
  late        (U-Net only) the per-pixel form of Hicks et al.'s hybrid CNN: dense layer on the satellite
              vector -> concatenated with the decoder's last feature map -> dense layer -> output.
The encoder split (encode / decode) lets evaluation run the drone encoder once and the fusion and
decoder once per control variant when the fusion is not `early`.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn(i, o, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class BasicBlock(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(i, o, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(o)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(o, o, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(o)
        self.downsample = None
        if stride != 1 or i != o:
            self.downsample = nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        y = self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x)))))
        return self.relu(y + (x if self.downsample is None else self.downsample(x)))


class ResNet18(nn.Module):
    """torchvision's ResNet18 layout and parameter names (the env has no torchvision), without the classifier."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        for k, (i, o, s) in enumerate([(64, 64, 1), (64, 128, 2), (128, 256, 2), (256, 512, 2)], 1):
            setattr(self, f"layer{k}", nn.Sequential(BasicBlock(i, o, s), BasicBlock(o, o, 1)))


RESNET18_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"     # torchvision IMAGENET1K_V1


def resnet18(pretrained=True):
    r = ResNet18()
    if pretrained:
        sd = torch.hub.load_state_dict_from_url(RESNET18_URL, map_location="cpu")
        missing = r.load_state_dict({k: v for k, v in sd.items() if not k.startswith("fc.")}, strict=True)
    return r


class Fuse(nn.Module):
    """Injects aux [B, C, h, w] into a feature map [B, F, h, w]."""

    def __init__(self, feat_ch, aux_ch, mode="bottleneck", hidden=128):
        super().__init__()
        self.mode = mode
        if mode == "bottleneck":
            self.proj = conv_bn(aux_ch, hidden, 1)
            self.mix = nn.Sequential(nn.Conv2d(feat_ch + hidden, feat_ch, 3, padding=1, bias=False),
                                     nn.BatchNorm2d(feat_ch))
        elif mode == "film":
            self.mlp = nn.Sequential(nn.Linear(aux_ch, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 2 * feat_ch))
            nn.init.zeros_(self.mlp[2].weight)
            nn.init.zeros_(self.mlp[2].bias)
        else:
            raise ValueError(mode)

    def forward(self, f, aux):
        aux = aux.to(f.dtype)
        if aux.shape[-2:] != f.shape[-2:]:
            aux = F.interpolate(aux, f.shape[-2:], mode="bilinear", align_corners=False)
        if self.mode == "bottleneck":
            return f + self.mix(torch.cat([f, self.proj(aux)], 1))
        g, b = self.mlp(aux.mean((2, 3))).chunk(2, 1)
        return f * (1 + g[:, :, None, None]) + b[:, :, None, None]


class Up(nn.Module):
    def __init__(self, i, skip, o):
        super().__init__()
        self.conv = nn.Sequential(conv_bn(i + skip, o), conv_bn(o, o))

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x if skip is None else torch.cat([x, skip], 1))


class FusionUNet(nn.Module):
    def __init__(self, aux_ch=0, fusion="bottleneck", pretrained=True, n_out=1):
        super().__init__()
        r = resnet18(pretrained)
        self.aux_ch, self.fusion = aux_ch, fusion
        if aux_ch and fusion == "early":
            w = r.conv1.weight.data
            r.conv1 = nn.Conv2d(3 + aux_ch, 64, 7, 2, 3, bias=False)
            r.conv1.weight.data.zero_()
            r.conv1.weight.data[:, :3] = w
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool, self.l1, self.l2, self.l3, self.l4 = r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4
        self.fuse = Fuse(512, aux_ch, fusion) if aux_ch and fusion not in ("early", "late") else None
        self.late = None
        if aux_ch and fusion == "late":
            # Hicks et al.'s hybrid idea per pixel: a dense layer on the satellite pixel vector, joined with the
            # image features by concatenation just before the output, then one dense layer (1x1 convolutions)
            self.late_sat = nn.Sequential(nn.Conv2d(aux_ch, 64, 1), nn.ReLU(inplace=True))
            self.late = nn.Sequential(nn.Conv2d(16 + 64, 64, 1), nn.ReLU(inplace=True))
        self.up = nn.ModuleList([Up(512, 256, 256), Up(256, 128, 128), Up(128, 64, 64), Up(64, 64, 32), Up(32, 0, 16)])
        self.head = nn.Conv2d(16, n_out, 3, padding=1) if self.late is None else nn.Conv2d(64, n_out, 1)

    def encode(self, x, aux=None):
        if self.aux_ch and self.fusion == "early":
            x = torch.cat([x, F.interpolate(aux.to(x.dtype), x.shape[-2:], mode="bilinear", align_corners=False)], 1)
        f1 = self.stem(x)
        f2 = self.l1(self.pool(f1))
        f3 = self.l2(f2)
        f4 = self.l3(f3)
        return [f1, f2, f3, f4, self.l4(f4)]

    def decode(self, feats, aux=None):
        f1, f2, f3, f4, f5 = feats
        if self.fuse is not None:
            f5 = self.fuse(f5, aux)
        x = self.up[0](f5, f4)
        x = self.up[1](x, f3)
        x = self.up[2](x, f2)
        x = self.up[4](self.up[3](x, f1))
        if self.late is not None:
            sat = F.interpolate(self.late_sat(aux.to(x.dtype)), x.shape[-2:], mode="bilinear", align_corners=False)
            x = self.late(torch.cat([x, sat], 1))
        return self.head(x)

    def forward(self, x, aux=None):
        return self.decode(self.encode(x, aux), aux)


class FusionSegFormer(nn.Module):
    """SegFormer with the same bottleneck / film fusion on its last (stride 32) stage, or `multi`:
    a bottleneck-style block on every stage output, i.e. on each of the four inputs of the decode head
    (the satellite map is interpolated to each stage's grid)."""

    def __init__(self, aux_ch=0, fusion="bottleneck", name="nvidia/segformer-b2-finetuned-ade-512-512", pretrained=True):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        if pretrained:
            self.net = SegformerForSemanticSegmentation.from_pretrained(name, num_labels=1, ignore_mismatched_sizes=True)
        else:
            self.net = SegformerForSemanticSegmentation(SegformerConfig(      # MiT-B2
                num_labels=1, depths=[3, 4, 6, 3], hidden_sizes=[64, 128, 320, 512], decoder_hidden_size=768))
        self.aux_ch, self.fusion = aux_ch, fusion
        assert fusion != "early", "early fusion is only implemented for the U-Net"
        if aux_ch and fusion == "multi":       # one bottleneck-style block on each of the four decode-head inputs
            self.fuse = nn.ModuleList([Fuse(h, aux_ch, "bottleneck", hidden=64) for h in self.net.config.hidden_sizes])
        else:
            self.fuse = Fuse(self.net.config.hidden_sizes[-1], aux_ch, fusion) if aux_ch else None

    def encode(self, x, aux=None):
        return list(self.net.segformer(x, output_hidden_states=True).hidden_states) + [x.shape[-2:]]

    def decode(self, feats, aux=None):
        *hs, size = feats
        if isinstance(self.fuse, nn.ModuleList):
            hs = [f(h, aux) for f, h in zip(self.fuse, hs)]
        elif self.fuse is not None:
            hs = hs[:-1] + [self.fuse(hs[-1], aux)]
        return F.interpolate(self.net.decode_head(hs), size, mode="bilinear", align_corners=False)

    def forward(self, x, aux=None):
        return self.decode(self.encode(x, aux), aux)


def build(arch, aux_ch, fusion, pretrained=True, n_out=1):
    if arch == "resnet18":
        return FusionUNet(aux_ch, fusion, pretrained, n_out)
    assert n_out == 1, "the multi-class head is only implemented for the U-Net"
    if arch == "segformer":
        return FusionSegFormer(aux_ch, fusion, pretrained=pretrained)
    raise ValueError(arch)


def jaccard_bce(logits, y, ignore=255, bce_weight=1.0):
    """Soft Jaccard loss on the mangrove probability plus bce_weight x BCE, over labelled pixels."""
    valid = y != ignore
    p = torch.sigmoid(logits.float()[:, 0])
    t = (y == 1).float()
    inter = (p * t * valid).sum()
    union = ((p + t - p * t) * valid).sum()
    loss = 1 - (inter + 1) / (union + 1)
    if bce_weight:
        bce = F.binary_cross_entropy_with_logits(logits.float()[:, 0], t, reduction="none")
        loss = loss + bce_weight * (bce * valid).sum() / valid.sum().clamp_min(1)
    return loss


def multiclass_loss(logits, y, weight=None, ignore=255):
    """Class-weighted cross-entropy plus soft Jaccard averaged over the classes present in the batch."""
    logits = logits.float()
    ce = F.cross_entropy(logits, y, weight=weight, ignore_index=ignore)
    valid = (y != ignore)[:, None]
    p = logits.softmax(1) * valid
    t = F.one_hot(y.clamp(max=logits.shape[1] - 1), logits.shape[1]).permute(0, 3, 1, 2).float() * valid
    inter, total = (p * t).sum((0, 2, 3)), (p + t).sum((0, 2, 3))
    present = t.sum((0, 2, 3)) > 0
    jac = 1 - (inter + 1) / (total - inter + 1)
    return ce + (jac[present].mean() if present.any() else 0)


class HybridTile(nn.Module):
    """Hicks et al. (2020) hybrid CNN, tile classifier: an EfficientNet-b0 feature extractor on the drone
    tile, one dense layer on the satellite pixel vector, the two concatenated into a dense layer, one
    output (mangrove logit). With aux_ch = 0 it is their drone-only baseline: features -> dense -> output.
    Layer widths are not given in the paper or thesis; 64 and 128 are ours."""

    def __init__(self, aux_ch=0, pretrained=True, sat_width=64, width=128):
        super().__init__()
        from transformers import EfficientNetConfig, EfficientNetModel
        self.enc = (EfficientNetModel.from_pretrained("google/efficientnet-b0") if pretrained
                    else EfficientNetModel(EfficientNetConfig(width_coefficient=1.0, depth_coefficient=1.0, hidden_dim=1280,
                                                              dropout_rate=0.2, image_size=224)))
        for m in self.enc.modules():          # the port carries TensorFlow's momentum 0.99, which in PyTorch means
            if isinstance(m, nn.BatchNorm2d):  # "forget the running statistics every step"; 0.01 is the intended value
                m.momentum = 0.01
        self.aux_ch = aux_ch
        self.sat = nn.Sequential(nn.Linear(aux_ch, sat_width), nn.ReLU(inplace=True)) if aux_ch else None
        self.fc = nn.Sequential(nn.Linear(1280 + (sat_width if aux_ch else 0), width), nn.ReLU(inplace=True), nn.Linear(width, 1))

    def encode(self, x):
        return self.enc(x).pooler_output

    def decode(self, f, aux=None):
        if self.sat is not None:
            f = torch.cat([f, self.sat(aux.to(f.dtype))], 1)
        return self.fc(f)[:, 0]

    def forward(self, x, aux=None):
        return self.decode(self.encode(x), aux)
