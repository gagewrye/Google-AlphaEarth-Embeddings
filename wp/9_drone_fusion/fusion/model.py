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

    def __init__(self, feat_ch, aux_ch, mode="bottleneck", hidden=128, gsd=False):
        super().__init__()
        self.mode = mode
        # gsd: one more aux channel, constant per crop = log2(metres per pixel / 0.1). Set .gsd (float or tensor [B])
        # before the forward pass; it is added here, after any input dropout, so the model always knows the resolution.
        self.use_gsd, self.gsd = gsd, 0.1
        aux_ch += int(gsd)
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
        if self.use_gsd:
            g = torch.log2(torch.as_tensor(self.gsd, dtype=f.dtype, device=f.device) / 0.1).reshape(-1, 1, 1, 1)
            aux = torch.cat([aux, g.expand(f.shape[0], 1, *f.shape[-2:])], 1)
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
    def __init__(self, aux_ch=0, fusion="bottleneck", pretrained=True, n_out=1, gsd=False):
        super().__init__()
        assert not gsd or (aux_ch and fusion == "bottleneck")
        r = resnet18(pretrained)
        self.aux_ch, self.fusion = aux_ch, fusion
        if aux_ch and fusion == "early":
            w = r.conv1.weight.data
            r.conv1 = nn.Conv2d(3 + aux_ch, 64, 7, 2, 3, bias=False)
            r.conv1.weight.data.zero_()
            r.conv1.weight.data[:, :3] = w
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool, self.l1, self.l2, self.l3, self.l4 = r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4
        self.fuse = Fuse(512, aux_ch, fusion, gsd=gsd) if aux_ch and fusion not in ("early", "late") else None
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


class CondLoRA(nn.Module):
    """A linear layer of the encoder plus a low-rank update: y = W x + (alpha / r) B(h), B starting at zero.
    Without a satellite input (e_ch = 0) h = A x: a plain LoRA. With one, e = the satellite map projected for this
    stage and sampled at the token (ctx[stage], [B, N, E]) and
      mode gate  h = (1 + G e) * A x   the satellite input scales each rank channel
      mode add   h = A x + G e         the satellite input is added in the low-rank space
    G is not zero-initialised, so the update depends on the satellite input from the first step it is non-zero."""

    def __init__(self, base, ctx, stage, r=16, alpha=16, e_ch=0, mode="gate"):
        super().__init__()
        self.base, self.ctx, self.stage, self.scale, self.mode = base, ctx, stage, alpha / r, mode
        self.lora_A = nn.Linear(base.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, base.out_features, bias=False)
        nn.init.zeros_(self.lora_B.weight)
        self.lora_g = nn.Linear(e_ch, r) if e_ch else None

    def forward(self, x):
        h = self.lora_A(x)
        if self.lora_g is not None:
            e = self.ctx[self.stage]
            assert e.shape[1] == x.shape[1], (e.shape, x.shape)
            g = self.lora_g(e.to(h.dtype))
            h = h * (1 + g) if self.mode == "gate" else h + g
        return self.base(x) + self.scale * self.lora_B(h)


SEG_IN_ENCODER = ("clora", "clora_mean", "alora", "early")
LORA_ON = {"all": ("query", "out", "dense1", "dense2"), "attn": ("query", "out"), "mlp": ("dense1", "dense2")}


class FusionSegFormer(nn.Module):
    """SegFormer (MiT-B2) with a satellite input. fusion:
      bottleneck / film  the U-Net's block on the last (stride 32) stage output, after the encoder
      multi              a bottleneck-style block on each of the four decode-head inputs
      early              the satellite map upsampled to the image grid as extra input channels of the first patch
                         embedding (new weights start at zero)
      clora              no block after the encoder: the satellite map gates low-rank updates (CondLoRA) of linear layers
                         in every encoder block, per token, so image features are computed with the satellite input
      clora_mean         clora with one gate per tile (the tile mean of the satellite map)
      alora              as clora, the satellite input added in the low-rank space instead of scaling it
    lora: rank of low-rank updates on every encoder block (plain LoRA unless the fusion is clora / clora_mean / alora).
    lora_on: which linear layers get them (LORA_ON). freeze: the encoder's pretrained weights do not train (the low-rank
    updates, satellite projections, an early-fusion patch embedding, fusion blocks and the decode head do)."""

    def __init__(self, aux_ch=0, fusion="bottleneck", name="nvidia/segformer-b2-finetuned-ade-512-512", pretrained=True,
                 lora=0, freeze=False, e_ch=32, n_out=1, gsd=False, lora_on="all"):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        if pretrained:
            self.net = SegformerForSemanticSegmentation.from_pretrained(name, num_labels=n_out, ignore_mismatched_sizes=True)
        else:
            self.net = SegformerForSemanticSegmentation(SegformerConfig(      # MiT-B2
                num_labels=n_out, depths=[3, 4, 6, 3], hidden_sizes=[64, 128, 320, 512], decoder_hidden_size=768))
        self.aux_ch, self.fusion = aux_ch, fusion
        self.aux_in_encoder = bool(aux_ch) and fusion in SEG_IN_ENCODER
        cond = self.aux_in_encoder and fusion != "early"          # the satellite input conditions the low-rank updates
        assert not cond or lora, f"{fusion} needs --lora"
        # gsd (fusions inside the encoder only): log2(metres per pixel / 0.1) as one more channel of the satellite map,
        # so every encoder block knows the resolution. Set with set_gsd() before the forward pass; it is added after
        # any input dropout, so it is there when the embedding is not.
        self.use_gsd, self.gsd = gsd, 0.1
        assert not gsd or self.aux_in_encoder, "the resolution input of the SegFormer needs a fusion inside the encoder"
        self.fuse, self.ctx = None, {}
        if lora:
            if cond:
                self.aux_proj = nn.ModuleList([conv_bn(aux_ch + int(gsd), e_ch, 1) for _ in self.net.config.hidden_sizes])
            for st, blocks in enumerate(self.net.segformer.encoder.block):
                for blk in blocks:
                    where = dict(query=(blk.attention.self, "query"), out=(blk.attention.output, "dense"), dense1=(blk.mlp, "dense1"), dense2=(blk.mlp, "dense2"))
                    for k in LORA_ON[lora_on]:
                        parent, attr = where[k]
                        setattr(parent, attr, CondLoRA(getattr(parent, attr), self.ctx, st, lora, lora, e_ch if cond else 0, "add" if fusion == "alora" else "gate"))
        early = self.aux_in_encoder and fusion == "early"
        if early:
            pe = self.net.segformer.encoder.patch_embeddings[0]
            old = pe.proj
            pe.proj = nn.Conv2d(3 + aux_ch + int(gsd), old.out_channels, old.kernel_size, old.stride, old.padding)
            pe.proj.weight.data.zero_()
            pe.proj.weight.data[:, :3] = old.weight.data
            pe.proj.bias.data.copy_(old.bias.data)
        if freeze:
            for n, p in self.net.segformer.named_parameters():
                p.requires_grad = "lora_" in n or (early and n.startswith("encoder.patch_embeddings.0.proj."))
        if self.aux_in_encoder:
            pass
        elif aux_ch and fusion == "multi":       # one bottleneck-style block on each of the four decode-head inputs
            self.fuse = nn.ModuleList([Fuse(h, aux_ch, "bottleneck", hidden=64) for h in self.net.config.hidden_sizes])
        else:
            self.fuse = Fuse(self.net.config.hidden_sizes[-1], aux_ch, fusion) if aux_ch else None

    def encode(self, x, aux=None):
        if self.aux_in_encoder and aux is None:
            return [x]                    # the satellite input enters the encoder: decode() runs it, once per input variant
        size = x.shape[-2:]
        if self.aux_in_encoder:
            aux = aux.to(x.dtype)
            if self.use_gsd:
                g = torch.log2(torch.as_tensor(self.gsd, dtype=x.dtype, device=x.device) / 0.1).reshape(-1, 1, 1, 1)
                aux = torch.cat([aux, g.expand(x.shape[0], 1, *aux.shape[-2:])], 1)
            if self.fusion == "early":
                x = torch.cat([x, F.interpolate(aux, size, mode="bilinear", align_corners=False)], 1)
            else:                         # the satellite map per stage, at the stage's token grid: [B, N, E]
                if self.fusion == "clora_mean":
                    aux = aux.mean((2, 3), keepdim=True)
                for st, proj in enumerate(self.aux_proj):
                    grid = (size[0] // (4 << st), size[1] // (4 << st))
                    e = proj(aux)
                    self.ctx[st] = (e if e.shape[-2:] == grid else F.interpolate(e, grid, mode="bilinear", align_corners=False)).flatten(2).transpose(1, 2)
        return list(self.net.segformer(x, output_hidden_states=True).hidden_states) + [size]

    def decode(self, feats, aux=None):
        if len(feats) == 1:
            feats = self.encode(feats[0], aux)
        *hs, size = feats
        if isinstance(self.fuse, nn.ModuleList):
            hs = [f(h, aux) for f, h in zip(self.fuse, hs)]
        elif self.fuse is not None:
            hs = hs[:-1] + [self.fuse(hs[-1], aux)]
        return F.interpolate(self.net.decode_head(hs), size, mode="bilinear", align_corners=False)

    def forward(self, x, aux=None):
        return self.decode(self.encode(x, aux), aux)


# timm's copies of Meta's DINOv3 weights (same DINOv3 licence, not gated); ViT-L/16: 24 layers, width 1024
DINO_REPOS = {"dinov3_vitl16_sat": "timm/vit_large_patch16_dinov3.sat493m",
              "dinov3_vitl16_web": "timm/vit_large_patch16_dinov3.lvd1689m"}
IMNET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
SAT493M = ((0.430, 0.411, 0.296), (0.213, 0.156, 0.143))      # DINOv3 model card, SAT-493M weights


class FusionDino(nn.Module):
    """Frozen DINOv3 ViT (patch 16) with a small trained decoder, and the same bottleneck / film fusion.

    Four evenly spaced transformer layers -> 1x1 conv each -> concatenated -> 3x3 conv at stride 16; the
    satellite map is injected there (it is interpolated from its stride-32 grid). Two upsampling steps to
    stride 4, where a two-convolution stem on the image supplies fine detail, then two more to full size.
    The backbone never trains and is kept out of checkpoints (trainable_state / load_trainable)."""

    def __init__(self, aux_ch=0, fusion="bottleneck", arch="dinov3_vitl16_sat", pretrained=True, n_out=1, width=256):
        super().__init__()
        from transformers import DINOv3ViTConfig, DINOv3ViTModel
        assert fusion in ("bottleneck", "film"), "only bottleneck and film fusion are implemented for DINOv3"
        if pretrained:
            self.backbone = DINOv3ViTModel(DINOv3ViTConfig(hidden_size=1024, num_hidden_layers=24, num_attention_heads=16,
                                                           intermediate_size=4096, num_register_tokens=4))
            load_timm_dinov3(self.backbone, DINO_REPOS[arch])
        else:
            self.backbone = DINOv3ViTModel(DINOv3ViTConfig(num_register_tokens=4))         # small random net for tests
        self.backbone.requires_grad_(False).eval()
        cfg = self.backbone.config
        self.skip_tok = 1 + cfg.num_register_tokens
        n = cfg.num_hidden_layers
        self.layers = [n // 4, n // 2, 3 * n // 4, n]
        self.aux_ch, self.fusion = aux_ch, fusion
        m_in, s_in = IMNET
        m_out, s_out = SAT493M if arch.endswith("_sat") else IMNET
        self.register_buffer("scale", torch.tensor([a / b for a, b in zip(s_in, s_out)]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("shift", torch.tensor([(a - b) / c for a, b, c in zip(m_in, m_out, s_out)]).view(1, 3, 1, 1), persistent=False)
        self.proj = nn.ModuleList([conv_bn(cfg.hidden_size, width, 1) for _ in self.layers])
        self.merge = conv_bn(len(self.layers) * width, width)
        self.fuse = Fuse(width, aux_ch, fusion) if aux_ch else None
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                                  nn.Conv2d(32, 64, 3, 2, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.up = nn.ModuleList([Up(width, 0, 128), Up(128, 64, 64), Up(64, 0, 32), Up(32, 0, 16)])
        self.head = nn.Conv2d(16, n_out, 3, padding=1)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def encode(self, x, aux=None):
        B, _, H, W = x.shape
        with torch.no_grad():
            hs = self.backbone(pixel_values=x * self.scale + self.shift, output_hidden_states=True).hidden_states
            hs = [self.backbone.norm(hs[i])[:, self.skip_tok:].transpose(1, 2).reshape(B, -1, H // 16, W // 16) for i in self.layers]
        return [hs, self.stem(x)]

    def decode(self, feats, aux=None):
        hs, fine = feats
        f = self.merge(torch.cat([p(h.float()) for p, h in zip(self.proj, hs)], 1))
        if self.fuse is not None:
            f = self.fuse(f, aux)
        x = self.up[1](self.up[0](f), fine.float())
        return self.head(self.up[3](self.up[2](x)))

    def forward(self, x, aux=None):
        return self.decode(self.encode(x, aux), aux)


def load_timm_dinov3(backbone, repo):
    """Load a timm DINOv3 ViT checkpoint into transformers' DINOv3ViTModel. timm's plain variants carry no
    query / value bias (it is dropped as negligible there), so those biases are set to zero; the mask token
    is unused. Every other tensor must be consumed and every other parameter filled."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    src = load_file(hf_hub_download(repo, "model.safetensors"))
    out = {"embeddings.cls_token": src.pop("cls_token"), "embeddings.register_tokens": src.pop("reg_token"),
           "embeddings.patch_embeddings.weight": src.pop("patch_embed.proj.weight"),
           "embeddings.patch_embeddings.bias": src.pop("patch_embed.proj.bias"),
           "norm.weight": src.pop("norm.weight"), "norm.bias": src.pop("norm.bias")}
    names = {"norm1.weight": "norm1.weight", "norm1.bias": "norm1.bias", "norm2.weight": "norm2.weight", "norm2.bias": "norm2.bias",
             "attn.proj.weight": "attention.o_proj.weight", "attn.proj.bias": "attention.o_proj.bias",
             "gamma_1": "layer_scale1.lambda1", "gamma_2": "layer_scale2.lambda1",
             "mlp.fc1.weight": "mlp.up_proj.weight", "mlp.fc1.bias": "mlp.up_proj.bias",
             "mlp.fc2.weight": "mlp.down_proj.weight", "mlp.fc2.bias": "mlp.down_proj.bias"}
    for i in range(backbone.config.num_hidden_layers):
        q, k, v = src.pop(f"blocks.{i}.attn.qkv.weight").chunk(3, 0)
        out.update({f"layer.{i}.attention.q_proj.weight": q, f"layer.{i}.attention.k_proj.weight": k, f"layer.{i}.attention.v_proj.weight": v,
                    f"layer.{i}.attention.q_proj.bias": torch.zeros(q.shape[0]), f"layer.{i}.attention.v_proj.bias": torch.zeros(q.shape[0])})
        for a, b in names.items():
            out[f"layer.{i}.{b}"] = src.pop(f"blocks.{i}.{a}")
    assert not src, list(src)[:5]
    missing, unexpected = backbone.load_state_dict(out, strict=False)
    assert not unexpected and set(missing) <= {"embeddings.mask_token"}, (missing, unexpected)


def trainable_state(model):
    """state_dict without a frozen backbone (a FusionDino checkpoint is its decoder only)."""
    return {k: v for k, v in model.state_dict().items() if not (isinstance(model, FusionDino) and k.startswith("backbone."))}


def load_trainable(model, sd):
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith("backbone.") for k in missing), (missing[:3], unexpected[:3])


def set_gsd(model, g):
    """Tell a model built with gsd=True the metres per pixel of the next batch (float or tensor [B])."""
    if getattr(getattr(model, "fuse", None), "use_gsd", False):
        model.fuse.gsd = g
    elif getattr(model, "use_gsd", False):
        model.gsd = g


def build(arch, aux_ch, fusion, pretrained=True, n_out=1, gsd=False, lora=0, freeze=False, lora_on="all"):
    if arch == "resnet18":
        return FusionUNet(aux_ch, fusion, pretrained, n_out, gsd)
    if arch == "segformer":
        return FusionSegFormer(aux_ch, fusion, pretrained=pretrained, lora=lora, freeze=freeze, n_out=n_out, gsd=gsd, lora_on=lora_on)
    assert not gsd
    if arch in DINO_REPOS:
        return FusionDino(aux_ch, fusion, arch, pretrained, n_out)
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
