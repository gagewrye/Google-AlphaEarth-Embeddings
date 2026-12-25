"""The ml-mangrove loss (UCSD-E4E/ml-mangrove, DroneClassification/models/loss.py at master 33a923b2, 2026-12-15) for the
loss comparison of 2026-12-21.

mlm_loss(logits, y, weight, boundary_weight=0.0):
    0.5 * CE + 0.5 * [(1 - b) * Jaccard + b * boundary]
    CE:       class-weighted, summed over valid pixels and divided by their count (as there, not by the weight sum)
    Jaccard:  1 - soft IoU per class over the batch, ALL classes, weighted by sqrt(class weight), smooth 1e-6
    boundary: ActiveBoundaryLoss, copied unchanged from that commit (Wang et al. 2021, arXiv 2102.02696; equal to the
              official implementation). As there, the term is left out of a batch when it returns None or 0.

Before 2d1ddfcf (2026-12-15) the ActiveBoundaryLoss in ml-mangrove returned exactly 0 for every input (its distance
map was all zeros), so runs made with boundary_weight = 0.3 before that date trained the same loss as 0.

label_boundary is ours and is used by eval_boundary only.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def label_boundary(y, ignore=255):
    b = torch.zeros_like(y, dtype=torch.bool)
    v = (y[:, 1:] != y[:, :-1]) & (y[:, 1:] != ignore) & (y[:, :-1] != ignore)
    b[:, 1:] |= v
    b[:, :-1] |= v
    h = (y[:, :, 1:] != y[:, :, :-1]) & (y[:, :, 1:] != ignore) & (y[:, :, :-1] != ignore)
    b[:, :, 1:] |= h
    b[:, :, :-1] |= h
    return b


def _abl_truncate(dist2):
    """floor(sqrt(dist2)) - 1, clamped at 0: the integer distances of the official implementation."""
    dist = dist2.sqrt().floor()
    dist = dist - (dist * dist > dist2).to(dist.dtype) + ((dist + 1) * (dist + 1) <= dist2).to(dist.dtype)
    return (dist - 1).clamp(min=0)


@torch.no_grad()
def _abl_sparse_dist_maps(boundary, query, max_elements=2**26, window=32):
    """
    Distance to the nearest True pixel of `boundary`, computed only where `query` is True.
    Exact there, 0 elsewhere.

    The loss reads the distance map only at the predicted boundary pixels and their
    neighbours, a few percent of one image, so a full distance transform is not needed.

    boundary, query: [B,H,W] bool. Returns [B,H,W] float32 on the same device.
    max_elements bounds the size of the largest temporary tensor.
    window: with many queries on a wide image, columns searched before the whole row.
    """
    n, h, w = boundary.shape
    if w > h:  # the row search below costs the width per query, so keep the width short
        return _abl_sparse_dist_maps(boundary.transpose(1, 2), query.transpose(1, 2), max_elements, window).transpose(1, 2)
    dev = boundary.device

    far = 2**14  # larger than any image side; 2 * far**2 still fits in int32
    # pass 1, whole map: distance to the nearest boundary pixel in the same column
    rows = torch.arange(h, dtype=torch.int32, device=dev).view(1, h, 1)
    above = torch.where(boundary, rows, torch.full_like(rows, -far)).cummax(dim=1)[0]
    below = torch.where(boundary, rows, torch.full_like(rows, 2 * far)).flip(1).cummin(dim=1)[0].flip(1)
    col_dist = torch.min(rows - above, below - rows).clamp(max=far)
    col_dist2 = col_dist * col_dist  # [B,H,W]

    # pass 2, queried pixels only: min_j (y - j)^2 + col_dist(x, j)^2 over the whole row
    out = torch.zeros((n, h, w), dtype=torch.float32, device=dev)
    qn, qx, qy = torch.nonzero(query).unbind(1)
    if qn.numel() == 0:
        return out
    cols = torch.arange(w, dtype=torch.int32, device=dev)

    def whole_row(i, j, k):
        chunk = max(1, max_elements // w)
        found = []
        for i, j, k in zip(i.split(chunk), j.split(chunk), k.split(chunk)):
            offset = k.to(torch.int32).view(-1, 1) - cols
            found.append((col_dist2[i, j] + offset * offset).min(dim=1)[0])
        return torch.cat(found)

    r = window
    if qn.numel() * w <= max_elements or w <= 2 * r + 1:
        dist2 = whole_row(qn, qx, qy)
    else:
        # first only the columns within r. Columns further away add more than (r + 1)^2,
        # so a result of at most (r + 1)^2 is already exact; the rest search the whole row.
        offs = torch.arange(-r, r + 1, device=dev)
        offs2 = (offs * offs).to(torch.int32)
        chunk = max(1, max_elements // (2 * r + 1))
        dist2 = []
        for i, j, k in zip(qn.split(chunk), qx.split(chunk), qy.split(chunk)):
            jj = k.view(-1, 1) + offs
            cand = col_dist2[i.view(-1, 1), j.view(-1, 1), jj.clamp(0, w - 1)] + offs2
            dist2.append(cand.masked_fill((jj < 0) | (jj >= w), far * far).min(dim=1)[0])
        dist2 = torch.cat(dist2)
        todo = torch.nonzero(dist2 > (r + 1) ** 2).squeeze(1)
        if todo.numel() > 0:
            dist2[todo] = whole_row(qn[todo], qx[todo], qy[todo])
    dist2 = dist2.to(torch.float32)
    has_boundary = boundary.flatten(1).any(dim=1)  # images without a GT boundary keep distance 0
    # nonzero lists the queries in the order masked_scatter_ fills them
    out.masked_scatter_(query, _abl_truncate(dist2) * has_boundary[qn])
    return out


class ActiveBoundaryLoss(nn.Module):
    """
    Active Boundary Loss, "Active Boundary Loss for Semantic Segmentation"
    https://arxiv.org/abs/2102.02696. It pulls predicted boundaries toward the
    ground-truth boundaries, which helps thin structures.

    Numerically equal to the official implementation (github.com/wangchi95/active-boundary-loss,
    label_smoothing=0), except that images without any GT boundary contribute 0 instead of
    meaningless distances. All of it runs on the logits' device.

    - logits: [B, C, H, W]. C == 1 is treated as binary: sigmoid(l) == softmax([0, l])[1].
    - target: [B, H, W] or [B, 1, H, W] with values in {0..num_classes-1} or ignore_index
    - returns a scalar, or None when there is nothing to compute (check for it outside)

    scale > 1 computes the loss at 1/scale of the label resolution. That is an
    approximation: boundaries and distances are measured on the coarser grid.
    """
    def __init__(
        self,
        num_classes: int,
        ignore_index: int = 255,
        max_N_ratio: float = 1/100,
        max_clip_dist: float = 20.0,
        detach_kl: bool = True,
        scale: int = 1,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.max_N_ratio = max_N_ratio
        self.max_clip_dist = max_clip_dist
        self.detach_kl = detach_kl
        self.scale = scale

        # CE over 8 directions
        self.criterion = nn.CrossEntropyLoss(reduction="none")

        # (dy, dx) of the 8 neighbours followed by the center
        # | 4| 0| 5|
        # | 2| 8| 3|
        # | 6| 1| 7|
        self.offsets: torch.Tensor
        self.register_buffer(
            "offsets",
            torch.tensor([
                [ 1, 0],
                [-1, 0],
                [ 0,-1],
                [ 0, 1],
                [-1, 1],
                [ 1, 1],
                [-1,-1],
                [ 1,-1],
                [ 0, 0],  # center
            ], dtype=torch.long)
        )
        # every threshold the adaptive loop of the official code can reach: 1e-5, then 1.2x per step
        eps, steps = 1e-5, []
        for _ in range(640):
            steps.append(eps)
            eps *= 1.2
        self.register_buffer("eps_steps", torch.tensor(steps, dtype=torch.float64).to(torch.float32), persistent=False)
        self._on_device = {}

    def _cached(self, name, device):
        # the loss module is not always moved to the logits' device
        key = (name, device)
        if key not in self._on_device:
            self._on_device[key] = getattr(self, name).to(device)
        return self._on_device[key]

    # ------------------------------------------------------------
    # GT → boundary mask
    # ------------------------------------------------------------
    def gt2boundary(self, target):
        boundary = target == self.ignore_index  # the ignore area counts as boundary
        boundary[:, :-1, :] |= target[:, 1:, :] != target[:, :-1, :]
        boundary[:, :, :-1] |= target[:, :, 1:] != target[:, :, :-1]
        return boundary  # [B,H,W] bool

    # ------------------------------------------------------------
    # Predicted KL-based boundary
    # ------------------------------------------------------------
    @torch.no_grad()
    def logits2boundary(self, logits):
        _, _, H, W = logits.shape
        prob = F.softmax(logits, dim=1)
        logp = F.log_softmax(logits, dim=1)
        # KL between vertically / horizontally adjacent pixels, [B,H,W]
        kl_ud = (prob[:, :, :-1, :] * (logp[:, :, :-1, :] - logp[:, :, 1:, :])).sum(1)
        kl_lr = (prob[:, :, :, :-1] * (logp[:, :, :, :-1] - logp[:, :, :, 1:])).sum(1)
        kl_map = F.pad(kl_lr, [0, 1, 0, 0]) + F.pad(kl_ud, [0, 0, 0, 1])

        # adaptive threshold: it grows by 1.2x until at most max_N pixels are above it.
        # More than max_N pixels are above a threshold exactly when the
        # (floor(max_N) + 1)-th largest value is, so one top-k replaces the loop.
        eps = 1e-5
        k = int(H * W * self.max_N_ratio) + 1
        if kl_map.numel() >= k:
            kth = torch.topk(kl_map.flatten(), k, sorted=False)[0].min().to(torch.float32)
            eps_steps = self._cached("eps_steps", logits.device)
            eps = eps_steps[(kth > eps_steps).sum()].to(kl_map.dtype)
        mask = (kl_map > eps).float()

        # dilate to stabilize edges
        return F.max_pool2d(mask.unsqueeze(1), 3, 1, 1).squeeze(1) > 0  # [B,H,W] bool

    # ------------------------------------------------------------
    # Distance to the GT boundary
    # ------------------------------------------------------------
    def get_dist_maps(self, boundary_mask, query=None):
        """
        boundary_mask: [B,1,H,W] or [B,H,W] bool
        query: [B,H,W] bool, the pixels where the distance is needed (default: all, slow on large images)
        Returns [B,H,W] distances: floor(distance) - 1, clamped at 0.
        """
        if boundary_mask.dim() == 4:
            boundary_mask = boundary_mask[:, 0]
        if query is None:
            query = torch.ones_like(boundary_mask)
        return _abl_sparse_dist_maps(boundary_mask, query)

    # ------------------------------------------------------------
    # FULL LOSS FORWARD
    # ------------------------------------------------------------
    def forward(self, logits, target):
        if target.dim() == 4:
            target = target[:, 0]
        logits = logits.float()
        if logits.shape[1] == 1:
            # binary logits: sigmoid(l) == softmax([0, l])[1]
            logits = torch.cat([torch.zeros_like(logits), logits], dim=1)

        if self.scale > 1:
            # one label per scale x scale cell, taken near its center
            target = target[:, self.scale // 2::self.scale, self.scale // 2::self.scale]
        H, W = target.shape[1:]

        # resize if needed
        ph, pw = logits.shape[2:]
        if (ph, pw) != (H, W):
            if self.scale > 1 and ph == H * (ph // H) and pw == W * (pw // W) and ph // H == pw // W:
                logits = F.avg_pool2d(logits, ph // H)  # average the logits of each cell
            else:
                logits = F.interpolate(logits, (H, W), mode="bilinear", align_corners=True)

        pred_bnd = self.logits2boundary(logits)

        # gather boundary coords
        b_idx, y_idx, x_idx = torch.nonzero(pred_bnd).unbind(1)  # K
        if b_idx.numel() == 0:
            return None  # nothing predicted

        # distances are only read at the predicted boundary pixels and their neighbours
        gt_bnd = self.gt2boundary(target)
        query = F.max_pool2d(pred_bnd.float().unsqueeze(1), 3, 1, 1).squeeze(1) > 0
        dist = _abl_sparse_dist_maps(gt_bnd, query)  # [B,H,W]

        # offsets to neighbors
        off = self._cached("offsets", logits.device)  # [9,2]
        b_nb = b_idx[:, None]            # [K,1]
        oy = y_idx[:, None] + off[:, 0]  # [K,9]
        ox = x_idx[:, None] + off[:, 1]

        # GT direction: the neighbour closest to the GT boundary.
        # Neighbours outside of the image can never be the target direction.
        dist_pad = F.pad(dist, (1, 1, 1, 1), mode="constant", value=1e5)
        dir_gt = torch.argmin(dist_pad[b_nb, oy + 1, ox + 1], dim=1)

        # drop the pixels that are already the closest (center)
        valid = dir_gt != 8
        dir_gt = dir_gt[valid]
        if dir_gt.numel() == 0:
            return None
        b_valid, y_valid, x_valid = b_idx[valid], y_idx[valid], x_idx[valid]
        oy8 = oy[valid, :8].clamp(0, H - 1)  # replicate the logits at the image border
        ox8 = ox[valid, :8].clamp(0, W - 1)

        # KL(neighbour || center) for the 8 neighbours
        logits_hw = logits.permute(0, 2, 3, 1)  # [B,H,W,C]
        center = logits_hw[b_valid, y_valid, x_valid]        # [K,C]
        neigh = logits_hw[b_valid[:, None], oy8, ox8]        # [K,8,C]
        if self.detach_kl:
            neigh = neigh.detach()
        neigh = neigh.transpose(1, 2)                        # [K,C,8]
        kl_vals = (F.softmax(neigh, dim=1) * (F.log_softmax(neigh, dim=1) - F.log_softmax(center, dim=1).unsqueeze(2))).sum(1)  # [K,8]

        # distance weights
        w = torch.clamp(dist[b_valid, y_valid, x_valid], max=self.max_clip_dist) / self.max_clip_dist

        # CE over 8 directions
        loss = self.criterion(kl_vals, dir_gt)
        return (loss * w).mean()


_ABL = None


def active_boundary_loss(logits, y, ignore=255):
    global _ABL
    if _ABL is None:
        _ABL = ActiveBoundaryLoss(num_classes=logits.shape[1], ignore_index=ignore)
    v = _ABL(logits.float(), y)
    return v if v is not None else logits.sum() * 0


def mlm_jaccard(logits, y, weight, ignore=255, smooth=1e-6):
    K = logits.shape[1]
    valid = (y != ignore)[:, None]
    p = logits.softmax(1) * valid
    t = F.one_hot(y.clamp(max=K - 1), K).permute(0, 3, 1, 2).float() * valid
    inter = (p * t).sum((0, 2, 3))
    union = (p + t).sum((0, 2, 3)) - inter
    iou = (inter + smooth) / (union + smooth)
    iw = weight.sqrt()
    return 1 - (iou * iw).sum() / (iw.sum() + smooth)


def mlm_loss(logits, y, weight, boundary_weight=0.0, ignore=255):
    logits = logits.float()
    valid = y != ignore
    ce = (F.cross_entropy(logits, y, weight=weight, ignore_index=ignore, reduction="none") * valid).sum() / (valid.sum() + 1e-6)
    jac = mlm_jaccard(logits, y, weight, ignore)
    if boundary_weight:
        b = active_boundary_loss(logits, y, ignore)
        if b > 0:
            jac = (1 - boundary_weight) * jac + boundary_weight * b
    return 0.5 * ce + 0.5 * jac
