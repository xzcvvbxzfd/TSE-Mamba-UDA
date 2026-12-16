from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def shrunk_coral_loss(
    source: torch.Tensor,
    target: torch.Tensor,
    shrinkage: float = 0.2,
    mean_weight: float = 1.0,
) -> torch.Tensor:
    """Mean and shrinkage-regularized second-order covariance alignment."""
    src = source.float()
    tgt = target.float()
    n_s, d = src.shape
    n_t = tgt.shape[0]
    if n_s < 2 or n_t < 2:
        return src.new_tensor(0.0)

    mean_s = src.mean(dim=0)
    mean_t = tgt.mean(dim=0)
    mean_loss = F.mse_loss(mean_s, mean_t)

    cs = src - mean_s
    ct = tgt - mean_t
    cov_s = (cs.t() @ cs) / max(n_s - 1, 1)
    cov_t = (ct.t() @ ct) / max(n_t - 1, 1)

    if shrinkage > 0.0:
        eye = torch.eye(d, device=src.device, dtype=torch.float32)
        cov_s = (1.0 - shrinkage) * cov_s + shrinkage * (torch.trace(cov_s) / d) * eye
        cov_t = (1.0 - shrinkage) * cov_t + shrinkage * (torch.trace(cov_t) / d) * eye

    cov_loss = torch.mean((cov_s - cov_t) ** 2)
    return mean_weight * mean_loss + cov_loss


def gaussian_mmd_loss(source: torch.Tensor, target: torch.Tensor, n_kernels: int = 5) -> torch.Tensor:
    """Multi-kernel RBF Maximum Mean Discrepancy."""
    src = source.float()
    tgt = target.float()
    total = torch.cat([src, tgt], dim=0)
    l2_dist = torch.cdist(total, total, p=2.0) ** 2
    n_total = total.shape[0]
    bandwidth = torch.sum(l2_dist.detach()) / max(n_total * n_total - n_total, 1)
    bandwidth = torch.clamp(bandwidth, min=1e-4)
    bandwidth /= 2.0 ** (n_kernels // 2)
    kernels = sum(torch.exp(-l2_dist / (bandwidth * (2.0 ** i) + 1e-8)) for i in range(n_kernels))
    n_s = src.shape[0]
    xx = kernels[:n_s, :n_s]
    yy = kernels[n_s:, n_s:]
    xy = kernels[:n_s, n_s:]
    return xx.mean() + yy.mean() - 2.0 * xy.mean()


def jmmd_loss(
    feat_s: torch.Tensor,
    prob_s: torch.Tensor,
    feat_t: torch.Tensor,
    prob_t: torch.Tensor,
) -> torch.Tensor:
    """Multi-kernel Joint Maximum Mean Discrepancy (Long et al., ICML 2017)."""
    fs, ft = feat_s.float(), feat_t.float()
    ps, pt = prob_s.float(), prob_t.float()
    f_all = torch.cat([fs, ft], dim=0)
    p_all = torch.cat([ps, pt], dim=0)
    n_all = f_all.shape[0]

    df = torch.cdist(f_all, f_all, p=2.0) ** 2
    dp = torch.cdist(p_all, p_all, p=2.0) ** 2
    bf = torch.clamp(df.detach().sum() / max(n_all * n_all - n_all, 1), min=1e-4)
    bp = torch.clamp(dp.detach().sum() / max(n_all * n_all - n_all, 1), min=1e-4)

    kf = sum(torch.exp(-df / (bf * m + 1e-8)) for m in (0.25, 0.5, 1.0, 2.0, 4.0)) / 5.0
    kp = sum(torch.exp(-dp / (bp * m + 1e-8)) for m in (0.5, 1.0, 2.0)) / 3.0
    k_joint = kf * kp

    n_s = fs.shape[0]
    return k_joint[:n_s, :n_s].mean() + k_joint[n_s:, n_s:].mean() - 2.0 * k_joint[:n_s, n_s:].mean()


def lmmd_loss(
    feat_s: torch.Tensor,
    labels_s: torch.Tensor,
    feat_t: torch.Tensor,
    logits_t: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    """Local Maximum Mean Discrepancy (Zhu et al., IEEE TNNLS 2021)."""
    fs, ft = feat_s.float(), feat_t.float()
    prob_t = F.softmax(logits_t.float(), dim=-1)
    ws = F.one_hot(labels_s, num_classes).float()
    wt = prob_t

    ws_sum = ws.sum(dim=0, keepdim=True)
    wt_sum = wt.sum(dim=0, keepdim=True)
    valid = (ws_sum.squeeze(0) > 0.5) & (wt_sum.squeeze(0) > 0.5)
    if not valid.any():
        return fs.new_tensor(0.0)
    ws = ws / ws_sum.clamp(min=1e-6)
    wt = wt / wt_sum.clamp(min=1e-6)

    f_all = torch.cat([fs, ft], dim=0)
    n_all = f_all.shape[0]
    dist = torch.cdist(f_all, f_all, p=2.0) ** 2
    bw = torch.clamp(dist.detach().sum() / max(n_all * n_all - n_all, 1), min=1e-4)
    k = sum(torch.exp(-dist / (bw * m + 1e-8)) for m in (0.25, 0.5, 1.0, 2.0, 4.0)) / 5.0

    n_s = fs.shape[0]
    k_ss = k[:n_s, :n_s]
    k_tt = k[n_s:, n_s:]
    k_st = k[:n_s, n_s:]

    ws_v = ws[:, valid]
    wt_v = wt[:, valid]
    loss = (
        torch.sum((ws_v.t() @ k_ss @ ws_v).diagonal())
        + torch.sum((wt_v.t() @ k_tt @ wt_v).diagonal())
        - 2.0 * torch.sum((ws_v.t() @ k_st @ wt_v).diagonal())
    ) / valid.sum().float()
    return torch.clamp(loss, min=0.0)


def minimum_class_confusion_loss(logits: torch.Tensor, temperature: float = 2.0) -> torch.Tensor:
    """Minimum Class Confusion (Jin et al., ECCV 2020) with entropy weighting."""
    logits_f = logits.float()
    probs = F.softmax(logits_f / temperature, dim=-1)
    entropy = -(probs * torch.log(probs.clamp(min=1e-6))).sum(dim=-1)
    weights = 1.0 + torch.exp(-entropy)
    weights = logits_f.shape[0] * weights / weights.sum().clamp(min=1e-6)
    weighted_probs = probs * weights.unsqueeze(-1)
    cov = weighted_probs.t() @ probs
    cov = cov / cov.sum(dim=1, keepdim=True).clamp(min=1e-6)
    c = logits_f.shape[1]
    off_diag = cov.sum() - torch.trace(cov)
    return off_diag / c


def marginal_balance_loss(logits: torch.Tensor) -> torch.Tensor:
    """KL divergence penalty from uniform class prior on target batch mean posterior."""
    probs = F.softmax(logits.float(), dim=-1)
    mean_prob = probs.mean(dim=0).clamp(min=1e-6)
    c = logits.shape[1]
    uniform = torch.full_like(mean_prob, 1.0 / c)
    return F.kl_div(mean_prob.log(), uniform, reduction="sum")


class ClassAwarePrototypeBank(nn.Module):
    """Stop-gradient certainty-weighted EMA prototype bank for JCAP-Align."""

    def __init__(self, num_classes: int, dim: int, momentum: float = 0.85) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.dim = dim
        self.momentum = momentum
        self.register_buffer("src_proto", torch.zeros(num_classes, dim))
        self.register_buffer("tgt_proto", torch.zeros(num_classes, dim))
        self.register_buffer("src_init", torch.zeros(num_classes, dtype=torch.bool))
        self.register_buffer("tgt_init", torch.zeros(num_classes, dtype=torch.bool))

    def update_and_loss(
        self,
        z_src: torch.Tensor,
        y_src: torch.Tensor,
        z_tgt: torch.Tensor,
        logits_tgt: torch.Tensor,
        conf_temperature: float = 1.5,
    ) -> torch.Tensor:
        zs = F.normalize(z_src.float(), dim=-1)
        zt = F.normalize(z_tgt.float(), dim=-1)
        pt = F.softmax(logits_tgt.float().detach() / conf_temperature, dim=-1)

        log_c = math.log(max(self.num_classes, 2))
        ent = -(pt * torch.log(pt.clamp(min=1e-6))).sum(dim=-1) / log_c
        cert = (1.0 - ent).clamp(min=0.0) ** 2
        conf_mask = (pt.max(dim=-1).values > 0.60).float()
        wt = pt * (cert * conf_mask).unsqueeze(-1)

        # Source prototypes updated with stop-gradient anchors
        ws = F.one_hot(y_src, self.num_classes).float()
        s_counts = ws.sum(dim=0)
        s_has = s_counts > 0.5
        s_sum = ws.t() @ zs.detach()
        s_batch = F.normalize(s_sum / s_counts.clamp(min=1.0).unsqueeze(-1), dim=-1)

        with torch.no_grad():
            s_ema_new = torch.where(
                self.src_init.unsqueeze(-1),
                F.normalize(self.momentum * self.src_proto + (1.0 - self.momentum) * s_batch, dim=-1),
                s_batch,
            )
            self.src_proto.copy_(torch.where(s_has.unsqueeze(-1), s_ema_new, self.src_proto))
            self.src_init.copy_(self.src_init | s_has)

        s_anchor = self.src_proto.detach()

        # Target soft centroids pulled toward detached source anchors
        t_counts = wt.sum(dim=0)
        t_has = t_counts > 0.5
        t_sum = wt.t() @ zt
        t_batch = F.normalize(t_sum / t_counts.clamp(min=1e-6).unsqueeze(-1), dim=-1)

        with torch.no_grad():
            t_ema_new = torch.where(
                self.tgt_init.unsqueeze(-1),
                F.normalize(self.momentum * self.tgt_proto + (1.0 - self.momentum) * t_batch.detach(), dim=-1),
                t_batch.detach(),
            )
            self.tgt_proto.copy_(torch.where(t_has.unsqueeze(-1), t_ema_new, self.tgt_proto))
            self.tgt_init.copy_(self.tgt_init | t_has)

        t_live = torch.where(
            t_has.unsqueeze(-1),
            F.normalize(self.momentum * self.tgt_proto.detach() + (1.0 - self.momentum) * t_batch, dim=-1),
            self.tgt_proto.detach(),
        )

        valid = self.src_init & t_has
        cos_dist = 1.0 - (s_anchor * t_live).sum(dim=-1)
        valid_f = valid.float()
        return (cos_dist * valid_f).sum() / valid_f.sum().clamp(min=1.0)


def cdan_input(features: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """Multilinear conditioning (Long et al., NeurIPS 2018) for CDAN."""
    probs = F.softmax(logits, dim=-1).detach()
    outer = torch.bmm(probs.unsqueeze(2), features.unsqueeze(1))
    return outer.view(features.shape[0], -1)
