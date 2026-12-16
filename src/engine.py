"""Unified training and evaluation engine for TSE-Mamba-UDA and comparators across 51.2 kHz and 25.6 kHz benchmarks."""
from __future__ import annotations

import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.losses import (
    ClassAwarePrototypeBank,
    cdan_input,
    jmmd_loss,
    lmmd_loss,
    marginal_balance_loss,
    minimum_class_confusion_loss,
    shrunk_coral_loss,
)
from src.models import (
    Conv1dResBlock,
    DomainDiscriminator,
    KimMultimodalTransformer,
    LogFreqFilterbank,
    Mamba2SSDBlock,
    MultiBandHilbertEnvelope,
    SpectralConvEncoder,
    TSEMambaClassifier,
    grad_reverse,
    parameter_count,
    standardize_window,
)
from src.metrics import aggregate_recording_metrics, compute_metrics, set_deterministic_seed


# Carrier bands for 51.2 kHz (Nyquist 25.6 kHz) vs 25.6 kHz (Nyquist 12.8 kHz)
BANDS_51K = (
    (500.0, 1500.0),
    (1500.0, 3000.0),
    (3000.0, 5000.0),
    (5000.0, 7000.0),
    (7000.0, 10000.0),
    (10000.0, 20000.0),
)
BANDS_25K = (
    (500.0, 1200.0),
    (1200.0, 2200.0),
    (2200.0, 3800.0),
    (3800.0, 5800.0),
    (5800.0, 8500.0),
    (8500.0, 12500.0),
)


class FairMultimodalVibrMamba(nn.Module):
    """Fair Multimodal VibrMamba baseline (Yi et al., Measurement 2025 extended symmetrically to vibration + current).

    applies identical multi-scale Conv (k=7,15,31) + 2x Mamba-2 SSD
    encoders to both vibration and stator current, fuses via concatenation, and adapts with Deep CORAL.
    """

    def __init__(
        self,
        num_classes: int = 6,
        d_model: int = 64,
        window_length: int = 16384,
        norm_mode: Literal["window_zscore", "window_demean_src_std", "global_zscore"] = "window_zscore",
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.norm_mode = norm_mode
        self.pool_k = 4 if window_length == 16384 else 2

        def make_branch():
            return nn.ModuleDict({
                "c7": nn.Conv1d(1, 16, kernel_size=7, stride=4, padding=3, bias=False),
                "c15": nn.Conv1d(1, 16, kernel_size=15, stride=4, padding=7, bias=False),
                "c31": nn.Conv1d(1, 16, kernel_size=31, stride=4, padding=15, bias=False),
                "gn0": nn.GroupNorm(8, 48),
                "stem": nn.Sequential(
                    nn.Conv1d(48, d_model, kernel_size=9, stride=4, padding=4, bias=False),
                    nn.GroupNorm(8, d_model),
                    nn.SiLU(),
                    nn.Conv1d(d_model, d_model, kernel_size=9, stride=4, padding=4, bias=False),
                    nn.GroupNorm(8, d_model),
                    nn.SiLU(),
                ),
                "m1": Mamba2SSDBlock(d_model, n_heads=4, d_state=16, d_conv=4, dropout=dropout),
                "m2": Mamba2SSDBlock(d_model, n_heads=4, d_state=16, d_conv=4, dropout=dropout),
                "ap": nn.Linear(d_model, 1),
                "proj": nn.Sequential(nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model), nn.SiLU()),
            })

        self.vib = make_branch()
        self.cur = make_branch()
        self.fuse = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, num_classes)

    def _run_branch(self, b: nn.ModuleDict, x_1d: torch.Tensor) -> torch.Tensor:
        h = x_1d.unsqueeze(1)
        if h.shape[-1] in (16384, 8192):
            h = F.avg_pool1d(h, self.pool_k, self.pool_k)
        ms = torch.cat([b["c7"](h), b["c15"](h), b["c31"](h)], dim=1)
        ms = F.silu(b["gn0"](ms))
        tok = b["stem"](ms).transpose(1, 2)  # (B, 64, D)
        tok = b["m2"](b["m1"](tok))
        w = torch.softmax(b["ap"](tok), dim=1)
        pooled = torch.cat([(tok * w).sum(dim=1), tok.max(dim=1).values], dim=-1)
        return b["proj"](pooled)

    def forward(
        self,
        signal: torch.Tensor,
        src_mean: torch.Tensor | None = None,
        src_std: torch.Tensor | None = None,
        return_details: bool = False,
        pre_spec: torch.Tensor | None = None,
        pre_env: torch.Tensor | None = None,
        already_standardized: bool = False,
    ):
        x = signal if already_standardized else standardize_window(signal, mode=self.norm_mode, src_mean=src_mean, src_std=src_std)
        hv = self._run_branch(self.vib, x[:, 0])
        hc = self._run_branch(self.cur, x[:, 1])
        feat = self.fuse(torch.cat([hv, hc], dim=-1))
        logits = self.head(self.drop(feat))
        if not return_details:
            return logits
        return {"logits": logits, "features": feat, "z_norm": F.normalize(feat, dim=-1), "aux_features": feat}


def build_tse_model_general(
    spec: "V3MethodSpec",
    num_classes: int,
    sample_rate: float = 51200.0,
    window_length: int = 16384,
) -> nn.Module:
    if spec.arch == "kim2025":
        m = KimMultimodalTransformer(
            num_classes=num_classes,
            d_model=spec.d_model,
            window_length=window_length,
            sample_rate=sample_rate,
            norm_mode=spec.norm_mode,
            dropout=spec.dropout,
        )
        return m
    if spec.arch == "vibrmamba_mm":
        return FairMultimodalVibrMamba(
            num_classes=num_classes,
            d_model=spec.d_model,
            window_length=window_length,
            norm_mode=spec.norm_mode,
            dropout=spec.dropout,
        )
    m = TSEMambaClassifier(
        num_classes=num_classes,
        d_model=spec.d_model,
        window_length=window_length,
        sample_rate=sample_rate,
        backbone=spec.backbone,
        input_mode=spec.input_mode,
        fusion_mode=spec.fusion_mode,
        use_temporal=spec.use_temporal,
        use_spectral=spec.use_spectral,
        use_envelope=spec.use_envelope,
        use_cosine_head=spec.use_cosine_head,
        norm_mode=spec.norm_mode,
        dropout=spec.dropout,
        branch_drop=spec.branch_drop,
        mod_drop=spec.mod_drop,
        aux_mode=spec.aux_mode,
    )
    # Adapt pre_pool & carrier bands cleanly for native 25.6 kHz (L=8192) -> exact same 65 temporal tokens!
    if window_length == 8192:
        for enc_name in ("vib_encoder", "cur_encoder"):
            if hasattr(m, enc_name):
                enc = getattr(m, enc_name)
                if hasattr(enc, "temporal"):
                    enc.temporal.pre_pool = nn.AvgPool1d(kernel_size=2, stride=2)
                if hasattr(enc, "hilbert_env"):
                    enc.hilbert_env = MultiBandHilbertEnvelope(
                        window_length=8192,
                        sample_rate=25600.0,
                        carrier_bands_hz=BANDS_25K,
                        n_env_bands=192,
                    )
    return m


@torch.no_grad()
def build_spec_env_pool_cache(
    signals: np.ndarray,
    windows_per_record: int,
    window_length: int = 16384,
    sample_rate: float = 51200.0,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute window_zscore log-spectra, fixed 6-band Hilbert envelopes, and pre-pooled 4096 waveforms on GPU."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    pool_k = 4 if window_length == 16384 else 2
    bands = BANDS_51K if sample_rate > 30000.0 else BANDS_25K
    log_fb = LogFreqFilterbank(window_length, sample_rate, 6.0, sample_rate / 2.0, 256).to(dev)
    hilb_env = MultiBandHilbertEnvelope(window_length, sample_rate, carrier_bands_hz=bands, n_env_bands=192).to(dev)

    n_rec = signals.shape[0]
    all_sp = torch.empty((n_rec, windows_per_record, 2, 256), dtype=torch.float16, device=dev)
    all_en = torch.empty((n_rec, windows_per_record, 2, 6, 192), dtype=torch.float16, device=dev)
    all_xp = torch.empty((n_rec, windows_per_record, 2, window_length // pool_k), dtype=torch.float16, device=dev)

    chunk_recs = 12
    for start in range(0, n_rec, chunk_recs):
        stop = min(start + chunk_recs, n_rec)
        arr = np.array(signals[start:stop, :, : windows_per_record * window_length], dtype=np.float32, copy=True)
        m = stop - start
        x = torch.from_numpy(
            arr.reshape(m, 2, windows_per_record, window_length).transpose(0, 2, 1, 3).reshape(-1, 2, window_length)
        ).to(dev)
        xz = standardize_window(x, mode="window_zscore")
        xp = F.avg_pool1d(xz, kernel_size=pool_k, stride=pool_k)
        all_xp[start:stop] = xp.half().view(m, windows_per_record, 2, window_length // pool_k)

        # Compute spec & env in micro-batches of 256
        sp_list, en_list = [], []
        for b0 in range(0, xz.shape[0], 256):
            xb = xz[b0 : b0 + 256]
            bs_ch, be_ch = [], []
            for ch in range(2):
                xc = xb[:, ch]
                mag = torch.abs(torch.fft.rfft(xc.float(), dim=-1))[..., 1:] / math.sqrt(window_length)
                banded = log_fb(torch.log1p(mag * 10.0))
                banded = (banded - banded.mean(dim=-1, keepdim=True)) / banded.std(dim=-1, keepdim=True).clamp(min=1e-5)
                bs_ch.append(banded)
                be_ch.append(hilb_env(xc))
            sp_list.append(torch.stack(bs_ch, dim=1))
            en_list.append(torch.stack(be_ch, dim=1))
        all_sp[start:stop] = torch.cat(sp_list, dim=0).half().view(m, windows_per_record, 2, 256)
        all_en[start:stop] = torch.cat(en_list, dim=0).half().view(m, windows_per_record, 2, 6, 192)
    del log_fb, hilb_env
    return all_sp, all_en, all_xp


def bnm_loss(logits_t: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(logits_t.float(), dim=-1)
    return -torch.linalg.svdvals(probs).sum() / max(probs.shape[0], 1)


def daln_nwd_loss(logits_s: torch.Tensor, logits_t: torch.Tensor) -> torch.Tensor:
    ps = F.softmax(logits_s.float(), dim=-1)
    pt = F.softmax(logits_t.float(), dim=-1)
    nwd = (torch.linalg.svdvals(ps).sum() / max(ps.shape[0], 1)) - (torch.linalg.svdvals(pt).sum() / max(pt.shape[0], 1))
    return -nwd  # GRL reverses grad on encoder: min(-nwd) maximizes NWD wrt head & minimizes NWD wrt encoder


def shot_im_and_pl_loss(z_t: torch.Tensor, logits_t: torch.Tensor, num_classes: int) -> torch.Tensor:
    """SHOT (Liang et al., ICML 2020): Information Maximization (entropy min + diversity) + cosine centroid pseudo-labeling."""
    pt = F.softmax(logits_t.float(), dim=-1)
    ent_loss = -(pt * torch.log(pt.clamp(min=1e-6))).sum(dim=-1).mean()
    m_prob = pt.mean(dim=0).clamp(min=1e-6)
    div_loss = (m_prob * torch.log(m_prob)).sum()  # -H(mean_prob)
    im_loss = ent_loss + div_loss

    # Self-supervised nearest-centroid pseudo-labeling in cosine feature space
    with torch.no_grad():
        zt_n = F.normalize(z_t.float(), dim=-1)
        cent = F.normalize(pt.t() @ zt_n, dim=-1)  # (C, D)
        sim = zt_n @ cent.t()
        pl = sim.argmax(dim=-1)
        # Second-pass centroid refinement (exact SHOT Eq. 5)
        oh = F.one_hot(pl, num_classes).float()
        counts = oh.sum(dim=0)
        valid = counts > 0.5
        if valid.any():
            cent2 = F.normalize(oh.t() @ zt_n, dim=-1)
            cent = torch.where(valid.unsqueeze(-1), cent2, cent)
            pl = (zt_n @ cent.t()).argmax(dim=-1)
    ce_pl = F.cross_entropy(logits_t.float(), pl)
    return im_loss + 0.3 * ce_pl


@dataclass(frozen=True)
class V3MethodSpec:
    name: str
    adaptation: str = "cap_align"  # none, coral, scoral, dann, cdan, jmmd, lmmd, mcc, shot, bnm, daln, cat_fair, osaa_fair, cap_only, scoral_cap, cap_align, cap_jmmd, oracle
    arch: Literal["tse_mamba", "kim2025", "vibrmamba_mm"] = "tse_mamba"
    backbone: Literal["mamba", "resnet", "gru", "transformer"] = "mamba"
    input_mode: Literal["multimodal", "vibration", "current"] = "multimodal"
    fusion_mode: Literal["concat", "reliability_gate"] = "concat"
    use_temporal: bool = True
    use_spectral: bool = True
    use_envelope: bool = True
    use_cosine_head: bool = True
    norm_mode: Literal["window_zscore", "window_demean_src_std", "global_zscore"] = "window_zscore"
    d_model: int = 64
    dropout: float = 0.15
    branch_drop: float = 0.0
    mod_drop: float = 0.10
    aux_mode: Literal["se", "mod"] = "se"
    w_scoral: float = 0.50
    w_aux_scoral: float = 0.25
    w_proto: float = 0.18
    w_mcc: float = 0.06
    w_bal: float = 0.04
    w_uda: float = 0.50
    shrinkage: float = 0.20


@dataclass(frozen=True)
class V3RunConfig:
    epochs: int = 18
    batch_size: int = 256
    lr: float = 3.0e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    warmup_epochs: int = 6
    selection_start_epoch: int = 10
    use_amp: bool = True
    device: str = "cuda"


def train_and_eval_fold_v3(
    spec: V3MethodSpec,
    cfg: V3RunConfig,
    num_classes: int,
    seed: int,
    src_tr_idx: list[int],
    src_va_idx: list[int],
    tgt_ad_idx: list[int],
    tgt_te_idx: list[int],
    signals: np.ndarray,
    records: list[dict],
    *,
    label_key: str = "label_index",
    windows_per_record: int = 93,
    window_length: int = 16384,
    sample_rate: float = 51200.0,
    precomputed_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    collect_diagnostics: bool = False,
    save_ckpt_path: Path | None = None,
) -> dict[str, Any]:
    """Unified zero-leakage GPU training & evaluation loop for Subzero v2, Paderborn, and KAIST 2023."""
    set_deterministic_seed(seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = build_tse_model_general(spec, num_classes, sample_rate=sample_rate, window_length=window_length).to(device)
    n_params = parameter_count(model)

    disc: DomainDiscriminator | None = None
    proto_bank: ClassAwarePrototypeBank | None = None
    extra_params: list[nn.Parameter] = []
    if spec.adaptation in ("dann", "osaa_fair"):
        disc = DomainDiscriminator(spec.d_model).to(device)
        extra_params.extend(disc.parameters())
    elif spec.adaptation == "cdan":
        disc = DomainDiscriminator(spec.d_model * num_classes).to(device)
        extra_params.extend(disc.parameters())
    elif spec.adaptation in ("cap_only", "scoral_cap", "cap_align", "cap_jmmd", "cat_fair"):
        proto_bank = ClassAwarePrototypeBank(num_classes, spec.d_model, momentum=0.85).to(device)

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + extra_params,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        fused=(device.type == "cuda"),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.use_amp and device.type == "cuda")

    def build_labels_and_recids(rindices: list[int], redact: bool = False):
        ys = np.repeat([(-1 if redact else int(records[r][label_key])) for r in rindices], windows_per_record).astype(np.int64)
        rids = np.repeat(rindices, windows_per_record).astype(np.int64)
        return ys, rids

    y_tr_np, _ = build_labels_and_recids(src_tr_idx, redact=False)
    y_va_np, r_va_np = build_labels_and_recids(src_va_idx, redact=False)
    y_ad_np, _ = build_labels_and_recids(tgt_ad_idx, redact=(spec.adaptation != "oracle"))
    y_te_np, r_te_np = build_labels_and_recids(tgt_te_idx, redact=False)
    if spec.adaptation != "oracle":
        assert np.all(y_ad_np == -1), "Target adaptation labels MUST be redacted!"

    y_tr = torch.from_numpy(y_tr_np).to(device, non_blocking=True)
    y_va_gpu = torch.from_numpy(y_va_np).to(device, non_blocking=True)
    y_ad = torch.from_numpy(y_ad_np).to(device, non_blocking=True)

    # Fast GPU precomputed path for window_zscore + TSE/VibrMamba (Kim2025 needs raw 16384/8192 waveforms)
    use_fast_cache = (
        precomputed_cache is not None
        and spec.norm_mode == "window_zscore"
        and spec.arch != "kim2025"
    )
    pool_k = 4 if window_length == 16384 else 2

    if use_fast_cache:
        all_sp, all_en, all_xp = precomputed_cache
        def gather3(rindices: list[int]):
            ridx = torch.tensor(rindices, dtype=torch.long, device=all_xp.device)
            xp = all_xp[ridx].reshape(-1, 2, all_xp.shape[-1]).to(device, non_blocking=True)
            sp = all_sp[ridx].reshape(-1, 2, 256).to(device, non_blocking=True)
            en = all_en[ridx].reshape(-1, 2, 6, 192).to(device, non_blocking=True)
            return xp, sp, en
        x_tr, sp_tr, en_tr = gather3(src_tr_idx)
        x_va, sp_va, en_va = gather3(src_va_idx)
        x_ad, sp_ad, en_ad = gather3(tgt_ad_idx)
        x_te, sp_te, en_te = gather3(tgt_te_idx)
    else:
        # Compute source mean/std for global_zscore / demean_src_std
        src_arr = np.asarray(signals[src_tr_idx, :, : windows_per_record * window_length], dtype=np.float32)
        src_mean = torch.from_numpy(src_arr.mean(axis=(0, 2)).astype(np.float32)).to(device).view(1, 2, 1)
        src_std = torch.from_numpy(np.maximum(src_arr.std(axis=(0, 2)).astype(np.float32), 1e-5)).to(device).view(1, 2, 1)
        del src_arr

        bands = BANDS_51K if sample_rate > 30000.0 else BANDS_25K
        log_fb = LogFreqFilterbank(window_length, sample_rate, 6.0, sample_rate / 2.0, 256).to(device)
        hilb_env = MultiBandHilbertEnvelope(window_length, sample_rate, carrier_bands_hz=bands, n_env_bands=192).to(device)

        def load_and_prep(rindices: list[int]):
            arr = np.array(signals[rindices, :, : windows_per_record * window_length], dtype=np.float32, copy=True)
            m = len(rindices)
            xw = torch.from_numpy(
                arr.reshape(m, 2, windows_per_record, window_length).transpose(0, 2, 1, 3).reshape(-1, 2, window_length)
            ).to(device)
            xz = standardize_window(xw, mode=spec.norm_mode, src_mean=src_mean, src_std=src_std)
            if precomputed_cache is not None and spec.norm_mode == "window_zscore":
                all_sp, all_en, _ = precomputed_cache
                ridx = torch.tensor(rindices, dtype=torch.long, device=all_sp.device)
                sp = all_sp[ridx].reshape(-1, 2, 256).to(device, non_blocking=True)
                en = all_en[ridx].reshape(-1, 2, 6, 192).to(device, non_blocking=True)
            else:
                sp_l, en_l = [], []
                with torch.no_grad():
                    for b0 in range(0, xz.shape[0], 256):
                        xb = xz[b0 : b0 + 256]
                        bs_c, be_c = [], []
                        for ch in range(2):
                            xc = xb[:, ch]
                            mag = torch.abs(torch.fft.rfft(xc.float(), dim=-1))[..., 1:] / math.sqrt(window_length)
                            bd = log_fb(torch.log1p(mag * 10.0))
                            bd = (bd - bd.mean(dim=-1, keepdim=True)) / bd.std(dim=-1, keepdim=True).clamp(min=1e-5)
                            bs_c.append(bd)
                            be_c.append(hilb_env(xc))
                        sp_l.append(torch.stack(bs_c, dim=1))
                        en_l.append(torch.stack(be_c, dim=1))
                sp = torch.cat(sp_l, dim=0).half()
                en = torch.cat(en_l, dim=0).half()
            x_out = xz if spec.arch == "kim2025" else F.avg_pool1d(xz, pool_k, pool_k)
            return x_out.half(), sp, en

        x_tr, sp_tr, en_tr = load_and_prep(src_tr_idx)
        x_va, sp_va, en_va = load_and_prep(src_va_idx)
        x_ad, sp_ad, en_ad = load_and_prep(tgt_ad_idx)
        x_te, sp_te, en_te = load_and_prep(tgt_te_idx)
        del log_fb, hilb_env

    n_src = x_tr.shape[0]
    n_tgt = x_ad.shape[0]
    bs_eff = min(cfg.batch_size, n_src, n_tgt)
    steps_per_epoch = max(n_src // bs_eff, 1)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 1337)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t0 = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        if disc is not None:
            disc.train()

        if epoch <= cfg.warmup_epochs:
            p_ramp = 0.0
        else:
            prog = (epoch - cfg.warmup_epochs) / max(cfg.epochs - cfg.warmup_epochs, 1)
            p_ramp = float(2.0 / (1.0 + math.exp(-5.0 * prog)) - 1.0)
        m_ramp = min(1.0, epoch / max(cfg.warmup_epochs, 1))

        perm_s = torch.randperm(n_src, generator=gen, device=device)
        perm_t = torch.randperm(n_tgt, generator=gen, device=device)

        for step in range(steps_per_epoch):
            s_idx = perm_s[step * bs_eff : (step + 1) * bs_eff]
            t_start = (step * bs_eff) % max(n_tgt - bs_eff + 1, 1)
            t_idx = perm_t[t_start : t_start + bs_eff]
            xs, ys = x_tr[s_idx], y_tr[s_idx]
            sps, ens = sp_tr[s_idx], en_tr[s_idx]
            xt = x_ad[t_idx]
            spt, ent_t = sp_ad[t_idx], en_ad[t_idx]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=cfg.use_amp and device.type == "cuda"):
                if spec.adaptation == "oracle":
                    yt = y_ad[t_idx]
                    out_all = model(
                        torch.cat([xs, xt], dim=0),
                        return_details=False,
                        pre_spec=torch.cat([sps, spt], dim=0),
                        pre_env=torch.cat([ens, ent_t], dim=0),
                        already_standardized=True,
                    )
                    loss = F.cross_entropy(out_all, torch.cat([ys, yt], dim=0), label_smoothing=cfg.label_smoothing)
                elif spec.adaptation == "none":
                    logits_s = model(xs, return_details=False, pre_spec=sps, pre_env=ens, already_standardized=True)
                    loss = F.cross_entropy(logits_s, ys, label_smoothing=cfg.label_smoothing)
                else:
                    bs = xs.shape[0]
                    out_both = model(
                        torch.cat([xs, xt], dim=0),
                        return_details=True,
                        pre_spec=torch.cat([sps, spt], dim=0),
                        pre_env=torch.cat([ens, ent_t], dim=0),
                        already_standardized=True,
                    )
                    out_s = {k: v[:bs] for k, v in out_both.items() if v is not None}
                    out_t = {k: v[bs:] for k, v in out_both.items() if v is not None}
                    ce_s = F.cross_entropy(out_s["logits"], ys, label_smoothing=cfg.label_smoothing)
                    uda_loss = ce_s.new_tensor(0.0)

                    if spec.adaptation == "coral":
                        uda_loss = m_ramp * spec.w_uda * shrunk_coral_loss(out_s["features"], out_t["features"], shrinkage=0.0, mean_weight=0.0)
                    elif spec.adaptation == "scoral":
                        uda_loss = m_ramp * (
                            spec.w_scoral * shrunk_coral_loss(out_s["features"], out_t["features"], shrinkage=spec.shrinkage)
                            + spec.w_aux_scoral * shrunk_coral_loss(out_s["aux_features"], out_t["aux_features"], shrinkage=spec.shrinkage)
                        )
                    elif spec.adaptation == "dann":
                        assert disc is not None
                        d_s = disc(grad_reverse(out_s["features"], p_ramp))
                        d_t = disc(grad_reverse(out_t["features"], p_ramp))
                        uda_loss = spec.w_uda * 0.5 * (
                            F.binary_cross_entropy_with_logits(d_s, torch.zeros_like(d_s))
                            + F.binary_cross_entropy_with_logits(d_t, torch.ones_like(d_t))
                        )
                    elif spec.adaptation == "cdan":
                        assert disc is not None
                        d_s = disc(grad_reverse(cdan_input(out_s["features"], out_s["logits"]), p_ramp))
                        d_t = disc(grad_reverse(cdan_input(out_t["features"], out_t["logits"]), p_ramp))
                        uda_loss = spec.w_uda * 0.5 * (
                            F.binary_cross_entropy_with_logits(d_s, torch.zeros_like(d_s))
                            + F.binary_cross_entropy_with_logits(d_t, torch.ones_like(d_t))
                        )
                    elif spec.adaptation == "jmmd":
                        ps = F.softmax(out_s["logits"].float(), dim=-1)
                        pt = F.softmax(out_t["logits"].float(), dim=-1)
                        uda_loss = m_ramp * spec.w_uda * jmmd_loss(out_s["features"], ps, out_t["features"], pt)
                    elif spec.adaptation == "lmmd":
                        uda_loss = p_ramp * spec.w_uda * lmmd_loss(out_s["features"], ys, out_t["features"], out_t["logits"], num_classes)
                    elif spec.adaptation == "mcc":
                        uda_loss = p_ramp * 0.35 * minimum_class_confusion_loss(out_t["logits"])
                    elif spec.adaptation == "shot":
                        uda_loss = p_ramp * spec.w_uda * shot_im_and_pl_loss(out_t["z_norm"], out_t["logits"], num_classes)
                    elif spec.adaptation == "bnm":
                        uda_loss = p_ramp * spec.w_uda * bnm_loss(out_t["logits"])
                    elif spec.adaptation == "daln":
                        # Discriminator-free adversarial nuclear-norm Wasserstein discrepancy via GRL into classifier
                        if hasattr(model, "use_cosine_head") and model.use_cosine_head:
                            w_n = F.normalize(model.classifier_weight, dim=-1)
                            zs_r = grad_reverse(out_s["z_norm"], p_ramp)
                            zt_r = grad_reverse(out_t["z_norm"], p_ramp)
                            ls_r = model.cosine_scale * F.linear(zs_r, w_n)
                            lt_r = model.cosine_scale * F.linear(zt_r, w_n)
                        else:
                            ls_r = model.classifier(grad_reverse(out_s["features"], p_ramp))
                            lt_r = model.classifier(grad_reverse(out_t["features"], p_ramp))
                        uda_loss = spec.w_uda * daln_nwd_loss(ls_r, lt_r)
                    elif spec.adaptation == "cat_fair":
                        assert proto_bank is not None
                        l_proto = proto_bank.update_and_loss(out_s["z_norm"], ys, out_t["z_norm"], out_t["logits"])
                        pt = F.softmax(out_t["logits"].float(), dim=-1)
                        conf, pl = pt.max(dim=-1)
                        mask = conf > 0.85
                        l_pl = F.cross_entropy(out_t["logits"][mask], pl[mask]) if mask.any() else ce_s.new_tensor(0.0)
                        uda_loss = p_ramp * (0.5 * l_proto + 0.3 * l_pl)
                    elif spec.adaptation == "osaa_fair":
                        assert disc is not None
                        d_s = disc(grad_reverse(out_s["features"], p_ramp))
                        d_t = disc(grad_reverse(out_t["features"], p_ramp))
                        pt = F.softmax(out_t["logits"].float().detach(), dim=-1)
                        ent = -(pt * torch.log(pt.clamp(min=1e-6))).sum(dim=-1)
                        w_sel = torch.exp(-ent)
                        w_sel = w_sel / w_sel.mean().clamp(min=1e-6)
                        l_ds = F.binary_cross_entropy_with_logits(d_s, torch.zeros_like(d_s))
                        l_dt = (F.binary_cross_entropy_with_logits(d_t, torch.ones_like(d_t), reduction="none") * w_sel).mean()
                        uda_loss = 0.4 * 0.5 * (l_ds + l_dt) + p_ramp * 0.2 * minimum_class_confusion_loss(out_t["logits"])
                    elif spec.adaptation == "cap_only":
                        assert proto_bank is not None
                        uda_loss = p_ramp * spec.w_proto * proto_bank.update_and_loss(out_s["z_norm"], ys, out_t["z_norm"], out_t["logits"])
                    elif spec.adaptation == "scoral_cap":
                        assert proto_bank is not None
                        l_sc = shrunk_coral_loss(out_s["features"], out_t["features"], shrinkage=spec.shrinkage)
                        l_aux = shrunk_coral_loss(out_s["aux_features"], out_t["aux_features"], shrinkage=spec.shrinkage)
                        l_cap = proto_bank.update_and_loss(out_s["z_norm"], ys, out_t["z_norm"], out_t["logits"])
                        uda_loss = m_ramp * (spec.w_scoral * l_sc + spec.w_aux_scoral * l_aux) + p_ramp * spec.w_proto * l_cap
                    elif spec.adaptation == "cap_align":
                        assert proto_bank is not None
                        l_sc = shrunk_coral_loss(out_s["features"], out_t["features"], shrinkage=spec.shrinkage)
                        l_aux = shrunk_coral_loss(out_s["aux_features"], out_t["aux_features"], shrinkage=spec.shrinkage)
                        l_cap = proto_bank.update_and_loss(out_s["z_norm"], ys, out_t["z_norm"], out_t["logits"])
                        l_mcc = minimum_class_confusion_loss(out_t["logits"])
                        l_bal = marginal_balance_loss(out_t["logits"])
                        uda_loss = (
                            m_ramp * (spec.w_scoral * l_sc + spec.w_aux_scoral * l_aux)
                            + p_ramp * (spec.w_proto * l_cap + spec.w_mcc * l_mcc + spec.w_bal * l_bal)
                        )
                    elif spec.adaptation == "cap_jmmd":
                        # Joint kernel + optional Shrunk-CORAL + Certainty-Weighted EMA Prototypes + MCC/Bal
                        assert proto_bank is not None
                        ps = F.softmax(out_s["logits"].float(), dim=-1)
                        pt = F.softmax(out_t["logits"].float(), dim=-1)
                        l_m = spec.w_uda * jmmd_loss(out_s["features"], ps, out_t["features"], pt)
                        if spec.w_scoral > 0.0:
                            l_m = l_m + spec.w_scoral * shrunk_coral_loss(out_s["features"], out_t["features"], shrinkage=spec.shrinkage)
                        if spec.w_aux_scoral > 0.0:
                            l_m = l_m + spec.w_aux_scoral * shrunk_coral_loss(out_s["aux_features"], out_t["aux_features"], shrinkage=spec.shrinkage)
                        l_cap = proto_bank.update_and_loss(out_s["z_norm"], ys, out_t["z_norm"], out_t["logits"])
                        l_mcc = minimum_class_confusion_loss(out_t["logits"])
                        l_bal = marginal_balance_loss(out_t["logits"]) if spec.w_bal > 0.0 else ce_s.new_tensor(0.0)
                        uda_loss = m_ramp * l_m + p_ramp * (spec.w_proto * l_cap + spec.w_mcc * l_mcc + spec.w_bal * l_bal)
                    else:
                        raise ValueError(f"Unknown adaptation: {spec.adaptation}")
                    loss = ce_s + uda_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()

        if (epoch >= cfg.selection_start_epoch and (epoch % 2 == 0)) or epoch == cfg.epochs:
            model.eval()
            val_ce = 0.0
            with torch.no_grad():
                for b0 in range(0, x_va.shape[0], 256):
                    with torch.amp.autocast("cuda", enabled=cfg.use_amp and device.type == "cuda"):
                        lg = model(x_va[b0:b0+256], return_details=False, pre_spec=sp_va[b0:b0+256], pre_env=en_va[b0:b0+256], already_standardized=True)
                    val_ce += F.cross_entropy(lg.float(), y_va_gpu[b0:b0+256], reduction="sum").item()
            val_ce /= max(x_va.shape[0], 1)
            if val_ce < best_val_loss:
                best_val_loss = val_ce
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_seconds = time.perf_counter() - t0
    model.load_state_dict(best_state)
    if save_ckpt_path is not None:
        save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, save_ckpt_path)

    # Evaluate on held-out target test set
    model.eval()
    all_probs, all_feats, all_vbw = [], [], []
    with torch.no_grad():
        for b0 in range(0, x_te.shape[0], 256):
            with torch.amp.autocast("cuda", enabled=cfg.use_amp and device.type == "cuda"):
                out = model(x_te[b0:b0+256], return_details=collect_diagnostics, pre_spec=sp_te[b0:b0+256], pre_env=en_te[b0:b0+256], already_standardized=True)
            lg = out["logits"] if isinstance(out, dict) else out
            all_probs.append(F.softmax(lg.float(), dim=-1).cpu().numpy())
            if collect_diagnostics and isinstance(out, dict):
                all_feats.append(out["z_norm"].float().cpu().numpy())
                if out.get("vib_branch_weights") is not None:
                    all_vbw.append(out["vib_branch_weights"].float().cpu().numpy())

    probs = np.concatenate(all_probs, axis=0)
    win_metrics = compute_metrics(y_te_np, probs, num_classes)
    rec_metrics, per_rec = aggregate_recording_metrics(y_te_np, probs, r_te_np, num_classes)

    del x_tr, x_va, x_ad, x_te, sp_tr, sp_va, sp_ad, sp_te, en_tr, en_va, en_ad, en_te, model, disc, proto_bank
    return {
        "method": spec.name,
        "seed": seed,
        "n_params": n_params,
        "best_epoch": best_epoch,
        "train_seconds": train_seconds,
        "val_ce": best_val_loss,
        "test_win_metrics": win_metrics,
        "test_rec_metrics": rec_metrics,
        "per_record_probs": per_rec,
        "window_probs": probs,
        "window_labels": y_te_np,
        "window_rec_ids": r_te_np,
        "diagnostics": {
            "features": np.concatenate(all_feats, axis=0) if all_feats else None,
            "vib_branch_weights": np.concatenate(all_vbw, axis=0) if all_vbw else None,
        } if collect_diagnostics else None,
    }
