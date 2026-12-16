from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F


class LogFreqFilterbank(nn.Module):
    """Fixed triangular log-frequency filterbank over DC-excluded rFFT magnitudes."""

    def __init__(
        self,
        n_fft: int,
        sample_rate: float = 51200.0,
        f_min: float = 6.0,
        f_max: float = 25600.0,
        n_bands: int = 256,
    ) -> None:
        super().__init__()
        freqs = torch.fft.rfftfreq(n_fft, d=1.0 / sample_rate)[1:]
        edges = torch.logspace(math.log10(f_min), math.log10(f_max), n_bands + 2)
        fb = torch.zeros(n_bands, freqs.numel(), dtype=torch.float32)
        for i in range(n_bands):
            left, center, right = edges[i], edges[i + 1], edges[i + 2]
            up = (freqs - left) / torch.clamp(center - left, min=1e-6)
            down = (right - freqs) / torch.clamp(right - center, min=1e-6)
            tri = torch.clamp(torch.minimum(up, down), min=0.0)
            if tri.sum() < 1e-8:
                nearest = torch.argmin(torch.abs(freqs - center))
                tri[nearest] = 1.0
            else:
                tri = tri / tri.sum()
            fb[i] = tri
        self.register_buffer("fb", fb, persistent=False)
        self.register_buffer("band_centers_hz", edges[1:-1], persistent=False)

    def forward(self, mag_no_dc: torch.Tensor) -> torch.Tensor:
        return torch.matmul(mag_no_dc, self.fb.t())


class MultiBandHilbertEnvelope(nn.Module):
    """Fixed multi-band cosine-tapered analytic Hilbert envelope demodulator."""

    def __init__(
        self,
        window_length: int = 16384,
        sample_rate: float = 51200.0,
        carrier_bands_hz: tuple[tuple[float, float], ...] = (
            (500.0, 1500.0),
            (1500.0, 3000.0),
            (3000.0, 5000.0),
            (5000.0, 7000.0),
            (7000.0, 10000.0),
            (10000.0, 20000.0),
        ),
        env_f_min: float = 5.0,
        env_f_max: float = 1200.0,
        n_env_bands: int = 192,
    ) -> None:
        super().__init__()
        self.window_length = window_length
        self.n_carrier_bands = len(carrier_bands_hz)

        full_freqs = torch.fft.fftfreq(window_length, d=1.0 / sample_rate)
        pos_mask = full_freqs > 0.0
        masks = []
        for f_lo, f_hi in carrier_bands_hz:
            bw = f_hi - f_lo
            taper = 0.08 * bw
            lo_ramp = torch.clamp((full_freqs - (f_lo - taper)) / max(taper, 1e-6), 0.0, 1.0)
            hi_ramp = torch.clamp(((f_hi + taper) - full_freqs) / max(taper, 1e-6), 0.0, 1.0)
            band = torch.sin(0.5 * math.pi * lo_ramp) ** 2 * torch.sin(0.5 * math.pi * hi_ramp) ** 2
            analytic_band = 2.0 * band * pos_mask.float()
            masks.append(analytic_band)
        self.register_buffer("analytic_masks", torch.stack(masks, dim=0), persistent=False)
        self.env_fb = LogFreqFilterbank(
            n_fft=window_length,
            sample_rate=sample_rate,
            f_min=env_f_min,
            f_max=env_f_max,
            n_bands=n_env_bands,
        )

    def forward(self, x_zero_mean: torch.Tensor) -> torch.Tensor:
        x_f32 = x_zero_mean.float()
        X = torch.fft.fft(x_f32, dim=-1)
        analytic = torch.fft.ifft(X.unsqueeze(1) * self.analytic_masks.unsqueeze(0), dim=-1)
        env = torch.abs(analytic)
        env = env - env.mean(dim=-1, keepdim=True)
        env_mag = torch.abs(torch.fft.rfft(env, dim=-1))[..., 1:] / math.sqrt(self.window_length)
        log_env = torch.log1p(env_mag * 10.0)
        banded = self.env_fb(log_env)
        mean = banded.mean(dim=(-2, -1), keepdim=True)
        std = banded.std(dim=(-2, -1), keepdim=True).clamp(min=1e-5)
        return (banded - mean) / std


def standardize_window(
    signal: torch.Tensor,
    mode: Literal["window_zscore", "window_demean_src_std", "global_zscore"] = "window_zscore",
    src_mean: torch.Tensor | None = None,
    src_std: torch.Tensor | None = None,
    clip_val: float = 10.0,
) -> torch.Tensor:
    """Channel-wise signal normalization supporting per-window, demeaned source-std, and global modes."""
    x = signal.float()
    if mode == "window_zscore":
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True).clamp(min=1e-5)
        return torch.clamp((x - mean) / std, -clip_val, clip_val)
    if mode == "window_demean_src_std":
        assert src_std is not None
        mean = x.mean(dim=-1, keepdim=True)
        return torch.clamp((x - mean) / src_std.clamp(min=1e-5), -clip_val, clip_val)
    if mode == "global_zscore":
        assert src_mean is not None and src_std is not None
        return torch.clamp((x - src_mean) / src_std.clamp(min=1e-5), -clip_val, clip_val)
    raise ValueError(f"Unknown normalization mode: {mode}")


class Mamba2SSDBlock(nn.Module):
    """Structured state-space duality (Mamba-2 SSD, Dao and Gu, ICML 2024) block in FP32 matrix form."""

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        d_state: int = 16,
        d_conv: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_state = d_state

        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_model * 2)
        self.conv = nn.Conv1d(
            d_model, d_model, kernel_size=d_conv, padding=d_conv - 1, groups=d_model
        )
        self.bcdt_proj = nn.Linear(d_model, n_heads * (2 * d_state + 1))
        self.a_log = nn.Parameter(torch.log(torch.linspace(0.5, 4.0, n_heads)))
        self.skip = nn.Parameter(torch.ones(d_model))
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.register_buffer("_tril_mask", torch.tril(torch.ones(64, 64, dtype=torch.bool)), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        H, P, N = self.n_heads, self.d_head, self.d_state
        h = self.norm(x)
        u, z = self.in_proj(h).chunk(2, dim=-1)
        u = F.silu(self.conv(u.transpose(1, 2))[..., :L].transpose(1, 2))

        bcdt = self.bcdt_proj(u).view(B, L, H, 2 * N + 1)
        B_mat = bcdt[..., :N].permute(0, 2, 1, 3).float()
        C_mat = bcdt[..., N : 2 * N].permute(0, 2, 1, 3).float()
        dt = F.softplus(bcdt[..., -1].permute(0, 2, 1).float()) * 0.1

        a_neg = -torch.exp(self.a_log.float()).clamp(max=16.0)
        log_a = dt * a_neg.view(1, H, 1)
        cs = torch.cumsum(log_a, dim=-1)
        diff = cs.unsqueeze(-1) - cs.unsqueeze(-2)
        tril = (
            self._tril_mask[:L, :L]
            if L <= self._tril_mask.shape[0]
            else torch.tril(torch.ones(L, L, device=x.device, dtype=torch.bool))
        )
        L_mat = torch.exp(diff.clamp(min=-40.0).masked_fill(~tril, -1e9))

        M = L_mat * torch.matmul(C_mat, B_mat.transpose(-1, -2))
        u_h = u.float().view(B, L, H, P).permute(0, 2, 1, 3) * dt.unsqueeze(-1)
        y = torch.matmul(M, u_h).permute(0, 2, 1, 3).reshape(B, L, D)
        y = (y + u.float() * self.skip.float()).to(x.dtype) * F.silu(z)
        return x + self.drop(self.out_proj(y))


class Conv1dResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, stride: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.gn1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False)
        self.gn2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.drop = nn.Dropout(dropout)
        self.shortcut = (
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.GroupNorm(min(8, out_ch), out_ch),
            )
            if (in_ch != out_ch or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.drop(h)
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.shortcut(x))


class TemporalEncoder(nn.Module):
    """Pre-pooled 1D convolutional stem followed by a sequence backbone (Mamba-2, ResNet, BiGRU, or Transformer)."""

    def __init__(
        self,
        d_model: int = 64,
        backbone: Literal["mamba", "resnet", "gru", "transformer"] = "mamba",
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.backbone_type = backbone
        self.pre_pool = nn.AvgPool1d(kernel_size=4, stride=4)
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=16, stride=8, padding=8, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv1d(32, d_model, kernel_size=16, stride=8, padding=8, bias=False),
            nn.GroupNorm(8, d_model),
            nn.SiLU(),
        )
        if backbone == "mamba":
            self.seq = Mamba2SSDBlock(d_model, n_heads=4, d_state=16, d_conv=4, dropout=dropout)
        elif backbone == "resnet":
            self.seq = Conv1dResBlock(d_model, d_model, kernel_size=7, stride=1, dropout=dropout)
        elif backbone == "gru":
            self.gru = nn.GRU(
                d_model, d_model // 2, num_layers=1, batch_first=True, bidirectional=True
            )
            self.seq_norm = nn.LayerNorm(d_model)
        elif backbone == "transformer":
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=4,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.seq = nn.TransformerEncoder(layer, num_layers=1)
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        self.attn_pool = nn.Linear(d_model, 1)
        self.out_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )

    def forward(self, x_1d: torch.Tensor) -> torch.Tensor:
        h = x_1d.unsqueeze(1)
        if h.shape[-1] == 16384:
            h = self.pre_pool(h)
        h = self.stem(h)
        if self.backbone_type == "resnet":
            h = self.seq(h)
            seq = h.transpose(1, 2)
        elif self.backbone_type == "gru":
            seq_in = h.transpose(1, 2)
            seq, _ = self.gru(seq_in)
            seq = self.seq_norm(seq + seq_in)
        else:
            seq = self.seq(h.transpose(1, 2))
        w = torch.softmax(self.attn_pool(seq), dim=1)
        pooled_attn = (seq * w).sum(dim=1)
        pooled_max = seq.max(dim=1).values
        return self.out_proj(torch.cat([pooled_attn, pooled_max], dim=-1))


class SpectralConvEncoder(nn.Module):
    """1D residual convolutional encoder over log-frequency or modulation-frequency bands."""

    def __init__(self, in_channels: int, d_model: int = 64, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, stride=4, padding=3, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            Conv1dResBlock(32, d_model, kernel_size=5, stride=2, dropout=dropout),
            nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, d_model),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        avg_p = h.mean(dim=-1)
        max_p = h.max(dim=-1).values
        return self.head(torch.cat([avg_p, max_p], dim=-1))


class SingleModalityTSEEncoder(nn.Module):
    """Parallel temporal (T), log-spectral (S), and six-band Hilbert envelope (E) encoder for one channel."""

    def __init__(
        self,
        d_model: int = 64,
        window_length: int = 16384,
        sample_rate: float = 51200.0,
        backbone: Literal["mamba", "resnet", "gru", "transformer"] = "mamba",
        use_temporal: bool = True,
        use_spectral: bool = True,
        use_envelope: bool = True,
        dropout: float = 0.15,
        branch_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.window_length = window_length
        self.use_temporal = use_temporal
        self.use_spectral = use_spectral
        self.use_envelope = use_envelope
        self.branch_drop = branch_drop
        self.active_branches = [
            b for b, on in [("T", use_temporal), ("S", use_spectral), ("E", use_envelope)] if on
        ]
        if not self.active_branches:
            raise ValueError("At least one branch (T, S, or E) must be active.")

        if use_temporal:
            self.temporal = TemporalEncoder(d_model=d_model, backbone=backbone, dropout=dropout)
        if use_spectral:
            self.log_fb = LogFreqFilterbank(
                n_fft=window_length, sample_rate=sample_rate, f_min=6.0, f_max=sample_rate / 2.0, n_bands=256
            )
            self.spectral = SpectralConvEncoder(in_channels=1, d_model=d_model, dropout=dropout)
        if use_envelope:
            self.hilbert_env = MultiBandHilbertEnvelope(
                window_length=window_length,
                sample_rate=sample_rate,
                n_env_bands=192,
            )
            self.envelope = SpectralConvEncoder(
                in_channels=self.hilbert_env.n_carrier_bands, d_model=d_model, dropout=dropout
            )

        n_b = len(self.active_branches)
        if n_b > 1:
            self.branch_gate = nn.Sequential(
                nn.Linear(d_model * n_b, d_model),
                nn.SiLU(),
                nn.Linear(d_model, n_b),
            )
            self.branch_proj = nn.Sequential(
                nn.Linear(d_model * n_b, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
            )

    def forward(
        self,
        x_1d: torch.Tensor,
        pre_spec: torch.Tensor | None = None,
        pre_env: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        feats = []
        out_dict: dict[str, torch.Tensor] = {}
        if self.use_temporal:
            h_t = self.temporal(x_1d)
            feats.append(h_t)
            out_dict["h_t"] = h_t
        if self.use_spectral:
            if pre_spec is not None:
                banded = pre_spec
            else:
                mag = torch.abs(torch.fft.rfft(x_1d.float(), dim=-1))[..., 1:] / math.sqrt(self.window_length)
                log_spec = torch.log1p(mag * 10.0)
                banded = self.log_fb(log_spec)
                banded = (banded - banded.mean(dim=-1, keepdim=True)) / banded.std(dim=-1, keepdim=True).clamp(min=1e-5)
            h_s = self.spectral(banded.unsqueeze(1))
            feats.append(h_s)
            out_dict["h_s"] = h_s
        if self.use_envelope:
            env_spec = pre_env if pre_env is not None else self.hilbert_env(x_1d)
            h_e = self.envelope(env_spec)
            feats.append(h_e)
            out_dict["h_e"] = h_e

        if len(feats) == 1:
            out_dict["h"] = feats[0]
            out_dict["branch_weights"] = torch.ones(x_1d.shape[0], 1, device=x_1d.device)
        else:
            n_b = len(feats)
            if self.training and self.branch_drop > 0.0:
                keep = (torch.rand(x_1d.shape[0], n_b, device=x_1d.device) > self.branch_drop).to(feats[0].dtype)
                all_zero = keep.sum(dim=1, keepdim=True) < 0.5
                keep = torch.where(all_zero, torch.ones_like(keep), keep)
                scale = n_b / keep.sum(dim=1, keepdim=True).clamp(min=1.0)
                feats_eff = [f * (keep[:, i : i + 1] * scale) for i, f in enumerate(feats)]
            else:
                feats_eff = feats
            cat = torch.cat(feats_eff, dim=-1)
            bw = torch.softmax(self.branch_gate(cat), dim=-1)
            stacked = torch.stack(feats_eff, dim=1)
            weighted = (stacked * bw.unsqueeze(-1)).sum(dim=1)
            out_dict["h"] = weighted + 0.5 * self.branch_proj(cat)
            out_dict["branch_weights"] = bw
        return out_dict


class TSEMambaClassifier(nn.Module):
    """Temporal-Spectral-Envelope Mamba (TSE-Mamba) multimodal classifier."""

    def __init__(
        self,
        num_classes: int = 6,
        d_model: int = 64,
        window_length: int = 16384,
        sample_rate: float = 51200.0,
        backbone: Literal["mamba", "resnet", "gru", "transformer"] = "mamba",
        input_mode: Literal["multimodal", "vibration", "current"] = "multimodal",
        fusion_mode: Literal["reliability_gate", "concat"] = "concat",
        use_temporal: bool = True,
        use_spectral: bool = True,
        use_envelope: bool = True,
        use_cosine_head: bool = True,
        cosine_scale: float = 12.0,
        norm_mode: Literal["window_zscore", "window_demean_src_std", "global_zscore"] = "window_zscore",
        dropout: float = 0.15,
        branch_drop: float = 0.0,
        mod_drop: float = 0.0,
        aux_mode: Literal["se", "mod"] = "se",
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.d_model = d_model
        self.input_mode = input_mode
        self.fusion_mode = fusion_mode
        self.use_cosine_head = use_cosine_head
        self.cosine_scale = cosine_scale
        self.norm_mode = norm_mode
        self.mod_drop = mod_drop
        self.aux_mode = aux_mode

        if input_mode in ("multimodal", "vibration"):
            self.vib_encoder = SingleModalityTSEEncoder(
                d_model=d_model,
                window_length=window_length,
                sample_rate=sample_rate,
                backbone=backbone,
                use_temporal=use_temporal,
                use_spectral=use_spectral,
                use_envelope=use_envelope,
                dropout=dropout,
                branch_drop=branch_drop,
            )
        if input_mode in ("multimodal", "current"):
            self.cur_encoder = SingleModalityTSEEncoder(
                d_model=d_model,
                window_length=window_length,
                sample_rate=sample_rate,
                backbone=backbone,
                use_temporal=use_temporal,
                use_spectral=use_spectral,
                use_envelope=use_envelope,
                dropout=dropout,
                branch_drop=branch_drop,
            )

        if input_mode == "multimodal":
            if fusion_mode == "reliability_gate":
                self.mod_gate = nn.Sequential(
                    nn.Linear(d_model * 3, d_model),
                    nn.LayerNorm(d_model),
                    nn.SiLU(),
                    nn.Linear(d_model, 2),
                )
                self.cross_interact = nn.Sequential(
                    nn.Linear(d_model, d_model),
                    nn.LayerNorm(d_model),
                    nn.SiLU(),
                )
                self.interact_alpha = nn.Parameter(torch.tensor(0.25))
            else:
                self.concat_fuse = nn.Sequential(
                    nn.Linear(d_model * 2, d_model),
                    nn.LayerNorm(d_model),
                    nn.SiLU(),
                )

        self.embed_norm = nn.LayerNorm(d_model)
        self.embed_drop = nn.Dropout(dropout)
        if use_cosine_head:
            self.classifier_weight = nn.Parameter(torch.empty(num_classes, d_model))
            nn.init.xavier_uniform_(self.classifier_weight)
        else:
            self.classifier = nn.Linear(d_model, num_classes)

    def forward(
        self,
        signal: torch.Tensor,
        src_mean: torch.Tensor | None = None,
        src_std: torch.Tensor | None = None,
        return_details: bool = False,
        pre_spec: torch.Tensor | None = None,
        pre_env: torch.Tensor | None = None,
        already_standardized: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        x = (
            signal
            if already_standardized
            else standardize_window(signal, mode=self.norm_mode, src_mean=src_mean, src_std=src_std)
        )

        aux_list = []
        vib_bw = None
        cur_bw = None
        mod_weights = None

        if self.input_mode == "vibration":
            v_out = self.vib_encoder(
                x[:, 0],
                pre_spec=pre_spec[:, 0] if pre_spec is not None else None,
                pre_env=pre_env[:, 0] if pre_env is not None else None,
            )
            fused = v_out["h"]
            vib_bw = v_out["branch_weights"]
            for k in ("h_s", "h_e"):
                if k in v_out:
                    aux_list.append(v_out[k])
        elif self.input_mode == "current":
            c_out = self.cur_encoder(
                x[:, 1],
                pre_spec=pre_spec[:, 1] if pre_spec is not None else None,
                pre_env=pre_env[:, 1] if pre_env is not None else None,
            )
            fused = c_out["h"]
            cur_bw = c_out["branch_weights"]
            for k in ("h_s", "h_e"):
                if k in c_out:
                    aux_list.append(c_out[k])
        else:
            v_out = self.vib_encoder(
                x[:, 0],
                pre_spec=pre_spec[:, 0] if pre_spec is not None else None,
                pre_env=pre_env[:, 0] if pre_env is not None else None,
            )
            c_out = self.cur_encoder(
                x[:, 1],
                pre_spec=pre_spec[:, 1] if pre_spec is not None else None,
                pre_env=pre_env[:, 1] if pre_env is not None else None,
            )
            hv, hc = v_out["h"], c_out["h"]
            vib_bw, cur_bw = v_out["branch_weights"], c_out["branch_weights"]
            if self.aux_mode == "mod":
                aux_list.extend([hv, hc])
            else:
                for d in (v_out, c_out):
                    for k in ("h_s", "h_e"):
                        if k in d:
                            aux_list.append(d[k])
            if self.training and self.mod_drop > 0.0:
                u = torch.rand(hv.shape[0], 1, device=hv.device)
                drop_v = (u < self.mod_drop).to(hv.dtype)
                drop_c = ((u >= self.mod_drop) & (u < 2.0 * self.mod_drop)).to(hc.dtype)
                hv_eff = hv * (1.0 - drop_v)
                hc_eff = hc * (1.0 - drop_c)
            else:
                hv_eff, hc_eff = hv, hc
            if self.fusion_mode == "reliability_gate":
                gate_in = torch.cat([hv_eff, hc_eff, torch.abs(hv_eff - hc_eff)], dim=-1)
                mod_weights = torch.softmax(self.mod_gate(gate_in), dim=-1)
                fused = (
                    mod_weights[:, 0:1] * hv_eff
                    + mod_weights[:, 1:2] * hc_eff
                    + self.interact_alpha * self.cross_interact(hv_eff * hc_eff)
                )
            else:
                fused = self.concat_fuse(torch.cat([hv_eff, hc_eff], dim=-1))

        feat = self.embed_norm(fused)
        feat_drop = self.embed_drop(feat)
        z_norm = F.normalize(feat, dim=-1)
        z_drop_norm = F.normalize(feat_drop, dim=-1)

        if self.use_cosine_head:
            w_norm = F.normalize(self.classifier_weight, dim=-1)
            logits = self.cosine_scale * F.linear(z_drop_norm, w_norm)
        else:
            logits = self.classifier(feat_drop)

        if not return_details:
            return logits

        aux_feat = torch.cat(aux_list, dim=-1) if aux_list else feat
        return {
            "logits": logits,
            "features": feat,
            "z_norm": z_norm,
            "aux_features": aux_feat,
            "mod_weights": mod_weights,
            "vib_branch_weights": vib_bw,
            "cur_branch_weights": cur_bw,
        }


class GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return GradientReversalFn.apply(x, lambd)


class DomainDiscriminator(nn.Module):
    """Domain discriminator for DANN and CDAN baselines."""

    def __init__(self, in_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class KimMultimodalTransformer(nn.Module):
    """Multimodal temporal-spectral cross-attention Transformer comparator (Kim et al., AEI 2025)."""

    def __init__(
        self,
        num_classes: int = 6,
        d_model: int = 64,
        window_length: int = 16384,
        sample_rate: float = 51200.0,
        norm_mode: Literal["window_zscore", "window_demean_src_std", "global_zscore"] = "window_zscore",
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.window_length = window_length
        self.norm_mode = norm_mode
        self.log_fb = LogFreqFilterbank(window_length, sample_rate, 6.0, sample_rate / 2.0, 256)

        def make_t_stem():
            return nn.Sequential(
                nn.Conv1d(1, 32, 15, stride=8, padding=7, bias=False),
                nn.GroupNorm(8, 32),
                nn.GELU(),
                nn.Conv1d(32, d_model, 9, stride=8, padding=4, bias=False),
                nn.GroupNorm(8, d_model),
                nn.GELU(),
                nn.Conv1d(d_model, d_model, 5, stride=4, padding=2, bias=False),
                nn.GroupNorm(8, d_model),
                nn.GELU(),
            )

        def make_s_stem():
            return nn.Sequential(
                nn.Conv1d(1, 32, 7, stride=4, padding=3, bias=False),
                nn.GroupNorm(8, 32),
                nn.GELU(),
                nn.Conv1d(32, d_model, 5, stride=2, padding=2, bias=False),
                nn.GroupNorm(8, d_model),
                nn.GELU(),
            )

        self.vt_stem = make_t_stem()
        self.ct_stem = make_t_stem()
        self.vs_stem = make_s_stem()
        self.cs_stem = make_s_stem()

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.vib_tr = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.cur_tr = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def _encode_mod(self, x_1d: torch.Tensor, t_stem, s_stem, tr, pre_spec: torch.Tensor | None = None) -> torch.Tensor:
        t_tok = t_stem(x_1d.unsqueeze(1)).transpose(1, 2)
        if pre_spec is not None:
            spec = pre_spec
        else:
            mag = torch.abs(torch.fft.rfft(x_1d.float(), dim=-1))[..., 1:] / math.sqrt(self.window_length)
            spec = self.log_fb(torch.log1p(mag * 10.0))
            spec = (spec - spec.mean(dim=-1, keepdim=True)) / spec.std(dim=-1, keepdim=True).clamp(min=1e-5)
        s_tok = s_stem(spec.unsqueeze(1)).transpose(1, 2)
        return tr(torch.cat([t_tok, s_tok], dim=1))

    def forward(
        self,
        signal: torch.Tensor,
        src_mean: torch.Tensor | None = None,
        src_std: torch.Tensor | None = None,
        return_details: bool = False,
        pre_spec: torch.Tensor | None = None,
        pre_env: torch.Tensor | None = None,
        already_standardized: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        x = (
            signal
            if already_standardized
            else standardize_window(signal, mode=self.norm_mode, src_mean=src_mean, src_std=src_std)
        )
        hv = self._encode_mod(
            x[:, 0],
            self.vt_stem,
            self.vs_stem,
            self.vib_tr,
            pre_spec=pre_spec[:, 0] if pre_spec is not None else None,
        )
        hc = self._encode_mod(
            x[:, 1],
            self.ct_stem,
            self.cs_stem,
            self.cur_tr,
            pre_spec=pre_spec[:, 1] if pre_spec is not None else None,
        )
        v_ca, _ = self.cross_attn(hv, hc, hc)
        c_ca, _ = self.cross_attn(hc, hv, hv)
        feat = self.norm(0.5 * (hv + v_ca).mean(dim=1) + 0.5 * (hc + c_ca).mean(dim=1))
        logits = self.head(feat)
        if not return_details:
            return logits
        return {"logits": logits, "features": feat, "z_norm": F.normalize(feat, dim=-1), "aux_features": feat}


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
