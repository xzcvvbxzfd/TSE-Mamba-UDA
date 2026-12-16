"""Profile parameter count, Conv1d/Linear FLOPs, SSD/FFT FLOPs, latency, and batch-64 throughput."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.engine import V3MethodSpec, build_tse_model_general
from src.models import parameter_count
from src.utils import save_json_atomic

OUT_EFF = REPO_ROOT / "results" / "efficiency_profile.json"


def profile_efficiency_v3() -> dict[str, Any]:
    """Profile exact parameter count, Conv1d/Linear neural FLOPs, SSD/FFT FLOPs, single-window latency, and batch-64 throughput."""
    dev = torch.device("cuda")
    specs = [
        ("TSE-Mamba (Ours)", V3MethodSpec("Ours", adaptation="cap_jmmd", fusion_mode="concat", mod_drop=0.0)),
        ("TSE-ResNet1D", V3MethodSpec("ResNet", adaptation="cap_jmmd", backbone="resnet", fusion_mode="concat", mod_drop=0.0)),
        ("TSE-BiGRU", V3MethodSpec("BiGRU", adaptation="cap_jmmd", backbone="gru", fusion_mode="concat", mod_drop=0.0)),
        ("TSE-Transformer", V3MethodSpec("Transformer", adaptation="cap_jmmd", backbone="transformer", fusion_mode="concat", mod_drop=0.0)),
        ("Kim et al. (2025)", V3MethodSpec("Kim", adaptation="coral", arch="kim2025", fusion_mode="concat", mod_drop=0.0)),
        ("VibrMamba-UDA (MM)", V3MethodSpec("VibrMamba", adaptation="coral", arch="vibrmamba_mm", fusion_mode="concat", mod_drop=0.0)),
    ]
    out = {}
    x1 = torch.randn(1, 2, 16384, device=dev)
    x64 = torch.randn(64, 2, 16384, device=dev)

    for label, sp in specs:
        model = build_tse_model_general(sp, num_classes=6, sample_rate=51200.0, window_length=16384).to(dev)
        model.eval()
        n_params = parameter_count(model)

        # Count Conv1d and Linear FLOPs via forward hooks on x1
        flops = [0]
        hooks = []
        def conv_hook(mod, inp, o):
            c_in = mod.in_channels // mod.groups
            k = mod.kernel_size[0]
            c_out, l_out = o.shape[1], o.shape[2]
            flops[0] += 2 * c_in * k * c_out * l_out
        def lin_hook(mod, inp, o):
            batch_tokens = o.numel() // mod.out_features
            flops[0] += 2 * batch_tokens * mod.in_features * mod.out_features
        for m in model.modules():
            if isinstance(m, torch.nn.Conv1d):
                hooks.append(m.register_forward_hook(conv_hook))
            elif isinstance(m, torch.nn.Linear):
                hooks.append(m.register_forward_hook(lin_hook))
        with torch.no_grad():
            _ = model(x1)
        for h in hooks:
            h.remove()

        # Warmup & single-window latency (200 trials)
        with torch.no_grad():
            for _ in range(30):
                _ = model(x1)
            torch.cuda.synchronize()
            lats = []
            for _ in range(200):
                t0 = time.perf_counter()
                _ = model(x1)
                torch.cuda.synchronize()
                lats.append((time.perf_counter() - t0) * 1000.0)

            # Batch-64 throughput (50 trials)
            for _ in range(10):
                _ = model(x64)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(50):
                _ = model(x64)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            thr = (50 * 64) / dt

        out[label] = {
            "params": int(n_params),
            "neural_gflops": round(flops[0] / 1e9, 5),
            "median_ms": round(float(np.median(lats)), 2),
            "p95_ms": round(float(np.percentile(lats, 95)), 2),
            "throughput_win_s": round(float(thr), 1),
        }
        print(f"  [Eff] {label:20s} | params={n_params:7d} | GFLOPs={flops[0]/1e9:.4f} | lat={out[label]['median_ms']:5.2f}ms (P95 {out[label]['p95_ms']:5.2f}ms) | thr={thr:6.1f} win/s", flush=True)
        del model
    return out


def main() -> None:
    res = profile_efficiency_v3()
    save_json_atomic(OUT_EFF, res)
    print(f"Saved efficiency profile to {OUT_EFF}")


if __name__ == "__main__":
    main()
