from __future__ import annotations

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import kurtosis

FS = 51200.0
WIN_LEN = 16384
BANDS_51K = [
    (500.0, 1500.0),
    (1500.0, 3000.0),
    (3000.0, 5000.0),
    (5000.0, 7000.0),
    (7000.0, 10000.0),
    (10000.0, 20000.0),
]


def std_window(x: np.ndarray) -> np.ndarray:
    m = float(np.mean(x))
    s = float(np.std(x)) + 1e-8
    return np.clip((x - m) / s, -10.0, 10.0)


def window_features(x: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Compute standardized kurtosis, crest factor, log-rFFT spectrum, 6-band power distribution, and histogram."""
    xz = std_window(x)
    kurt = float(kurtosis(xz, fisher=False))
    crest = float(np.max(np.abs(xz)) / (np.sqrt(np.mean(xz * xz)) + 1e-8))

    mag = np.abs(np.fft.rfft(xz))[1:] / np.sqrt(len(xz))
    freqs = np.fft.rfftfreq(len(xz), d=1.0 / FS)[1:]
    log_spec = np.log1p(10.0 * mag)

    pwr = mag * mag
    band_e = np.array(
        [float(np.sum(pwr[(freqs >= f0) & (freqs < f1)])) for f0, f1 in BANDS_51K],
        dtype=np.float64,
    )
    band_e = band_e / (np.sum(band_e) + 1e-12)

    hist, _ = np.histogram(xz, bins=120, range=(-6.0, 6.0), density=False)
    hist = hist.astype(np.float64) + 1e-6
    hist = hist / np.sum(hist)
    return kurt, crest, log_spec, band_e, hist


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def jsd_base2(p: np.ndarray, q: np.ndarray) -> float:
    d = float(jensenshannon(p, q, base=np.e))
    return float(d * d)


def summarize_domain_class(signals, indices, ch: int, n_win_per_rec: int = 10) -> dict:
    kurts, crests = [], []
    specs, bands, hists = [], [], []
    for ridx in indices:
        sig = np.asarray(signals[ridx, ch], dtype=np.float64)
        max_w = len(sig) // WIN_LEN
        step = max(1, max_w // n_win_per_rec)
        for w in range(0, min(max_w, step * n_win_per_rec), step):
            seg = sig[w * WIN_LEN : (w + 1) * WIN_LEN]
            k, c, sp, be, hi = window_features(seg)
            kurts.append(k)
            crests.append(c)
            specs.append(sp)
            bands.append(be)
            hists.append(hi)
    mean_spec = np.mean(specs, axis=0)
    mean_band = np.mean(bands, axis=0)
    mean_band = mean_band / (np.sum(mean_band) + 1e-12)
    mean_hist = np.mean(hists, axis=0)
    mean_hist = mean_hist / (np.sum(mean_hist) + 1e-12)
    spec_prob = mean_spec / (np.sum(mean_spec) + 1e-12)
    return {
        "n_windows": len(kurts),
        "kurtosis_mean": float(np.mean(kurts)),
        "kurtosis_sd": float(np.std(kurts)),
        "crest_mean": float(np.mean(crests)),
        "crest_sd": float(np.std(crests)),
        "mean_spec": mean_spec,
        "mean_band": mean_band,
        "mean_hist": mean_hist,
        "spec_prob": spec_prob,
    }
