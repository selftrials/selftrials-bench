"""Atrial fibrillation from an ECG or a light signal: find the beats, and call AF where the gap from one beat to the
next jumps about by more than a tenth of the mean gap (normalised RMSSD over 0.1, a threshold set by hand).

    selftrials-bench try bench/examples/af-signal.py --task af-ppg
"""

import numpy as np

BANDS = {"ecg": (5.0, 15.0), "ppg": (0.5, 4.0)}  # Hz: a QRS complex's band, and a pulse's
MIN_GAP_S = 0.33     # two beats are never closer than this (180 beats a minute)
IRREGULAR = 0.10     # RMSSD of the beat gaps over their mean, above which the rhythm is called AF


def band_pass(x, hz, low, high):
    spectrum = np.fft.rfft(x - x.mean())
    freqs = np.fft.rfftfreq(len(x), 1 / hz)
    spectrum[(freqs < low) | (freqs > high)] = 0
    return np.fft.irfft(spectrum, len(x))


def beat_gaps(view, kind, a, b):
    """Seconds between beats from a to b: peaks of the band-passed signal (its size, for an ECG of either polarity)."""
    hz, chans, gap = view.even(kind)
    i, j = int(round(a * hz)), int(round(b * hz))
    x = np.asarray(next(iter(chans.values()))[i:j], float)
    if len(x) < 2 * hz or gap[i:j].any():
        return np.array([])
    y = band_pass(x, hz, *BANDS[kind])
    y = np.abs(y) if kind == "ecg" else y
    floor = 0.4 * np.percentile(y, 98) if kind == "ecg" else np.median(y)
    middle = y[1:-1]
    kept = []
    for k in np.flatnonzero((middle > y[:-2]) & (middle >= y[2:]) & (middle > floor)) + 1:
        if not kept or k - kept[-1] >= MIN_GAP_S * hz:
            kept.append(k)
    return np.diff(kept) / hz


def af(view, at):
    """1 for AF or 0 for not, for each entry of `at` (at.t[i] to at.end[i], seconds); NaN where too few beats."""
    kind = "ecg" if view.has("ecg") else "ppg"
    out = []
    for a, b in zip(at.t, at.end):
        g = beat_gaps(view, kind, a, b)
        g = g[(g > 0.25) & (g < 2.0)]
        out.append(float(np.sqrt(np.mean(np.diff(g) ** 2)) / g.mean() > IRREGULAR) if len(g) >= 8 else np.nan)
    return out
