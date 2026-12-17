"""Heart rate from wrist PPG: band-pass the light signal to the range a heart beats in, find its peaks, and turn the
average gap between peaks into beats a minute. The simplest open method; motion is not used, so it fails in movement.

    selftrials-bench try bench/examples/heart-rate.py --task heart-rate-activity
"""

import numpy as np

LOW_HZ, HIGH_HZ = 0.7, 3.5  # 42 to 210 beats a minute
MIN_GAP_S = 0.33            # two beats are never closer than this (180 beats a minute)


def band_pass(signal, hz):
    """Keep only the frequencies between LOW_HZ and HIGH_HZ, by zeroing the rest of the spectrum."""
    spectrum = np.fft.rfft(signal - signal.mean())
    freqs = np.fft.rfftfreq(len(signal), 1 / hz)
    spectrum[(freqs < LOW_HZ) | (freqs > HIGH_HZ)] = 0
    return np.fft.irfft(spectrum, len(signal))


def peaks(signal, hz):
    """Indices of local maxima above the signal's middle, at least MIN_GAP_S apart."""
    middle = signal[1:-1]
    up = np.flatnonzero((middle > signal[:-2]) & (middle >= signal[2:]) & (middle > np.median(signal))) + 1
    kept = []
    for i in up:
        if not kept or i - kept[-1] >= MIN_GAP_S * hz:
            kept.append(i)
    return np.array(kept)


def heart_rate(ppg, accel, starts, hz, accel_hz, width=8):
    """One heart rate per window starting at each of `starts` (seconds), `width` seconds long; NaN where no answer."""
    out = np.full(len(starts), np.nan)
    n = int(round(width * hz))
    for k, start in enumerate(starts):
        i = int(round(start * hz))
        window = np.asarray(ppg[i:i + n], dtype=float)
        if len(window) < n // 2 or not np.isfinite(window).all():
            continue
        found = peaks(band_pass(window, hz), hz)
        if len(found) >= 3:
            out[k] = 60 * hz / np.mean(np.diff(found))
    return out
