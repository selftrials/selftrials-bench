"""Breathing rate from a light signal: each breath swells and shrinks the light the skin gives back, so the signal's
strongest slow rhythm, between 6 and 24 a minute, is taken as the breathing rate.

    selftrials-bench try bench/examples/breathing.py --task breathing-rate-activity
"""

import numpy as np

LOW_HZ, HIGH_HZ = 0.1, 0.4  # 6 to 24 breaths a minute, the band HeartPy reads breathing in
PAD = 8                     # the spectrum is read on a grid this many times finer than the window gives


def green(view):
    """The light sensor's green channel where it has one, else its first."""
    chans = view.signals["ppg"]["channels"]
    return next((c["name"] for c in chans if c.get("light") == "green"), chans[0]["name"])


def breathing(view, at):
    """Breaths a minute in each window of `at` (at.t[i] to at.end[i], seconds); NaN where the signal has a gap."""
    if not view.has("ppg"):
        raise ValueError("this device gives no light signal")
    hz, chans, gap = view.even("ppg")
    x = np.asarray(chans[green(view)], float)
    out = []
    for a, b in zip(at.t, at.end):
        i, j = int(round(a * hz)), int(round(b * hz))
        if j > len(x) or gap[i:j].any():
            out.append(np.nan)
            continue
        w = x[i:j] - x[i:j].mean()
        spectrum = np.abs(np.fft.rfft(w * np.hanning(len(w)), PAD * len(w)))
        freqs = np.fft.rfftfreq(PAD * len(w), 1 / hz)
        band = (freqs >= LOW_HZ) & (freqs <= HIGH_HZ)
        out.append(60 * freqs[band][np.argmax(spectrum[band])])
    return out
