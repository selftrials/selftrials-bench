"""Training load over a session as Banister's TRIMP, from the light signal's heart rate: each minute's rate is the
strongest rhythm between 42 and 210 a minute, then the bench's own anchors (resting 60, maximum 208 less 0.7 times
age) weight each minute by how hard it was. Motion is not used, so a running step can pass for a heartbeat.

    selftrials-bench try bench/examples/training-load.py --task training-load-activity
"""

import numpy as np

LOW_HZ, HIGH_HZ = 0.7, 3.5        # 42 to 210 beats a minute
REST_BPM, AGE_IF_UNKNOWN = 60.0, 30.0
MEN, WOMEN = (0.64, 1.92), (0.86, 1.67)  # Banister's c and b


def minute_rates(x, gap, hz, a, minutes):
    """Beats a minute in each whole minute from a: the spectrum's peak in the heart's band; NaN over a gap."""
    out = np.full(minutes, np.nan)
    for k in range(minutes):
        i, j = int(round((a + 60 * k) * hz)), int(round((a + 60 * k + 60) * hz))
        if j <= len(x) and not gap[i:j].any():
            w = x[i:j] - x[i:j].mean()
            spectrum, freqs = np.abs(np.fft.rfft(w * np.hanning(len(w)))), np.fft.rfftfreq(len(w), 1 / hz)
            band = (freqs >= LOW_HZ) & (freqs <= HIGH_HZ)
            out[k] = 60 * freqs[band][np.argmax(spectrum[band])]
    return out


def training_load(view, at):
    """TRIMP over each span of `at` (at.t[i] to at.end[i], seconds); NaN where under half its minutes have a rate.
    view.person holds the person's sex and age_band ("40-44"), either of which may be missing."""
    hz, chans, gap = view.even("ppg")
    light = view.signals["ppg"]["channels"]
    x = np.asarray(chans[next((c["name"] for c in light if c.get("light") == "green"), light[0]["name"])], float)
    lo, _, hi = str(view.person.get("age_band") or "").partition("-")
    age = (float(lo) + float(hi)) / 2 if lo.isdigit() and hi.isdigit() else AGE_IF_UNKNOWN
    c, b = WOMEN if view.person.get("sex") == "female" else MEN
    out = []
    for start, end in zip(at.t, at.end):
        rates = minute_rates(x, gap, hz, start, int((end - start) // 60))
        ok = np.isfinite(rates)
        if not len(rates) or ok.sum() < len(rates) / 2:
            out.append(np.nan)
            continue
        rates = rates[np.maximum.accumulate(np.where(ok, np.arange(len(rates)), np.argmax(ok)))]
        effort = np.clip((rates - REST_BPM) / (208 - 0.7 * age - REST_BPM), 0, 1)
        out.append(float(np.sum(effort * c * np.exp(b * effort))))
    return out
