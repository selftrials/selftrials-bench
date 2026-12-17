"""Adapter: a stress answer for each span of a protocol, higher for more stress, from the wrist's skin conductance or
pulse. The stress task scores only each answer's order within one person, so no method is put on a common scale.

From skin conductance (EDA), on its even grid at the band's 4 a second:
- SCR[neurokit]: NeuroKit2's eda_process at its defaults finds skin conductance responses; the answer is how many
  start a minute in the span.
- TONIC[neurokit]: the mean of the tonic level eda_process separates from the responses, in microsiemens.
- CVXEDA: Greco, Valenza, Lanata, Scilingo and Citi's cvxEDA (IEEE TBME 2015, the authors' package) on the whole
  recording standardised, as they recommend, at its defaults; the answer is the sparse sudomotor driver it finds,
  summed over the span, a minute.

From the pulse (PPG), its green channel where it says which, beats found once over the whole recording by NeuroKit2's
ppg_process at its defaults:
- HR[neurokit]: the mean of its PPG_Rate over the span, in beats a minute.
- RMSSD[neurokit]: NeuroKit2's hrv_time RMSSD of the beats in the span, negated, so less variability answers higher.
- BAEVSKY: Baevsky's stress index (Baevsky and Chernikova, Cardiometry 2017) on the same beats, written here from
  the formula: the share of intervals in the modal 50 ms bin, in percent, over twice the mode times the range, in
  seconds. It is the bench's own code.

A span its signal does not cover, or with under MIN_BEATS beats, has no answer; a recording without the signal at all
is listed as missed."""

import sys

import numpy as np

MIN_BEATS = 10
BIN_S = 0.05


def not_answered(why: str):
    """The runner's own NotAnswered, so the person is listed as missed with why and the run goes on."""
    raise getattr(sys.modules.get("__main__"), "NotAnswered", RuntimeError)(why)


def _signal(view, name: str):
    if not view.has(name):
        not_answered(f"the recording holds no {name} from this device")
    rate, chans, gap = view.even(name)
    info = view.signals[name]["channels"]
    pick = next((c["name"] for c in info if c.get("light") == "green"), info[0]["name"])
    return np.asarray(chans[pick], float), rate, gap


def _per_span(at, covered, of) -> list[float]:
    return [float(of(a, b)) if ok else float("nan") for a, b, ok in zip(np.asarray(at.t), np.asarray(at.end), covered)]


def _eda_process(view):
    import neurokit2 as nk

    eda, rate, _ = _signal(view, "eda")
    signals, info = nk.eda_process(eda, sampling_rate=rate)
    return signals, info, rate


def scr_rate(view, at) -> list[float]:
    _, info, rate = _eda_process(view)
    onsets = np.asarray(info["SCR_Onsets"], float)
    onsets = onsets[np.isfinite(onsets)] / rate
    return _per_span(at, view.covered("eda", at), lambda a, b: np.sum((onsets >= a) & (onsets < b)) * 60.0 / (b - a))


def tonic_level(view, at) -> list[float]:
    signals, _, rate = _eda_process(view)
    tonic = np.asarray(signals["EDA_Tonic"], float)
    return _per_span(at, view.covered("eda", at), lambda a, b: tonic[int(np.ceil(a * rate)):int(np.ceil(b * rate))].mean())


def cvxeda_driver(view, at) -> list[float]:
    import cvxeda

    eda, rate, _ = _signal(view, "eda")
    z = (eda - eda.mean()) / eda.std()
    _, p, *_ = cvxeda.cvxEDA(z, 1.0 / rate, options={"show_progress": False})
    p = np.asarray(p, float).ravel()
    return _per_span(at, view.covered("eda", at), lambda a, b: p[int(np.ceil(a * rate)):int(np.ceil(b * rate))].sum() * 60.0 / (b - a))


def _beats(view):
    import neurokit2 as nk

    ppg, rate, _ = _signal(view, "ppg")
    signals, info = nk.ppg_process(ppg, sampling_rate=rate)
    return np.asarray(signals["PPG_Rate"], float), np.asarray(info["PPG_Peaks"], int), rate


def mean_hr(view, at) -> list[float]:
    hr, _, rate = _beats(view)
    return _per_span(at, view.covered("ppg", at), lambda a, b: hr[int(np.ceil(a * rate)):int(np.ceil(b * rate))].mean())


def _inside(peaks: np.ndarray, rate: float, a: float, b: float) -> np.ndarray:
    return peaks[(peaks >= a * rate) & (peaks < b * rate)]


def negative_rmssd(view, at) -> list[float]:
    import neurokit2 as nk

    _, peaks, rate = _beats(view)

    def one(a, b):
        mine = _inside(peaks, rate, a, b)
        return -float(nk.hrv_time(mine, sampling_rate=rate)["HRV_RMSSD"].iloc[0]) if len(mine) >= MIN_BEATS else np.nan
    return _per_span(at, view.covered("ppg", at), one)


def baevsky(view, at) -> list[float]:
    _, peaks, rate = _beats(view)

    def one(a, b):
        rr = np.diff(_inside(peaks, rate, a, b)) / rate
        if len(rr) + 1 < MIN_BEATS or np.ptp(rr) == 0:
            return np.nan
        counts = np.bincount(np.floor(rr / BIN_S).astype(int))
        mode = (np.argmax(counts) + 0.5) * BIN_S
        return 100.0 * counts.max() / len(rr) / (2 * mode * np.ptp(rr))
    return _per_span(at, view.covered("ppg", at), one)
