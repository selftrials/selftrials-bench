"""Adapter: breathing rate from a light signal with HeartPy (van Gent et al. 2019, MIT).

heartpy_breathing is breathing's view form, fn(view, at). Each window of the view's PPG on its even grid goes to
hp.process(window, rate) with every setting at its default, which finds the pulse peaks, rejects implausible ones and
works out the breathing rate from how the beat intervals rise and fall with each breath (calc_breathing: the
intervals resampled to 1000 a second, band-passed to 0.1 to 0.4 Hz, and the Welch spectrum's peak). HeartPy gives
Hz; the answer is breaths a minute. A window HeartPy rejects, or holding a gap, is left unanswered."""

import numpy as np


def ppg_name(view) -> str:
    if not view.has("ppg"):
        raise ValueError("this device gives no light signal")
    return "ppg"


def heartpy_breathing(view, at) -> list[float]:
    import heartpy as hp

    name = ppg_name(view)
    rate, chans, gap = view.even(name)
    x = next(iter(chans.values()))
    out = []
    for a, b in zip(np.asarray(at.t), np.asarray(at.end)):
        i, j = int(round(a * rate)), int(round(b * rate))
        if j > len(x) or gap[i:j].any():
            out.append(float("nan"))
            continue
        try:
            _, m = hp.process(x[i:j].astype(float), rate)
            got = float(m["breathingrate"]) * 60
        except Exception:
            got = float("nan")
        out.append(got if np.isfinite(got) and got > 0 else float("nan"))
    print(f"{sum(np.isnan(out))} of {len(out)} windows unanswered")
    return out


BIOBSS = "/bench/src"
TUTORIAL_SD = 0.0126  # the spread of BIOBSS's own 64-a-second sample, which its tutorial's peakdet delta of 0.01 is set for


def biobss_smartfusion(view, at) -> list[float]:
    """BIOBSS's respiratory tutorial on each window alone (examples/respiratory_analysis.ipynb): the pulse's peaks and
    troughs by peakdet, the breathing signals in its amplitude, its rate and its baseline resampled to 10 a second and
    cleaned by NeuroKit2, a rate from each (xcorr, xcorr, peakdet), then Karlen's smart fusion of the three. Each window
    is scaled to the tutorial sample's spread so the tutorial's delta means the same; a window it can't fuse is NaN."""
    import sys

    sys.path.insert(0, BIOBSS)
    from biobss import ppgtools, resptools

    rate, chans, gap = view.even(ppg_name(view))
    x = next(iter(chans.values()))
    out, why = [], {}
    for a, b in zip(np.asarray(at.t), np.asarray(at.end)):
        i, j = int(round(a * rate)), int(round(b * rate))
        if j > len(x) or gap[i:j].any() or not np.std(x[i:j]) > 0:
            out.append(float("nan"))
            continue
        sig = (x[i:j] - np.mean(x[i:j])) / np.std(x[i:j]) * TUTORIAL_SD
        try:
            got = float(biobss_window(ppgtools, resptools, sig, rate))
        except Exception as e:
            key = str(e) if str(e) == "smart fusion rejected the window" else type(e).__name__
            why[key] = why.get(key, 0) + 1
            got = float("nan")
        out.append(got if np.isfinite(got) and got > 0 else float("nan"))
    print(f"{sum(np.isnan(out))} of {len(out)} windows unanswered; errors: {why or 'none'}")
    return out


def biobss_window(ppgtools, resptools, sig, rate) -> float:
    info = ppgtools.ppg_detectpeaks(sig=sig, sampling_rate=rate, method="peakdet", delta=0.01, correct_peaks=True)
    resp = resptools.extract_resp_sig(sig=sig, peaks_locs=info["Peak_locs"], troughs_locs=info["Trough_locs"],
                                      sampling_rate=rate, mod_type=["AM", "FM", "BW"], resampling_rate=10)
    f = resptools.filter_resp_sig(resampling_rate=10, am_sig=resp["am_y"], am_x=resp["am_x"], fm_sig=resp["fm_y"],
                                  fm_x=resp["fm_x"], bw_sig=resp["bw_y"], bw_x=resp["bw_x"])
    rr = [resptools.estimate_rr(f["am_sig"], 10, method="xcorr"), resptools.estimate_rr(f["fm_sig"], 10, method="xcorr"),
          resptools.estimate_rr(f["bw_sig"], 10, method="peakdet")]
    fused = resptools.fuse_rr(rr_est=rr, fusion_method="SmartFusion")
    if isinstance(fused, list):  # smart fusion answers ["invalid signal"] where the three rates spread over 4 a minute
        raise ValueError("smart fusion rejected the window")
    return fused
