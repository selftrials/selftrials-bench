"""Adapter: heart rate in each window (8 seconds unless the task says otherwise) from wrist PPG, by one open library's
own method.

Every library but HeartPy runs once on the whole recording, as its documentation shows, and a window takes the mean
of the library's own heart-rate output inside it. HeartPy is made to read short segments, so it reads each window
alone. Each METHODS entry is heart-rate's simple form, heart_rate(ppg, accel, starts, hz, accel_hz, width), which the
loader (measure_io.py) calls with the view's PPG and acceleration in g; the measure fills a window a method gives nothing for
from the nearest answer before it, and the log counts those windows. An error a library raises on any recording stops
the whole run, as it always has here, rather than leaving that person out.
"""

import functools
import os
import subprocess
import sys
import traceback

import numpy as np

PPG_HZ, ACC_HZ, WIDTH = 64, 32, 8.0  # PPG-DaLiA's rates


def mean_in_windows(ts, hr, starts, width=WIDTH):
    """The mean of a time series' finite values inside each [t, t + width) window; NaN where there are none."""
    ts, hr = np.asarray(ts, float), np.asarray(hr, float)
    keep = np.isfinite(hr)
    ts, hr = ts[keep], hr[keep]
    lo, hi = np.searchsorted(ts, starts), np.searchsorted(ts, starts + width)
    sums = np.concatenate([[0.0], np.cumsum(hr)])
    n = hi - lo
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (sums[hi] - sums[lo]) / np.maximum(n, 1), np.nan)


def heartpy(ppg, accel, starts, hz=PPG_HZ, acc_hz=ACC_HZ, width=WIDTH):
    import heartpy as hp
    from heartpy.exceptions import BadSignalWarning

    out = np.full(len(starts), np.nan)
    n = int(width * hz)
    for k, t in enumerate(starts):
        i = int(round(t * hz))
        try:
            _, m = hp.process(ppg[i:i + n].astype(float), float(hz))
            out[k] = m["bpm"]
        except (BadSignalWarning, ValueError, IndexError, ZeroDivisionError):
            pass
    return out


def neurokit(ppg, accel, starts, hz=PPG_HZ, acc_hz=ACC_HZ, peaks="default", width=WIDTH):
    import neurokit2 as nk

    signals, _ = nk.ppg_process(ppg.astype(float), sampling_rate=hz, method_peaks=peaks)
    return mean_in_windows(np.arange(len(signals)) / hz, signals["PPG_Rate"].to_numpy(), starts, width)


def biosppy(ppg, accel, starts, hz=PPG_HZ, acc_hz=ACC_HZ, width=WIDTH):
    from biosppy.signals.ppg import ppg as biosppy_ppg

    got = biosppy_ppg(signal=ppg.astype(float), sampling_rate=float(hz), show=False)
    return mean_in_windows(got["heart_rate_ts"], got["heart_rate"], starts, width)


PIECE_S, MARGIN_S, WHOLE_S = 1800, 30, 3 * 3600


def pieces(length_s, width=0.0):
    """Half-hour pieces of a recording over three hours: (core start, core end, first and last second read), each
    read with MARGIN_S either side. Systole works at 1000 Hz, so a whole night would not fit a run's memory."""
    if length_s <= WHOLE_S:
        return [(0.0, np.inf, 0.0, length_s)]
    return [(a, a + PIECE_S, max(0.0, a - MARGIN_S), min(length_s, a + PIECE_S + width + MARGIN_S))
            for a in np.arange(0.0, length_s, PIECE_S)]


def systole(ppg, accel, starts, hz=PPG_HZ, acc_hz=ACC_HZ, width=WIDTH):
    from systole.detection import ppg_peaks
    from systole.utils import heart_rate

    starts, out = np.asarray(starts, float), np.full(len(starts), np.nan)
    for a, b, lo, hi in pieces(len(ppg) / hz, width):
        k = (starts >= a) & (starts < b)
        if not k.any():
            continue
        try:
            _, peaks = ppg_peaks(ppg[int(lo * hz):int(np.ceil(hi * hz))].astype(float), sfreq=hz)
            # The default cubic spline swings below zero across a long gap between beats; linear is one of the kinds
            # the docstring names for instantaneous heart rate, and stays between the beat-to-beat rates it joins.
            hr, time = heart_rate(peaks, sfreq=1000, unit="bpm", kind="linear")
        except ValueError:  # a flat piece, where the band had stopped: nothing for its clipping repair to join
            continue
        out[k] = mean_in_windows(time + lo, hr, starts[k], width)
    return out


def beliefppg(ppg, accel, starts, hz=PPG_HZ, acc_hz=ACC_HZ, width=WIDTH):
    """BeliefPPG's estimate k reads its 8-second frames k to k + n_frames - 1 and answers for the last, as its training
    lines its labels up. A window takes the mean of the estimates whose frame lies inside it: on 8-second windows, the
    one estimate for that window; the first n_frames - 1 frames have no estimate of their own."""
    from beliefppg import infer_hr_uncertainty
    from beliefppg.model.load import load_inference_model
    import beliefppg.inference.inference as inference

    model = load_inference_model(os.path.join(os.path.dirname(inference.__file__), "inference_model"))
    n_frames = model.input_spec[0].shape[1]
    hr, _, _ = infer_hr_uncertainty(ppg.reshape(-1, 1).astype(float), hz, acc=accel.astype(float), acc_freq=acc_hz)
    hr = np.asarray(hr, float).ravel()
    at = (np.arange(len(hr)) + n_frames - 1) * 2.0
    starts = np.asarray(starts, float)
    if width == WIDTH:
        out = np.full(len(starts), np.nan)
        index = {float(t): k for k, t in enumerate(starts)}
        for t, v in zip(at, hr):
            if t in index:
                out[index[t]] = v
        return out
    return mean_in_windows(at, hr, starts, width - WIDTH + 1e-9)


def stops_the_run(fn):
    """A library's error ends the run with its own last line, as an uncaught error did before the loader."""
    @functools.wraps(fn)
    def call(*args, **kw):
        try:
            return fn(*args, **kw)
        except Exception as e:  # noqa: BLE001 - every library error is reported, then stops the run
            traceback.print_exc()
            sys.stderr.flush()
            raise SystemExit(traceback.format_exception_only(e)[-1].strip()) from None
    return call


def beliefppg_view(view, at):
    """BeliefPPG on the view: PPG-DaLiA's acceleration goes in the dataset's own 1/64 g, as its published figure here
    was made and as the authors' own training reads PPG-DaLiA; acceleration stored in g stays in g."""
    hz, ppg, _ = view.even("ppg")
    acc_hz, acc, _ = view.even("accel")
    accel = np.column_stack([acc[c] for c in "xyz"])
    if view.signals["accel"].get("from_unit") == "g/64":
        accel = accel * np.float32(64)
    chans = view.signals["ppg"]["channels"]
    light = next((c["name"] for c in chans if c.get("light") == "green"), chans[0]["name"])
    whole = lambda r: int(r) if float(r).is_integer() else r  # noqa: E731
    return METHODS["beliefppg"](ppg[light], accel, at.t, whole(hz), whole(acc_hz), width=at.width() or WIDTH)


METHODS = {k: stops_the_run(f) for k, f in {"heartpy": heartpy, "neurokit": neurokit, "biosppy": biosppy, "systole": systole,
                                           "beliefppg": beliefppg}.items()}
METHODS["neurokit-msptdfast"] = stops_the_run(functools.partial(neurokit, peaks="charlton"))


# ---- training load: Banister's TRIMP over a span from a method's heart rate (selftrials_bench/training_load.py) ----

REST_BPM, AGE_IF_UNKNOWN, MEN, WOMEN = 60.0, 30.0, (0.64, 1.92), (0.86, 1.67)
LOAD_STEP, LOAD_SHARE = 2.0, 0.5


def trimp(minute_hr, person):
    """TRIMP over one-minute heart rates by training_load.trimp's anchors, held equal to it by test_training_load."""
    p = person or {}
    lo, _, hi = str(p.get("age_band") or "").partition("-")
    age = (float(lo) + float(hi)) / 2 if lo.isdigit() and hi.isdigit() else AGE_IF_UNKNOWN
    c, b = WOMEN if p.get("sex") == "female" else MEN
    x = np.clip((np.asarray(minute_hr, float) - REST_BPM) / (208.0 - 0.7 * age - REST_BPM), 0.0, 1.0)
    return float(np.sum(x * c * np.exp(b * x)))


def load_of(window_hr, starts, a, b, person=None):
    """A span's TRIMP from 8-second windows starting every 2 s from a: each whole minute the mean of the windows that
    start in it and answered, kept where half of them did; a gap takes the minute before. NaN under half the minutes."""
    minutes = int((b - a) // MINUTE)
    per = np.full(minutes, np.nan)
    for k in range(minutes):
        got = window_hr[(starts >= a + k * MINUTE) & (starts < a + (k + 1) * MINUTE)]
        if len(got) and np.isfinite(got).sum() >= len(got) / 2:
            per[k] = np.nanmean(got)
    ok = np.flatnonzero(np.isfinite(per))
    if not minutes or len(ok) < LOAD_SHARE * minutes:
        return float("nan")
    per = per[np.maximum.accumulate(np.where(np.isfinite(per), np.arange(minutes), ok[0]))]
    return trimp(per, person)


def training_load(name):
    """fn(view, at) for one METHODS entry: its heart rate in 8-second windows over every span, then load_of."""
    def run(view, at):
        hz, ppg, _ = view.even("ppg")
        light = _ppg(view)[0]
        if view.has("accel"):
            acc_hz, acc, _ = view.even("accel")
            accel = np.column_stack([acc[c] for c in "xyz"])
        else:
            acc_hz, accel = hz, np.zeros((len(light), 3), np.float32)
        whole = lambda r: int(r) if float(r).is_integer() else r  # noqa: E731
        spans = list(zip(np.asarray(at.t, float), np.asarray(at.end, float)))
        starts = [np.arange(a, b - WIDTH + 1e-9, LOAD_STEP) for a, b in spans]
        every = np.concatenate(starts) if starts else np.zeros(0)
        hr = np.asarray(METHODS[name](light, accel, every, whole(hz), whole(acc_hz)), float)
        out, i = [], 0
        for (a, b), s in zip(spans, starts):
            out.append(load_of(hr[i:i + len(s)], s, a, b, view.person))
            i += len(s)
        return out
    return run


LOAD = {k: training_load(k) for k in ("heartpy", "neurokit", "neurokit-msptdfast", "biosppy", "systole")}


# ---- through the night: RMSSD in five-minute windows and the lowest sustained heart rate, from beats ----

RR_MIN_MS, RR_MAX_MS, NN_SPREAD, MIN_PAIRS = 300, 2000, 0.20, 30
HR_SPREAD, MIN_BEATS, MINUTE, SUSTAINED = 0.30, 4, 60.0, 5


def rmssd_of(beats, starts, width):
    """Per window, RMSSD of the neighbouring intervals closing inside it that are both normal: 300 to 2000 ms and
    within 20% of the window's median, the rule the task's reference uses. NaN with under MIN_PAIRS such pairs."""
    beats = np.asarray(beats, float)
    rr, closes = np.diff(beats) * 1000.0, beats[1:]
    out = np.full(len(starts), np.nan)
    for k, (a, b) in enumerate(zip(np.searchsorted(closes, starts), np.searchsorted(closes, np.asarray(starts) + width))):
        iv = rr[a:b]
        inside = (iv >= RR_MIN_MS) & (iv <= RR_MAX_MS)
        if inside.sum() < 2:
            continue
        med = np.median(iv[inside])
        ok = inside & (np.abs(iv - med) <= NN_SPREAD * med)
        pair = ok[1:] & ok[:-1]
        if pair.sum() >= MIN_PAIRS:
            out[k] = float(np.sqrt(np.mean(np.diff(iv)[pair] ** 2)))
    return out


def lowest_sustained(beats, start, end):
    """The lowest mean of SUSTAINED minutes in a row, each minute's heart rate the mean beat-to-beat rate of the beats
    in it (at least MIN_BEATS, every interval 250 to 2000 ms and within 30% of the minute's median), counted from the
    night's start: the task's reference rule. NaN where no such run exists."""
    beats = np.asarray(beats, float)
    rr, closes = np.diff(beats) * 1000.0, beats[1:]
    edges = start + np.arange(int((end - start) // MINUTE) + 1) * MINUTE
    per = np.full(len(edges) - 1, np.nan)
    for k, (a, b) in enumerate(zip(np.searchsorted(closes, edges[:-1]), np.searchsorted(closes, edges[1:]))):
        iv = rr[a:b]
        if len(iv) >= MIN_BEATS and np.all((iv >= 250) & (iv <= RR_MAX_MS)) and np.all(np.abs(iv - np.median(iv)) <= HR_SPREAD * np.median(iv)):
            per[k] = np.mean(60000.0 / iv)
    runs = [per[i:i + SUSTAINED].mean() for i in range(len(per) - SUSTAINED + 1) if np.all(np.isfinite(per[i:i + SUSTAINED]))]
    return min(runs) if runs else np.nan


def neurokit_beats(ppg, hz):
    import neurokit2 as nk

    _, info = nk.ppg_process(ppg.astype(float), sampling_rate=hz)
    return np.asarray(info["PPG_Peaks"], float) / hz


def systole_beats(ppg, hz):
    from systole.detection import ppg_peaks

    def find(x, hz):
        try:
            return np.flatnonzero(ppg_peaks(x.astype(float), sfreq=hz)[1]) / 1000.0
        except ValueError:  # a flat piece, as in systole()
            return np.zeros(0)
    return beats_in_pieces(find, ppg, hz)


def beats_in_pieces(find, ppg, hz):
    """A beat finder run piece by piece (pieces), each piece's beats kept only inside its core."""
    out = []
    for a, b, lo, hi in pieces(len(ppg) / hz):
        t = find(ppg[int(lo * hz):int(np.ceil(hi * hz))], hz) + lo
        out.append(t[(t >= a) & (t < b)])
    return np.concatenate(out)


def _ppg(view):
    hz, ppg, _ = view.even("ppg")
    chans = view.signals["ppg"]["channels"]
    return ppg[next((c["name"] for c in chans if c.get("light") == "green"), chans[0]["name"])], hz


def _night(find):
    """hrv and resting-hr from one library's beats in the view's PPG, found once over the whole recording."""
    def hrv(view, at):
        return rmssd_of(find(*_ppg(view)), at.t, at.width())

    def resting_hr(view, at):
        beats = find(*_ppg(view))
        return [lowest_sustained(beats, a, b) for a, b in zip(at.t, at.end)]
    return stops_the_run(hrv), stops_the_run(resting_hr)


def hrvanalysis_rmssd(beat_t, beat_ms, starts, width):
    """hrv-analysis's own cleaning and RMSSD on the device's beat intervals closing in each window, as its README
    shows: outliers outside 300 to 2000 ms and Malik's ectopic beats taken out, the gaps filled by straight lines."""
    from hrvanalysis import get_time_domain_features, interpolate_nan_values, remove_ectopic_beats, remove_outliers

    out = np.full(len(starts), np.nan)
    for k, (a, b) in enumerate(zip(np.searchsorted(beat_t, starts), np.searchsorted(beat_t, np.asarray(starts) + width))):
        rr = [float(v) for v in beat_ms[a:b]]
        if len(rr) < MIN_PAIRS + 1:
            continue
        rr = interpolate_nan_values(remove_outliers(rr, low_rri=RR_MIN_MS, high_rri=RR_MAX_MS, verbose=False), interpolation_method="linear")
        nn = interpolate_nan_values(remove_ectopic_beats(rr, method="malik", verbose=False), interpolation_method="linear")
        nn = [v for v in nn if np.isfinite(v)]
        if len(nn) > MIN_PAIRS:
            out[k] = get_time_domain_features(nn)["rmssd"]
    return out


def pyhrv_rmssd(beat_t, beat_ms, starts, width):
    """pyHRV's time_domain.rmssd on the device's beat intervals closing in each window, as given: pyHRV has no
    cleaning step of its own, so an interval spanning a beat the band left out goes in as it is."""
    from pyhrv.time_domain import rmssd

    out = np.full(len(starts), np.nan)
    for k, (a, b) in enumerate(zip(np.searchsorted(beat_t, starts), np.searchsorted(beat_t, np.asarray(starts) + width))):
        nni = np.asarray(beat_ms[a:b], float)
        if len(nni) > MIN_PAIRS:
            out[k] = float(rmssd(nni=nni)["rmssd"])
    return out


RHRV_SRC = os.environ.get("RHRV_SRC", "/bench/src")
RHRV_R = """
for (f in c("Utils", "checkingStructure", "CreateHRVData", "LoadBeatVector", "BuildNIHR", "FilterNIHR", "CreateTimeAnalysis"))
  source(file.path(src, "R", paste0(f, ".R")))
dyn.load(file.path(src, "filterhr.so"))
hd <- FilterNIHR(BuildNIHR(LoadBeatVector(CreateHRVData(), read.csv(beats)$t)))
w <- read.csv(windows)
w$rmssd <- sapply(seq_len(nrow(w)), function(k) {
  sub <- hd
  sub$Beat <- hd$Beat[hd$Beat$Time >= w$start[k] & hd$Beat$Time < w$start[k] + width, ]
  if (nrow(sub$Beat) <= least) return(NA)
  tryCatch(suppressWarnings(CreateTimeAnalysis(sub, size = width))$TimeAnalysis[[1]]$rMSSD, error = function(e) NA)
})
write.csv(w, out, row.names = FALSE)
"""


def rhrv_rmssd(beat_t, beat_ms, starts, width):
    """RHRV's own pipeline from its R files and its compiled filterhr: the device's beats as positions in seconds go
    through LoadBeatVector, BuildNIHR and FilterNIHR at its defaults once over the night, then each window's kept
    beats through CreateTimeAnalysis, whose rMSSD is the answer."""
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        paths = {k: os.path.join(d, f"{k}.csv") for k in ("beats", "windows", "out")}
        np.savetxt(paths["beats"], np.asarray(beat_t, float), header="t", comments="", fmt="%.6f")
        np.savetxt(paths["windows"], np.asarray(starts, float), header="start", comments="", fmt="%.6f")
        args = [f'{k} <- "{v}"' for k, v in paths.items()] + [f'src <- "{RHRV_SRC}"', f"width <- {float(width)}", f"least <- {MIN_PAIRS}"]
        got = subprocess.run(["Rscript", "--vanilla", "-e", "; ".join(args) + RHRV_R], capture_output=True, text=True)
        if got.returncode != 0:
            raise RuntimeError(f"Rscript failed: {got.stderr.strip()[-400:]}")
        rows = np.genfromtxt(paths["out"], delimiter=",", names=True)
    return np.asarray(np.atleast_1d(rows["rmssd"]), float)


OPENSTRAP_SRC = os.environ.get("OPENSTRAP_SRC", "/bench/src")
OPENSTRAP_DART = """import 'dart:io';
import 'file://SRC/lib/onehz.dart';

void main(List<String> a) {
  final ts = <double>[], rr = <double>[];
  for (final line in File(a[0]).readAsLinesSync().skip(1)) {
    final p = line.split(',');
    ts.add(double.parse(p[0]));
    rr.add(double.parse(p[1]));
  }
  final width = int.parse(a[3]), out = StringBuffer('start,rmssd\\n');
  for (final line in File(a[1]).readAsLinesSync().skip(1)) {
    final s = int.parse(line);
    final m = sleepSessionWindowedRmssd(rr, ts, startSec: s, endSec: s + width);
    out.write('$s,${m.present ? m.value : ''}\\n');
  }
  File(a[2]).writeAsStringSync(out.toString());
}
"""
EPOCH_S = 1_000_000_000  # OpenStrap wants epoch seconds above zero; a constant shift changes no interval


def openstrap_rmssd(beat_t, beat_ms, starts, width):
    """OpenStrap's sleepSessionWindowedRmssd, its nightly RMSSD, called on each window as a session of its own: its
    300 to 2000 ms range filter, Malik ectopic rejection, 20-difference floor and jitter gates, at every default."""
    import tempfile

    starts = np.asarray(starts, float)
    shift = EPOCH_S - (starts[0] % 1.0 if len(starts) else 0.0)
    with tempfile.TemporaryDirectory() as d:
        paths = [os.path.join(d, n) for n in ("beats.csv", "windows.csv", "out.csv", "bench.dart")]
        np.savetxt(paths[0], np.column_stack([(np.asarray(beat_t, float) + shift) * 1000.0, np.asarray(beat_ms, float)]),
                   delimiter=",", header="t_ms,rr_ms", comments="", fmt="%.3f")
        np.savetxt(paths[1], np.round(starts + shift).astype(np.int64), header="start", comments="", fmt="%d")
        with open(paths[3], "w") as f:
            f.write(OPENSTRAP_DART.replace("SRC", OPENSTRAP_SRC))
        dart = os.path.join(OPENSTRAP_SRC, "dart-sdk", "bin", "dart")
        got = subprocess.run([dart, paths[3], *paths[:3], str(int(round(width)))], cwd=d,
                             capture_output=True, text=True, env={**os.environ, "HOME": d})
        if got.returncode != 0:
            raise RuntimeError(f"dart failed: {(got.stderr or got.stdout).strip()[-400:]}")
        rows = np.genfromtxt(paths[2], delimiter=",", names=True)
    return np.asarray(np.atleast_1d(rows["rmssd"]), float)


# ---- firmware and MATLAB code the image built or fetched into /bench/src: InfiniTime's Ppg, ppg-beats, the toolbox ----

FIRMWARE_SRC = os.environ.get("FIRMWARE_SRC", "/bench/src")
HRS_HZ = 10  # InfiniTime's Ppg::deltaTms is 100 ms: HeartRateTask reads the HRS3300 ten times a second
HRS_MID, HRS_STEP = 32768, 5.0  # counts; see hrs_counts
MSPTD_HZ = 25  # the task's lowest light rate (GalaxyPPG's, and HealthRing's ring before the authors' grid)


def bin_means(x, hz, rate):
    """The signal brought down to `rate` a second, each new sample the mean of the samples in its 1/rate seconds."""
    x = np.asarray(x, float)
    n = int(len(x) * rate // hz)
    edges = np.searchsorted(np.arange(len(x)) / hz, np.arange(n + 1) / rate)
    sums = np.concatenate([[0.0], np.cumsum(x)])
    return (sums[edges[1:]] - sums[edges[:-1]]) / np.maximum(edges[1:] - edges[:-1], 1)


def hrs_counts(light):
    """The light as the HRS3300's 16-bit counts: about its median at mid-scale, scaled so its median step between
    samples is HRS_STEP counts, a pulse about 10 counts high, which sits mid-way (on a log scale) in the 1 to 100
    counts within which Ppg answers a clean synthetic pulse; larger, it refuses on its fixed DC threshold."""
    x = np.asarray(light, float) - np.median(light)
    step = np.median(np.abs(np.diff(x))) if len(x) > 1 else 0.0
    x = x * (HRS_STEP / step) if step > 0 else x
    return np.clip(np.round(x + HRS_MID), 0, 65535).astype(np.uint16)


def infinitime(ppg, accel, starts, hz=PPG_HZ, acc_hz=ACC_HZ, width=WIDTH):
    """InfiniTime's Ppg fed as HeartRateTask feeds it (infinitime_ppg in the image's shim): one sample a tick, a heart
    rate asked for after each, -1 resetting all but the samples, -1 and -2 shown as no reading. A window takes the
    mean of the readings above zero given inside it, each stamped at the end of the tenth of a second it closes."""
    import ctypes

    lib = ctypes.CDLL(os.path.join(FIRMWARE_SRC, "infinitime_ppg.so"))
    hrs = np.ascontiguousarray(hrs_counts(bin_means(ppg, hz, HRS_HZ)))
    bpm = np.zeros(len(hrs), np.int32)
    lib.infinitime_ppg(hrs.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(len(hrs)), bpm.ctypes.data_as(ctypes.c_void_p))
    return mean_in_windows((np.arange(len(bpm)) + 1.0) / HRS_HZ, np.where(bpm > 0, bpm, np.nan), starts, width)


def octave(call, x, hz):
    """One MATLAB call under Octave on signal x at hz (named x and fs there); it must leave its sample numbers in y."""
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        np.asarray(x, "<f8").tofile(os.path.join(d, "x.bin"))
        code = (f"addpath(genpath('{FIRMWARE_SRC}')); f = fopen('x.bin'); x = fread(f, Inf, 'double'); fclose(f); fs = {hz}; "
                f"{call} f = fopen('y.bin', 'w'); fwrite(f, double(y(:)), 'double'); fclose(f);")
        got = subprocess.run(["octave-cli", "--norc", "--no-history", "--quiet", "--eval", code], cwd=d, capture_output=True,
                             text=True, env={**os.environ, "HOME": d})
        if got.returncode != 0:
            raise RuntimeError(f"octave failed: {(got.stderr or got.stdout).strip()[-400:]}")
        return np.fromfile(os.path.join(d, "y.bin"), "<f8")


def beat_rates(beats, starts, width):
    """Per window, the mean of the beat-to-beat heart rates whose closing beat falls inside it."""
    beats = np.unique(np.asarray(beats, float))
    return mean_in_windows(beats[1:], 60.0 / np.diff(beats), starts, width)


def msptd(ppg, accel, starts, hz=PPG_HZ, acc_hz=ACC_HZ, width=WIDTH):
    """ppg-beats' msptd_beat_detector on the whole recording, brought to MSPTD_HZ first where it is faster."""
    rate = min(hz, MSPTD_HZ)
    x = bin_means(ppg, hz, rate) if hz > rate else np.asarray(ppg, float)
    peaks = octave("[y, ~] = msptd_beat_detector(x, fs);", x, rate)
    return beat_rates((peaks - 1) / rate, starts, width)


def qppg_beats(ppg, hz):
    """The PhysioNet Cardiovascular Signal Toolbox's qppg on the whole recording: each beat is a pulse onset."""
    return (octave("y = qppg(x, fs);", ppg, hz) - 1) / hz


METHODS.update({"infinitime": stops_the_run(infinitime), "ppg-beats-msptd": stops_the_run(msptd)})
NIGHT = {"neurokit": _night(neurokit_beats), "systole": _night(systole_beats)}
HRV = {"neurokit": NIGHT["neurokit"][0], "systole": NIGHT["systole"][0], "hrv-analysis": stops_the_run(hrvanalysis_rmssd),
       "pyhrv": stops_the_run(pyhrv_rmssd), "rhrv": stops_the_run(rhrv_rmssd),
       "openstrap": stops_the_run(openstrap_rmssd), "qppg": _night(qppg_beats)[0]}
RESTING = {"neurokit": NIGHT["neurokit"][1], "systole": NIGHT["systole"][1]}
