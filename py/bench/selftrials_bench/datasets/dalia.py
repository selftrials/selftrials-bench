"""PPG-DaLiA (Reiss et al. 2019): an Empatica E4's wrist signals and the heart rate the authors worked out from a chest
ECG in 8-second windows moved on every 2 seconds, one Python 2 pickle per person, plus each person's own E4 files. The
chest strap's respiration belt gives the breathing reference, counted by selftrials in 32-second windows."""

from __future__ import annotations

import io
import math
import pickle
import re
import zipfile
from fractions import Fraction
from pathlib import Path

import numpy as np
from numpy._core import multiarray

from ..files import Refused, read_member, time_key
from . import describe, device, iso, place_on, write_people
from .labels import Keep, Rule

class NumpyOnly(pickle.Unpickler):
    """A pickle can run any code it names. This one builds only the plain values and the three numpy types PPG-DaLiA's
    files hold, so a file that names anything else is refused before it can run."""

    ALLOWED = {("numpy.core.multiarray", "_reconstruct"): multiarray._reconstruct, ("numpy", "ndarray"): np.ndarray, ("numpy", "dtype"): np.dtype}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise Refused(f"the pickle names {module}.{name}, which is not one of the numpy types these files hold; nothing in it was run")
        return self.ALLOWED[(module, name)]

    def persistent_load(self, pid):
        raise Refused("the pickle asks for an outside object, which these files never do")


def load_pickle(data: bytes, name: str) -> dict:
    """A Python 2 pickle of numpy arrays, already checked against its pin by read_member, read with NumpyOnly."""
    got = NumpyOnly(io.BytesIO(data), encoding="latin1").load()
    if not isinstance(got, dict):
        raise Refused(f"{name} holds a {type(got).__name__}, not the mapping PPG-DaLiA's files hold")
    return got


DALIA_PPG, DALIA_ACC, DALIA_STEP, DALIA_WIDTH = 64, 32, 2, 8


def dalia_inner(raw: Path) -> zipfile.ZipFile:
    """The data.zip inside the archive as UCI serves it, read in place."""
    return zipfile.ZipFile(zipfile.ZipFile(raw / "ppg+dalia.zip").open("data.zip"))


def dalia_pickle(inner: zipfile.ZipFile, name: str, pins: dict) -> dict:
    """One person's pickle, checked against its pin and unpickled with NumpyOnly."""
    return load_pickle(read_member(inner, name, pins.get(f"data.zip/{name}")), f"data.zip/{name}")


def dalia_member(inner: zipfile.ZipFile, name: str, pins: dict) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    return dalia_parts(dalia_pickle(inner, name, pins), name)


def dalia_parts(d: dict, name: str) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    """A person's id, wrist PPG, wrist acceleration and the chest ECG's heart rate per window, refused unless the three
    line up."""
    pid = str(d["subject"]).strip()
    if pid != Path(name).stem:
        raise Refused(f"ppg-dalia-2019: {name} says it is person {pid!r}")
    bvp = np.asarray(d["signal"]["wrist"]["BVP"], np.float32).ravel()
    acc = np.asarray(d["signal"]["wrist"]["ACC"], np.float32)
    hr = np.asarray(d["label"], float).ravel()
    seconds = len(bvp) / DALIA_PPG
    if acc.shape != (int(seconds * DALIA_ACC), 3) or (len(hr) - 1) * DALIA_STEP + DALIA_WIDTH > seconds or not np.all(np.isfinite(hr)):
        raise Refused(f"ppg-dalia-2019 {pid}: the PPG, acceleration and labels do not line up as the dataset describes")
    return pid, bvp, acc, hr


def dalia_labels(hr: np.ndarray) -> dict[str, float]:
    """The ECG heart rates as the labels file holds them, keyed by each window's start."""
    return {time_key(i * DALIA_STEP): float(f"{v:.4f}") for i, v in enumerate(hr)}


# ---- the recording ----

CHEST, BAND = "respiban", "empatica-e4"
LABELS = {"heart-rate": Rule("heart-rate", f"{CHEST}.hr", given=True),
          "breathing": Rule("breathing", f"{CHEST}.breathing-rate", keep=(Keep(f"{CHEST}.activities", "spans", "outside a labelled activity"),))}
LABELS["training-load"] = Rule("training-load", f"{CHEST}.hr")
PLAIN_NUMBER = re.compile(r"^\d+(?:\.\d+)?$")
FIRST = 10 * DALIA_PPG  # the dataset's first 10 seconds must match the band's BVP.csv at exactly one place
US_PPG, US_ACC, US_SLOW = 15_625, 31_250, 250_000  # one sample at 64, 32 and 4 a second, in microseconds, all exact


def e4_csv(e4: zipfile.ZipFile, name: str) -> tuple[Fraction, Fraction, np.ndarray]:
    """One of Empatica's one-column files: the unix time of its first value, how many a second, then the values."""
    if name not in e4.namelist():
        raise Refused(f"the band's files hold no {name}")
    lines = [ln.strip() for ln in e4.read(name).decode("ascii", errors="replace").splitlines() if ln.strip()]
    if len(lines) < 3 or not PLAIN_NUMBER.match(lines[0]) or not PLAIN_NUMBER.match(lines[1]) or not float(lines[1]) > 0:
        raise Refused(f"{name} does not start with a start time and a rate, as Empatica writes it")
    try:
        values = np.array([float(v) for v in lines[2:]])
    except ValueError:
        raise Refused(f"{name} holds a value that is not a number") from None
    return Fraction(lines[0]), Fraction(lines[1]), values


def line_up(wrist: np.ndarray, bvp: np.ndarray, pid: str) -> np.ndarray:
    """For each sample of the dataset's wrist signal, the index of the equal sample in the band's own BVP.csv. The
    dataset's signal is a crop of the band's in which single samples may have been left out (the authors did so for
    five people); any other difference, or a start found at more than one place, is refused."""
    k = min(len(wrist), FIRST)
    starts = [int(o) for o in np.flatnonzero(bvp[: len(bvp) - k + 1] == wrist[0]) if np.array_equal(bvp[o:o + k], wrist[:k])]
    if len(starts) != 1:
        raise Refused(f"{pid}: the dataset's wrist signal starts at {'no' if not starts else 'more than one'} place in the band's own BVP.csv")
    where, i, off = np.empty(len(wrist), np.int64), 0, starts[0]
    while True:
        n = min(len(wrist) - i, len(bvp) - i - off)
        differ = np.flatnonzero(wrist[i:i + n] != bvp[i + off:i + off + n])
        stop = i + int(differ[0] if len(differ) else n)
        where[i:stop] = np.arange(i, stop) + off
        if stop == len(wrist):
            return where
        i, off = stop, off + 1
        if i + off >= len(bvp) or wrist[i] != bvp[i + off]:
            raise Refused(f"{pid}: the dataset's wrist signal stops matching the band's own BVP.csv at its sample {i}, "
                          "by more than a single sample left out")


def on_dataset_time(where: np.ndarray, bvp_start: Fraction, hr_start: Fraction, hr_rate: Fraction, n: int) -> np.ndarray:
    """Each HR.csv value's stamp on the dataset's time, in microseconds from its first sample. The dataset's sample j
    (counted from 1) ends on the band's clock at bvp_start + (where[j-1] + 1) / 64; a value takes the first such end at
    or after its own stamp, so it is at or before a window's end on one time exactly when it is on the other. Values
    before the first sample or after the last keep their own distance from it."""
    ends = where + 1
    out = np.empty(n, np.int64)
    for k in range(n):
        s = (hr_start - bvp_start) * DALIA_PPG + k * DALIA_PPG / hr_rate  # in 1/64 s from BVP.csv's first sample
        if s <= ends[0]:
            at = s - where[0]
        elif s > ends[-1]:
            at = len(where) + (s - ends[-1])
        else:
            at = Fraction(int(np.searchsorted(ends, math.ceil(s), "left")) + 1)
        out[k] = round(at * US_PPG)
    return out


# ---- the breathing reference, from the chest's inductive belt ----

CHEST_HZ, BREATH_S = 700, 32  # Charlton et al. 2016 (Physiol Meas 37:610) cut breathing into adjacent 32-second windows
BELT_BAND = (0.1, 0.7)  # 6 to 42 breaths a minute: breathing during stairs and cycling passes, stride sway mostly does not
BELT_FLOOR = 0.3  # a window whose filtered belt spreads less than this holds no breathing (S1's and S6's belts drop out)
COUNTERS_AGREE = 2.0  # one breath more or less in 32 seconds moves the rate by 1.9 a minute
ACTIVITIES = {1: ("sitting still, reading", "sedentary"), 2: ("ascending and descending stairs", "stairs"),
              3: ("table soccer", "other"), 4: ("cycling", "cycle"), 5: ("driving a car", "sedentary"),
              6: ("lunch break", "other"), 7: ("walking", "walk"), 8: ("working at a desk", "sedentary")}


def extrema(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = np.diff(v)
    return np.flatnonzero((d[:-1] > 0) & (d[1:] < 0)) + 1, np.flatnonzero((d[:-1] < 0) & (d[1:] > 0)) + 1


def count_orig(v: np.ndarray, rate: float) -> float:
    """Schäfer and Kratky 2008's Count-orig, as RRest's CtO.m: peaks above 0.2 × their upper quartile, and a breath
    from one such peak to the next with exactly one trough below zero between them; 60 over the mean breath."""
    peaks, troughs = extrema(v)
    if len(peaks) < 2:
        return float("nan")
    peaks, troughs = peaks[v[peaks] > 0.2 * np.percentile(v[peaks], 75)], troughs[v[troughs] < 0]
    breaths = [(b - a) / rate for a, b in zip(peaks[:-1], peaks[1:]) if np.sum((troughs > a) & (troughs < b)) == 1]
    return 60 / float(np.mean(breaths)) if breaths else float("nan")


def count_adv(v: np.ndarray, rate: float) -> float:
    """Schäfer and Kratky 2008's Count-adv, as RRest's CtA.m: drop the closest peak and trough pair until every rise
    or fall exceeds 0.3 × the upper quartile of them all, trim to start and end on a peak, then breaths over time."""
    peaks, troughs = extrema(v)
    ex = list(np.sort(np.concatenate([peaks, troughs])))
    if len(ex) < 3:
        return float("nan")
    floor = 0.3 * np.percentile(np.abs(np.diff(v[ex])), 75)
    while len(ex) >= 3:
        steps = np.abs(np.diff(v[ex]))
        if steps.min() > floor:
            break
        del ex[int(np.argmin(steps)):int(np.argmin(steps)) + 2]
    if len(ex) >= 3 and v[ex[0]] < v[ex[1]]:
        ex = ex[1:]
    if len(ex) >= 3 and v[ex[-1]] < v[ex[-2]]:
        ex = ex[:-1]
    return 60 * (len(ex) - 1) / 2 / ((ex[-1] - ex[0]) / rate) if len(ex) >= 3 else float("nan")


def belt_rates(belt: np.ndarray, rate: int = CHEST_HZ, width: int = BREATH_S) -> np.ndarray:
    """Breaths a minute in each adjacent window from the start: the belt band-passed (4th-order Butterworth, forward and
    back), then the mean of Count-orig and Count-adv where both count and agree within COUNTERS_AGREE, else NaN."""
    from scipy import signal

    x = signal.sosfiltfilt(signal.butter(4, BELT_BAND, "bandpass", fs=rate, output="sos"), belt)
    n = rate * width
    out = np.full(len(x) // n, np.nan)
    for k in range(len(out)):
        v = x[k * n:(k + 1) * n]
        if v.std() >= BELT_FLOOR and abs((a := count_adv(v, rate)) - (o := count_orig(v, rate))) <= COUNTERS_AGREE:
            out[k] = (a + o) / 2
    return out


def activity_spans(act: np.ndarray, pid: str) -> list[tuple[int, int, int]]:
    """Each run of one labelled activity in the 4-a-second activity signal, as (first sample, end sample, id); the
    transient periods between activities (0) are left out."""
    act = act.astype(int)
    if stray := sorted(set(np.unique(act).tolist()) - set(ACTIVITIES) - {0}):
        raise Refused(f"ppg-dalia-2019 {pid}: activity id {stray[0]}, which the dataset's readme does not list")
    edges = np.flatnonzero(np.diff(act)) + 1
    return [(int(a), int(b), int(act[a])) for a, b in zip(np.r_[0, edges], np.r_[edges, len(act)]) if act[a] != 0]


def person(inner: zipfile.ZipFile, name: str, pins: dict, dataset: dict) -> tuple[str, dict, dict]:
    """One person's wrist signals at exact 1/64 and 1/32 seconds from their first sample, placed on the band's own
    clock where that sample sits in its BVP.csv; the chest heart rate the authors give per window; the band's own heart
    rate on the same time, so the latest value at or before a window's end is the one the band had given by then."""
    import pyarrow as pa
    from bodydata import recording

    d = dalia_pickle(inner, name, pins)
    pid, bvp, acc, hr = dalia_parts(d, name)
    wrist = np.asarray(d["signal"]["wrist"]["BVP"], float).ravel()  # float64: matching BVP.csv exactly depends on it
    e4_name = f"{Path(name).parent}/{pid}_E4.zip"
    e4 = zipfile.ZipFile(io.BytesIO(read_member(inner, e4_name, pins.get(f"data.zip/{e4_name}"))))
    bvp_start, bvp_rate, bvp_csv = e4_csv(e4, "BVP.csv")
    hr_start, hr_rate, rates = e4_csv(e4, "HR.csv")
    if bvp_rate != DALIA_PPG:
        raise Refused(f"{pid}: BVP.csv is {bvp_rate} a second, not the dataset's {DALIA_PPG}")
    where = line_up(wrist, bvp_csv, pid)
    start = (bvp_start + Fraction(int(where[0]), DALIA_PPG)) * 10 ** 6
    if start.denominator != 1:
        raise Refused(f"{pid}: the band's start time is finer than a microsecond")
    start = int(start)

    def at(n: int, step: int):
        return recording.stamps(start + step * np.arange(n, dtype=np.int64), "us")

    eda = np.asarray(d["signal"]["wrist"]["EDA"], float).ravel()
    temp = np.asarray(d["signal"]["wrist"]["TEMP"], float).ravel()
    starts = start + 2 * 10 ** 6 * np.arange(len(hr), dtype=np.int64)
    belt = np.asarray(d["signal"]["chest"]["Resp"], float).ravel()
    act = np.asarray(d["activity"]).ravel()
    if len(belt) * DALIA_PPG != len(bvp) * CHEST_HZ or len(act) * DALIA_PPG != len(bvp) * 4:
        raise Refused(f"ppg-dalia-2019 {pid}: the chest's belt or the activity labels do not cover the wrist signal's time")
    brpm = belt_rates(belt)
    ok = np.isfinite(brpm)
    spans = activity_spans(act, pid)
    tables = {
        f"{CHEST}.hr": pa.table({"t": recording.stamps(starts, "us"), "value": hr}),
        f"{BAND}.bvp": pa.table({"t": at(len(bvp), US_PPG), "bvp": bvp.astype(float)}),
        f"{BAND}.motion": pa.table({"t": at(len(acc), US_ACC), **{c: acc[:, j].astype(float) for j, c in enumerate("xyz")}}),
        f"{BAND}.eda": pa.table({"t": at(len(eda), US_SLOW), "value": eda}),
        f"{BAND}.skin-temperature": pa.table({"t": at(len(temp), US_SLOW), "value": temp}),
        f"{BAND}.hr": pa.table({"t": recording.stamps(start + on_dataset_time(where, bvp_start, hr_start, hr_rate, len(rates)), "us"),
                                "value": rates}),
        f"{CHEST}.respiration": pa.table({"t": recording.stamps(start + np.round(np.arange(len(belt)) * (10 ** 6 / CHEST_HZ)).astype(np.int64), "us"),
                                          "belt": belt}),
        f"{CHEST}.breathing-rate": pa.table({"t": recording.stamps(start + BREATH_S * 10 ** 6 * np.flatnonzero(ok).astype(np.int64), "us"),
                                             "value": brpm[ok]}),
        f"{CHEST}.activities": pa.table({"t": recording.stamps([start + a * US_SLOW for a, _, _ in spans], "us"),
                                         "end": recording.stamps([start + b * US_SLOW for _, b, _ in spans], "us"),
                                         "condition": [ACTIVITIES[k][1] for _, _, k in spans],
                                         "words": [ACTIVITIES[k][0] for _, _, k in spans]}),
    }
    streams = [
        {"id": f"{CHEST}.hr", "device": CHEST, "kind": "heart-rate", "made_by": {"kind": "reference"}, "unit": "bpm", "clock": "e4",
         "grain_s": DALIA_WIDTH, "stamp": "start", "note": "The authors' heart rate from the chest ECG's R-peaks over each 8-second "
                                                           "window, one every 2 seconds, so the windows overlap."},
        {"id": f"{BAND}.bvp", "device": BAND, "kind": "ppg", "made_by": {"kind": "as-sold"}, "unit": "channels", "clock": "e4",
         "rate_hz": DALIA_PPG, "even": True, "sensor": "ppg", "processing": "device-filtered",
         "channels": [{"name": "bvp", "unit": "relative", "light": None}],
         "note": "The band's blood volume pulse, its own processing of its green and red light combined, as the dataset holds it "
                 "(float32). Where the authors left a single sample out, the samples after it are stamped one place earlier."},
        {"id": f"{BAND}.motion", "device": BAND, "kind": "motion", "made_by": {"kind": "as-sold"}, "unit": "g/64", "clock": "e4",
         "rate_hz": DALIA_ACC, "even": True, "sensor": "imu", "note": "As the dataset holds it: 1/64 g, float32."},
        {"id": f"{BAND}.eda", "device": BAND, "kind": "eda", "made_by": {"kind": "as-sold"}, "unit": "uS", "clock": "e4", "rate_hz": 4,
         "even": True, "sensor": "eda"},
        {"id": f"{BAND}.skin-temperature", "device": BAND, "kind": "skin-temperature", "made_by": {"kind": "as-sold"}, "unit": "degC",
         "clock": "e4", "grain_s": 0.25, "stamp": "start", "sensor": "temperature"},
        {"id": f"{BAND}.hr", "device": BAND, "kind": "heart-rate", "made_by": {"kind": "as-sold"}, "unit": "bpm", "clock": "e4",
         "grain_s": 1, "stamp": "end", "note": "The band's own heart rate from its HR.csv, once a second, placed on the dataset's time "
                                               "as on_dataset_time() says. One second stamped at its end is assumed."},
        {"id": f"{CHEST}.respiration", "device": CHEST, "kind": "breathing", "made_by": {"kind": "reference"}, "unit": "channels",
         "clock": "e4", "rate_hz": CHEST_HZ, "sensor": "respiration", "processing": "unknown",
         "channels": [{"name": "belt", "unit": "relative"}],
         "note": "The RespiBAN strap's inductive respiration sensor around the chest, as the dataset's synchronised file holds it, "
                 "in a unit the readme does not give. Stamped at i/700 seconds from the wrist's first sample, to the microsecond."},
        {"id": f"{CHEST}.breathing-rate", "device": CHEST, "kind": "resp-rate", "unit": "breaths/min", "clock": "e4",
         "grain_s": BREATH_S, "stamp": "start",
         "made_by": {"kind": "algorithm", "name": "selftrials-bench convert: Count-orig and Count-adv (Schäfer and Kratky 2008)",
                     "version": "0.2.0", "from": [f"{CHEST}.respiration"]},
         "note": f"Breaths a minute in each adjacent {BREATH_S}-second window from the wrist's first sample. The belt is band-passed "
                 f"{BELT_BAND[0]:g} to {BELT_BAND[1]:g} Hz (4th-order Butterworth, forward and back), then each window's breaths are "
                 "counted two ways from Schäfer and Kratky (Ann Biomed Eng 2008;36:476), as Charlton's RRest toolbox codes them: "
                 "Count-orig (peaks above a fifth of their upper quartile, one trough below zero between two) and Count-adv (the "
                 f"smallest rises and falls dropped first). A window is kept where its filtered belt spreads at least {BELT_FLOOR:g} "
                 f"and the two counts agree within {COUNTERS_AGREE:g} breaths a minute, one breath in {BREATH_S} seconds; its value "
                 "is their mean."},
        {"id": f"{CHEST}.activities", "device": CHEST, "kind": "condition", "made_by": {"kind": "reference"}, "unit": "condition",
         "clock": "e4", "note": "The protocol's activities from the dataset's 4-a-second activity signal, which the authors made "
                                "from their activity log and lined up with the chest; the transient periods between them are left out."},
    ]
    devices = [
        device(CHEST, "RespiBAN Professional", "PLUX", "reference", "chest", place_on("chest"), "research-logger",
               "the authors' recording, synchronised with the band by them", "the authors' pipeline", [{"id": "ecg", "kind": "ecg"}, {"id": "respiration", "kind": "respiration"}]),
        device(BAND, "Empatica E4", "Empatica", "device", "non-dominant wrist", place_on("wrist", dominant=False), "band",
               "the band's own memory, read with Empatica's software", "E4 Connect",
               [{"id": "ppg", "kind": "ppg"}, {"id": "imu", "kind": "imu"}, {"id": "eda", "kind": "eda"}, {"id": "temperature", "kind": "temperature"}]),
    ]
    session = {"kind": "session", "start": iso(start), "end": iso(start + len(bvp) * US_PPG), "tz_offset_min": 0, "setting": "free-living",
               "note": "About two and a half hours of everyday activities, in and out of a lab: sitting, stairs, table soccer, cycling, "
                       "driving, lunch, walking and working. The offset from UTC is not given, so local time is not worked out."}
    clocks = [{"id": "e4", "kind": "device", "to_utc_ms": 0, "note": "The band's own clock, from its files' start times; the chest "
                                                                     "signals were lined up with the band by the authors."}]
    members = [pins[k] for k in (f"data.zip/{name}", f"data.zip/{e4_name}") if k in pins]
    return pid, describe(dataset, pid, person={}, session=session, devices=devices, references={"heart-rate": CHEST, "breathing": CHEST}, clocks=clocks,
                         streams=streams, members=members, consent="Published by its authors under CC BY 4.0; selftrials holds no consent "
                                                                   "of its own from this person."), tables


def convert(raw: Path, out: Path, dataset: dict, say=print, only: list[str] | None = None) -> list[Path]:
    pins = {m["path"]: m for m in dataset.get("members", [])}
    inner = dalia_inner(raw)
    names = {Path(n).stem: n for n in inner.namelist() if n.endswith(".pkl")}
    people = sorted(names, key=lambda p: int(p[1:]))

    def one(pid: str) -> tuple[dict, dict]:
        got, description, tables = person(inner, names[pid], pins, dataset)
        return description, tables

    return write_people(out, people, one, say, only)
