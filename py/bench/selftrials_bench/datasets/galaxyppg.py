"""GalaxyPPG (Park, Zheng and Lee, 2025): a Galaxy Watch 5's raw light signal for the open methods, the heart rate
selftrials works out from a Polar H10 chest strap's raw ECG as the reference, and the watch's and an Empatica E4's own
heart rate, all on the clocks the dataset stamps. `convert` writes each person as one paired recording, read from the
archive in place with every member checked against its pin, nothing resampled or filtered."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from ..files import Refused, read_member
from . import describe, device, iso, place_on, write_people
from .labels import Built, Keep, Rule, rows

ARCHIVE = "GalaxyPPG.zip"
POLAR_AHEAD_MS = 9 * 3600 * 1000  # the dataset's README: Polar's phoneTimestamp is "in UTC+9"
WATCH_HZ, ECG_HZ = 25, 130
WIDTH_MS = 8000  # one window: the activity log must span at least this
DETECTOR = "neurokit"  # Hamilton (2002) locks onto the strap's saturated stretches and finds almost no beats after them
WATCH_OK, WATCH_NOT_PPG = (0, 500), -999
HR_MEASURED = 1
LEFT_OUT = ("watch signal missing", "ECG missing", "too few beats", "an interval out of range", "an irregular interval")


class Held:
    """The archive, read in place: every member checked against its pin as it is read."""

    def __init__(self, raw: Path, dataset: dict):
        self.zip = zipfile.ZipFile(raw / ARCHIVE)
        self.pins = {m["path"]: m for m in dataset.get("members", [])}

    def has(self, name: str) -> bool:
        return name in self.zip.namelist()

    def table(self, name: str, columns: tuple[str, ...]) -> dict[str, list[str]]:
        """A member's CSV as columns of text, refused unless its header names exactly these columns."""
        text = read_member(self.zip, name, self.pins.get(name)).decode("utf-8")
        rows = csv.reader(io.StringIO(text))
        head = next(rows, None)
        if head is None or sorted(head) != sorted(columns):
            raise Refused(f"{name}: the columns are {head}, the dataset's README gives {list(columns)}")
        body = [r for r in rows if r]
        if any(len(r) != len(head) for r in body):
            raise Refused(f"{name}: a row does not have {len(head)} values")
        return {c: [r[head.index(c)] for r in body] for c in columns}

    def everyone(self) -> list[str]:
        return sorted({n.split("/")[1] for n in self.zip.namelist() if n.count("/") >= 2 and n.startswith("Dataset/P")})

    def people(self) -> list[str]:
        """Everyone with the watch's raw signal and the activity log; the dataset names P01 as having neither."""
        return [p for p in self.everyone() if self.has(f"Dataset/{p}/GalaxyWatch/PPG.csv") and self.has(f"Dataset/{p}/Event.csv")]


def whole(values: list[str], name: str) -> np.ndarray:
    try:
        return np.array([int(v) for v in values], np.int64)
    except ValueError:
        raise Refused(f"{name}: a value that should be a whole number is not one") from None


def numbers(values: list[str], name: str) -> np.ndarray:
    try:
        got = np.array([float(v) for v in values])
    except ValueError:
        raise Refused(f"{name}: a value that should be a number is not one") from None
    if not np.all(np.isfinite(got)):
        raise Refused(f"{name}: a value is not finite")
    return got


def rising(t: np.ndarray, name: str, strictly: bool = True) -> np.ndarray:
    d = np.diff(t)
    if len(t) < 2 or np.any(d <= 0 if strictly else d < 0):
        raise Refused(f"{name}: the stamps are not in order")
    return t


def protocol(held: Held, pid: str) -> tuple[int, int]:
    """The protocol's span in unix milliseconds: from the first event the activity log stamps to the last."""
    name = f"Dataset/{pid}/Event.csv"
    t = whole(held.table(name, ("timestamp", "session", "status"))["timestamp"], name)
    start, end = int(t.min()), int(t.max())
    if end - start < WIDTH_MS:
        raise Refused(f"{pid}: the activity log spans under one window")
    return start, end


def r_peaks(ecg: np.ndarray) -> np.ndarray:
    """R-peak sample indices by NeuroKit2's own default detector, cleaned as its ecg_process does for that method."""
    import neurokit2 as nk

    cleaned = nk.ecg_clean(ecg.astype(float), sampling_rate=ECG_HZ, method=DETECTOR)
    _, info = nk.ecg_peaks(cleaned, sampling_rate=ECG_HZ, method=DETECTOR, correct_artifacts=False)
    return np.unique(np.asarray(info["ECG_R_Peaks"], np.int64))


def window_means(t: np.ndarray, values: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """The mean of the values stamped in each [start, end), NaN where none is."""
    lo, hi = np.searchsorted(t, starts, "left"), np.searchsorted(t, ends, "left")
    sums = np.concatenate([[0.0], np.cumsum(values)])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(hi > lo, (sums[hi] - sums[lo]) / np.maximum(hi - lo, 1), np.nan)


# ---- the recording ----

STRAP, WATCH, BAND = "polar-h10", "samsung-galaxy-watch-5", "empatica-e4"
LABELS = {"heart-rate": Rule("heart-rate", f"{STRAP}.r-peaks", keep=(
    Keep(f"{STRAP}.ecg", "gaps", "ECG missing"), Keep(f"{WATCH}.ppg", "gaps", "watch signal missing")))}
LABELS["training-load"] = Rule("training-load", f"{STRAP}.r-peaks")


def meta(held: Held) -> dict[str, dict[str, str]]:
    cols = held.table("Dataset/Meta.csv", ("UID", "AGE", "GENDER", "TSST", "SSST", "GalaxyWatch"))
    return {uid: {"age": a, "sex": g, "side": s} for uid, a, g, s in zip(cols["UID"], cols["AGE"], cols["GENDER"], cols["GalaxyWatch"])}


def age_band(age: str) -> str | None:
    if not age.isdigit():
        return None
    low = int(age) // 5 * 5
    return f"{low}-{low + 4}"


def ibi_lists(values: list[str], name: str) -> list[list[int]]:
    try:
        out = [json.loads(v) if v else [] for v in values]
    except json.JSONDecodeError:
        raise Refused(f"{name}: an ibi list is not a JSON list") from None
    if not all(isinstance(x, list) and all(isinstance(i, int) for i in x) for x in out):
        raise Refused(f"{name}: an ibi list holds something other than whole numbers")
    return out


def by_time(t: np.ndarray, *cols: np.ndarray) -> tuple[np.ndarray, ...]:
    order = np.argsort(t, kind="stable")
    return (t[order], *(c[order] for c in cols))


def person(held: Held, pid: str, about: dict, dataset: dict, detect=None) -> tuple[dict, dict]:
    """One person's description and tables. Stamps are the dataset's own, moved to UTC: the strap's phone stamps less
    the nine hours its README gives, the watch's and the band's as they are. The strap's R-peaks, found in its raw ECG
    by NeuroKit2's own detector, are the heart-rate reference."""
    import pyarrow as pa
    from bodydata import recording

    p = f"Dataset/{pid}"
    start, end = protocol(held, pid)
    tables: dict = {}
    streams: list[dict] = []

    def add(entry: dict, table: dict) -> None:
        streams.append(entry)
        tables[entry["id"]] = pa.table(table)

    def stamped(t: np.ndarray, unit: str = "ms"):
        return recording.stamps(t, unit)

    name = f"{p}/PolarH10/IBI.csv"
    c = held.table(name, ("phoneTimestamp", "duration"))
    t, ms = by_time(whole(c["phoneTimestamp"], name) - POLAR_AHEAD_MS, numbers(c["duration"], name))
    closes, closing_ms = by_time(t + ms.astype(np.int64), ms)
    add({"id": f"{STRAP}.rr", "device": STRAP, "kind": "beat-intervals", "made_by": {"kind": "reference"}, "unit": "ms",
         "clock": "polar-phone", "note": "The strap's own beat-to-beat intervals as Polar Sensor Logger saved them. The logger "
         "stamps each at the beat that opens it; selftrials stamps each at the beat that closes it, the logger's stamp plus the interval."},
        {"t": stamped(closes), "ms": closing_ms})
    name = f"{p}/PolarH10/HR.csv"
    c = held.table(name, ("phoneTimestamp", "hr", "hrv"))
    t, hr = by_time(whole(c["phoneTimestamp"], name) - POLAR_AHEAD_MS, numbers(c["hr"], name))
    add({"id": f"{STRAP}.hr", "device": STRAP, "kind": "heart-rate", "made_by": {"kind": "reference"}, "unit": "bpm",
         "clock": "polar-phone", "grain_s": 1, "stamp": "end", "note": "The strap's own heart rate, about once a second. The "
         "span each value covers is not documented; one second, stamped at its end, is assumed. The README's unexplained hrv column is left out."},
        {"t": stamped(t), "value": hr})
    name = f"{p}/PolarH10/ECG.csv"
    c = held.table(name, ("phoneTimestamp", "sensorTimestamp", "ecg"))
    t = rising(whole(c["phoneTimestamp"], name) - POLAR_AHEAD_MS, name, strictly=False)
    ecg = numbers(c["ecg"], name)
    add({"id": f"{STRAP}.ecg", "device": STRAP, "kind": "ecg", "made_by": {"kind": "reference"}, "unit": "uV",
         "clock": "polar-phone", "rate_hz": ECG_HZ, "sensor": "ecg", "processing": "raw", "channels": [{"name": "ecg", "unit": "uV"}],
         "note": "Single-lead ECG. Samples arrive in packets and share the phone's stamp within one."},
        {"t": stamped(t), "ecg": ecg})
    peaks = (detect or r_peaks)(ecg)
    if len(peaks) and (peaks[0] < 0 or peaks[-1] >= len(t)):
        raise Refused(f"{name}: the detector gave an R-peak outside the recording")
    beats = t[peaks]
    add({"id": f"{STRAP}.r-peaks", "device": STRAP, "kind": "beat-intervals", "unit": "ms", "clock": "polar-phone",
         "made_by": {"kind": "algorithm", "name": f"neurokit2 ecg_peaks, method {DETECTOR}", "version": _version("neurokit2"),
                     "from": [f"{STRAP}.ecg"]},
         "note": "R-peaks found in the strap's raw ECG by NeuroKit2's own default detector, after its ecg_clean for that method, "
                 "each stamped at the ECG sample it falls on; the first peak opens the first interval and has no row of its own."},
        {"t": stamped(beats[1:]), "ms": np.diff(beats).astype(float)})
    name = f"{p}/PolarH10/ACC.csv"
    c = held.table(name, ("phoneTimestamp", "sensorTimestamp", "X", "Y", "Z"))
    t, x, y, z = by_time(whole(c["phoneTimestamp"], name) - POLAR_AHEAD_MS, *(numbers(c[k], name) for k in "XYZ"))
    add({"id": f"{STRAP}.motion", "device": STRAP, "kind": "motion", "made_by": {"kind": "reference"}, "unit": "mg",
         "clock": "polar-phone", "rate_hz": 200, "sensor": "imu"}, {"t": stamped(t), "x": x, "y": y, "z": z})

    watch_hr = f"{p}/GalaxyWatch/HR.csv"
    if held.has(watch_hr):
        c = held.table(watch_hr, ("dataReceived", "timestamp", "hr", "hrStatus", "ibi", "ibiStatus"))
        t, hr, status = by_time(whole(c["timestamp"], watch_hr), numbers(c["hr"], watch_hr), whole(c["hrStatus"], watch_hr))
        add({"id": f"{WATCH}.hr", "device": WATCH, "kind": "heart-rate", "made_by": {"kind": "as-sold"}, "unit": "bpm",
             "clock": "watch", "grain_s": 1, "stamp": "end", "status_ok": [HR_MEASURED],
             "note": "The watch's own heart rate, once a second. hrStatus 1 is the watch's code for a measured value; every "
                     "other code is kept as it was given. One second stamped at its end is assumed."},
            {"t": stamped(t), "value": hr, "status": status.astype(np.int32)})
        beats_t, beat_ms, flags = [], [], []
        for ts, ibi, ok in zip(whole(c["timestamp"], watch_hr), ibi_lists(c["ibi"], watch_hr), ibi_lists(c["ibiStatus"], watch_hr)):
            if len(ibi) != len(ok):
                raise Refused(f"{watch_hr}: an ibi list and its ibiStatus list differ in length")
            beats_t += (int(ts) + np.cumsum(ibi)).tolist() if ibi else []
            beat_ms += ibi
            flags += ok
        t, ms, status = by_time(np.array(beats_t, np.int64), np.array(beat_ms, float), np.array(flags, np.int32))
        add({"id": f"{WATCH}.ibi", "device": WATCH, "kind": "beat-intervals", "made_by": {"kind": "as-sold"}, "unit": "ms",
             "clock": "watch", "status_ok": [0],
             "note": "The watch sends its beat intervals in batches with no time per beat. selftrials places each batch's first "
                     "beat one interval after the batch's stamp and the rest end to end, so a beat's time is good to about a "
                     "second. ibiStatus 0 is the watch's code for a normal interval, -1 for an error."},
            {"t": stamped(t), "ms": ms, "status": status})
    name = f"{p}/GalaxyWatch/PPG.csv"
    c = held.table(name, ("dataReceived", "timestamp", "ppg", "status"))
    t, ppg, status = by_time(whole(c["timestamp"], name), numbers(c["ppg"], name), whole(c["status"], name))
    if strange := sorted(set(status.tolist()) - {*WATCH_OK, WATCH_NOT_PPG}):
        raise Refused(f"{name}: status {strange[0]}, which the dataset's README does not give for the PPG")
    add({"id": f"{WATCH}.ppg", "device": WATCH, "kind": "ppg", "made_by": {"kind": "as-sold"}, "unit": "channels",
         "clock": "watch", "rate_hz": WATCH_HZ, "status_ok": list(WATCH_OK), "sensor": "ppg", "processing": "raw",
         "channels": [{"name": "green", "unit": "adc", "light": "green"}],
         "note": "The green light's raw reading. Status 0 is a normal value and 500 a value from older watch software that "
                 "cannot report a status; -999 means another sensor had the light, and its value is not a reading."},
        {"t": stamped(t), "green": ppg, "status": status.astype(np.int32)})
    name = f"{p}/GalaxyWatch/ACC.csv"
    c = held.table(name, ("dataReceived", "timestamp", "x", "y", "z"))
    t, x, y, z = by_time(whole(c["timestamp"], name), *(numbers(c[k], name) for k in "xyz"))
    add({"id": f"{WATCH}.motion", "device": WATCH, "kind": "motion", "made_by": {"kind": "as-sold"}, "unit": "m/s2",
         "clock": "watch", "rate_hz": WATCH_HZ, "sensor": "imu"}, {"t": stamped(t), "x": x, "y": y, "z": z})
    name = f"{p}/GalaxyWatch/SkinTemp.csv"
    if held.has(name):
        c = held.table(name, ("dataReceived", "timestamp", "ambientTemp", "objectTemp", "status"))
        t, temp, status = by_time(whole(c["timestamp"], name), numbers(c["objectTemp"], name), whole(c["status"], name))
        add({"id": f"{WATCH}.skin-temperature", "device": WATCH, "kind": "skin-temperature", "made_by": {"kind": "as-sold"},
             "unit": "degC", "clock": "watch", "grain_s": 60, "stamp": "end", "status_ok": [0],
             "note": "The watch's objectTemp column, about once a minute; its ambientTemp is left out."},
            {"t": stamped(t), "value": temp, "status": status.astype(np.int32)})

    e4 = f"{p}/E4"
    name = f"{e4}/HR.csv"
    c = held.table(name, ("value", "timestamp"))
    t, hr = by_time(whole(c["timestamp"], name), numbers(c["value"], name))
    add({"id": f"{BAND}.hr", "device": BAND, "kind": "heart-rate", "made_by": {"kind": "as-sold"}, "unit": "bpm", "clock": "e4",
         "grain_s": 1, "stamp": "end", "note": "The band's own average heart rate, once a second, as the README gives it. One "
                                               "second stamped at its end is assumed."},
        {"t": stamped(t, "us"), "value": hr})
    name = f"{e4}/IBI.csv"
    c = held.table(name, ("timestamp", "duration"))
    t, us = by_time(whole(c["timestamp"], name), numbers(c["duration"], name))
    add({"id": f"{BAND}.ibi", "device": BAND, "kind": "beat-intervals", "made_by": {"kind": "as-sold"}, "unit": "ms",
         "clock": "e4", "note": "The band's own beat intervals, stamped at the beat that closes each."},
        {"t": stamped(t, "us"), "ms": us / 1000.0})
    name = f"{e4}/BVP.csv"
    c = held.table(name, ("value", "timestamp"))
    t, bvp = by_time(whole(c["timestamp"], name), numbers(c["value"], name))
    add({"id": f"{BAND}.bvp", "device": BAND, "kind": "ppg", "made_by": {"kind": "as-sold"}, "unit": "channels", "clock": "e4",
         "rate_hz": 64, "sensor": "ppg", "processing": "device-filtered", "channels": [{"name": "bvp", "unit": "relative", "light": None}],
         "note": "The band's blood volume pulse: its own processing of its green and red light, combined, not the raw light."},
        {"t": stamped(t, "us"), "bvp": bvp})
    name = f"{e4}/ACC.csv"
    c = held.table(name, ("x", "y", "z", "timestamp"))
    t, x, y, z = by_time(whole(c["timestamp"], name), *(numbers(c[k], name) for k in "xyz"))
    add({"id": f"{BAND}.motion", "device": BAND, "kind": "motion", "made_by": {"kind": "as-sold"}, "unit": "g/64", "clock": "e4",
         "rate_hz": 32, "sensor": "imu"}, {"t": stamped(t, "us"), "x": x, "y": y, "z": z})
    name = f"{e4}/TEMP.csv"
    c = held.table(name, ("value", "timestamp"))
    t, temp = by_time(whole(c["timestamp"], name), numbers(c["value"], name))
    add({"id": f"{BAND}.skin-temperature", "device": BAND, "kind": "skin-temperature", "made_by": {"kind": "as-sold"},
         "unit": "degC", "clock": "e4", "grain_s": 0.25, "stamp": "start"}, {"t": stamped(t, "us"), "value": temp})

    side = {"L": "left", "R": "right"}.get(about.get("side", ""))
    imu, light = {"id": "imu", "kind": "imu"}, {"id": "ppg", "kind": "ppg"}
    devices = [
        device(STRAP, "Polar H10", "Polar", "reference", "chest", place_on("chest"), "chest-strap",
               "Bluetooth stream to an Android phone", "Polar Sensor Logger", [{"id": "ecg", "kind": "ecg"}, imu]),
        device(WATCH, "Samsung Galaxy Watch 5", "Samsung", "device", f"{side} wrist" if side else "wrist, side not given",
               place_on("wrist", side), "watch", "Samsung's sensor SDK on the watch, sent to an Android phone",
               "GalaxyPPG Logger (github.com/Kaist-ICLab/GalaxyPPG-Logger)", [light, imu]),
        device(BAND, "Empatica E4", "Empatica", "device", "wrist, side not given", place_on("wrist"), "band",
               "Bluetooth to an Android phone, then the E4 cloud", "E4 Realtime", [light, imu, {"id": "temperature", "kind": "temperature"}]),
    ]
    clocks = [
        {"id": "polar-phone", "kind": "phone", "to_utc_ms": -POLAR_AHEAD_MS,
         "note": "The phone's stamps; the dataset's README says they are in UTC+9, so nine hours are taken off."},
        {"id": "watch", "kind": "device", "to_utc_ms": 0, "note": "The watch's own timestamp column, unix milliseconds."},
        {"id": "e4", "kind": "device", "to_utc_ms": 0, "note": "The band's own stamps, unix microseconds."},
    ]
    session = {"kind": "session", "start": iso(start * 1000), "end": iso(end * 1000), "tz_offset_min": 540, "setting": "lab",
               "note": "About an hour in a lab: rest, two stress tasks, typing, standing, walking, jogging and running. It runs "
                       "from the first to the last entry of the dataset's activity log. Not a night."}
    members = [m for m in held.pins.values() if m["path"].startswith(f"{p}/") or m["path"] == "Dataset/Meta.csv"]
    return describe(dataset, pid, person={"sex": {"F": "female", "M": "male"}.get(about.get("sex", "")), "age_band": age_band(about.get("age", ""))},
                    session=session, devices=devices, references={"heart-rate": STRAP}, clocks=clocks, streams=streams,
                    members=members, consent="Published by its authors under CC BY 4.0; selftrials holds no consent of its own from this person."), tables


def _version(package: str) -> str:
    from importlib.metadata import version

    return version(package)


def convert(raw: Path, out: Path, dataset: dict, say=print, only: list[str] | None = None, detect=None) -> list[Path]:
    """Every person with the watch's signal and the activity log, as data/bench/recordings/galaxyppg-2025/<person>/."""
    held = Held(raw, dataset)
    about = meta(held)
    return write_people(out, held.people(), lambda pid: person(held, pid, about.get(pid, {}), dataset, detect), say, only)


def about_labels(labels: Path, built: list[Built], recs: dict, dataset: dict) -> None:
    """reference.json: how many windows each rule left out, and the strap's own heart rate against the reference."""
    left, agree = dict.fromkeys(LEFT_OUT, 0), []
    for b in built:
        for why, n in b.reasons().items():
            left[why] += n
        t, cols, _ = rows(recs[b.pid], f"{STRAP}.hr")
        keep = b.scored
        strap = window_means(t, cols["value"], b.t_us[keep], b.end_us[keep])
        agree.append(np.abs(strap - b.value[keep])[np.isfinite(strap)])
    gaps = np.concatenate(agree) if agree else np.zeros(0)
    check = {"windows": int(len(gaps)), "mae_bpm": round(float(gaps.mean()), 4) if len(gaps) else None,
             "within_5_bpm": round(float(np.mean(gaps <= 5)), 4) if len(gaps) else None}
    (labels / "reference.json").write_text(json.dumps({"detector": f"neurokit2 {DETECTOR}", "left_out": left, "strap_agreement": check}, indent=2))
