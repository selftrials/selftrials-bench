"""Pulse Transit Time PPG (Mehrgardt, Khushi, Poon and Withana, 2022): 22 people, each sitting, walking on the spot and
running on the spot for about eight minutes, with two MAX30101 light sensors on the left index finger, one on the
fingertip (distal phalanx) and one on its base (proximal phalanx, where a ring sits), each reading red, infrared and
green light, and a 3-lead ECG whose R-peaks the authors found and checked by hand, all at 500 a second on one clock.

Each activity is its own recording, `<person>-<activity>`, with the person's id as its pseudonym, since the WFDB files
give no clock time and so no order between them. The files are read as published (WFDB format 212); each is checked
against its pin before it is read."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from ..files import Refused, safe_path
from . import NO_CLOCK, describe, device, iso, place_on, write_people
from .labels import Built, Keep, Rule

DATASET = "ptt-ppg-2022"
HZ = 500
ACTIVITIES = {"sit": "rest", "walk": "walk", "run": "run"}
SIGNALS = ("ecg", "pleth_1", "pleth_2", "pleth_3", "pleth_4", "pleth_5", "pleth_6", "lc_1", "lc_2", "temp_1", "temp_2",
           "temp_3", "a_x", "a_y", "a_z", "g_x", "g_y", "g_z")
# The page names pleth_1 and pleth_4 red and pleth_2 and pleth_5 infrared in one place, the other way round in another.
# In every sitting record red's pulse is 0.36 to 0.61 of infrared's relative to its level, as red's is at normal oxygen.
LIGHTS = {"distal": (("red", "pleth_1"), ("infrared", "pleth_2"), ("green", "pleth_3")),
          "proximal": (("red", "pleth_4"), ("infrared", "pleth_5"), ("green", "pleth_6"))}
ECG, PROXIMAL, DISTAL = "ptt-ecg", "ptt-proximal", "ptt-distal"
G = 9.80665
LABELS = {"heart-rate": Rule("heart-rate", f"{ECG}.r-peaks", keep=(
    Keep(f"{ECG}.ecg", "gaps", "ECG missing"), Keep(f"{PROXIMAL}.ppg", "gaps", "light signal missing")))}
LABELS["training-load"] = Rule("training-load", f"{ECG}.r-peaks")
LEFT_OUT = ("ECG missing", "light signal missing", "too few beats", "an interval out of range", "an irregular interval")


def read_pinned(raw: Path, pin: dict | None, name: str) -> bytes:
    """A published file's bytes, refused unless they equal its pin."""
    if not pin:
        raise Refused(f"{name} has no pin in the dataset file")
    data = safe_path(raw, pin["path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != pin["sha256"] or len(data) != pin["bytes"]:
        raise Refused(f"{name} does not match its pinned sha256 and size")
    return data


class Header:
    """A WFDB header: the record's rate and length, each signal's gain, baseline and unit, and the authors' numerics."""

    def __init__(self, text: str, name: str):
        lines = [x for x in text.splitlines() if x.strip()]
        head = lines[0].split()
        if len(head) < 4 or int(head[1]) != len(SIGNALS) or float(head[2]) != HZ:
            raise Refused(f"{name}: not {len(SIGNALS)} signals at {HZ} a second")
        self.n = int(head[3])
        self.gain, self.base, self.unit = {}, {}, {}
        for line in lines[1:1 + len(SIGNALS)]:
            p = line.split()
            got = re.fullmatch(r"([0-9.eE+-]+)\((-?\d+)\)/(.+)", p[2])
            if p[1] != "212" or not got:
                raise Refused(f"{name}: a signal is not stored as format 212 with a gain and baseline")
            self.gain[p[-1]], self.base[p[-1]], self.unit[p[-1]] = float(got[1]), int(got[2]), got[3]
        if list(self.gain) != list(SIGNALS):
            raise Refused(f"{name}: the signals are {list(self.gain)}, the dataset's page gives {list(SIGNALS)}")
        self.info = dict(re.findall(r"<([a-z_0-9]+)>: (\S+)", " ".join(x for x in lines if x.startswith("#"))))


def samples(data: bytes, n: int, name: str) -> np.ndarray:
    """Format 212: two 12-bit two's-complement samples in every three bytes, the signals interleaved frame by frame."""
    need = n * len(SIGNALS) * 3 // 2
    if len(data) != need:
        raise Refused(f"{name}: {len(data)} bytes, and {n} frames of {len(SIGNALS)} signals take {need}")
    b = np.frombuffer(data, np.uint8).reshape(-1, 3).astype(np.int32)
    v = np.empty(len(b) * 2, np.int32)
    v[0::2] = b[:, 0] | ((b[:, 1] & 0x0F) << 8)
    v[1::2] = b[:, 2] | ((b[:, 1] & 0xF0) << 4)
    v[v > 2047] -= 4096
    return v.reshape(n, len(SIGNALS))


def beats(data: bytes, name: str) -> np.ndarray:
    """The sample numbers of a WFDB annotation file's beats; any annotation other than a normal beat is refused."""
    w = np.frombuffer(data[: len(data) // 2 * 2], "<u2").astype(np.int64)
    out, t, i = [], 0, 0
    while i < len(w):
        code, value = int(w[i] >> 10), int(w[i] & 0x3FF)
        if code == 0 and value == 0:
            break
        if code == 59:  # SKIP: the next two words hold a longer step
            t += (int(w[i + 1]) << 16) | int(w[i + 2])
            i += 3
            continue
        if code != 1:
            raise Refused(f"{name}: an annotation of code {code}; the dataset marks only R-peaks of normal beats")
        t += value
        out.append(t)
        i += 1
    got = np.array(out, np.int64)
    if len(got) < 2 or np.any(np.diff(got) <= 0):
        raise Refused(f"{name}: the R-peaks are not in order")
    return got


def people(dataset: dict) -> list[str]:
    """`<person>-<activity>` for every record the pins hold all three files of."""
    paths = {f["path"] for f in dataset.get("files", [])}
    found = {p[:-4] for p in paths if re.fullmatch(r"s\d+_(sit|walk|run)\.hea", p)}
    whole = [r for r in found if {f"{r}.hea", f"{r}.dat", f"{r}.atr"} <= paths]
    return sorted((r.replace("_", "-") for r in whole), key=lambda k: (int(k[1:].split("-")[0]), list(ACTIVITIES).index(k.split("-")[1])))


def person(raw: Path, key: str, dataset: dict) -> tuple[dict, dict]:
    """One person's activity: the ECG and its checked R-peaks, both finger sensors' three lights, and the fingertip's
    motion, stamped at each sample's place in the record from a stand-in midnight."""
    import pyarrow as pa
    from bodydata import recording

    pins = {f["path"]: f for f in dataset.get("files", [])}
    rec = key.replace("-", "_")
    pid, activity = key.split("-")
    head = Header(read_pinned(raw, pins.get(f"{rec}.hea"), f"{rec}.hea").decode("ascii"), f"{rec}.hea")
    adu = samples(read_pinned(raw, pins.get(f"{rec}.dat"), f"{rec}.dat"), head.n, f"{rec}.dat")
    physical = lambda s: (adu[:, SIGNALS.index(s)] - head.base[s]) / head.gain[s]  # noqa: E731
    if head.info.get("activity") != activity:
        raise Refused(f"{rec}.hea: its activity is {head.info.get('activity')!r}, not {activity}")
    peaks = beats(read_pinned(raw, pins.get(f"{rec}.atr"), f"{rec}.atr"), f"{rec}.atr")
    if peaks[-1] >= head.n:
        raise Refused(f"{rec}.atr: an R-peak after the record's end")
    t = recording.stamps(np.arange(head.n, dtype=np.int64) * (10 ** 6 // HZ), "us")
    motion = np.column_stack([physical(a) for a in ("a_x", "a_y", "a_z")])
    if not 5 < float(np.median(np.linalg.norm(motion, axis=1))) < 15:
        raise Refused(f"{rec}: the acceleration's median size is far from 9.8, so it is not in m/s2")
    tables = {f"{ECG}.ecg": pa.table({"t": t, "ecg": physical("ecg")}),
              f"{ECG}.r-peaks": pa.table({"t": recording.stamps(peaks[1:] * (10 ** 6 // HZ), "us"), "ms": np.diff(peaks) * 1000.0 / HZ})}
    streams = [
        {"id": f"{ECG}.ecg", "device": ECG, "kind": "ecg", "made_by": {"kind": "reference"}, "unit": "mV", "clock": "rig",
         "rate_hz": HZ, "sensor": "ecg", "processing": "raw", "channels": [{"name": "ecg", "unit": "mV"}],
         "note": "The AD8232's 3-lead ECG as the 12-bit WFDB file stores it."},
        {"id": f"{ECG}.r-peaks", "device": ECG, "kind": "beat-intervals", "made_by": {"kind": "reference"}, "unit": "ms",
         "clock": "rig", "note": "The R-peaks in the record's annotation file, which the authors found automatically and "
         "checked by hand, each stamped at its ECG sample; the first opens the first interval and has no row of its own."}]
    for part, dev in (("proximal", PROXIMAL), ("distal", DISTAL)):
        tables[f"{dev}.ppg"] = pa.table({"t": t, **{light: physical(s) for light, s in LIGHTS[part]}})
        streams.append({"id": f"{dev}.ppg", "device": dev, "kind": "ppg", "made_by": {"kind": "as-sold"}, "unit": "channels",
                        "clock": "rig", "rate_hz": HZ, "sensor": "ppg", "processing": "raw", "polarity": "pulse-down",
                        "channels": [{"name": light, "unit": "adc", "light": light} for light, _ in LIGHTS[part]],
                        "note": "The sensor's unfiltered readings in its own counts, as the 12-bit WFDB file stores them: to "
                                "within a third of a count for green and, where a record's range is wide, to within about "
                                "two and a half counts for red and infrared."})
        tables[f"{dev}.motion"] = pa.table({"t": t, **{c: motion[:, i] for i, c in enumerate("xyz")}})
        streams.append({"id": f"{dev}.motion", "device": dev, "kind": "motion", "made_by": {"kind": "as-sold"}, "unit": "m/s2",
                        "clock": "rig", "rate_hz": HZ, "sensor": "imu",
                        "note": "The rig's one IMU (MPU-9250), on the fingertip beside the distal sensor, 4 cm from the "
                                "proximal one; both sensors carry it. The files say g, and the values are in m/s2."})
    tables[f"{ECG}.activity"] = pa.table({"t": recording.stamps([0], "us"), "end": recording.stamps([head.n * (10 ** 6 // HZ)], "us"),
                                          "condition": [ACTIVITIES[activity]], "words": [activity]})
    streams.append({"id": f"{ECG}.activity", "device": ECG, "kind": "condition", "made_by": {"kind": "reference"},
                    "unit": "condition", "clock": "rig", "note": "The record's activity as its file name and header give it."})
    finger = lambda part, dev: device(  # noqa: E731
        dev, f"Maxim Integrated MAX30101 on the {part} phalanx", "Maxim Integrated", "device",
        f"left index finger, {'base' if part == 'proximal' else 'first'} segment, palmar side",
        place_on("finger", "left", detail=f"{part} phalanx of the index finger, palmar side"), "clip",
        "the authors' own Cortex-M4 logger", "the authors' logger", [{"id": "ppg", "kind": "ppg"}, {"id": "imu", "kind": "imu"}])
    devices = [device(ECG, "AD8232 ECG amplifier, 3 leads", "Analog Devices", "reference", "chest", place_on("chest"),
                      "research-logger", "the authors' own Cortex-M4 logger", "the authors' logger", [{"id": "ecg", "kind": "ecg"}]),
               finger("proximal", PROXIMAL), finger("distal", DISTAL)]
    clocks = [{"id": "rig", "kind": "logger", "to_utc_ms": 0, "note": NO_CLOCK + " Every sensor was read by one "
               "microcontroller within the same 2 ms, so the record has one clock."}]
    session = {"kind": "session", "start": iso(0), "end": iso(head.n * (10 ** 6 // HZ)), "tz_offset_min": 0, "setting": "lab",
               "note": {"sit": "Sitting.", "walk": "Walking on the spot.", "run": "Running on the spot."}[activity]
               + " The three activities came in a random order the files don't give."}
    members = [pins[f"{rec}.{x}"] for x in ("hea", "dat", "atr")]
    return describe(dataset, key, person={"pseudonym": pid, "sex": head.info.get("gender") if head.info.get("gender") in ("female", "male") else None,
                                          "age_band": None},
                    session=session, devices=devices, references={"heart-rate": ECG}, clocks=clocks, streams=streams,
                    members=members, consent="Published by its authors on PhysioNet under the Open Database License 1.0; "
                                             "selftrials holds no consent of its own from this person."), tables


def convert(raw: Path, out: Path, dataset: dict, say=print, only: list[str] | None = None) -> list[Path]:
    return write_people(out, people(dataset), lambda key: person(raw, key, dataset), say, only)


def about_labels(labels: Path, built: list[Built], recs: dict, dataset: dict) -> None:
    """reference.json: how many windows each rule left out, per activity."""
    left = {a: dict.fromkeys(LEFT_OUT, 0) for a in ACTIVITIES}
    for b in built:
        for why, n in b.reasons().items():
            left[b.pid.split("-")[1]][why] += n
    (labels / "reference.json").write_text(json.dumps({"beats": "the authors' hand-checked R-peaks", "left_out": left}, indent=2))
