"""ScientISST MOVE (Areias Saraiva et al., 2024): about 37 minutes of everyday moves, running among them, with a chest
ECG at 500 a second, a PPG on the left index finger at 500 a second and an Empatica E4's PPG on the left wrist at 64.

Each person is written as two recordings, one per light sensor, so every heart-rate method is scored on each and the
results split by where the light sensor sat: `<code>-finger` and `<code>-wrist`, each holding the chest ECG, the
reference worked out from it and the activities the authors marked. Both carry the person's code as their pseudonym,
which scoring counts people by. The archive is read in place and never unpacked; every member is checked against its pin."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from ..files import Refused, read_member
from . import describe, device, iso, place_on, write_people
from .labels import Built, Keep, Rule

DATASET = "scientisst-move-2024"
PREFIX = "scientisst-move-annotated-wearable-multimodal-biosignals-recorded-during-everyday-life-activities-in-naturalistic-environments-1.0.1/"
ARCHIVE = "scientisst-move-biosignals-1.0.1.zip"
CHEST, FINGER, BAND = "scientisst-chest", "scientisst-forearm", "empatica-e4"
FILES = {CHEST: "scientisst_chest.edf", FINGER: "scientisst_forearm.edf", BAND: "empatica.edf"}
PARTS = {"finger": FINGER, "wrist": BAND}
ECG_LABEL, ECG_HZ = "ecg:gel", 500
DETECTOR = "neurokit"
DAY0_US = 946_684_800 * 10 ** 6  # 2000-01-01T00:00:00Z: the authors moved every recording's start to this midnight
SAME_EVENT_S = 0.002  # a file's marks may sit no further than this from the chest's once its start is moved
CONDITIONS = {"baseline": "rest", "lift": "household", "greetings": "other", "gesticulate": "sedentary", "jumps": "other",
              "walk": "walk", "run": "run", "sprint": "run"}
STREAMS = {"finger": f"{FINGER}.ppg", "wrist": f"{BAND}.bvp"}
LABELS = {"heart-rate": Rule("heart-rate", f"{CHEST}.r-peaks", keep=(
    Keep(f"{CHEST}.ecg", "gaps", "ECG missing"),
    Keep(f"{CHEST}.activities", "spans", "outside the marked activities"),
    Keep(STREAMS["finger"], "gaps", "light signal missing", when_held=True),
    Keep(STREAMS["wrist"], "gaps", "light signal missing", when_held=True)))}
LEFT_OUT = ("ECG missing", "outside the marked activities", "light signal missing", "too few beats", "an interval out of range",
            "an irregular interval")


class Edf:
    """One EDF+C file read from its bytes: the start in whole seconds after midnight, each channel's rate and physical
    values, and the annotations as (onset s, duration s, text). Bytes after the last whole data record, fewer than one
    record, are left unread; the E4's files end with such a cut-off record."""

    def __init__(self, data: bytes, name: str):
        if data[:8].strip() != b"0" or len(data) < 256:
            raise Refused(f"{name} is not an EDF file")
        if not data[192:236].decode("latin-1").startswith("EDF+C"):
            raise Refused(f"{name} is not continuous EDF+ (EDF+C)")
        ns = int(data[252:256])
        sig = data[256:256 + 256 * ns]
        field = lambda off, w: [sig[off * ns + i * w:off * ns + (i + 1) * w].decode("latin-1").strip() for i in range(ns)]  # noqa: E731
        cuts = np.cumsum([0, 16, 80, 8, 8, 8, 8, 8, 80])
        self.labels = field(0, 16)
        pmin, pmax, dmin, dmax = (np.array([float(v) for v in field(cuts[k], 8)]) for k in (3, 4, 5, 6))
        nsamp = np.array([int(v) for v in field(cuts[8], 8)])
        records, seconds = int(data[236:244]), float(data[244:252])
        if seconds != 1.0:
            raise Refused(f"{name}: its data records last {seconds} s, not the 1 s every file of the dataset has")
        h, m, s = (int(x) for x in data[176:184].decode().split("."))
        self.start_s = h * 3600 + m * 60 + s
        base, per = 256 + 256 * ns, int(nsamp.sum()) * 2
        if base + records * per > len(data) or len(data) - base - records * per >= per:
            raise Refused(f"{name}: its header gives {records} records, and the file holds {(len(data) - base) / per:.2f}")
        block = np.frombuffer(data[base:base + records * per], "<i2").reshape(records, -1)
        at = np.concatenate([[0], np.cumsum(nsamp)])
        self.rate, self.values = {}, {}
        for i, label in enumerate(self.labels):
            if label == "EDF Annotations":
                self.events = self._annotations(block[:, at[i]:at[i + 1]].tobytes(), name)
                continue
            gain = (pmax[i] - pmin[i]) / (dmax[i] - dmin[i])
            self.rate[label] = float(nsamp[i])
            self.values[label] = (block[:, at[i]:at[i + 1]].ravel().astype(np.float64) - dmin[i]) * gain + pmin[i]
        if "EDF Annotations" not in self.labels:
            raise Refused(f"{name} has no annotations channel")

    @staticmethod
    def _annotations(raw: bytes, name: str) -> list[tuple[float, float, str]]:
        out = []
        for tal in raw.split(b"\x00"):
            if not tal:
                continue
            parts = tal.decode("latin-1").split("\x14")
            onset, _, duration = parts[0].partition("\x15")
            for text in (p for p in parts[1:] if p):
                try:
                    out.append((float(onset), float(duration or 0), text))
                except ValueError:
                    raise Refused(f"{name}: an annotation's onset or duration is not a number") from None
        return out

    def channel(self, label: str, name: str) -> np.ndarray:
        if self.labels.count(label) != 1:
            raise Refused(f"{name}: {label!r} is not exactly one of its channels")
        return self.values[label]


def shift_onto(chest: Edf, other: Edf, name: str) -> tuple[float, int]:
    """Seconds to add to `other`'s start to put it on the chest's clock, and how many marks agree on it. The headers
    give whole seconds; the marks, set on all three devices at the same moments, give the fraction. With no mark in
    common, the headers' whole seconds stand."""
    mine = {text: on for on, _, text in chest.events}
    pairs = [(chest.start_s + mine[text]) - (other.start_s + on) for on, _, text in other.events if text in mine]
    if not pairs:
        return 0.0, 0
    if max(pairs) - min(pairs) > SAME_EVENT_S:
        raise Refused(f"{name}: its marks sit {max(pairs) - min(pairs):.3f} s apart from the chest's from one mark to the next")
    return float(np.median(pairs)), len(pairs)


def condition(text: str) -> str:
    return next((v for k, v in CONDITIONS.items() if text == k or text.startswith(f"{k}_") or text.startswith(f"{k}-")), "other")


def r_peaks(ecg: np.ndarray) -> np.ndarray:
    """R-peak sample indices by NeuroKit2's own default detector, cleaned as its ecg_process does for that method."""
    import neurokit2 as nk

    cleaned = nk.ecg_clean(ecg.astype(float), sampling_rate=ECG_HZ, method=DETECTOR)
    _, info = nk.ecg_peaks(cleaned, sampling_rate=ECG_HZ, method=DETECTOR, correct_artifacts=False)
    return np.unique(np.asarray(info["ECG_R_Peaks"], np.int64))


class Held:
    def __init__(self, raw: Path, dataset: dict):
        self.zip = zipfile.ZipFile(raw / ARCHIVE)
        self.pins = {m["path"]: m for m in dataset.get("members", [])}

    def path(self, code: str, dev: str) -> str:
        return f"{PREFIX}{code}/{FILES[dev]}"

    def has(self, code: str, dev: str) -> bool:
        return self.path(code, dev) in self.zip.namelist()

    def edf(self, code: str, dev: str) -> Edf:
        name = self.path(code, dev)
        return Edf(read_member(self.zip, name, self.pins.get(name)), name)

    def about(self) -> dict[str, dict]:
        name = f"{PREFIX}subject-info.csv"
        table = list(csv.DictReader(io.StringIO(read_member(self.zip, name, self.pins.get(name)).decode("utf-8"))))
        if not table or set(table[0]) != {"Subject Code", "Age", "Sex", "Clinical History"}:
            raise Refused(f"{name}: its columns are not the ones the dataset's page gives")
        return {r["Subject Code"]: r for r in table}

    def people(self) -> list[str]:
        """`<code>-finger` and `<code>-wrist` for each person whose archive holds that light sensor's file."""
        return sorted(f"{code}-{part}" for code in self.about() for part, dev in PARTS.items()
                      if self.has(code, CHEST) and self.has(code, dev))


def age_band(age: str) -> str | None:
    if not age.isdigit():
        return None
    low = int(age) // 5 * 5
    return f"{low}-{low + 4}"


def person(held: Held, key: str, about: dict, dataset: dict, detect=None) -> tuple[dict, dict]:
    """One person's recording for one light sensor, on the chest's clock: the chest ECG and its R-peaks, the marked
    activities, and the sensor's own signals, its start moved by the shared marks."""
    import pyarrow as pa
    from bodydata import recording

    code, part = key.rsplit("-", 1)
    dev = PARTS[part]
    chest, other = held.edf(code, CHEST), held.edf(code, dev)
    shift, agreeing = shift_onto(chest, other, held.path(code, dev))
    stamps = lambda start_s, n, hz: recording.stamps(DAY0_US + np.round((start_s + np.arange(n) / hz) * 1e6).astype(np.int64), "us")  # noqa: E731
    ecg = chest.channel(ECG_LABEL, held.path(code, CHEST))
    t_ecg = stamps(chest.start_s, len(ecg), ECG_HZ)
    peaks = (detect or r_peaks)(ecg)
    beats = t_ecg.cast("int64").to_numpy()[peaks]
    tables = {f"{CHEST}.ecg": pa.table({"t": t_ecg, "ecg": ecg}),
              f"{CHEST}.r-peaks": pa.table({"t": recording.stamps(beats[1:], "us"), "ms": np.diff(beats) / 1000.0})}
    streams = [
        {"id": f"{CHEST}.ecg", "device": CHEST, "kind": "ecg", "made_by": {"kind": "reference"}, "unit": "mV", "clock": "chest",
         "rate_hz": ECG_HZ, "sensor": "ecg", "processing": "raw", "channels": [{"name": "ecg", "unit": "mV"}],
         "note": "The gel-electrode ECG (Lead I, ground on the left iliac crest), the file's ecg:gel channel. The dry textile "
                 "ECG beside it, with no ground, is left out."},
        {"id": f"{CHEST}.r-peaks", "device": CHEST, "kind": "beat-intervals", "unit": "ms", "clock": "chest",
         "made_by": {"kind": "algorithm", "name": f"neurokit2 ecg_peaks, method {DETECTOR}", "version": _version("neurokit2"),
                     "from": [f"{CHEST}.ecg"]},
         "note": "R-peaks found in the gel ECG by NeuroKit2's own default detector (Makowski et al. 2021, Behav Res Methods "
                 "53:1689) after its ecg_clean for that method, each stamped at its ECG sample; the first opens the first interval."}]
    marks = chest.events or [(on + other.start_s + shift - chest.start_s, d, text) for on, d, text in other.events]
    marks = sorted((chest.start_s + on, chest.start_s + on + d, text) for on, d, text in marks if d > 0)
    if not marks:
        raise Refused(f"{key}: no file marks an activity")
    tables[f"{CHEST}.activities"] = pa.table({"t": recording.stamps([DAY0_US + round(a * 1e6) for a, _, _ in marks], "us"),
                                              "end": recording.stamps([DAY0_US + round(b * 1e6) for _, b, _ in marks], "us"),
                                              "condition": [condition(w) for _, _, w in marks], "words": [w for _, _, w in marks]})
    streams.append({"id": f"{CHEST}.activities", "device": CHEST, "kind": "condition", "made_by": {"kind": "reference"},
                    "unit": "condition", "clock": "chest", "note": "The activities the authors marked from the E4's button "
                    "presses, with their own words; the chest file's marks, or the light sensor's file's where the chest's has none."})
    start = other.start_s + shift
    if part == "finger":
        ppg = other.channel("ppg:finger", held.path(code, dev))
        tables[STREAMS[part]] = pa.table({"t": stamps(start, len(ppg), other.rate["ppg:finger"]), "finger": ppg})
        streams.append({"id": STREAMS[part], "device": dev, "kind": "ppg", "made_by": {"kind": "as-sold"}, "unit": "channels",
                        "clock": "forearm", "rate_hz": other.rate["ppg:finger"], "sensor": "ppg", "processing": "raw",
                        "channels": [{"name": "finger", "unit": "relative", "light": None}],
                        "note": "The finger sensor's 12-bit reading, scaled by the file to -1 to 1. The sensor's light colour is not given."})
        sensors = [{"id": "ppg", "kind": "ppg"}]
        dev_entry = device(dev, "ScientISST Sense (forearm unit), finger PPG", "ScientISST", "device", "left index finger",
                           place_on("finger", "left"), "research-logger", "the ScientISST board's own recording, synchronised "
                           "by the authors in LTBio", "LTBio", sensors)
    else:
        bvp = other.channel("ppg:wrist", held.path(code, dev))
        tables[STREAMS[part]] = pa.table({"t": stamps(start, len(bvp), other.rate["ppg:wrist"]), "bvp": bvp})
        streams.append({"id": STREAMS[part], "device": dev, "kind": "ppg", "made_by": {"kind": "as-sold"}, "unit": "channels",
                        "clock": "e4", "rate_hz": other.rate["ppg:wrist"], "sensor": "ppg", "processing": "device-filtered",
                        "channels": [{"name": "bvp", "unit": "relative", "light": None}],
                        "note": "The band's blood volume pulse, its own processing of its green and red light, scaled by the file to -1 to 1."})
        axes = {a: other.channel(f"acc_e4:{a}", held.path(code, dev)) for a in "xyz"}
        tables[f"{BAND}.motion"] = pa.table({"t": stamps(start, len(axes["x"]), other.rate["acc_e4:x"]), **axes})
        streams.append({"id": f"{BAND}.motion", "device": BAND, "kind": "motion", "made_by": {"kind": "as-sold"}, "unit": "g",
                        "clock": "e4", "rate_hz": other.rate["acc_e4:x"], "sensor": "imu"})
        dev_entry = device(BAND, "Empatica E4", "Empatica", "device", "left wrist", place_on("wrist", "left"), "band",
                           "the E4's own recording, synchronised by the authors in LTBio", "LTBio",
                           [{"id": "ppg", "kind": "ppg"}, {"id": "imu", "kind": "imu"}])
    devices = [device(CHEST, "ScientISST Sense (chest unit)", "ScientISST", "reference", "chest", place_on("chest"),
                      "research-logger", "the ScientISST board's own recording", "LTBio", [{"id": "ecg", "kind": "ecg"}]), dev_entry]
    how = (f"{agreeing} marks shared with the chest's file give the fraction of a second" if agreeing
           else "no mark is shared with the chest's file, so the headers' whole seconds stand, good to about a second")
    clocks = [{"id": "chest", "kind": "logger", "to_utc_ms": 0, "note": "The chest file's start, in whole seconds after the "
               "midnight of 2000-01-01 the authors moved every recording to, then its samples at 500 a second. Not a real date."},
              {"id": "forearm" if part == "finger" else "e4", "kind": "logger" if part == "finger" else "device", "to_utc_ms": 0,
               "note": f"This file's start moved by {shift:+.3f} s onto the chest's clock: {how}."}]
    session = {"kind": "session", "start": iso(DAY0_US + round(marks[0][0] * 1e6)), "end": iso(DAY0_US + round(max(b for _, b, _ in marks) * 1e6)),
               "tz_offset_min": 0, "setting": "free-living",
               "note": "From the first marked activity to the last: lifting a chair, greetings, talking with the hands, jumps, "
                       "walks and a run outdoors, each as the person did them. Windows outside the marks are not scored."}
    members = [held.pins[n] for n in (held.path(code, CHEST), held.path(code, dev), f"{PREFIX}subject-info.csv")]
    return describe(dataset, key, person={"pseudonym": code, "sex": {"F": "female", "M": "male"}.get(about.get("Sex", "")),
                                          "age_band": age_band(about.get("Age", ""))},
                    session=session, devices=devices, references={"heart-rate": CHEST}, clocks=clocks, streams=streams,
                    members=members, consent="Published by its authors under CC BY 4.0; selftrials holds no consent of its own "
                                             "from this person."), tables


def _version(package: str) -> str:
    from importlib.metadata import version

    return version(package)


def convert(raw: Path, out: Path, dataset: dict, say=print, only: list[str] | None = None, detect=None) -> list[Path]:
    held = Held(raw, dataset)
    about = held.about()
    return write_people(out, held.people(), lambda key: person(held, key, about[key.rsplit("-", 1)[0]], dataset, detect), say, only)


def about_labels(labels: Path, built: list[Built], recs: dict, dataset: dict) -> None:
    """reference.json: how many windows each rule left out, per light sensor."""
    left = {part: dict.fromkeys(LEFT_OUT, 0) for part in PARTS}
    for b in built:
        for why, n in b.reasons().items():
            left[b.pid.rsplit("-", 1)[1]][why] += n
    (labels / "reference.json").write_text(json.dumps({"detector": f"neurokit2 {DETECTOR}", "left_out": left}, indent=2))
