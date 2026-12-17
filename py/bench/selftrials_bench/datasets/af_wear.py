"""Two atrial fibrillation (AF) datasets scored from a signal itself rather than from beats: MIMIC PERform AF (Charlton
et al. 2022; 35 intensive-care patients, 20 minutes each of fingertip light and lead II ECG from the bedside monitor at
125 a second, each patient's recording AF or not AF as a whole; its ECG is scaled, not in
millivolts, so only the light is kept) and the PhysioNet/CinC Challenge 2017 training set
(Clifford et al. 2017; 8,528 single-lead ECGs of 9 to 61 seconds from AliveCor's handheld recorder at 300 a second,
each labelled normal, AF, other rhythm or too noisy by the challenge's experts, revised labels v3).

Both are read straight out of their pinned zip archives and never unpacked. Each recording's label becomes one
`rhythm` span on the reference device running the whole recording. MIMIC PERform's recordings are named by the
original MIMIC-III subject id from its `_fix.txt`, never by the archive's own af/non_af file names, so nothing in a view
says which group a person is in."""

from __future__ import annotations

import csv
import functools
import io
import re
import zipfile
from pathlib import Path

import numpy as np

from ..files import Refused, read_member, safe_path
from . import EPOCH, NO_CLOCK, describe, device, iso, place_on, write_people
from .labels import Keep, Rule

MIMIC, CINC = "mimic-perform-af-2022", "cinc-2017"
REF, FINGER, HANDHELD = "rhythm-label", "bedside-finger", "alivecor-ecg"
MIMIC_HZ, CINC_HZ = 125, 300
GROUPS = {"mimic_perform_af_csv.zip": ("af", "atrial-fibrillation", "AF"),
          "mimic_perform_non_af_csv.zip": ("non_af", "other", "non-AF")}
CINC_RHYTHMS = {"N": "sinus", "A": "atrial-fibrillation", "O": "other", "~": "noise"}
CINC_WORDS = {"N": "normal rhythm", "A": "atrial fibrillation", "O": "other rhythm", "~": "too noisy to classify"}
NO_LIGHT = "light signal missing"
LABELS = {"af": Rule("af", f"{REF}.rhythm", keep=(Keep(f"{FINGER}.ppg", "gaps", NO_LIGHT, when_held=True),), digits=0)}


def _pins(dataset: dict) -> dict[str, dict]:
    return {f["path"]: f for f in [*dataset.get("files", []), *dataset.get("members", [])]}


def mimic_index(raw: Path, dataset: dict) -> dict[str, tuple[str, str, str]]:
    """Each MIMIC-III subject id to (archive, its _data.csv member, group), from the pinned _fix.txt files."""
    pins, out = _pins(dataset), {}
    for archive, (group, _, _) in GROUPS.items():
        with zipfile.ZipFile(safe_path(raw, archive)) as z:
            for name in sorted(n for n in z.namelist() if n.endswith("_fix.txt")):
                text = read_member(z, name, pins.get(name)).decode("utf-8")
                got = re.search(r"Original Subject ID: (p\d+)", text)
                if not got or "Sampling frequency: 125 Hz" not in text:
                    raise Refused(f"{name}: no subject id, or not 125 a second")
                if got[1] in out:
                    raise Refused(f"{name}: subject {got[1]} appears twice")
                out[got[1]] = (archive, name.replace("_fix.txt", "_data.csv"), group)
    return out


def mimic_signals(text: str, name: str) -> tuple[np.ndarray, np.ndarray]:
    """The Time and PPG columns of a _data.csv as sample numbers and values, NaN where a value is missing."""
    rows = list(csv.reader(io.StringIO(text)))
    if rows[0][:3] != ["Time", "PPG", "ECG"]:
        raise Refused(f"{name}: columns {rows[0]}, not Time, PPG, ECG")
    vals = np.array([[float(x) if x not in ("", "NaN") else np.nan for x in r[:2]] for r in rows[1:]])
    k = np.round(vals[:, 0] * MIMIC_HZ).astype(np.int64)
    if np.any(np.abs(vals[:, 0] * MIMIC_HZ - k) > 1e-3) or np.any(np.diff(k) != 1) or k[0] != 0:
        raise Refused(f"{name}: the Time column is not every 1/125 s from 0")
    return k, vals[:, 1:]


def mimic_person(raw: Path, pid: str, dataset: dict) -> tuple[dict, dict]:
    import pyarrow as pa
    from bodydata import recording

    pins = _pins(dataset)
    archive, member, group = mimic_index(raw, dataset)[pid]
    _, rhythm, word = GROUPS[archive]
    with zipfile.ZipFile(safe_path(raw, archive)) as z:
        k, vals = mimic_signals(read_member(z, member, pins.get(member)).decode("utf-8"), member)
    end = int(k[-1] + 1) * (10 ** 6 // MIMIC_HZ)
    us = k * (10 ** 6 // MIMIC_HZ)
    ok = np.isfinite(vals[:, 0])
    tables = {f"{FINGER}.ppg": pa.table({"t": recording.stamps(us[ok], "us"), "ppg": vals[ok, 0]})}
    streams = [{"id": f"{FINGER}.ppg", "device": FINGER, "kind": "ppg", "made_by": {"kind": "as-sold"}, "unit": "channels",
                "clock": "monitor", "rate_hz": MIMIC_HZ, "sensor": "ppg", "processing": "unknown", "polarity": "unknown",
                "channels": [{"name": "ppg", "unit": "scaled", "light": None}],
                "note": "The bedside monitor's fingertip light signal as MIMIC PERform publishes it: MIMIC-III's samples at 125 "
                        "a second, each recording scaled by the dataset's authors to between 0 and 1. "
                        f"{int((~ok).sum())} missing samples are left out, so each run of them is a gap."}]
    tables[f"{REF}.rhythm"] = pa.table({"t": recording.stamps([0], "us"), "end": recording.stamps([end], "us"),
                                        "rhythm": [rhythm], "words": [word]})
    streams.append({"id": f"{REF}.rhythm", "device": REF, "kind": "rhythm", "made_by": {"kind": "reference"}, "unit": "rhythm",
                    "clock": "monitor", "note": "The whole recording's rhythm as Bashar and colleagues (2019) read it off the "
                    "monitor's ECG, from which MIMIC PERform's authors chose AF and non-AF recordings: AF throughout, or no AF. "
                    "Non-AF recordings may hold other rhythms, so they are stored as other, not as sinus rhythm."})
    bedside = lambda dev, what, site, worn, sensor: device(  # noqa: E731
        dev, f"Bedside patient monitor, {what}", "not given (MIMIC-III's monitors at Beth Israel Deaconess)", "device", worn,
        place_on(site, detail=worn), "bedside", "MIMIC-III Waveform Database", "MIMIC PERform's CSV export",
        [{"id": sensor, "kind": sensor}])
    devices = [device(REF, "Rhythm labels for the recording", "Bashar et al. 2019", "reference", "not worn", None,
                      "annotation", "annotated", "MIMIC PERform's file groups"),
               bedside(FINGER, "fingertip light sensor", "finger", "a fingertip clip; hand and finger not given", "ppg")]
    session = {"kind": "session", "start": iso(0), "end": iso(end), "tz_offset_min": 0, "setting": "lab",
               "note": "Twenty minutes of routine care in an intensive care unit, from MIMIC-III's matched waveform subset. "
                       "The setting is a hospital ward, which the format has no word for."}
    clocks = [{"id": "monitor", "kind": "device", "to_utc_ms": 0, "note": NO_CLOCK}]
    members = [pins[member], pins[member.replace("_data.csv", "_fix.txt")]]
    return describe(dataset, pid, person={}, session=session, devices=devices, references={"af": REF}, clocks=clocks,
                    streams=streams, members=members,
                    consent="Published by MIMIC PERform's authors on Zenodo under the Open Database License 1.0, from MIMIC-III's "
                            "de-identified waveforms; selftrials holds no consent of its own from this person."), tables


@functools.lru_cache(maxsize=2)
def cinc_labels(raw: Path) -> dict[str, str]:
    """REFERENCE-v3.csv: each record's revised label."""
    out = {}
    for row in csv.reader(io.StringIO(safe_path(raw, "REFERENCE-v3.csv").read_text())):
        if len(row) != 2 or row[1] not in CINC_RHYTHMS:
            raise Refused(f"REFERENCE-v3.csv: a row {row} is not a record and one of {', '.join(CINC_RHYTHMS)}")
        out[row[0]] = row[1]
    return out


def read_mat4(data: bytes, name: str) -> np.ndarray:
    """A MATLAB level 4 file holding one int16 row named val, as the challenge's .mat files store each ECG."""
    kind, rows, cols, imag, namelen = np.frombuffer(data[:20], "<i4")
    if kind != 30 or rows != 1 or imag or data[20:20 + namelen] != b"val\0" or len(data) != 20 + namelen + 2 * cols:
        raise Refused(f"{name}: not one little-endian int16 row named val")
    return np.frombuffer(data[20 + namelen:], "<i2").astype(np.float64)


def cinc_person(raw: Path, pid: str, dataset: dict) -> tuple[dict, dict]:
    import pyarrow as pa
    from bodydata import recording

    pins, label = _pins(dataset), cinc_labels(raw)[pid]
    with zipfile.ZipFile(safe_path(raw, "training2017.zip")) as z:
        head = z.read(f"training2017/{pid}.hea").decode("ascii").split("\n")
        mv = read_mat4(z.read(f"training2017/{pid}.mat"), pid)
    first, sig = head[0].split(), head[1].split()
    if int(first[2]) != CINC_HZ or int(first[3]) != len(mv) or sig[2] != "1000/mV" or sig[4] != "0":
        raise Refused(f"{pid}.hea: not {CINC_HZ} a second at 1000 counts a millivolt from 0, or not {len(mv)} samples")
    us = np.round(np.arange(len(mv)) * (10 ** 6 / CINC_HZ)).astype(np.int64)  # floored, the last falls before its grid point
    end = len(mv) * 10 ** 6 // CINC_HZ
    tables = {f"{HANDHELD}.ecg": pa.table({"t": recording.stamps(us, "us"), "ecg": mv / 1000.0}),
              f"{REF}.rhythm": pa.table({"t": recording.stamps([0], "us"), "end": recording.stamps([end], "us"),
                                         "rhythm": [CINC_RHYTHMS[label]], "words": [CINC_WORDS[label]]})}
    streams = [
        {"id": f"{HANDHELD}.ecg", "device": HANDHELD, "kind": "ecg", "made_by": {"kind": "as-sold"}, "unit": "mV",
         "clock": "handheld", "rate_hz": CINC_HZ, "sensor": "ecg", "processing": "device-filtered",
         "channels": [{"name": "ecg", "unit": "mV"}],
         "note": "The single-lead ECG as the challenge publishes it: AliveCor's band-pass filtered recording at 300 a second, "
                 "1000 counts a millivolt."},
        {"id": f"{REF}.rhythm", "device": REF, "kind": "rhythm", "made_by": {"kind": "reference"}, "unit": "rhythm",
         "clock": "handheld", "note": "The recording's label in the challenge's revised reference (v3): normal rhythm, AF, "
         "another rhythm, or too noisy to classify, set by the organisers' experts and reviewed after the challenge."}]
    devices = [device(REF, "Rhythm label for the recording", "the challenge's annotators", "reference", "not worn", None,
                      "annotation", "annotated", "REFERENCE-v3.csv"),
               device(HANDHELD, "AliveCor single-lead ECG recorder", "AliveCor", "device",
                      "held in both hands, a finger of each on its two electrodes", place_on("other", detail="held in both "
                      "hands, a finger of each on the device's two electrodes, a lead I; not worn"), "clip", "AliveCor's app", "PhysioNet/CinC Challenge 2017",
                      [{"id": "ecg", "kind": "ecg"}])]
    session = {"kind": "session", "start": iso(0), "end": iso(end), "tz_offset_min": 0, "setting": "free-living",
               "note": "One recording a person took with AliveCor's handheld device, held for 9 to 61 seconds. Several "
                       "recordings may come from one person; the challenge does not say which."}
    clocks = [{"id": "handheld", "kind": "device", "to_utc_ms": 0, "note": NO_CLOCK}]
    return describe(dataset, pid, person={}, session=session, devices=devices, references={"af": REF}, clocks=clocks,
                    streams=streams, members=[pins["training2017.zip"], pins["REFERENCE-v3.csv"]],
                    consent="Published by the challenge's organisers on PhysioNet under the Open Data Commons Attribution "
                            "licence, anonymised; selftrials holds no consent of its own from this person."), tables


def convert(raw: Path, out: Path, dataset: dict, say=print, only: list[str] | None = None) -> list[Path]:
    if dataset["id"] == MIMIC:
        return write_people(out, sorted(mimic_index(raw, dataset)), lambda pid: mimic_person(raw, pid, dataset), say, only)
    if dataset["id"] == CINC:
        return write_people(out, sorted(cinc_labels(raw)), lambda pid: cinc_person(raw, pid, dataset), say, only)
    raise Refused(f"{dataset['id']}: af_wear converts {MIMIC} and {CINC} only")
