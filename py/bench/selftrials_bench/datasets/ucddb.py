"""UCDDB, the St. Vincent's University Hospital / University College Dublin Sleep Apnea Database (PhysioNet 1.0.0,
ODC-By 1.0): one overnight polysomnogram each of 25 adults referred for suspected sleep-disordered breathing. A sleep
technologist scored apneas and hypopneas, and stages by Rechtschaffen and Kales, on the Jaeger-Toennies recording.

Only the finger oximeter's SpO2, the scored events and the stages are read. Each night's EDF (about 30 MB) is fetched
by the converter, read and removed; the event and stage text files are small and held. The files give a time of day
but no date, so each night is stored from 1970-01-01 at its start time, a stand-in day."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..files import Refused, fetch_for_convert
from . import describe, device, iso, place_on, write_people
from .boas import edf_signals
from .labels import Rule

PSG, OXIMETER = "jaeger-psg", "jaeger-oximeter"
EPOCH, DAY = 30, 86_400
LOW, HIGH = 50.0, 100.0
EVENTS = {"APNEA-O": "apnea-obstructive", "APNEA-C": "apnea-central", "APNEA-M": "apnea-mixed",
          "HYP-O": "hypopnea", "HYP-C": "hypopnea", "HYP-M": "hypopnea"}
NOT_COUNTED = ("PB", "POSSIBLE")  # periodic breathing runs and possible events: not apneas or hypopneas
STAGES = {0: "wake", 1: "rem", 2: "n1", 3: "n2", 4: "n3", 5: "n3", 6: "unknown", 7: "unknown", 8: "unknown"}
LINE = re.compile(r"^(\d\d):(\d\d):(\d\d)\s+(\S+)\s+(.*)$")
LABELS = {"apnea": Rule("apnea", f"{PSG}.events", digits=2, asleep=f"{PSG}.stages")}
CONSENT = ("Published by St. Vincent's University Hospital and University College Dublin on PhysioNet under the Open "
           "Data Commons Attribution License 1.0; selftrials holds no consent of its own from these patients.")


def people(dataset: dict) -> list[str]:
    return sorted(m.group(1) for f in dataset.get("files", []) if (m := re.fullmatch(r"ucddb(\d{3})\.rec", f["path"])))


def read_events(path: Path, start_s: int) -> tuple[list[tuple[int, int, str]], dict[str, int]]:
    """Each scored apnea or hypopnea as (seconds from the recording's start, its seconds, its kind), and how many lines
    of each kind not counted. Times of day after midnight are taken as the next day."""
    out, skipped = [], {}
    for raw in path.read_text(encoding="latin1").splitlines():
        m = LINE.match(raw.strip())
        if not m:
            continue
        h, mi, s, kind, rest = int(m[1]), int(m[2]), int(m[3]), m[4], m[5].split()
        if kind in NOT_COUNTED:
            skipped[kind] = skipped.get(kind, 0) + 1
            continue
        if kind not in EVENTS:
            raise Refused(f"{path.name}: an event of an unknown kind, {kind}")
        if rest and rest[0] in ("PB", "CS"):
            rest = rest[1:]
        if not rest or not rest[0].isdigit():
            raise Refused(f"{path.name}: no duration in {raw.strip()!r}")
        at = (h * 3600 + mi * 60 + s - start_s) % DAY
        out.append((at, int(rest[0]), EVENTS[kind]))
    return sorted(out), skipped


def read_stages(path: Path) -> list[str]:
    codes = [int(x) for x in path.read_text().split()]
    if stray := sorted(set(codes) - set(STAGES)):
        raise Refused(f"{path.name}: stage code {stray[0]} is not one of R&K's")
    return [STAGES[c] for c in codes]


def person(raw: Path, pid: str, dataset: dict) -> tuple[dict, dict]:
    """One night: the technologist's events and stages and the oximeter's SpO2, on the recording's own clock."""
    import pyarrow as pa
    from bodydata import recording

    pins = {f["path"]: f for f in dataset["files"]}
    rec = f"ucddb{pid}.rec"
    try:
        sig, start, _ = edf_signals(fetch_for_convert(raw, pins[rec]), ("SpO2",))
    finally:
        if pins[rec].get("after") == "convert":
            (raw / rec).unlink(missing_ok=True)
    if "SpO2" not in sig:
        raise Refused(f"{rec}: no SpO2 signal")
    spo2, rate = sig["SpO2"]
    start_s = start.hour * 3600 + start.minute * 60 + start.second
    events, skipped = read_events(raw / f"ucddb{pid}_respevt.txt", start_s)
    stages = read_stages(raw / f"ucddb{pid}_stage.txt")
    length_s = min(len(spo2) / rate, len(stages) * EPOCH)
    if any(a >= length_s for a, _, _ in events):
        raise Refused(f"{pid}: an event starts after the recording ends")
    t0 = start_s * 10 ** 6
    n_ep = int(length_s // EPOCH)
    s = t0 + np.arange(n_ep, dtype=np.int64) * EPOCH * 10 ** 6
    x = spo2[: int(round(length_s * rate))].astype(float)
    ok = (x >= LOW) & (x <= HIGH)
    t = t0 + np.round(np.arange(len(x)) * (10 ** 6 / rate)).astype(np.int64)
    streams, tables = [], {}

    def add(entry: dict, table: dict) -> None:
        streams.append({"clock": "psg", **entry})
        tables[entry["id"]] = pa.table(table)

    note = ", ".join(f"{n} {k}" for k, n in sorted(skipped.items())) or "none"
    add({"id": f"{PSG}.events", "device": PSG, "kind": "respiratory-event", "made_by": {"kind": "reference"}, "unit": "event",
         "note": "Obstructive, central and mixed apneas and hypopneas a sleep technologist scored on the oro-nasal thermistor, "
                 "the ribcage and abdomen strain gauges and the finger oximeter (the _respevt files), each from its time of day "
                 f"for its duration in seconds. Lines not stored: periodic breathing (PB) and possible events, here {note}."},
        {"t": recording.stamps(np.array([t0 + a * 10 ** 6 for a, _, _ in events], np.int64), "us"),
         "end": recording.stamps(np.array([t0 + (a + d) * 10 ** 6 for a, d, _ in events], np.int64), "us"),
         "event": [e for _, _, e in events]})
    add({"id": f"{PSG}.stages", "device": PSG, "kind": "sleep-stage", "made_by": {"kind": "reference"}, "unit": "stage",
         "scored_by": {"kind": "psg", "rules": "Rechtschaffen and Kales", "scorers": 1},
         "note": "One technologist's 30-second stages by Rechtschaffen and Kales (the _stage files). Stages 3 and 4 are stored "
                 "as n3; artefact and indeterminate stretches as unknown."},
        {"t": recording.stamps(s, "us"), "end": recording.stamps(s + EPOCH * 10 ** 6, "us"), "stage": stages[:n_ep]})
    add({"id": f"{OXIMETER}.spo2", "device": OXIMETER, "kind": "spo2", "made_by": {"kind": "as-sold"}, "unit": "%",
         "grain_s": 1 / rate, "stamp": "start",
         "note": f"The polysomnograph's finger pulse oximeter SpO2, stored {rate:g} times a second in the EDF; the oximeter "
                 f"itself reads about once a second, so each reading repeats. Samples under {LOW:g} or over {HIGH:g} "
                 "(a probe off reads 0) are left out."},
        {"t": recording.stamps(t[ok], "us"), "value": x[ok]})
    devices = [
        device(PSG, "polysomnograph", "Jaeger-Toennies (Erich Jaeger GmbH)", "reference", "head and body, as a sleep lab wires it",
               place_on("head", detail="polysomnography: two EEG, EOG, chin EMG, ECG, thermistor, ribcage and abdomen gauges, "
                                       "finger oximeter, tracheal microphone, position"),
               "research-logger", "EDF and text files on PhysioNet", "the authors' export",
               [{"id": "eeg", "kind": "eeg"}, {"id": "respiration", "kind": "respiration"}]),
        device(OXIMETER, "finger pulse oximeter of the polysomnograph", "Jaeger-Toennies (Erich Jaeger GmbH)", "device",
               "a finger, as a sleep lab clips it",
               place_on("finger", detail="the polysomnograph's finger oximeter; it stands in for a ring's finger site"),
               "clip", "recorded by the polysomnograph, exported as EDF", "the authors' export", [{"id": "ppg", "kind": "ppg"}]),
    ]
    session = {"kind": "night", "start": iso(t0), "end": iso(t0 + int(length_s * 10 ** 6)), "tz_offset_min": 0, "setting": "lab",
               "note": "A night in the sleep disorders clinic of St. Vincent's University Hospital, Dublin, from the start of the "
                       "recording to the end of its last scored stretch. The files give the time of day the recording started "
                       "but no date, so the night is stored from 1970-01-01, a stand-in day."}
    clocks = [{"id": "psg", "kind": "logger", "to_utc_ms": 0,
               "note": "The polysomnograph's time of day in Dublin, on a stand-in day; the offset to UTC that night is unknown."}]
    members = [pins[f] for f in (rec, f"ucddb{pid}_respevt.txt", f"ucddb{pid}_stage.txt")]
    return describe(dataset, pid, person={}, session=session, devices=devices, references={"apnea": PSG}, clocks=clocks,
                    streams=streams, members=members, consent=CONSENT), tables


def convert(raw: Path, out: Path, dataset: dict, say=print, only: list[str] | None = None) -> list[Path]:
    """Every night written from its EDF, fetched just before and removed after, and its held event and stage files."""
    return write_people(out, people(dataset), lambda pid: person(raw, pid, dataset), say, only)
