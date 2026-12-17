"""WEEE (Gashi and colleagues, Scientific Data 2022; Zenodo 6420886): 17 adults through about 30 minutes of sitting,
standing, cycling at two speeds and running at two speeds, 5 minutes each, with an Empatica E4 on the non-dominant
wrist and a VO2 Master mask measuring oxygen uptake.

The reference is energy per minute over the third to fifth minutes of each phase. The mask measures oxygen and not
carbon dioxide, so Weir's equation is applied at an assumed respiratory exchange ratio of 0.85 (4.881 kcal per litre
of oxygen); a true ratio from 0.7 to 1.0 would move each figure by -3.4% to +3.4%. The archive also holds a Fitbit
Sense export and an Apple Watch export, both from one account the study's devices were signed into throughout, so
each person's calories there were worked out from that account's body, not theirs: they are not converted. The
archive is read in place and never unpacked; every member is checked against its pin."""

from __future__ import annotations

import csv
import io
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from bodydata.measures import ACTIVITIES

from ..files import Refused, read_member
from . import describe, device, iso, place_on, write_people
from .aauwss import e4_rate_file, e4_stamps
from .habitslab import BOUT_S, MINUTE_S, STEADY_S, WEIR_CO2, WEIR_O2
from .labels import Keep, Rule

DATASET = "weee-2022"
ARCHIVE = "dataset.zip"
ROOT = "dataset/"
MASK, BAND = "vo2-master", "empatica-e4"
RER = 0.85
MIN_SECONDS = 54  # of a minute's 60, the mask must give an uptake in this many
KCAL_PER_L = WEIR_O2 + WEIR_CO2 * RER
PHASES = (("Sit", "rest"), ("Stand", "sedentary"), ("Cycle1", "cycle"), ("Cycle2", "cycle"), ("Run1", "run"), ("Run2", "run"))
MOTION = (Keep(f"{BAND}.motion", "gaps", "band motion missing"),)
LABELS = {"energy": Rule("energy", f"{MASK}.energy", given=True, keep=MOTION),
          "activity": Rule("activity", f"{MASK}.phases", keep=MOTION, words=ACTIVITIES, relabel=(("Sit", "sedentary"),)),
          "active-minutes": Rule("active-minutes", f"{MASK}.energy", given=True, keep=MOTION, digits=0,
                                 within=f"{MASK}.phases")}
CONSENT = "Published by its authors under CC BY 4.0; selftrials holds no consent of its own from this person."


def wall(text: str) -> int:
    """A file's wall-clock time (the study ran in Cambridge, UK, in November and December, on UTC) in microseconds."""
    return round(datetime.strptime(text.strip(), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp() * 1e6)


def phase_minutes(info: dict) -> tuple[list[tuple[str, int, int]], list[int], list[str]]:
    """Each phase in the protocol's order as (name, start, end), its end the next phase's start (Run2's 5 minutes after
    its own), the start of each scored minute (the third to fifth of each phase, ending by its end), and why phases
    were left out: one whose start is not after the phase before it (P14's sheet gives 11:05 for the last four)."""
    starts = [(name, cond, wall(info[f"Start_{name}"])) for name, cond in PHASES]
    spans, left, last = [], [], None
    for i, (name, cond, s) in enumerate(starts):
        if last is not None and s <= last:
            left.append(f"{name}: its start in the sheet is not after the phase before it")
            continue
        nxt = next((x for _, _, x in starts[i + 1:] if x > s), None)
        spans.append((name, cond, s, min(nxt, s + BOUT_S * 10 ** 6) if nxt else s + BOUT_S * 10 ** 6))
        last = s
    minutes = [s + k * 10 ** 6 for _, _, s, e in spans for k in range(STEADY_S, BOUT_S, MINUTE_S) if s + (k + MINUTE_S) * 10 ** 6 <= e]
    return [(n, c, s, e) for n, c, s, e in spans], minutes, left


def mask_minutes(t_us: np.ndarray, vo2_ml: np.ndarray, starts: list[int]) -> np.ndarray:
    """kcal over each minute: the mean of the mask's one-second oxygen uptakes above zero (zero is a second it gave
    none), by Weir at the assumed ratio; NaN unless the minute has all 60 rows and at least 54 of them above zero."""
    out = np.full(len(starts), np.nan)
    for k, a in enumerate(starts):
        v = vo2_ml[(t_us >= a) & (t_us < a + MINUTE_S * 10 ** 6)]
        if len(v) == MINUTE_S and (v > 0).sum() >= MIN_SECONDS:
            out[k] = float(v[v > 0].mean() / 1000 * KCAL_PER_L)
    return out


class Held:
    def __init__(self, raw: Path, dataset: dict):
        self.zip = zipfile.ZipFile(raw / ARCHIVE)
        self.pins = {m["path"]: m for m in dataset.get("members", [])}
        self.read: list[str] = []

    def bytes(self, name: str) -> bytes:
        self.read.append(name)
        return read_member(self.zip, name, self.pins.get(name))

    def table(self, name: str) -> list[dict]:
        return list(csv.DictReader(io.StringIO(self.bytes(f"{ROOT}{name}").decode("utf-8-sig"))))

    def people(self) -> list[str]:
        return sorted(r["Participant"] for r in self.table("Demographics.csv"))


def person(held: Held, pid: str, dataset: dict, say=print) -> tuple[dict, dict]:
    import pyarrow as pa
    from bodydata import recording

    held.read = []
    about = next(r for r in held.table("Demographics.csv") if r["Participant"] == pid)
    info = next(r for r in held.table("Study_Information.csv") if r["Participant"] == pid)
    rows = list(csv.DictReader(io.StringIO(held.bytes(f"{ROOT}{pid}/VO2/DataAverage.csv").decode("utf-8-sig"))))
    if not rows or "VO2[mL/min]" not in rows[0] or "Time" not in rows[0]:
        raise Refused(f"{pid}: DataAverage.csv lacks its VO2[mL/min] or Time column")
    t = np.array([wall(r["Time"]) for r in rows], np.int64)
    vo2 = np.array([float(r["VO2[mL/min]"] or 0) for r in rows])
    if np.any(np.diff(t) <= 0):
        raise Refused(f"{pid}: DataAverage.csv's seconds are not in order")
    spans, minutes, left = phase_minutes(info)
    kcal = mask_minutes(t, vo2, minutes)
    keep = np.isfinite(kcal)
    a_us, b_us = int(t[0]), int(t[-1])
    text = lambda f: held.bytes(f"{ROOT}{pid}/E4/{f}").decode()  # noqa: E731
    stamps = lambda v: recording.stamps(np.asarray(v, np.int64), "us")  # noqa: E731
    tables = {f"{MASK}.gas-exchange": pa.table({"t": stamps(t[vo2 > 0]), "vo2": vo2[vo2 > 0], "vco2": np.full(int((vo2 > 0).sum()), np.nan)}),
              f"{MASK}.energy": pa.table({"t": stamps(np.array(minutes, np.int64)[keep]), "value": np.round(kcal[keep], 6)}),
              f"{MASK}.phases": pa.table({"t": stamps([s for _, _, s, _ in spans]), "end": stamps([e for _, _, _, e in spans]),
                                          "condition": [c for _, c, _, _ in spans], "words": [n for n, _, _, _ in spans]})}
    streams = [
        {"id": f"{MASK}.gas-exchange", "device": MASK, "kind": "gas-exchange", "made_by": {"kind": "reference"}, "unit": "mL/min",
         "clock": "lab", "note": "The mask's oxygen uptake once a second, as its DataAverage export gives it; seconds reading "
                                 "zero (before the first breath, or while the mask was off) are left out. It measures no "
                                 "carbon dioxide, so vco2 is empty."},
        {"id": f"{MASK}.energy", "device": MASK, "kind": "energy", "part": "total", "unit": "kcal", "clock": "lab",
         "grain_s": MINUTE_S, "stamp": "start", "made_by": {"kind": "algorithm", "name": f"Weir 1949 at RER {RER}", "version": "1",
                                                            "from": [f"{MASK}.gas-exchange"]},
         "note": f"Energy over each scored minute, the third to fifth of each phase: the minute's mean oxygen uptake times "
                 f"{KCAL_PER_L:.3f} kcal a litre (Weir's 3.941 + 1.106 x {RER}). A minute where the mask gives an uptake in "
                 f"fewer than {MIN_SECONDS} of its seconds is left out."},
        {"id": f"{MASK}.phases", "device": MASK, "kind": "condition", "made_by": {"kind": "reference"}, "unit": "condition",
         "clock": "lab", "note": "The protocol's phases from Study_Information.csv, each until the next one starts."}]

    def add(sid: str, entry: dict, cols: dict) -> None:
        inside = (cols["t"] >= a_us) & (cols["t"] <= b_us)
        tables[sid] = pa.table({k: stamps(v[inside]) if k == "t" else v[inside] for k, v in cols.items()})
        streams.append({"id": sid, "device": BAND, "made_by": {"kind": "as-sold"}, "clock": "e4", **entry})

    t0, rate, acc = e4_rate_file(text("ACC.csv"), "ACC.csv")
    add(f"{BAND}.motion", {"kind": "motion", "unit": "g/64", "rate_hz": rate, "sensor": "imu", "range_g": 2},
        {"t": e4_stamps(t0, rate, len(acc)), "x": acc[:, 0], "y": acc[:, 1], "z": acc[:, 2]})
    t0, rate, bvp = e4_rate_file(text("BVP.csv"), "BVP.csv")
    add(f"{BAND}.bvp", {"kind": "ppg", "unit": "channels", "rate_hz": rate, "sensor": "ppg", "processing": "device-filtered",
                        "channels": [{"name": "bvp", "unit": "relative", "light": None}],
                        "note": "The band's blood volume pulse, its own processing of its green and red light."},
        {"t": e4_stamps(t0, rate, len(bvp)), "bvp": bvp[:, 0]})
    t0, rate, hr = e4_rate_file(text("HR.csv"), "HR.csv")
    add(f"{BAND}.hr", {"kind": "heart-rate", "unit": "bpm", "grain_s": 1 / rate, "stamp": "end",
                       "note": "The band's own average heart rate, once a second; its first row comes 10 seconds after its other files start."},
        {"t": e4_stamps(t0, rate, len(hr)), "value": hr[:, 0]})
    devices = [device(MASK, "VO2 Master Analyzer", "VO2 Master Health Sensors", "reference", "face mask",
                      place_on("head", detail="face mask"), "research-logger", "the VO2 Master Manager app's DataAverage export",
                      "VO2 Master Manager", [{"id": "gas", "kind": "gas-analyser"}]),
               device(BAND, "Empatica E4", "Empatica", "device", "non-dominant wrist", place_on("wrist", None, False), "band",
                      "recorded on the band, exported as Empatica's CSV files", "E4 connect",
                      [{"id": "ppg", "kind": "ppg"}, {"id": "imu", "kind": "imu"}])]
    clocks = [{"id": "lab", "kind": "logger", "to_utc_ms": 0, "note": "The mask's export and the study sheet stamp UK wall time, "
                                                                     "which in November and December is UTC."},
              {"id": "e4", "kind": "device", "to_utc_ms": 0, "note": "Empatica's files give unix time in UTC."}]
    session = {"kind": "session", "start": iso(a_us), "end": iso(b_us), "tz_offset_min": 0, "setting": "lab",
               "note": "From the mask's first second to its last: sitting, standing, cycling at two speeds and running at "
                       "two speeds, about 5 minutes each; only each phase's third to fifth minutes are scored."}
    for why in left:
        say(f"  {pid}: {why}")
    age = about.get("Age", "").strip()
    members = [held.pins[n] for n in dict.fromkeys(held.read)]
    return describe(dataset, pid, person={"sex": {"F": "female", "M": "male"}.get(about.get("Gender", "").strip()),
                                          "age_band": f"{int(age) // 5 * 5}-{int(age) // 5 * 5 + 4}" if age.isdigit() else None,
                                          "mass_kg": round(float(about["Weight"]), 1) if about.get("Weight") else None},
                    session=session, devices=devices, references={"energy": MASK}, clocks=clocks, streams=streams,
                    members=members, consent=CONSENT), tables


def convert(raw: Path, out: Path, dataset: dict, say=print, only: list[str] | None = None) -> list[Path]:
    held = Held(raw, dataset)
    return write_people(out, held.people(), lambda pid: person(held, pid, dataset, say), say, only)
