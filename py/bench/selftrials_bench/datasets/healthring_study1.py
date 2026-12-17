"""HealthRing (Tang et al., 2026), Study 1: a seated rest, a spell breathing low-oxygen air and two sets of deep squats,
with a Contec CMS50E+ oximeter on a finger and a Samsung Galaxy Ring on the other hand, whose heart rate the authors
read off its display at set moments and filed beside the oximeter's.

Only those numbers are read: the Galaxy Ring's own readings and the oximeter's heart rate over the windows the authors
filed each under. The tables hold an Oura Ring's readings too; they are never read, since Oura rows wait on counsel.
The tables come in the same zips as Study 2's, fetched, read and removed one at a time."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np

from ..files import Refused, fetch_for_convert, read_member
from . import describe, device, iso, place_on
from .healthring import FOLDER, load, zips
from .labels import Built, Rule

OXIMETER, GALAXY = "contec-cms50e-plus", "samsung-galaxy-ring"
READ = ("start", "end", "hr", "samsung_hr", "Experiment", "Label")
CONDITIONS = {"sitting": ("rest", "seated rest"), "spo2": ("rest", "seated, breathing low-oxygen air and then normal air"),
              "deepsquat": ("other", "deep squats and the rest between them")}
NO_OXIMETER = 1
LABELS = {"heart-rate": Rule("heart-rate", f"{OXIMETER}.hr", answers="heart-rate", digits=None, keys="unix")}


def readings(table, name: str) -> list[dict]:
    """The Galaxy Ring's readings in the stimulus study, each over the run of touching windows the authors filed it under
    (a reading taken near a window's edge is filed under both), with the oximeter's mean over those windows."""
    rows = table[table["Experiment"] == "Health"].reset_index(drop=True)
    value = rows["samsung_hr"].to_numpy(dtype=object)
    have = np.array([v is not None and np.isfinite(float(v)) for v in value])
    out, k = [], 0
    while k < len(rows):
        if not have[k]:
            k += 1
            continue
        j = k
        while j + 1 < len(rows) and have[j + 1] and float(value[j + 1]) == float(value[k]) and rows["start"][j + 1] == rows["end"][j]:
            j += 1
        if len(set(rows["Label"][k:j + 1])) != 1 or rows["Label"][k] not in CONDITIONS:
            raise Refused(f"{name}: a Galaxy Ring reading is filed under windows of {sorted(set(rows['Label'][k:j + 1]))}")
        hr = rows["hr"][k:j + 1].to_numpy(float)
        out.append({"start": float(rows["start"][k]), "end": float(rows["end"][j]), "value": float(value[k]),
                    "reference": float(hr.mean()) if np.all(np.isfinite(hr)) else np.nan, "label": rows["Label"][k]})
        k = j + 1
    return out


def person(got: list[dict], pid: str, dataset: dict, pin: dict) -> tuple[dict, dict]:
    import pyarrow as pa
    from bodydata import recording

    us = lambda key: recording.stamps(np.round(np.array([r[key] for r in got]) * 1e6).astype(np.int64), "us")  # noqa: E731
    ref = np.array([r["reference"] for r in got])
    tables = {f"{OXIMETER}.hr": pa.table({"t": us("end"), "value": np.nan_to_num(ref),
                                          "status": np.where(np.isfinite(ref), 0, NO_OXIMETER).astype(np.int32)}),
              f"{GALAXY}.hr": pa.table({"t": us("end"), "value": [r["value"] for r in got]}),
              f"{OXIMETER}.activity": pa.table({"t": us("start"), "end": us("end"),
                                                "condition": [CONDITIONS[r["label"]][0] for r in got],
                                                "words": [CONDITIONS[r["label"]][1] for r in got]})}
    streams = [
        {"id": f"{OXIMETER}.hr", "device": OXIMETER, "kind": "heart-rate", "made_by": {"kind": "reference"}, "unit": "bpm",
         "clock": "study", "status_ok": [0], "grain_s": 30, "stamp": "end",
         "note": "The oximeter's once-a-second heart rate, as the authors averaged it over each 30-second window (the "
                 "files' hr), and here averaged again over the window or two a Galaxy Ring reading is filed under, "
                 "stamped at the last one's end. Status 1: a window with no oximeter reading."},
        {"id": f"{GALAXY}.hr", "device": GALAXY, "kind": "heart-rate", "made_by": {"kind": "as-sold"}, "unit": "bpm",
         "clock": "study", "grain_s": 30, "stamp": "end",
         "note": "The Galaxy Ring's own heart rate, which the authors read off its display at set moments in each activity "
                 "(the files' samsung_hr), stamped at the end of the last window they filed it under; a reading filed "
                 "under two touching windows is one row. The moment it was taken is not given more finely."},
        {"id": f"{OXIMETER}.activity", "device": OXIMETER, "kind": "condition", "made_by": {"kind": "reference"},
         "unit": "condition", "clock": "study", "note": "The files' Label over each reading's windows."}]
    devices = [
        device(OXIMETER, "Contec CMS50E+ finger pulse oximeter", "Contec", "reference", "a finger, hand not given",
               place_on("finger"), "clip", "USB to a computer", "the authors' recording software", [{"id": "ppg", "kind": "ppg"}]),
        device(GALAXY, "Samsung Galaxy Ring", "Samsung", "device", "a finger of the hand without the research rings",
               place_on("finger"), "ring", "read off the ring's display", "the authors' notes", [{"id": "ppg", "kind": "ppg"}])]
    clocks = [{"id": "study", "kind": "logger", "to_utc_ms": 0, "note": "UTC, as the files' window starts and ends give it."}]
    t0, t1 = min(r["start"] for r in got), max(r["end"] for r in got)
    sess = {"kind": "session", "start": iso(int(round(t0 * 1e6))), "end": iso(int(round(t1 * 1e6))), "tz_offset_min": 480,
            "setting": "lab", "note": "From the first Galaxy Ring reading to the last, in about half an hour of seated rest, "
                                      "low-oxygen breathing and deep squats."}
    return describe(dataset, pid, person={"pseudonym": pid, "sex": None, "age_band": None}, session=sess, devices=devices,
                    references={"heart-rate": OXIMETER}, clocks=clocks, streams=streams, members=[pin],
                    consent="Published by its authors under CC BY 4.0; selftrials holds no consent of its own from this person."), tables


def convert(raw: Path, out: Path, dataset: dict, say=print, only: list[str] | None = None) -> list[Path]:
    """Each zip fetched and read for the ring-1 tables of its people, then removed; a person with no Galaxy Ring reading
    in the stimulus study gets no recording. The ring-2 tables repeat ring 1's readings where they hold any (as checked in
    the first thirteen people), so they are not read."""
    from bodydata import recording

    from . import CONVERTER

    pins = {f["path"]: f for f in dataset.get("files", [])}
    members = {m["path"]: m for m in dataset.get("members", [])}
    out.mkdir(parents=True, exist_ok=True)
    written, none = [], []
    for zname in zips(dataset):
        with zipfile.ZipFile(fetch_for_convert(raw, pins[zname])) as z:
            for name in sorted(n for n in z.namelist() if n.startswith(FOLDER) and n.endswith("_ring1_processed.pkl")):
                pid = name[len(FOLDER):len(FOLDER) + 5]
                if only and pid not in only:
                    continue
                if name not in members:
                    raise Refused(f"{name} has no pin in the dataset file's members")
                table = load(read_member(z, name, members[name]), name)
                got = readings(table[list(READ)], name)
                del table
                if not got:
                    none.append(pid)
                    continue
                folder = out / pid
                if not folder.exists():
                    description, tables = person(got, pid, dataset, members[name])
                    recording.write(folder, description, tables, writer=CONVERTER)
                    say(f"  {pid}: {len(got)} Galaxy Ring readings written to {folder}")
                written.append(folder)
        if pins[zname].get("after") == "convert":
            (raw / zname).unlink(missing_ok=True)
    say(f"  no Galaxy Ring reading in the stimulus study: {', '.join(none) or 'none'}")
    return written


def about_labels(labels: Path, built: list[Built], recs: dict, dataset: dict) -> None:
    """labels/<device>/about.json: the readings scored, and those left out for want of an oximeter reading."""
    folder = labels / GALAXY
    folder.mkdir(parents=True, exist_ok=True)
    mine = [b for b in built if b.device == GALAXY]
    (folder / "about.json").write_text(json.dumps({
        "dataset": dataset["id"], "device": GALAXY, "digest": dataset.get("digest"),
        "people": sum(1 for b in mine if b.scored.any()), "units": int(sum(b.scored.sum() for b in mine)),
        "unscored": {"no_oximeter_reading": int(sum((~b.scored).sum() for b in mine))}}, indent=2))
