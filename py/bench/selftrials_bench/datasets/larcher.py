"""Larcher 2026: free-living exercise sessions with a Polar H10 chest strap's heart rate as the reference and a Fitbit
Charge 6's or a Garmin Venu 3's own heart rate beside it, one watch per session. The archive holds no raw signal, so
only the watches' own answers are scored on it, each reading against the strap's reading stamped at the same second.

The archive is read in place and never unpacked; every member read is checked against its pin. Each session file
holds the strap's readings for the session and the watch's readings for the whole day, which repeat from one session
of a day to the next; the watch's are kept only from the session's first strap reading to its last."""

from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..files import Refused, read_member
from . import describe, device, iso, place_on, write_people
from .labels import Built, Rule

DATASET = "larcher-2026"
ARCHIVE = "raw_sessions_final.zip"
ROOT = "raw_sessions/"
STRAP = "polar-h10"
WATCHES = {"FitbitFile": ("fitbit-charge-6", "Fitbit Charge 6", "Fitbit (Google)", "band"),
           "GarminFile": ("garmin-venu-3", "Garmin Venu 3", "Garmin", "watch")}
NO_WATCH = "NoneType"
# The watches' stamps run an hour ahead of the strap's from the night the clocks went back in Italy, as if the watches
# kept summer time; from that wall time on, an hour is taken off every watch stamp. A calendar rule, not a fit.
CLOCKS_BACK = datetime(2025, 10, 26, 3, 0, 0)
# One copy of another person: the same user.json and the same session files, all but one byte for byte.
COPIES = {"45gt5454": "5gferbnm5"}
# r42gsfg4l's strap reads an hour behind both watches over these days; its seconds there are left out, not moved.
CLOCK_OFF = {"r42gsfg4l": (datetime(2025, 10, 3), datetime(2025, 10, 19))}
STRAP_OK, STRAP_ZERO, STRAP_CLOCK_OFF = 0, 1, 2
CONDITIONS = {"WALKING": "walk", "HIKING": "walk", "RUNNING": "run", "JOGGING": "run", "CYCLING": "cycle",
              "INDOOR_CYCLING": "cycle", "SPINNING": "cycle", "E_BIKE": "cycle", "ROWING": "other"}
LABELS = {"heart-rate": Rule("heart-rate", f"{STRAP}.hr", answers="heart-rate", digits=None, keys="unix")}
LABELS["training-load"] = Rule("training-load", f"{STRAP}.sessions", given=True)  # sessions are the grid


def seconds(stamps: list, name: str) -> np.ndarray:
    """The archive's wall times (2025-10-30T15:45:19, no zone) as whole seconds on a stand-in UTC clock."""
    try:
        got = [datetime.fromisoformat(s) for s in stamps]
    except (TypeError, ValueError):
        raise Refused(f"{name}: a time is not an ISO date and time") from None
    if any(t.tzinfo is not None or t.microsecond for t in got):
        raise Refused(f"{name}: a time carries a zone or a fraction of a second, which the README's times do not")
    return np.array([int(t.replace(tzinfo=timezone.utc).timestamp()) for t in got], np.int64)


def bpm(values: list, name: str) -> np.ndarray:
    try:
        got = np.array([float(v) for v in values])
    except (TypeError, ValueError):
        raise Refused(f"{name}: a heart rate is not a number") from None
    if not np.all(np.isfinite(got)) or np.any(got < 0):
        raise Refused(f"{name}: a heart rate is negative or not finite")
    return got


def unix(when: datetime) -> int:
    return int(when.replace(tzinfo=timezone.utc).timestamp())


class Held:
    """The archive, read in place: every member checked against its pin as it is read."""

    def __init__(self, raw: Path, dataset: dict):
        self.zip = zipfile.ZipFile(raw / ARCHIVE)
        self.pins = {m["path"]: m for m in dataset.get("members", [])}

    def read(self, name: str) -> bytes:
        return read_member(self.zip, name, self.pins.get(name))

    def everyone(self) -> list[str]:
        return sorted({n[len(ROOT):].split("/")[0] for n in self.zip.namelist() if n.startswith(ROOT) and n.endswith("/user.json")})

    def people(self) -> list[str]:
        everyone = self.everyone()
        for copy, kept in COPIES.items():
            if copy in everyone and self.read(f"{ROOT}{copy}/user.json") != self.read(f"{ROOT}{kept}/user.json"):
                raise Refused(f"{copy} is left out as a copy of {kept}, but their user.json files differ")
        return [p for p in everyone if p not in COPIES]

    def sessions(self, pid: str) -> list[tuple[str, dict]]:
        """Each distinct session file of a person, in name order; a file whose bytes repeat another's is read once."""
        names = sorted(n for n in self.zip.namelist() if n.startswith(f"{ROOT}{pid}/reports/sessions/records/") and n.endswith(".json"))
        seen, out = set(), []
        for name in names:
            raw = self.read(name)
            if (h := hashlib.sha256(raw).hexdigest()) in seen:
                continue
            seen.add(h)
            out.append((name, json.loads(raw)))
        return out


def session_rows(name: str, s: dict) -> tuple[np.ndarray, np.ndarray, str, tuple | None]:
    """A session's strap seconds and heart rates, its watch, and the watch's (seconds, heart rates) on the strap's
    clock within the session's span, or None when the file names no watch or the watch has no reading in it."""
    if s.get("associated_device_name") not in (*WATCHES, NO_WATCH):
        raise Refused(f"{name}: associated_device_name is {s.get('associated_device_name')!r}, which the README does not give")
    t, hr = seconds(s.get("heart_rate_times") or [], name), bpm(s.get("heart_rate_values") or [], name)
    if len(t) != len(hr):
        raise Refused(f"{name}: heart_rate_times and heart_rate_values differ in length")
    watch, theirs = s["associated_device_name"], s.get("associated_device_records")
    if watch == NO_WATCH or not len(t) or not isinstance(theirs, dict) or not theirs.get("heart_rate_times"):
        return t, hr, watch, None
    wt, whr = seconds(theirs["heart_rate_times"], name), bpm(theirs["heart_rate_values"], name)
    if len(wt) != len(whr):
        raise Refused(f"{name}: the watch's times and heart rates differ in length")
    wt = np.where(wt >= unix(CLOCKS_BACK), wt - 3600, wt)
    inside = (wt >= t.min()) & (wt <= t.max())
    return t, hr, watch, (wt[inside], whr[inside])


def merged(parts: list[tuple[np.ndarray, np.ndarray]], what: str) -> tuple[np.ndarray, np.ndarray]:
    """Readings from several files as one stream in time order; a second given twice must give the same value."""
    t = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0, np.int64)
    v = np.concatenate([p[1] for p in parts]) if parts else np.zeros(0)
    order = np.lexsort((v, t))
    t, v = t[order], v[order]
    again = np.flatnonzero(np.diff(t) == 0)
    if len(clash := again[v[again] != v[again + 1]]):
        raise Refused(f"{what}: the second {iso(int(t[clash[0]]) * 10 ** 6)} is given two different heart rates")
    keep = np.ones(len(t), bool)
    keep[again + 1] = False
    return t[keep], v[keep]


def age_band(age: object) -> str | None:
    if not isinstance(age, int):
        return None
    low = age // 5 * 5
    return f"{low}-{low + 4}"


def person(held: Held, pid: str, dataset: dict) -> tuple[dict, dict]:
    """One person's strap readings over every session, each watch's readings within those sessions, and the sessions'
    activity types. Each reading is taken to cover the second that ends at its stamp, so a watch's reading and the
    strap's pair when they are stamped at the same second."""
    import pyarrow as pa
    from bodydata import recording

    strap, watches, spans, read = [], {w: [] for w in WATCHES}, [], []
    for name, s in held.sessions(pid):
        read.append(name)
        t, hr, watch, theirs = session_rows(name, s)
        if not len(t):
            continue
        strap.append((t, hr))
        spans.append((int(t.min()), int(t.max()), str(s.get("activity_type") or "")))
        if theirs is not None and len(theirs[0]):
            watches[watch].append(theirs)
    t, hr = merged(strap, f"{pid}'s strap")
    status = np.where(hr == 0, STRAP_ZERO, STRAP_OK)
    if pid in CLOCK_OFF:
        a, b = (unix(x) for x in CLOCK_OFF[pid])
        status = np.where((t >= a) & (t < b), STRAP_CLOCK_OFF, status)
    us = lambda s: recording.stamps(np.asarray(s, np.int64) * 10 ** 6, "us")  # noqa: E731
    tables = {f"{STRAP}.hr": pa.table({"t": us(t), "value": hr, "status": status.astype(np.int32)})}
    streams = [{"id": f"{STRAP}.hr", "device": STRAP, "kind": "heart-rate", "made_by": {"kind": "reference"}, "unit": "bpm",
                "clock": "strap", "grain_s": 1, "stamp": "end", "status_ok": [STRAP_OK],
                "note": "The strap's heart rate about once a second over every session, as the archive gives it. Status 1: the "
                        "value is 0, the strap's reading with no skin contact; 2: a stretch where this person's strap clock "
                        "reads an hour behind both watches, left out. One second stamped at its end is assumed."}]
    spans.sort()
    tables[f"{STRAP}.sessions"] = pa.table({"t": us([a for a, _, _ in spans]), "end": us([b + 1 for _, b, _ in spans]),
                                            "condition": [CONDITIONS.get(k, "other") for _, _, k in spans],
                                            "words": [k or "not given" for _, _, k in spans]})
    streams.append({"id": f"{STRAP}.sessions", "device": STRAP, "kind": "condition", "made_by": {"kind": "reference"},
                    "unit": "condition", "clock": "strap", "note": "Each session from its first strap reading to its last, "
                    "with the activity type the Polar session names; types other than walking, running and cycling are other."})
    devices = [device(STRAP, "Polar H10", "Polar", "reference", "chest", place_on("chest"), "chest-strap",
                      "Polar Flow's training-session export", "the authors' session files", [{"id": "ecg", "kind": "ecg"}])]
    for watch, parts in watches.items():
        if not parts:
            continue
        dev, model, maker, form = WATCHES[watch]
        wt, whr = merged(parts, f"{pid}'s {model}")
        tables[f"{dev}.hr"] = pa.table({"t": us(wt), "value": whr})
        streams.append({"id": f"{dev}.hr", "device": dev, "kind": "heart-rate", "made_by": {"kind": "as-sold"}, "unit": "bpm",
                        "clock": "watch", "grain_s": 1, "stamp": "end",
                        "note": f"The {model}'s own heart rate, as the authors exported it beside each session, kept from the "
                                "session's first strap reading to its last. Its readings come every few seconds, not every second."})
        devices.append(device(dev, model, maker, "device", "wrist, side not given", place_on("wrist"), form,
                              f"{maker.split(' ')[0]}'s own export, gathered by the authors", "the authors' session files",
                              [{"id": "ppg", "kind": "ppg"}]))
    about = json.loads(held.read(f"{ROOT}{pid}/user.json"))
    clocks = [{"id": "strap", "kind": "device", "to_utc_ms": 0, "note": "The strap's wall time in whole seconds. Its zone is "
               "not given, so it is stored as if it were UTC."},
              {"id": "watch", "kind": "device", "to_utc_ms": 0, "note": "The watch's wall time in whole seconds, stored as if "
               "UTC. From 2025-10-26 03:00 on the watch's clock, when Italy's clocks went back, it reads an hour ahead of the "
               "strap's, so an hour is taken off each of its stamps from then on."}]
    session = {"kind": "session", "start": iso(int(t.min()) * 10 ** 6), "end": iso((int(t.max()) + 1) * 10 ** 6),
               "tz_offset_min": 0, "setting": "free-living",
               "note": "About two months of the person's own exercise sessions, each recorded with the strap and one watch."}
    members = [held.pins[n] for n in [f"{ROOT}{pid}/user.json", *read]]
    return describe(dataset, pid, person={"sex": about.get("sex"), "age_band": age_band(about.get("age"))}, session=session,
                    devices=devices, references={"heart-rate": STRAP}, clocks=clocks, streams=streams, members=members,
                    consent="Published by its authors under CC BY 4.0; selftrials holds no consent of its own from this person."), tables


def convert(raw: Path, out: Path, dataset: dict, say=print, only: list[str] | None = None) -> list[Path]:
    held = Held(raw, dataset)
    return write_people(out, held.people(), lambda pid: person(held, pid, dataset), say, only)


def about_labels(labels: Path, built: list[Built], recs: dict, dataset: dict) -> None:
    """labels/<device>/about.json: each watch's people and readings scored, and why its other readings within the
    sessions are not: no strap reading at that second, or one the strap's status leaves out."""
    for dev in sorted({b.device for b in built}):
        mine = [b for b in built if b.device == dev]
        left = {"no_strap_reading": 0, "strap_zero": 0, "strap_clock_off": 0}
        for b in mine:
            t, cols = recs[b.pid].table(f"{STRAP}.hr")["t"].cast("int64").to_numpy(), recs[b.pid].table(f"{STRAP}.hr")
            code = dict(zip(t.tolist(), cols["status"].to_numpy().tolist()))
            for end, why in zip(b.end_us.tolist(), b.why):
                if why is not None:
                    left[{STRAP_ZERO: "strap_zero", STRAP_CLOCK_OFF: "strap_clock_off"}.get(code.get(end), "no_strap_reading")] += 1
        folder = labels / dev
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "about.json").write_text(json.dumps({"dataset": DATASET, "device": dev, "digest": dataset.get("digest"),
                                                       "people": sum(1 for b in mine if b.scored.any()),
                                                       "units": int(sum(b.scored.sum() for b in mine)), "unscored": left}, indent=2))
