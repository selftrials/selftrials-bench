"""Neudorfer 2024: four consumer heart rate sensors, each paired second by second with a medical ECG by the authors.

The dataset is four SPSS system files, one per device. They are read here by a small reader of that published format
that only unpacks numbers and text; nothing in a file is run, and any record it does not know is refused.
"""

from __future__ import annotations

import json
import re
import struct
from datetime import datetime
from pathlib import Path

import numpy as np

from ..files import Refused, time_key
from . import describe, device, iso, place_on, write_people
from .labels import Built, Rule

SYSMIS = -struct.unpack("<d", b"\xff\xff\xff\xff\xff\xff\xef\x7f")[0]  # SPSS's system-missing value, -DBL_MAX
HEADER = 176


def _take(buf: bytes, at: int, fmt: str) -> tuple[tuple, int]:
    size = struct.calcsize(fmt)
    if at + size > len(buf):
        raise Refused("the SPSS file ends inside a record")
    return struct.unpack_from(fmt, buf, at), at + size


def _skip(buf: bytes, at: int, n: int, name: str) -> int:
    """The read position moved on by n bytes, refused if n would move it backwards or past the file's end."""
    if n < 0:
        raise Refused(f"{name}: a record gives a negative length or count")
    if at + n > len(buf):
        raise Refused(f"{name} ends inside a record")
    return at + n


def read_sav(buf: bytes, name: str = "the file", keep: tuple[str, ...] | None = None) -> dict[str, np.ndarray]:
    """The variables of a bytecode-compressed SPSS system file (all, or those in keep): numbers as float64 with NaN for
    missing, text as str. Every length and count in it is checked before the read position moves."""
    if buf[:4] != b"$FL2":
        raise Refused(f"{name} is not an SPSS system file of the kind this reader takes ($FL2)")
    (layout, slots, compression, _weight, cases, bias), _ = _take(buf, 64, "<iiiiid")
    if layout not in (2, 3) or compression != 1 or slots <= 0 or cases < 0:
        raise Refused(f"{name}: the header is not one this reader takes (layout {layout}, compression {compression})")
    at, kinds, names, long_names = HEADER, [], [], {}
    while True:
        (rec,), at = _take(buf, at, "<i")
        if rec == 2:
            (width, has_label, n_missing, _p, _w), at = _take(buf, at, "<iiiii")
            if not -1 <= width <= 255 or has_label not in (0, 1) or n_missing not in (-3, -2, 0, 1, 2, 3):
                raise Refused(f"{name}: a variable record gives a width, label or missing-value count no SPSS file has")
            short = buf[at:at + 8].decode("latin-1").rstrip()
            at = _skip(buf, at, 8, name)
            if has_label:
                (n,), at = _take(buf, at, "<i")
                at = _skip(buf, at, (n + 3) // 4 * 4 if n >= 0 else -1, name)
            at = _skip(buf, at, abs(n_missing) * 8, name)
            if width >= 0:
                kinds.append([width, 1])
                names.append(short)
            elif kinds:
                kinds[-1][1] += 1
        elif rec == 3:
            (count,), at = _take(buf, at, "<i")
            at = _skip(buf, at, 0 if count >= 0 else -1, name)
            for _ in range(count):
                (n,), _ = _take(buf, at + 8, "<B")  # each label's length follows its 8-byte value
                at = _skip(buf, at, 8 + (1 + n + 7) // 8 * 8, name)
            (rec4, n), at = _take(buf, at, "<ii")
            if rec4 != 4:
                raise Refused(f"{name}: value labels are not followed by the variables they label")
            at = _skip(buf, at, 4 * n, name)
        elif rec == 6:
            (n,), at = _take(buf, at, "<i")
            at = _skip(buf, at, 80 * n, name)
        elif rec == 7:
            (sub, size, count), at = _take(buf, at, "<iii")
            at = _skip(buf, at, 0 if size >= 0 and count >= 0 else -1, name)
            body, at = buf[at:at + size * count], _skip(buf, at, size * count, name)
            if sub == 13:
                for pair in body.decode("utf-8", errors="replace").split("\t"):
                    short, _, full = pair.partition("=")
                    long_names[short] = full
            elif sub == 14 and body.strip(b"\x00"):
                raise Refused(f"{name} holds text longer than 255 characters, which this reader does not take")
        elif rec == 999:
            at = _skip(buf, at, 4, name)
            break
        else:
            raise Refused(f"{name} holds a record of type {rec}, which this reader does not know")
    if sum(k[1] for k in kinds) != slots:
        raise Refused(f"{name}: its variables fill {sum(k[1] for k in kinds)} slots, the header says {slots}")
    if slots * cases > len(buf) - at:
        raise Refused(f"{name}: its header gives {cases} cases of {slots} slots, more than the rest of the file could hold")
    flat = _slots(buf, at, slots * cases, bias, name)
    table = flat.reshape(cases, slots) if cases else flat.reshape(0, slots)
    out, col = {}, 0
    for short, (width, used) in zip(names, kinds):
        cells, col, full = table[:, col:col + used], col + used, long_names.get(short, short)
        if keep is not None and full not in keep:
            continue
        if width == 0:
            v = cells[:, 0].view("<f8").astype(float)
            v[v == SYSMIS] = np.nan
            out[full] = v
        else:
            raw, which = np.unique(np.ascontiguousarray(cells).view(f"S{8 * used}").ravel(), return_inverse=True)
            out[full] = np.array([s[:width].decode("utf-8", errors="replace").rstrip() for s in raw] or [""])[which.ravel()]
    if keep is not None and (absent := sorted(set(keep) - set(out))):
        raise Refused(f"{name} has no variable {absent[0]}")
    return out


def _slots(buf: bytes, at: int, want: int, bias: float, name: str) -> np.ndarray:
    """SPSS's bytecode compression undone: each 8-byte block of codes is followed by the raw slots its 253s name."""
    out = np.empty(want, "<u8")
    numbers = [struct.unpack("<Q", struct.pack("<d", c - bias))[0] for c in range(256)]
    spaces, missing = struct.unpack("<Q", b" " * 8)[0], struct.unpack("<Q", struct.pack("<d", SYSMIS))[0]
    n, end = 0, len(buf)
    while n < want:
        if at + 8 > end:
            raise Refused(f"{name} ends before its {want} slots are filled")
        codes, at = buf[at:at + 8], at + 8
        for c in codes:
            if n == want:
                break
            if 1 <= c <= 251:
                out[n] = numbers[c]
            elif c == 253:
                if at + 8 > end:
                    raise Refused(f"{name} ends inside a value")
                out[n] = int.from_bytes(buf[at:at + 8], "little")
                at += 8
            elif c == 254:
                out[n] = spaces
            elif c == 255:
                out[n] = missing
            elif c == 252:
                raise Refused(f"{name} ends after {n} of its {want} slots")
            else:
                continue
            n += 1
    return out


DATASET = "neudorfer-2024"
FILES = {"garmin-venu-2s": "Garmin.sav", "polar-vantage-m2": "Polar_VantageM2.sav",
         "polar-verity-sense": "Polar_VeritySense.sav", "scosche-rhythm24": "Scosche.sav"}
COLUMNS = ("Source.Name", "local_time", "ecg", "device")
SPSS_TO_UNIX = int((datetime(1970, 1, 1) - datetime(1582, 10, 14)).total_seconds())
PERSON = re.compile(r"^(P\d{2})_[a-z0-9]+(?:_S[12])?\.xlsx$")
WHOLE = 0.001  # the authors' times sit on whole seconds, give or take float rounding of about 2 microseconds
# ---- the recording ----

ECG = "amedtec-ecgpro"
LABELS = {"heart-rate": Rule("heart-rate", f"{ECG}.hr", answers="heart-rate", digits=None, keys="unix")}
GIVEN, NO_VALUE, ZERO = 0, 1, 2  # status codes of a device's rows: a heart rate, a second with no value, a value of 0
DEVICES = {"garmin-venu-2s": ("Garmin Venu 2S", "Garmin", "watch", "wrist"),
           "polar-vantage-m2": ("Polar Vantage M2", "Polar", "watch", "wrist"),
           "polar-verity-sense": ("Polar Verity Sense", "Polar", "armband", "upper-arm"),
           "scosche-rhythm24": ("Scosche Rhythm24", "Scosche", "armband", "upper-arm")}


def rows_of(cols: dict[str, np.ndarray], name: str) -> dict[str, dict]:
    """Per person, every second of one device's file as {second: (ECG, device)}, NaN where a value is missing, and how
    many rows have no time. A row no rule covers is refused: a second twice, a time off the whole second, a heart rate
    with no time, a device value below zero or an ECG value not above it."""
    people: dict[str, dict] = {}
    for src, at, ecg, dev in zip(cols["Source.Name"], cols["local_time"], cols["ecg"], cols["device"]):
        m = PERSON.match(src)
        if not m:
            raise Refused(f"{name}: a row names {src!r}, which is not a person's file as the authors name them")
        one = people.setdefault(m.group(1), {"seconds": {}, "untimed": 0})
        if not np.isfinite(at):
            if np.isfinite(ecg) or np.isfinite(dev):
                raise Refused(f"{name}: {m.group(1)} has a heart rate on a row with no time")
            one["untimed"] += 1
            continue
        if abs(at - round(at)) > WHOLE:
            raise Refused(f"{name}: {m.group(1)} has a row at a time that is not a whole second ({at})")
        second = round(at) - SPSS_TO_UNIX
        if second in one["seconds"]:
            raise Refused(f"{name}: {m.group(1)} has the second {time_key(second)} twice")
        if np.isfinite(ecg) and not ecg > 0:
            raise Refused(f"{name}: {m.group(1)} has an ECG heart rate of {ecg}")
        if np.isfinite(dev) and dev < 0:
            raise Refused(f"{name}: {m.group(1)} has a device heart rate of {dev}")
        one["seconds"][second] = (float(ecg), float(dev))
    return people


def person(pid: str, files: dict[str, dict], dataset: dict) -> tuple[dict, dict]:
    """One person's seconds from every device file holding them. The authors' clock is local time with no offset
    given, so it is stored as if it were UTC. Each value covers its second and is stamped at the second's end. The
    ECG's heart rate is one stream: where two files pair the same second, they give the same ECG value."""
    import pyarrow as pa
    from bodydata import recording

    ecg: dict[int, float] = {}
    tables, streams, devices = {}, [], []
    for dev, one in files.items():
        seconds = sorted(one["seconds"])
        for sec in seconds:
            e = one["seconds"][sec][0]
            if np.isfinite(e):
                if ecg.setdefault(sec, e) != e:
                    raise Refused(f"neudorfer-2024 {pid}: two files give the second {sec} different ECG values")
        value = np.array([one["seconds"][sec][1] for sec in seconds])
        status = np.where(np.isnan(value), NO_VALUE, np.where(value == 0, ZERO, GIVEN)).astype(np.int32)
        tables[f"{dev}.hr"] = pa.table({"t": recording.stamps((np.array(seconds, np.int64) + 1) * 10 ** 6, "us"),
                                        "value": pa.array(np.where(np.isnan(value), 0, value), mask=np.isnan(value)), "status": status})
        streams.append({"id": f"{dev}.hr", "device": dev, "kind": "heart-rate", "made_by": {"kind": "as-sold"}, "unit": "bpm",
                        "clock": "authors", "grain_s": 1, "stamp": "end", "status_ok": [GIVEN], "untimed_rows": one["untimed"],
                        "note": "The device's own heart rate at each second the authors paired with the ECG. Status 1: the file "
                                "holds no value for the second; 2: it holds 0. untimed_rows counts the file's rows with no time."})
        model, maker, form, site = DEVICES[dev]
        devices.append(device(dev, model, maker, "device", site.replace("-", " "), place_on(site), form,
                              "the maker's own export, paired with the ECG by the authors", "the authors' SPSS files"))
    seconds = np.array(sorted(ecg), np.int64)
    tables[f"{ECG}.hr"] = pa.table({"t": recording.stamps((seconds + 1) * 10 ** 6, "us"), "value": [ecg[s] for s in seconds.tolist()]})
    streams.insert(0, {"id": f"{ECG}.hr", "device": ECG, "kind": "heart-rate", "made_by": {"kind": "reference"}, "unit": "bpm",
                       "clock": "authors", "grain_s": 1, "stamp": "end",
                       "note": "The medical ECG's heart rate at every second any device file pairs with it."})
    devices.insert(0, device(ECG, "Amedtec ECGpro EP830", "Amedtec", "reference", "chest", place_on("chest"), "research-logger",
                             "the ECG's own software, exported by the authors", "the authors' SPSS files", [{"id": "ecg", "kind": "ecg"}]))
    every = [s for one in files.values() for s in one["seconds"]]
    session = {"kind": "session", "start": iso(min(every) * 10 ** 6), "end": iso((max(every) + 1) * 10 ** 6), "tz_offset_min": 0,
               "note": "About a day: laboratory sessions (everyday tasks, cycling on an ergometer, treadmill running) and free "
                       "living. The Scosche Rhythm24 was worn in the two laboratory sessions only."}
    clocks = [{"id": "authors", "kind": "logger", "to_utc_ms": 0, "note": "The authors' local clock time in whole seconds. Its "
               "offset from UTC is not given, so it is stored as if it were UTC, and tz_offset_min is 0."}]
    members = [f for f in dataset.get("files", []) if f["path"] in {FILES[d] for d in files}]
    return describe(dataset, pid, person={}, session=session, devices=devices, references={"heart-rate": ECG}, clocks=clocks,
                    streams=streams, members=members, consent="Published by its authors under the dataset's licence; selftrials holds "
                                                              "no consent of its own from this person."), tables


def convert(raw: Path, out: Path, dataset: dict, say=print, only: list[str] | None = None) -> list[Path]:
    by_device = {dev: rows_of(read_sav((raw / name).read_bytes(), name, COLUMNS), name) for dev, name in FILES.items()}
    people = sorted({pid for per in by_device.values() for pid in per})
    return write_people(out, people, lambda pid: person(pid, {d: per[pid] for d, per in by_device.items() if pid in per}, dataset),
                        say, only)


def about_labels(labels: Path, built: list[Built], recs: dict, dataset: dict) -> None:
    """labels/<device>/about.json: how many people and seconds each device is scored on, and why the rest are not."""
    for dev in FILES:
        mine = [b for b in built if b.device == dev]
        reasons = [b.reasons() for b in mine]
        untimed = sum(recs[b.pid].entry(f"{dev}.hr").get("untimed_rows", 0) for b in mine)
        left = {"no_ecg": sum(r.get("no reference value", 0) for r in reasons) + untimed,
                "no_device": sum(r.get(f"status {NO_VALUE}", 0) for r in reasons), "zero": sum(r.get(f"status {ZERO}", 0) for r in reasons)}
        folder = labels / dev
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "about.json").write_text(json.dumps({"dataset": DATASET, "device": dev, "digest": dataset.get("digest"),
                                                       "people": sum(1 for b in mine if b.scored.any()),
                                                       "units": int(sum(b.scored.sum() for b in mine)), "unscored": left}, indent=2))
