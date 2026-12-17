"""Two PhysioNet Holter databases scored for atrial fibrillation, read from their annotation files alone: the MIT-BIH
Atrial Fibrillation Database (Moody and Mark 1983; 25 ten-hour recordings at 250 a second) and the Long-Term AF
Database (Petrutiu et al. 2007; 84 recordings of about a day at 128 a second). Each record's beat annotations become
beat intervals on a chest device, as a chest strap or ECG patch gives them, and the annotators' rhythm labels become
`rhythm` spans on the reference. The ECG signals themselves are never fetched.

Annotation files are WFDB's MIT format: 16-bit little-endian words, the top six bits a code and the low ten a time
step in samples, with codes for a long skip, an aux string and fields this reader passes over. Beats are every code
WFDB counts as a QRS; a rhythm change is code 28 with its rhythm in the aux string, such as "(AFIB"."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from ..files import Refused
from . import EPOCH, describe, device, iso, place_on, write_people
from .labels import Keep, Rule

SKIP, NUM, SUB, CHN, AUX, RHYTHM = 59, 60, 61, 62, 63, 28
QRS = frozenset({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 25, 30, 34, 35, 38, 41})  # WFDB's isqrs codes
RHYTHMS = {"(N": "sinus", "(SBR": "sinus-bradycardia", "(AFIB": "atrial-fibrillation", "(AFL": "atrial-flutter",
           "(AB": "atrial-bigeminy", "(SVTA": "supraventricular-tachycardia", "(J": "junctional", "(NOD": "junctional",
           "(B": "ventricular-bigeminy", "(T": "ventricular-trigeminy", "(VT": "ventricular-tachycardia",
           "(IVR": "idioventricular", "(P": "paced"}
REF, CHEST = "holter", "holter-beats"
LEAD_OFF = "under half the record's usual beats: the ECG was off or unreadable there"
LABELS = {"af": Rule("af", f"{REF}.rhythm", keep=(Keep(f"{CHEST}.beats", "half-median", LEAD_OFF),), digits=0)}


class Ann:
    """One annotation file: each annotation's sample, code and aux string (None where it has none)."""

    def __init__(self, sample: np.ndarray, code: np.ndarray, aux: list[str | None]):
        self.sample, self.code, self.aux = sample, code, aux

    def beats(self) -> np.ndarray:
        return self.sample[np.isin(self.code, list(QRS))]

    def rhythms(self) -> list[tuple[int, str]]:
        return [(int(s), a) for s, c, a in zip(self.sample, self.code, self.aux) if c == RHYTHM and a]


def read_annotations(path: Path) -> Ann:
    """Every annotation in a WFDB MIT-format file, in file order."""
    raw = path.read_bytes()
    words = np.frombuffer(raw[: len(raw) // 2 * 2], "<u2")
    sample, code, aux, t, i = [], [], [], 0, 0
    while i < len(words):
        a, x = int(words[i]) >> 10, int(words[i]) & 0x3FF
        i += 1
        if a == 0 and x == 0:
            break
        if a == SKIP:
            if i + 2 > len(words):
                raise Refused(f"{path.name}: a skip runs past the end of the file")
            step = (int(words[i]) << 16) | int(words[i + 1])
            t += step - (1 << 32) if step >= 1 << 31 else step
            i += 2
        elif a == AUX:
            if code:
                aux[-1] = raw[2 * i: 2 * i + x].split(b"\0")[0].decode("ascii", "replace")
            i += (x + 1) // 2
        elif a not in (NUM, SUB, CHN):
            t += x
            sample.append(t)
            code.append(a)
            aux.append(None)
    if any(np.diff(sample) < 0):
        raise Refused(f"{path.name}: the annotations go back in time")
    return Ann(np.array(sample, np.int64), np.array(code, int), aux)


def read_header(path: Path) -> tuple[float, int, datetime | None]:
    """A WFDB header's samples a second, its length in samples (0 where the record has no signals) and its start: the
    date and time where both are given, the time alone on a stand-in day, or None."""
    first = path.read_text().split("\n")[0].split()
    if len(first) < 4:
        raise Refused(f"{path.name}: the record line has no sampling rate and length")
    fs, n = float(first[2].split("/")[0]), int(first[3])
    if len(first) < 5:
        return fs, n, None
    h, m, s = (float(x) for x in ([0, 0] + first[4].split(":"))[-3:])
    day = datetime.strptime(first[5], "%d/%m/%Y").replace(tzinfo=timezone.utc) if len(first) > 5 else EPOCH
    return fs, n, day + timedelta(hours=h, minutes=m, seconds=s)


def _people(raw: Path) -> list[str]:
    return sorted(raw.joinpath("RECORDS").read_text().split())


def spans(rhythm: list[tuple[int, str]], last: int, name: str) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Each rhythm label from its onset to the next one, the last to the record's end: starts, ends (samples), the
    format's rhythm and the annotator's own code. A run of one rhythm labelled twice stays two spans."""
    if bad := sorted({a for _, a in rhythm if a not in RHYTHMS}):
        raise Refused(f"{name}: rhythm {bad[0]!r}, which the reader does not know")
    starts = np.array([s for s, _ in rhythm], np.int64)
    ends = np.append(starts[1:], max(last, int(starts[-1]) + 1)) if len(starts) else starts
    keep = ends > starts
    return starts[keep], ends[keep], [RHYTHMS[a] for (_, a), k in zip(rhythm, keep) if k], [a for (_, a), k in zip(rhythm, keep) if k]


def beat_file(raw: Path, pid: str, dataset: dict) -> Path:
    """Where a record's beats are: the MIT-BIH AF database's corrected beats (.qrsc) where it has them, else its
    detector's (.qrs); the Long-Term AF database's own reviewed beats in its .atr."""
    if dataset["id"] == "ltaf-2007":
        return raw / f"{pid}.atr"
    return next(p for p in (raw / f"{pid}.qrsc", raw / f"{pid}.qrs") if p.is_file())


WORDS = {
    "mitbih-af-1983": {
        "beats": "The database's beat annotations: for 23 records the unaudited output of an automated QRS detector run on "
                 "the Holter ECG (the .qrs files), and for 05091 and 07859 the same beats corrected by hand (.qrsc).",
        "rhythm": "Rhythm changes the database's annotators marked on the two-lead Holter ECG: atrial fibrillation, atrial "
                  "flutter, junctional rhythm and all other rhythms as normal.",
        "session": "A ten-hour ambulatory ECG (Holter) recording made at Boston's Beth Israel Hospital, of a person "
                   "with atrial fibrillation, mostly paroxysmal. The day is a stand-in, 1 January 1970: the "
                   "header gives only a clock time, and records 08378, 08405 and 08455 not even that.",
        "consent": "Published by its authors on PhysioNet under the Open Data Commons Attribution licence, anonymised; "
                   "selftrials holds no consent of its own from this person.",
    },
    "ltaf-2007": {
        "beats": "The database's own beat annotations (.atr): an automated detector's beats reviewed and corrected by its "
                 "annotators, each labelled normal, premature atrial, premature ventricular or unclassifiable.",
        "rhythm": "Rhythm changes the database's annotators marked on the two-lead ECG: sinus rhythm and sinus "
                  "bradycardia, atrial fibrillation, atrial bigeminy, supraventricular tachyarrhythmia, ventricular "
                  "bigeminy, trigeminy and tachycardia, and idioventricular rhythm.",
        "session": "A day-long ambulatory ECG (Holter) recording of a person with paroxysmal or persistent atrial "
                   "fibrillation. The date and clock time are the header's.",
        "consent": "Published on PhysioNet under the Open Data Commons Attribution licence, anonymised; selftrials holds "
                   "no consent of its own from this person.",
    },
}


def person(raw: Path, pid: str, dataset: dict) -> tuple[dict, dict]:
    """One record: its beats as beat intervals on the chest device and its rhythm labels on the reference."""
    import pyarrow as pa
    from bodydata import recording

    fs, n, start = read_header(raw / f"{pid}.hea")
    beats = read_annotations(beat_file(raw, pid, dataset)).beats()
    rhythm = read_annotations(raw / f"{pid}.atr").rhythms()
    if len(beats) < 2 or not rhythm:
        raise Refused(f"{pid}: {len(beats)} beats and {len(rhythm)} rhythm labels; a record needs both")
    last = max(n, int(beats[-1]) + 1, rhythm[-1][0] + 1)
    a, b, rh, words = spans(rhythm, last, pid)
    t0 = int((start or EPOCH).timestamp() * 1e6)
    us = lambda s: t0 + np.round(np.asarray(s, np.int64) * (1e6 / fs)).astype(np.int64)  # noqa: E731
    w = WORDS[dataset["id"]]
    streams = [
        {"id": f"{REF}.rhythm", "device": REF, "kind": "rhythm", "made_by": {"kind": "reference"}, "unit": "rhythm",
         "clock": "holter", "note": w["rhythm"] + " Each label runs until the next one, the last to the record's end; before "
                                                 "the first, nothing says what the rhythm was."},
        {"id": f"{CHEST}.beats", "device": CHEST, "kind": "beat-intervals", "made_by": {"kind": "as-sold"}, "unit": "ms",
         "clock": "holter", "note": w["beats"] + f" Each is stamped at the beat that closes it, from the annotation's sample "
                                                 f"at {fs:g} a second rounded to the microsecond; the interval itself is "
                                                 "exact. The first beat opens the first interval and has no row of its own."},
    ]
    tables = {
        f"{REF}.rhythm": pa.table({"t": recording.stamps(us(a), "us"), "end": recording.stamps(us(b), "us"), "rhythm": rh,
                                   "words": words}),
        f"{CHEST}.beats": pa.table({"t": recording.stamps(us(beats[1:]), "us"), "ms": np.diff(beats) * (1000.0 / fs)}),
    }
    devices = [
        device(REF, "Holter rhythm annotations", "the database's annotators", "reference", "chest, as a Holter ECG is wired",
               place_on("chest", detail="two-lead ambulatory ECG, its rhythm read by the database's annotators"),
               "annotation", "annotated", "WFDB annotation files"),
        device(CHEST, "Beats of the Holter ECG", "the database's annotators", "device", "chest, as a Holter ECG is wired",
               place_on("chest", detail="the Holter's chest electrodes; the beats stand in for a chest strap or ECG patch"),
               "patch", "the database's beat annotations", "WFDB annotation files"),
    ]
    session = {"kind": "session", "start": iso(t0), "end": iso(int(us([last])[0])), "tz_offset_min": 0,
               "setting": "free-living", "note": w["session"]}
    clocks = [{"id": "holter", "kind": "logger", "to_utc_ms": 0,
               "note": "The Holter recorder's clock as the header gives it, in local time; no time zone is given, so it is stored as UTC."}]
    names = {f"{pid}.hea", f"{pid}.atr", beat_file(raw, pid, dataset).name}
    files = [f for f in dataset.get("files", []) if f["path"] in names]
    return describe(dataset, pid, person={}, session=session, devices=devices, references={"af": REF}, clocks=clocks,
                    streams=streams, members=files, consent=w["consent"]), tables


def convert(raw: Path, out: Path, dataset: dict, say=print, only: list[str] | None = None) -> list[Path]:
    return write_people(out, _people(raw), lambda pid: person(raw, pid, dataset), say, only)
