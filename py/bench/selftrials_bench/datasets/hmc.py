"""HMC (Alvarez-Estevez and Rijsman, PhysioNet 2022): 151 whole nights in the Haaglanden Medisch Centrum sleep
centre, each a SOMNOmedics polysomnogram with one ECG lead (modified lead II, 256 a second) beside the technicians'
AASM 2.4 scoring in 30-second stretches. The bench reads the ECG and the scoring only: the ECG's R-peaks become beat
intervals on a chest device, the way a chest strap or ECG patch gives them, and the scoring is the reference."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..files import Refused
from . import describe, device, iso, place_on, write_people
from .labels import Keep, Rule

EPOCH = 30
PSG, CHEST = "psg", "chest-ecg"
DETECTOR = "neurokit"  # NeuroKit2's default R-peak method (Makowski et al. 2021), as galaxyppg.py uses on the Polar H10
STAGES = {"Sleep stage W": "wake", "Sleep stage N1": "n1", "Sleep stage N2": "n2", "Sleep stage N3": "n3",
          "Sleep stage R": "rem", "Sleep stage ?": "unknown"}
FLAT_UV = 5.0  # a stretch whose ECG spreads less than this is a lead off or pinned at the recorder's rail
LEAD_OFF = "under half the night's usual beats: the ECG lead was off or too noisy for its R-peaks"
LABELS = {"sleep-stages": Rule("sleep-stages", f"{PSG}.stages", keep=(Keep(f"{CHEST}.beats", "half-median", LEAD_OFF),),
                               words=("wake", "light", "deep", "rem"))}


def _people(raw: Path) -> list[str]:
    return sorted(p.stem for p in (raw / "recordings").glob("SN*.edf"))


def flat_share(ecg: np.ndarray, rate: float, stretches: int) -> float:
    """The share of the scored stretches whose ECG spreads under FLAT_UV microvolts."""
    n = int(EPOCH * rate)
    return float(np.mean(ecg[:stretches * n].reshape(stretches, n).std(axis=1) < FLAT_UV))


def kept(raw: Path, pid: str) -> bool:
    """A night is converted unless its ECG is flat in over half its scored stretches: no beats to stage it from."""
    ecg, rate, _ = read_edf(raw / "recordings" / f"{pid}.edf")
    return flat_share(ecg, rate, len(read_scoring(raw / "recordings" / f"{pid}_sleepscoring.txt"))) <= 0.5


def read_edf(path: Path, label: str = "ECG") -> tuple[np.ndarray, float, datetime]:
    """One signal of an EDF file in its physical unit, its samples a second, and the file's start as written (the
    header's dd.mm.yy hh.mm.ss, a year under 85 being 20yy as the EDF specification says)."""
    with open(path, "rb") as f:
        head = f.read(256)
        ns, records, duration = int(head[252:256]), int(head[236:244]), float(head[244:252])
        ext = f.read(256 * ns)
        data = np.fromfile(f, dtype="<i2")

    def field(offset: int, width: int) -> list[str]:
        return [ext[offset + i * width: offset + (i + 1) * width].decode("ascii").strip() for i in range(ns)]

    labels = field(0, 16)
    if labels.count(label) != 1:
        raise Refused(f"{path.name}: {labels.count(label)} signals called {label}")
    k = labels.index(label)
    at = 16 * ns + 80 * ns + 8 * ns
    pmin, pmax, dmin, dmax = (np.array(field(at + 8 * ns * j, 8), float) for j in range(4))
    per = np.array(field(at + 32 * ns + 80 * ns, 8), int)
    if data.size != records * per.sum():
        raise Refused(f"{path.name}: {data.size} samples, the header promises {records * per.sum()}")
    block = data.reshape(records, per.sum())[:, per[:k].sum(): per[:k + 1].sum()].ravel()
    gain = (pmax[k] - pmin[k]) / (dmax[k] - dmin[k])
    day, clock = head[168:176].decode(), head[176:184].decode()
    dd, mm, yy = (int(x) for x in day.split("."))
    h, mi, s = (int(x) for x in clock.split("."))
    start = datetime(2000 + yy if yy < 85 else 1900 + yy, mm, dd, h, mi, s, tzinfo=timezone.utc)
    return (pmin[k] + (block - dmin[k]) * gain).astype(np.float32), per[k] / duration, start


def read_scoring(path: Path) -> list[tuple[float, float, str]]:
    """The scoring file's sleep stages as (onset s, duration s, stage), in order; lights markers are left out."""
    out = []
    for line in path.read_text().splitlines()[1:]:
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 5 or not cols[4].startswith("Sleep stage"):
            continue
        if cols[4] not in STAGES:
            raise Refused(f"{path.name}: {cols[4]!r}, which the dataset does not use")
        out.append((float(cols[2]), float(cols[3]), STAGES[cols[4]]))
    onsets = np.array([o for o, _, _ in out])
    if not out or onsets[0] != 0 or np.any(np.diff(onsets) != EPOCH) or any(d != EPOCH for _, d, _ in out):
        raise Refused(f"{path.name}: the stages are not back to back every {EPOCH} seconds from the file's start")
    return out


def r_peaks(ecg: np.ndarray, rate: float) -> np.ndarray:
    """R-peak sample indices by NeuroKit2's own default detector, cleaned as its ecg_process does for that method."""
    import neurokit2 as nk

    cleaned = nk.ecg_clean(ecg.astype(float), sampling_rate=rate, method=DETECTOR)
    _, info = nk.ecg_peaks(cleaned, sampling_rate=rate, method=DETECTOR, correct_artifacts=False)
    return np.unique(np.asarray(info["ECG_R_Peaks"], np.int64))


def _version(name: str) -> str:
    from importlib.metadata import version

    return version(name)


def person(raw: Path, pid: str, dataset: dict, detect=None) -> tuple[dict, dict]:
    """One night: the stages from the first scored stretch to the end of the last, the ECG over that span, and the
    beat intervals worked out from it."""
    import pyarrow as pa
    from bodydata import recording

    ecg, rate, start = read_edf(raw / "recordings" / f"{pid}.edf")
    if rate != 256:
        raise Refused(f"{pid}.edf: ECG at {rate:g} a second, the dataset says 256")
    stages = read_scoring(raw / "recordings" / f"{pid}_sleepscoring.txt")
    n = int(len(stages) * EPOCH * rate)
    if len(ecg) < n:
        raise Refused(f"{pid}.edf: {len(ecg) / rate:g} s of ECG, the scoring runs {n / rate:g} s")
    ecg = ecg[:n]
    t0 = int(start.timestamp()) * 10 ** 6
    t = t0 + np.round(np.arange(n) * (10 ** 6 / rate)).astype(np.int64)
    peaks = (detect or r_peaks)(ecg, rate)
    if len(peaks) and (peaks[0] < 0 or peaks[-1] >= n):
        raise Refused(f"{pid}.edf: the detector gave an R-peak outside the recording")
    beats = t[peaks]
    s = t0 + np.arange(len(stages), dtype=np.int64) * EPOCH * 10 ** 6
    streams = [
        {"id": f"{PSG}.stages", "device": PSG, "kind": "sleep-stage", "made_by": {"kind": "reference"}, "unit": "stage", "clock": "psg",
         "scored_by": {"kind": "psg", "rules": "AASM 2.4", "scorers": 1},
         "note": "The sleep centre's scoring in 30-second stretches by one of its technicians, as the dataset's scoring file gives it."},
        {"id": f"{PSG}.ecg", "device": PSG, "kind": "ecg", "made_by": {"kind": "reference"}, "unit": "uV", "clock": "psg",
         "rate_hz": 256, "sensor": "ecg", "processing": "raw", "channels": [{"name": "ecg", "unit": "uV"}],
         "note": "The polysomnogram's one ECG lead, modified lead II, from the EDF file's 16-bit samples in microvolts. Only the "
                 "recorder's analogue pre-filter was applied (in the EDF header, for example HP 1 Hz, LP 150 Hz). Stamps are "
                 "rounded to the whole microsecond. It sits on the reference device, so no algorithm reads it."},
        {"id": f"{CHEST}.beats", "device": CHEST, "kind": "beat-intervals", "unit": "ms", "clock": "psg",
         "made_by": {"kind": "algorithm", "name": f"neurokit2 ecg_peaks, method {DETECTOR}", "version": _version("neurokit2"),
                     "from": [f"{PSG}.ecg"]},
         "note": "R-peaks found in the ECG by NeuroKit2's own default detector (Makowski et al. 2021, "
                 "https://doi.org/10.3758/s13428-020-01516-y) after its ecg_clean for that method, with no artefact correction, "
                 "each stamped at the ECG sample it falls on; the first peak opens the first interval and has no row of its own. "
                 "These are the intervals a chest strap or ECG patch would give."},
    ]
    tables = {
        f"{PSG}.stages": pa.table({"t": recording.stamps(s, "us"), "end": recording.stamps(s + EPOCH * 10 ** 6, "us"),
                                   "stage": [st for _, _, st in stages]}),
        f"{PSG}.ecg": pa.table({"t": recording.stamps(t, "us"), "ecg": ecg}),
        f"{CHEST}.beats": pa.table({"t": recording.stamps(beats[1:], "us"), "ms": np.diff(beats) / 1000.0}),
    }
    devices = [
        device(PSG, "SOMNOscreen polysomnograph", "SOMNOmedics", "reference", "head and body, as a sleep centre wires it",
               place_on("head", detail="polysomnography: four EEG, two EOG and chin EMG leads, scored by the centre's technicians"),
               "research-logger", "the sleep centre's own scoring", "the centre's scoring software",
               [{"id": "eeg", "kind": "eeg"}, {"id": "ecg", "kind": "ecg"}]),
        device(CHEST, "ECG lead of the polysomnograph (modified lead II)", "SOMNOmedics", "device", "chest, as a lead II ECG is placed",
               place_on("chest", detail="two Ag/AgCl electrodes on the chest wired to the polysomnograph; it stands in for a chest strap or ECG patch"),
               "patch", "the beat intervals worked out from the polysomnograph's ECG", "selftrials-bench convert"),
    ]
    session = {"kind": "night", "start": iso(int(s[0])), "end": iso(int(s[-1]) + EPOCH * 10 ** 6), "tz_offset_min": 0,
               "setting": "lab", "note": "A night in the sleep centre, some at home after set-up there, from its first scored "
                                         "stretch to the end of its last: the dataset clips each night to lights off and on. "
                                         "The date is the dataset's anonymised stand-in, 1 January 2001, for a night in 2018; "
                                         "the time of day is the centre's Dutch local clock, stored as if it were UTC."}
    clocks = [{"id": "psg", "kind": "logger", "to_utc_ms": 0, "note": "The polysomnograph's clock, in local time; the dataset "
                                                                       "gives no time zone, so it is stored as UTC."}]
    files = [f for f in dataset.get("files", []) if Path(f["path"]).name in (f"{pid}.edf", f"{pid}_sleepscoring.txt")]
    return describe(dataset, pid, person={}, session=session, devices=devices, references={"sleep-stages": PSG}, clocks=clocks,
                    streams=streams, members=files, consent="Published by its authors on PhysioNet under the dataset's licence, "
                                                            "anonymised, with ethics approval for reuse (METC-19-065); selftrials "
                                                            "holds no consent of its own from this person."), tables


def convert(raw: Path, out: Path, dataset: dict, say=print, only: list[str] | None = None) -> list[Path]:
    if stray := sorted(set(only or []) - set(_people(raw))):
        raise Refused(f"{stray[0]} is not one of this dataset's people")
    people = []
    for pid in only or _people(raw):
        if kept(raw, pid):
            people.append(pid)
        else:
            say(f"  {pid}: left out, its ECG is flat in over half the night's scored stretches")
    return write_people(out, people, lambda pid: person(raw, pid, dataset), say, None)
