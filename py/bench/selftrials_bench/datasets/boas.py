"""BOAS (López-Larraz et al., OpenNeuro ds005555, CC0): 128 nights in Bitbrain's sleep lab in Zaragoza from 100 healthy
adults, each recorded at once by a Micromed polysomnograph and Bitbrain's own forehead headband. The reference is the
three scorers' majority on the PSG. The headband gives two EEG channels near AF7 and AF8 and a forehead light signal;
its own stages (stage_ai) are an as-sold answer. On the nights with breathing belts, the PSG's finger oximeter pulse
is a second light signal and the belts give the breathing reference.

The headband's motion channels are not converted: their stated unit, g, cannot be right (at rest every axis reads
about -30 and the sum about 64 g), and no task reads them."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from ..files import Refused, fetch_for_convert
from . import describe, device, iso, place_on, write_people
from .labels import Keep, Rule

EPOCH, MINUTE, RATE = 30, 60, 256
PSG, HB, FINGER = "psg", "bitbrain-ikon-sleep", "finger-oximeter"
ZONE = ZoneInfo("Europe/Madrid")
CODES = {"0": "wake", "1": "n1", "2": "n2", "3": "n3", "4": "rem", "8": "unknown", "-2": "unknown"}
BELT_METHOD = "biosppy"  # NeuroKit2's rsp_clean and rsp_peaks after Carreiras et al. 2015: 0.1 to 0.35 Hz, then extrema
BELT_FLOOR_UV = 5.0  # a minute whose cleaned belt spreads less than this carries no breathing (sub-24's belts are dead)
BELTS_AGREE = 1.0  # breaths a minute the two belts may differ by in a minute that is scored
FLAT = 1e-2  # a channel whose EDF header gives a physical range under this holds one value all night
LABELS = {
    "sleep-stages": Rule("sleep-stages", f"{PSG}.stages", words=("wake", "light", "deep", "rem")),
    "breathing": Rule("breathing", f"{PSG}.breathing-rate", keep=(Keep(f"{HB}.ppg", "gaps", "no forehead light signal"),)),
}
CONSENT = ("Published by Bitbrain on OpenNeuro under CC0, with written informed consent and ethics approval (CEICA "
           "PI24/046); selftrials holds no consent of its own from this person.")


def edf_signals(path: Path, wanted: tuple[str, ...]) -> tuple[dict[str, tuple[np.ndarray, float]], datetime, dict[str, float]]:
    """The named signals of an EDF in their physical units with their rates, the start as written, and each signal's
    physical range from the header (0 for a channel held at one value). A missing name is left out of the first dict."""
    with open(path, "rb") as f:
        head = f.read(256)
        ns, records, duration = int(head[252:256]), int(head[236:244]), float(head[244:252])
        ext = f.read(256 * ns)
        data = np.fromfile(f, dtype="<i2")

    def field(offset: int, width: int) -> list[str]:
        return [ext[offset + i * width: offset + (i + 1) * width].decode("latin1").strip() for i in range(ns)]

    labels = field(0, 16)
    at = 16 * ns + 80 * ns + 8 * ns
    pmin, pmax, dmin, dmax = (np.array(field(at + 8 * ns * j, 8), float) for j in range(4))
    per = np.array(field(at + 32 * ns + 80 * ns, 8), int)
    if data.size != records * per.sum():
        raise Refused(f"{path.name}: {data.size} samples, the header promises {records * per.sum()}")
    block, out = data.reshape(records, per.sum()), {}
    for name in wanted:
        if labels.count(name) > 1:
            raise Refused(f"{path.name}: {labels.count(name)} signals called {name}")
        if name in labels:
            k = labels.index(name)
            raw = block[:, per[:k].sum(): per[:k + 1].sum()].ravel()
            gain = (pmax[k] - pmin[k]) / (dmax[k] - dmin[k])
            out[name] = ((pmin[k] + (raw - dmin[k]) * gain).astype(np.float32), per[k] / duration)
    dd, mm, yy = (int(x) for x in head[168:176].decode().split("."))
    h, mi, s = (int(x) for x in head[176:184].decode().split("."))
    start = datetime(2000 + yy if yy < 85 else 1900 + yy, mm, dd, h, mi, s)
    return out, start, dict(zip(labels, (pmax - pmin).tolist()))


def read_events(path: Path, column: str) -> list[str]:
    """One stage column of a BIDS events file as stage words, refused unless its rows are back to back every 30 s
    from the recording's start."""
    lines = path.read_text().splitlines()
    cols = lines[0].split("\t")
    rows = [dict(zip(cols, line.split("\t"))) for line in lines[1:] if line.strip()]
    onsets = np.array([float(r["onset"]) for r in rows])
    if not rows or onsets[0] != 0 or np.any(np.diff(onsets) != EPOCH) or any(float(r["duration"]) != EPOCH for r in rows):
        raise Refused(f"{path.name}: the stages are not back to back every {EPOCH} seconds from the recording's start")
    if stray := sorted({r[column] for r in rows} - set(CODES)):
        raise Refused(f"{path.name}: {column} holds {stray[0]!r}, which the dataset's README does not list")
    return [CODES[r[column]] for r in rows]


def belt_peaks(x: np.ndarray, rate: float) -> tuple[np.ndarray, np.ndarray]:
    """Breath peaks (sample indices) by NeuroKit2's biosppy method, and the cleaned belt they were found in."""
    import neurokit2 as nk

    clean = nk.rsp_clean(x.astype(float), sampling_rate=rate, method=BELT_METHOD)
    _, info = nk.rsp_peaks(clean, sampling_rate=rate, method=BELT_METHOD)
    return np.asarray(info["RSP_Peaks"], np.int64), np.asarray(clean)


def minute_rates(peaks: np.ndarray, clean: np.ndarray, rate: float, minutes: int) -> np.ndarray:
    """Breaths a minute in each minute from the start: 60 × (peaks − 1) over the time from its first peak to its last;
    NaN with under three peaks, or where the cleaned belt spreads under BELT_FLOOR_UV."""
    out = np.full(minutes, np.nan)
    t = peaks / rate
    n = int(MINUTE * rate)
    for k in range(minutes):
        q = t[(t >= k * MINUTE) & (t < (k + 1) * MINUTE)]
        if len(q) >= 3 and clean[k * n:(k + 1) * n].std() >= BELT_FLOOR_UV:
            out[k] = 60 * (len(q) - 1) / (q[-1] - q[0])
    return out


def flat_share(clean: np.ndarray, rate: float, minutes: int) -> float:
    """The share of minutes whose cleaned belt spreads under BELT_FLOOR_UV."""
    n = int(MINUTE * rate)
    return float(np.mean(clean[:minutes * n].reshape(minutes, n).std(axis=1) < BELT_FLOOR_UV))


def breathing_reference(thor: np.ndarray, abd: np.ndarray, rate: float, minutes: int, peaks=None) -> np.ndarray | None:
    """Each minute's breaths a minute: the mean of the two belts' rates where both have one and they agree within
    BELTS_AGREE, else NaN. None when either belt is flat in over half the night's minutes: it was off or dead."""
    found = [(peaks or belt_peaks)(x, rate) for x in (thor, abd)]
    if any(flat_share(clean, rate, minutes) > 0.5 for _, clean in found):
        return None
    a, b = (minute_rates(p, clean, rate, minutes) for p, clean in found)
    return np.where(np.abs(a - b) <= BELTS_AGREE, (a + b) / 2, np.nan)


def _version(name: str) -> str:
    from importlib.metadata import version

    return version(name)


def _files(dataset: dict, pid: str) -> list[dict]:
    return [f for f in dataset.get("files", []) if f["path"].startswith(f"{pid}/")]


def _ppg(dev: str, chan: str, unit: str, processing: str, note: str) -> dict:
    return {"id": f"{dev}.ppg", "device": dev, "kind": "ppg", "made_by": {"kind": "as-sold"},
            "unit": "channels", "clock": "psg", "rate_hz": RATE, "sensor": "ppg", "processing": processing,
            "channels": [{"name": chan, "unit": unit, "light": None}], "note": note}


def person(raw: Path, pid: str, dataset: dict, about: dict, peaks=None) -> tuple[dict, dict]:
    """One night: the scorers' stages, the headband's EEG, light signal and own stages, and on a breathing night the
    belts' breathing rate and the finger oximeter's pulse, all on the one clock the two recorders shared."""
    import pyarrow as pa
    from bodydata import recording

    pins = {f["path"]: f for f in _files(dataset, pid)}
    base = f"{pid}/eeg/{pid}_task-Sleep_acq-"
    hb_path, psg_path = f"{base}headband_eeg.edf", f"{base}psg_eeg.edf"
    hb, start, ranges = edf_signals(fetch_for_convert(raw, pins[hb_path]), ("HB_1", "HB_2", "HB_PULSE"))
    stages = read_events(raw / f"{base}psg_events.tsv", "stage_hum")
    sold = read_events(raw / f"{base}headband_events.tsv", "stage_ai")
    if len(sold) != len(stages):
        raise Refused(f"{pid}: the headband's events give {len(sold)} stretches, the PSG's {len(stages)}")
    n = len(stages) * EPOCH * RATE
    if any(r != RATE for _, r in hb.values()) or len(hb["HB_1"][0]) < n:
        raise Refused(f"{pid}: the headband's EDF is not {len(stages) * EPOCH} s at {RATE} a second")
    offset = int(start.replace(tzinfo=ZONE).utcoffset().total_seconds() // 60)
    t0 = int(start.replace(tzinfo=ZONE).timestamp()) * 10 ** 6
    t = recording.stamps(t0 + np.round(np.arange(n) * (10 ** 6 / RATE)).astype(np.int64), "us")
    s = t0 + np.arange(len(stages), dtype=np.int64) * EPOCH * 10 ** 6
    span = {"t": recording.stamps(s, "us"), "end": recording.stamps(s + EPOCH * 10 ** 6, "us")}
    streams, tables = [], {}

    def add(entry: dict, table: dict) -> None:
        streams.append(entry)
        tables[entry["id"]] = pa.table(table)

    add({"id": f"{PSG}.stages", "device": PSG, "kind": "sleep-stage", "made_by": {"kind": "reference"}, "unit": "stage", "clock": "psg",
         "scored_by": {"kind": "psg", "rules": "AASM", "scorers": 3},
         "note": "stage_hum: three sleep experts each scored the PSG in 30-second stretches by the AASM rules, and each stretch "
                 "takes the stage at least two gave; where all three differed a fourth scorer decided. Stretches the PSG was "
                 "disconnected for (code 8) are stored as unknown."}, {**span, "stage": stages})
    add({"id": f"{HB}.eeg", "device": HB, "kind": "eeg", "made_by": {"kind": "as-sold"}, "unit": "uV", "clock": "psg",
         "rate_hz": RATE, "sensor": "eeg", "processing": "raw",
         "channels": [{"name": "af7", "unit": "uV"}, {"name": "af8", "unit": "uV"}],
         "note": "The headband's two forehead EEG channels, HB_1 and HB_2, at about AF7 and AF8, referenced to the left mastoid "
                 "(the BIDS sidecar), from the EDF's 16-bit samples in microvolts. Only the recorder's 0.15 Hz high-pass was "
                 "applied. Stamps are rounded to the whole microsecond."},
        {"t": t, "af7": hb["HB_1"][0][:n].astype(float), "af8": hb["HB_2"][0][:n].astype(float)})
    if "HB_PULSE" in hb and ranges.get("HB_PULSE", 0) > FLAT:
        add(_ppg(HB, "light", "nA", "device-filtered",
                 "HB_PULSE, the headband's forehead light sensor, in nanoamperes as the EDF gives it, after the recorder's "
                 "0.1 to 10 Hz band-pass (the EDF header). The light's colour is not given."),
            {"t": t, "light": hb["HB_PULSE"][0][:n].astype(float)})
    add({"id": f"{HB}.stages", "device": HB, "kind": "sleep-stage", "made_by": {"kind": "as-sold"}, "unit": "stage", "clock": "psg",
         "note": "stage_ai in the headband's events file: Bitbrain's own network scoring the headband's signals in 30-second "
                 "stretches (Esparza-Iaizzo et al. 2026). The README says the network was trained and checked by "
                 "cross-validation on these same nights against the scorers' stages. Code -2, artefact or missing, is unknown."},
        {**span, "stage": sold})

    breathing = psg_path in pins
    if breathing:
        psg, pstart, pranges = edf_signals(fetch_for_convert(raw, pins[psg_path]), ("PSG_THOR", "PSG_ABD", "PSG_PULSE"))
        if pstart != start or any(r != RATE for _, r in psg.values()) or len(psg["PSG_THOR"][0]) < n:
            raise Refused(f"{pid}: the PSG's EDF does not start with the headband's, or is not {n / RATE:g} s at {RATE} a second")
        minutes = n // (MINUTE * RATE)
        thor, abd = psg["PSG_THOR"][0][:n], psg["PSG_ABD"][0][:n]
        brpm = breathing_reference(thor, abd, RATE, minutes, peaks)
        brpm = np.full(minutes, np.nan) if brpm is None else brpm
        m = t0 + np.arange(minutes, dtype=np.int64) * MINUTE * 10 ** 6
        add({"id": f"{PSG}.belts", "device": PSG, "kind": "breathing", "made_by": {"kind": "reference"}, "unit": "channels",
             "clock": "psg", "rate_hz": RATE, "sensor": "respiration", "processing": "raw",
             "channels": [{"name": "thoracic", "unit": "uV"}, {"name": "abdominal", "unit": "uV"}],
             "note": "PSG_THOR and PSG_ABD, the thoracic and abdominal breathing belts, as the EDF gives them in microvolts."},
            {"t": t, "thoracic": thor.astype(float), "abdominal": abd.astype(float)})
        keep = np.isfinite(brpm)
        add({"id": f"{PSG}.breathing-rate", "device": PSG, "kind": "resp-rate", "unit": "breaths/min", "clock": "psg",
             "grain_s": MINUTE, "stamp": "start",
             "made_by": {"kind": "algorithm", "name": f"neurokit2 rsp_peaks, method {BELT_METHOD}", "version": _version("neurokit2"),
                         "from": [f"{PSG}.belts"]},
             "note": f"Breaths a minute in each minute from the session's start, from each belt alone: NeuroKit2's rsp_clean and "
                     f"rsp_peaks with method biosppy (a 0.1 to 0.35 Hz band-pass, then the breath peaks; Carreiras et al. "
                     f"2015, Makowski et al. 2021), and 60 × (peaks − 1) over the time from the minute's first peak to its last. "
                     f"A minute is kept where both belts have three peaks or more, each cleaned belt spreads at least "
                     f"{BELT_FLOOR_UV:g} µV, and the two agree within {BELTS_AGREE:g} breath a minute; its value is their mean. "
                     f"A night is given no value where either cleaned belt spreads under {BELT_FLOOR_UV:g} µV in over half its "
                     f"minutes, as sub-24's belts do. The band-pass cannot follow breathing faster than 21 a minute."},
            {"t": recording.stamps(m[keep], "us"), "value": brpm[keep]})
        if "PSG_PULSE" in psg and pranges.get("PSG_PULSE", 0) > FLAT:
            add(_ppg(FINGER, "pleth", "relative", "unknown",
                     "PSG_PULSE, the polysomnograph's finger pulse oximeter waveform, as the EDF gives it with no unit. It is "
                     "stored at 256 a second but changes about every third sample, so the oximeter's own rate is lower."),
                {"t": t, "pleth": psg["PSG_PULSE"][0][:n].astype(float)})

    devices = [
        device(PSG, "Brain Quick Plus Evolution polysomnograph", "Micromed", "reference", "head and body, as a sleep lab wires it",
               place_on("head", detail="polysomnography: six EEG, EOG and chin EMG leads, scored by three sleep experts"),
               "research-logger", "the three scorers' consensus in the BIDS events file", "FieldTrip data2bids",
               [{"id": "eeg", "kind": "eeg"}, {"id": "respiration", "kind": "respiration"}]),
        device(HB, "IKON Sleep headband", "Bitbrain", "device", "forehead, as the headband is worn",
               place_on("head", detail="forehead: two EEG electrodes at about AF7 and AF8, and a light sensor"), "headband",
               "recorded on the headband, exported by its authors as EDF", "FieldTrip data2bids",
               [{"id": "eeg", "kind": "eeg"}, {"id": "ppg", "kind": "ppg"}, {"id": "imu", "kind": "imu"}]),
    ]
    if f"{FINGER}.ppg" in tables:
        devices.append(device(FINGER, "pulse oximeter of the polysomnograph", "Micromed", "device", "a finger, as a sleep lab clips it",
                              place_on("finger", detail="the polysomnograph's finger pulse oximeter; it stands in for a ring's light signal"),
                              "clip", "recorded by the polysomnograph, exported by its authors as EDF", "FieldTrip data2bids",
                              [{"id": "ppg", "kind": "ppg"}]))
    session = {"kind": "night", "start": iso(int(s[0])), "end": iso(int(s[-1]) + EPOCH * 10 ** 6), "tz_offset_min": offset,
               "setting": "lab", "note": "A night in Bitbrain's sleep lab in Zaragoza, from the first scored stretch to the end "
                                         "of the last. The two recorders were started together and share one clock; both EDFs "
                                         "give the same start, read as Zaragoza's wall time."}
    clocks = [{"id": "psg", "kind": "logger", "to_utc_ms": -offset * 60_000,
               "note": f"Both EDFs stamp Zaragoza's wall time; {offset} minutes are taken off, Europe/Madrid's offset that night."}]
    sex = {"F": "female", "M": "male"}.get(about.get("sex", ""))
    refs = {"sleep-stages": PSG, **({"breathing": PSG} if breathing else {})}
    return describe(dataset, pid, person={"sex": sex}, session=session, devices=devices, references=refs, clocks=clocks,
                    streams=streams, members=_files(dataset, pid), consent=CONSENT), tables


def people(raw: Path) -> list[str]:
    """Each person's first night: 28 of the 100 slept two, and a second night would count them twice."""
    first: dict[str, str] = {}
    for rec, row in sorted(participants(raw).items(), key=lambda kv: int(kv[0][4:])):
        first.setdefault(row["pid"], rec)
    return sorted(first.values(), key=lambda s: int(s[4:]))


def participants(raw: Path) -> dict[str, dict[str, str]]:
    lines = (raw / "participants.tsv").read_text().splitlines()
    cols = lines[0].split("\t")
    return {r["participant_id"]: r for r in (dict(zip(cols, line.split("\t"))) for line in lines[1:] if line.strip())}


def convert(raw: Path, out: Path, dataset: dict, say=print, only: list[str] | None = None, peaks=None) -> list[Path]:
    """Each night written, its EDFs fetched just before and removed just after, so they are never all held at once."""
    about = participants(raw)

    def one(pid: str) -> tuple[dict, dict]:
        try:
            return person(raw, pid, dataset, about.get(pid, {}), peaks)
        finally:
            for f in _files(dataset, pid):
                if f.get("after") == "convert":
                    (raw / f["path"]).unlink(missing_ok=True)

    return write_people(out, people(raw), one, say, only)
