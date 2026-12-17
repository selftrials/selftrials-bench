"""HealthRing (Tang et al., 2026), Study 3: 20 people running on a treadmill for about forty minutes a session, most
on two days, with the authors' own reflective ring (Ring 1) on the left hand and a VivaLNK ECG patch on the chest.

The release holds one pandas pickle per person, one row per 30-second window, packed two to four people a zip. Each
zip is fetched, checked, read and removed in turn (pinned `after: convert`), so the 4.2 GB never sit on disk at once.
A pickle can run any code it names; these are read by an unpickler that builds only the pandas and numpy types the
files hold. Each session is its own recording, `<person>-<n>` in time order, with the person's id as its pseudonym.
The `oura_hr` column is never read: Oura rows wait on counsel."""

from __future__ import annotations

import importlib
import io
import json
import pickle
import re
import zipfile
from pathlib import Path

import numpy as np

from ..files import Refused, fetch_for_convert, read_member
from . import describe, device, iso, place_on
from .labels import Built, Keep, Rule, spans_of

FOLDER = "RingDatasetV2.1/"
RING, PATCH = "healthring-ring1", "vivalnk-patch"
ECG_HZ = 100
DETECTOR = "neurokit"
LIGHTS = (("infrared", "ir"), ("red", "red"), ("green", "green"))
LABELS = {"heart-rate": Rule("heart-rate", f"{PATCH}.r-peaks", keep=(
    Keep(f"{PATCH}.ecg", "gaps", "ECG missing"), Keep(f"{RING}.ppg", "gaps", "ring signal missing")))}
LEFT_OUT = ("ECG missing", "ring signal missing", "too few beats", "an interval out of range", "an irregular interval")


class PandasOnly(pickle.Unpickler):
    """Builds a DataFrame of numbers, text and numpy arrays and nothing else: any other name in the file is refused
    before it can run. The Study 1/2 files were written by numpy 1, which named its modules numpy.core."""

    ALLOWED = {("pandas.core.frame", "DataFrame"), ("pandas.core.internals.managers", "BlockManager"),
               ("pandas._libs.internals", "_unpickle_block"), ("pandas.core.indexes.base", "_new_Index"),
               ("pandas.core.indexes.base", "Index"), ("pandas.core.indexes.range", "RangeIndex"),
               ("numpy._core.numeric", "_frombuffer"), ("numpy._core.multiarray", "_reconstruct"),
               ("numpy._core.multiarray", "scalar"), ("numpy", "ndarray"), ("numpy", "dtype"), ("builtins", "slice")}
    RENAMED = {"numpy.core.numeric": "numpy._core.numeric", "numpy.core.multiarray": "numpy._core.multiarray"}

    def find_class(self, module, name):
        module = self.RENAMED.get(module, module)
        if (module, name) not in self.ALLOWED:
            raise Refused(f"the pickle names {module}.{name}, which is not one of the types these files hold; nothing in it was run")
        return getattr(importlib.import_module(module), name)

    def persistent_load(self, pid):
        raise Refused("the pickle asks for an outside object, which these files never do")


def load(data: bytes, name: str):
    import pandas as pd

    got = PandasOnly(io.BytesIO(data)).load()
    if not isinstance(got, pd.DataFrame):
        raise Refused(f"{name} holds a {type(got).__name__}, not the table the dataset's README gives")
    return got.sort_values("start", kind="stable").reset_index(drop=True)


def zips(dataset: dict) -> dict[str, list[str]]:
    """Each pinned zip and the people its name says it holds (`..._00050_00051.zip`: 00050 to 00051)."""
    out = {}
    for f in dataset.get("files", []):
        if got := re.search(r"_(\d{5})_(\d{5})\.zip$", f["path"]) or re.search(r"_part\d+\.zip$", f["path"]):
            out[f["path"]] = [f"{n:05d}" for n in range(int(got[1]), int(got[2]) + 1)] if got.lastindex else []
    return out


def pickle_of(dataset: dict, pid: str, ring: int = 1) -> dict:
    name = f"{FOLDER}{pid}_ring{ring}_processed.pkl"
    pin = next((m for m in dataset.get("members", []) if m["path"] == name), None)
    if pin is None:
        raise Refused(f"{name} has no pin in the dataset file's members")
    return pin


def sessions(table, name: str) -> list:
    """The windows of each session, in time order; a session's windows must not overlap."""
    out = []
    for _, part in table.groupby("session_name", sort=False):
        part = part.sort_values("start", kind="stable")
        if np.any(part["start"].to_numpy()[1:] <= part["end"].to_numpy()[:-1]):
            raise Refused(f"{name}: two windows of one session overlap")
        out.append(part)
    return sorted(out, key=lambda p: float(p["start"].iloc[0]))


def stamps_of(windows, column: str, hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Whole microseconds since 1970 for every sample of a 100-a-second column, each window's from its own start,
    and the samples; the empty first sample of each window is left out."""
    t, v = [], []
    for start, x in zip(windows["start"].to_numpy(), windows[column]):
        x = np.asarray(x, float)
        if len(x) != round(30 * hz):
            raise Refused(f"{column}: a window holds {len(x)} samples, not {round(30 * hz)}")
        t.append(np.round((start + np.arange(len(x)) / hz) * 1e6).astype(np.int64))
        v.append(x)
    t, v = np.concatenate(t), np.concatenate(v)
    return t[np.isfinite(v)], v[np.isfinite(v)]


def r_peaks(ecg: np.ndarray) -> np.ndarray:
    """R-peak sample indices by NeuroKit2's own default detector, cleaned as its ecg_process does for that method."""
    import neurokit2 as nk

    cleaned = nk.ecg_clean(ecg.astype(float), sampling_rate=ECG_HZ, method=DETECTOR)
    _, info = nk.ecg_peaks(cleaned, sampling_rate=ECG_HZ, method=DETECTOR, correct_artifacts=False)
    return np.unique(np.asarray(info["ECG_R_Peaks"], np.int64))


def session(windows, key: str, dataset: dict, pin: dict, detect=None) -> tuple[dict, dict]:
    """One treadmill session: the ring's three lights and motion, the patch's ECG as the authors put it on the ring's
    timeline, the R-peaks found in it, and the patch's own heart rate per window."""
    import pyarrow as pa
    from bodydata import recording

    pid = key.split("-")[0]
    tables, streams = {}, []
    if set(windows["fs"].tolist()) != {100}:
        raise Refused(f"{key}: a window is not at 100 a second")
    lights = {}
    for light, col in LIGHTS:
        t, lights[light] = stamps_of(windows, f"{col}-raw", 100)
        if light == "infrared":
            t_ppg = t
        elif not np.array_equal(t, t_ppg):
            raise Refused(f"{key}: the ring's lights are empty at different samples")
    tables[f"{RING}.ppg"] = pa.table({"t": recording.stamps(t_ppg, "us"), **lights})
    streams.append({"id": f"{RING}.ppg", "device": RING, "kind": "ppg", "made_by": {"kind": "as-sold"}, "unit": "channels",
                    "clock": "ring", "rate_hz": 100, "sensor": "ppg", "processing": "raw", "polarity": "pulse-down",
                    "channels": [{"name": light, "unit": "adc", "light": light} for light, _ in LIGHTS],
                    "note": "The ring's raw readings (the files' ir-raw, red-raw and green-raw). The ring read about 25 a "
                            "second; the authors put the readings on a 100-a-second grid by straight lines, so three "
                            "samples in four lie on a line between two readings. Each window's first sample is empty "
                            "in the files and is left out."})
    axes = {}
    for a in "xyz":
        t_acc, axes[a] = stamps_of(windows, f"a{a}-raw", 100)
    tables[f"{RING}.motion"] = pa.table({"t": recording.stamps(t_acc, "us"), **axes})
    streams.append({"id": f"{RING}.motion", "device": RING, "kind": "motion", "made_by": {"kind": "as-sold"}, "unit": "mg",
                    "clock": "ring", "rate_hz": 100, "sensor": "imu",
                    "note": "The files' ax-raw, ay-raw and az-raw, put on the 100-a-second grid as the light is. The "
                            "README says g or m/s2; the values sit near 1000 when the hand is still, so they are in mg."})
    t_ecg, ecg = stamps_of(windows, "ecg-raw-100", ECG_HZ)
    tables[f"{PATCH}.ecg"] = pa.table({"t": recording.stamps(t_ecg, "us"), "ecg": ecg})
    peaks = (detect or r_peaks)(ecg)
    beats = t_ecg[peaks]
    tables[f"{PATCH}.r-peaks"] = pa.table({"t": recording.stamps(beats[1:], "us"), "ms": np.diff(beats) / 1000.0})
    hr = windows["hr"].to_numpy(float)
    ok = np.isfinite(hr)
    tables[f"{PATCH}.hr"] = pa.table({"t": recording.stamps(np.round(windows["end"].to_numpy()[ok] * 1e6).astype(np.int64), "us"),
                                      "value": hr[ok]})
    streams += [
        {"id": f"{PATCH}.ecg", "device": PATCH, "kind": "ecg", "made_by": {"kind": "reference"}, "unit": "mV", "clock": "ring",
         "rate_hz": ECG_HZ, "sensor": "ecg", "processing": "raw", "channels": [{"name": "ecg", "unit": "mV"}],
         "note": "The files' ecg-raw-100: the patch's 128-a-second ECG put by the authors on the ring's 100-a-second "
                 "timeline. The files' own 128-a-second copy is not used: its stamps are when each one-second packet "
                 "reached the phone, and packets held up in the radio link arrive many to a second."},
        {"id": f"{PATCH}.r-peaks", "device": PATCH, "kind": "beat-intervals", "unit": "ms", "clock": "ring",
         "made_by": {"kind": "algorithm", "name": f"neurokit2 ecg_peaks, method {DETECTOR}", "version": _version("neurokit2"),
                     "from": [f"{PATCH}.ecg"]},
         "note": "R-peaks found in the 100-a-second ECG by NeuroKit2's own default detector (Makowski et al. 2021, Behav "
                 "Res Methods 53:1689) after its ecg_clean for that method, each stamped at its sample; the first opens "
                 "the first interval."},
        {"id": f"{PATCH}.hr", "device": PATCH, "kind": "heart-rate", "made_by": {"kind": "reference"}, "unit": "bpm", "clock": "ring",
         "grain_s": 30, "stamp": "end",
         "note": "The files' hr: the patch's own once-a-second heart rate, averaged by the authors over each window of "
                 "30 seconds (29.99 in the files), stamped at its end. Used only to check the reference worked out from the ECG."}]
    t0, t1 = int(round(windows["start"].iloc[0] * 1e6)), int(round(windows["end"].iloc[-1] * 1e6))
    tables[f"{PATCH}.activity"] = pa.table({"t": recording.stamps([t0], "us"), "end": recording.stamps([t1], "us"),
                                            "condition": ["run"], "words": ["treadmill running"]})
    streams.append({"id": f"{PATCH}.activity", "device": PATCH, "kind": "condition", "made_by": {"kind": "reference"},
                    "unit": "condition", "clock": "ring", "note": "The files' Label for every window of the session."})
    devices = [
        device(PATCH, "VivaLNK continuous ECG patch (FDA 510(k) K191870)", "VivaLNK", "reference", "chest", place_on("chest"),
               "patch", "Bluetooth to a phone, the patch's own SDK", "the authors' PhysRecorder software", [{"id": "ecg", "kind": "ecg"}]),
        device(RING, "HealthRing Ring 1, the authors' reflective ring", "Tsinghua University (research prototype)", "device",
               "a finger of the left hand", place_on("finger", "left"), "ring", "Bluetooth to a Windows computer",
               "the authors' PhysRecorder software", [{"id": "ppg", "kind": "ppg"}, {"id": "imu", "kind": "imu"}])]
    clocks = [{"id": "ring", "kind": "logger", "to_utc_ms": 0, "note": "UTC as the authors' software stamped each reading "
               "on arrival; every window's samples are placed from its own start at 100 a second."}]
    sess = {"kind": "session", "start": iso(t0), "end": iso(t1), "tz_offset_min": 480, "setting": "lab",
            "note": "Running on a treadmill with the arms swinging freely, as each person chose to run, for about forty minutes."}
    return describe(dataset, key, person={"pseudonym": pid, "sex": None, "age_band": None}, session=sess, devices=devices,
                    references={"heart-rate": PATCH}, clocks=clocks, streams=streams, members=[pin],
                    consent="Published by its authors under CC BY 4.0; selftrials holds no consent of its own from this person."), tables


def _version(package: str) -> str:
    from importlib.metadata import version

    return version(package)


def convert(raw: Path, out: Path, dataset: dict, say=print, only: list[str] | None = None, detect=None) -> list[Path]:
    """Each zip fetched, its people's sessions written, then removed; a session already written is left as it is."""
    from bodydata import recording

    from . import CONVERTER

    pins = {f["path"]: f for f in dataset.get("files", [])}
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for zname, people in zips(dataset).items():
        todo = [p for p in people if not only or any(k.split("-")[0] == p for k in only)]
        held = [f for p in todo for f in sorted(out.glob(f"{p}-*")) if f.is_dir()]
        if not todo or (not only and all(any(f.name.startswith(f"{p}-") for f in held) for p in todo)):
            written += held
            continue
        with zipfile.ZipFile(fetch_for_convert(raw, pins[zname])) as z:
            for pid in todo:
                pin = pickle_of(dataset, pid)
                table = load(read_member(z, pin["path"], pin), pin["path"])
                for n, windows in enumerate(sessions(table, pin["path"]), 1):
                    key = f"{pid}-{n}"
                    if only and key not in only and pid not in only:
                        continue
                    folder = out / key
                    if not folder.exists():
                        description, tables = session(windows, key, dataset, pin, detect)
                        recording.write(folder, description, tables, writer=CONVERTER)
                        say(f"  {key}: {len(windows)} windows written to {folder}")
                    written.append(folder)
                del table
        if pins[zname].get("after") == "convert":
            (raw / zname).unlink(missing_ok=True)
    return written


def about_labels(labels: Path, built: list[Built], recs: dict, dataset: dict) -> None:
    """reference.json: how many windows each rule left out, and the patch's own heart rate against the reference."""
    left, gaps = dict.fromkeys(LEFT_OUT, 0), []
    for b in built:
        for why, n in b.reasons().items():
            left[why] += n
        a, e, cols, _ = spans_of(recs[b.pid], f"{PATCH}.hr")
        keep = b.scored
        mid = (b.t_us[keep] + b.end_us[keep]) // 2
        k = np.searchsorted(a, mid, "right") - 1
        inside = (k >= 0) & (mid < e[np.clip(k, 0, None)])
        gaps.append(np.abs(cols["value"][k[inside]] - b.value[keep][inside]))
    g = np.concatenate(gaps) if gaps else np.zeros(0)
    check = {"windows": int(len(g)), "mae_bpm": round(float(g.mean()), 4) if len(g) else None,
             "within_5_bpm": round(float(np.mean(g <= 5)), 4) if len(g) else None}
    (labels / "reference.json").write_text(json.dumps({"detector": f"neurokit2 {DETECTOR}", "left_out": left,
                                                       "patch_agreement": check}, indent=2))
