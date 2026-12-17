"""HealthRing: made-up treadmill and stimulus-study tables in zips read and removed, each treadmill session its own
recording with beats from the ECG, the Galaxy Ring's readings each paired once with the oximeter, and no Oura value
read. Made-up tables are pickled by today's pandas, whose class names differ from the release's, so they are loaded
plainly here and the restricted unpickler is tested on its own."""

import hashlib
import io
import os
import pickle
import zipfile

import numpy as np
import pandas as pd
import pytest

from selftrials_bench.datasets import healthring as hr, healthring_study1 as s1
from selftrials_bench.files import Refused, dataset_digest, sha256_file

OBJ = lambda xs: pd.Series(list(xs), dtype=object)  # noqa: E731


def treadmill(sessions: list[float], windows: int = 3) -> pd.DataFrame:
    """Windows of 30 s at 100 a second, the first sample of each empty; a beat every second in the ECG."""
    starts = [s + 30.0 * k for s in sessions for k in range(windows)]
    wave = lambda v: OBJ(np.concatenate([[np.nan], np.full(2999, v)]) for _ in starts)  # noqa: E731
    ecg = np.zeros(3000)
    ecg[50::100] = 1.0
    return pd.DataFrame({"start": starts, "end": [s + 29.99 for s in starts], "fs": [100] * len(starts),
                         **{f"{c}-raw": wave(k) for k, c in enumerate(("ir", "red", "green", "ax", "ay", "az"))},
                         "ecg-raw-100": OBJ(ecg for _ in starts), "hr": [60.0] * len(starts),
                         "session_name": OBJ(f"s{i}" for i, _ in enumerate(sessions) for _ in range(windows))})


def stimulus() -> pd.DataFrame:
    """Six windows of the stimulus study: one reading filed under two touching windows, one under one, one with no
    oximeter value; an Oura column that must never be read."""
    return pd.DataFrame({"start": [0.0, 30.0, 60.0, 90.0, 120.0, 150.0], "end": [30.0, 60.0, 90.0, 120.0, 150.0, 180.0],
                         "hr": [70.0, 74.0, 80.0, 90.0, 95.0, np.nan], "samsung_hr": OBJ([72.0, 72.0, None, 95.0, None, 99.0]),
                         "oura_hr": OBJ([1.0] * 6), "Experiment": OBJ(["Health"] * 6),
                         "Label": OBJ(["sitting", "sitting", "spo2", "deepsquat", "deepsquat", "deepsquat"])})


def zipped(tmp, name: str, tables: dict[str, pd.DataFrame]) -> tuple[dict, list[dict]]:
    buf = io.BytesIO()
    members = {f"{hr.FOLDER}{k}": pickle.dumps(v) for k, v in tables.items()}
    with zipfile.ZipFile(buf, "w") as z:
        for k, data in members.items():
            z.writestr(k, data)
    (tmp / name).write_bytes(buf.getvalue())
    pins = [{"path": k, "sha256": hashlib.sha256(v).hexdigest(), "bytes": len(v)} for k, v in members.items()]
    return {"path": name, "url": "https://example.org/x", "sha256": sha256_file(tmp / name), "bytes": len(buf.getvalue()),
            "after": "convert"}, pins


@pytest.fixture
def plain_pickles(monkeypatch):
    for mod in (hr, s1):
        monkeypatch.setattr(mod, "load", lambda data, name: pickle.loads(data).sort_values("start").reset_index(drop=True))


def test_each_treadmill_session_is_a_recording_and_its_zip_is_removed(tmp_path, plain_pickles):
    from bodydata import recording

    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    f, members = zipped(raw, "RingDatasetV2.1_Study3_Treadmill_00050_00050.zip",
                        {"00050_ring1_processed.pkl": treadmill([1.7e9 + 600, 1.7e9])})
    ds = {"id": "healthring-2026", "files": [f], "members": members, "digest": dataset_digest([f])}
    hr.convert(raw, out, ds, say=lambda *_: None, detect=lambda ecg: np.flatnonzero(ecg > 0.5))
    assert sorted(p.name for p in out.iterdir()) == ["00050-1", "00050-2"] and not (raw / f["path"]).exists()
    rec = recording.open(out / "00050-1")
    assert rec.table(f"{hr.RING}.ppg")["t"].cast("int64").to_numpy()[0] == int(1.7e9 * 1e6) + 10_000
    assert rec.form_factor(hr.RING) == "ring" and rec.placement(hr.RING)["site"] == "finger"
    assert np.allclose(rec.stream(f"{hr.PATCH}.r-peaks")["ms"][:2], 1000.0)
    assert rec.description["person"]["pseudonym"] == "00050"


def test_galaxy_readings_pair_once_with_the_oximeter_and_oura_is_never_read(tmp_path, plain_pickles):
    from bodydata import recording

    got = s1.readings(stimulus()[list(s1.READ)], "made up")
    assert [(r["start"], r["end"], r["value"]) for r in got] == [(0.0, 60.0, 72.0), (90.0, 120.0, 95.0), (150.0, 180.0, 99.0)]
    assert got[0]["reference"] == 72.0 and np.isnan(got[2]["reference"])
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    table = stimulus().iloc[:4]
    f, members = zipped(raw, "RingDatasetV2.1_Study12_part01.zip", {"00001_ring1_processed.pkl": table})
    s1.convert(raw, out, {"id": "healthring-study1-2026", "files": [f], "members": members}, say=lambda *_: None)
    rec = recording.open(out / "00001")
    assert rec.stream(f"{s1.GALAXY}.hr")["value"].tolist() == [72.0, 95.0]
    assert "oura" not in str(rec.description).lower() and not any("oura" in s["id"] for s in rec.streams())


def test_two_readings_in_touching_windows_stay_two():
    t = stimulus()
    t.loc[2, "samsung_hr"], t.loc[2, "Label"] = 80.0, "sitting"
    got = s1.readings(t[list(s1.READ)], "made up")
    assert [(r["end"], r["value"], r["reference"]) for r in got[:2]] == [(60.0, 72.0, 72.0), (90.0, 80.0, 80.0)]


def test_the_unpickler_builds_only_tables_and_runs_nothing():
    class Boom:
        def __reduce__(self):
            return (os.system, ("true",))
    with pytest.raises(Refused, match="nothing in it was run"):
        hr.load(pickle.dumps(Boom()), "made up")
    with pytest.raises(Refused, match="holds a ndarray"):
        hr.load(pickle.dumps(np.arange(3)), "made up")
