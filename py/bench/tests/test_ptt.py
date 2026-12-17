"""Pulse Transit Time PPG: a made-up WFDB record (format 212 and an annotation file) read as published, written as one
recording per activity with both finger sensors' lights named from the files, and labelled from the authors' R-peaks."""

import numpy as np
import pytest

from selftrials_bench.datasets import prepare, ptt
from selftrials_bench.files import Place, Refused, dataset_digest
from test_bench import pinned, write_task

N = 500 * 20
GAINS = {"ecg": 1000.0, "a_x": 100.0, "a_y": 100.0, "a_z": 100.0}


def pack212(adu: np.ndarray) -> bytes:
    v = (adu.reshape(-1).astype(np.int64) & 0xFFF).reshape(-1, 2)
    out = np.empty((len(v), 3), np.uint8)
    out[:, 0], out[:, 1], out[:, 2] = v[:, 0] & 0xFF, (v[:, 0] >> 8) | ((v[:, 1] >> 8) << 4), v[:, 1] & 0xFF
    return out.tobytes()


def record(name: str, activity: str, accel_g: float = 9.8, codes: tuple = ()) -> dict[str, bytes]:
    """20 s at 500 a second: a beat every second, each finger light a pulse of its own size, the IMU still."""
    t = np.arange(N) / 500
    signal = {s: np.zeros(N) for s in ptt.SIGNALS}
    signal["ecg"][250::500] = 1.0
    for k, s in enumerate(("pleth_1", "pleth_2", "pleth_3", "pleth_4", "pleth_5", "pleth_6")):
        signal[s] = 100 * (k + 1) + 50 * np.sin(2 * np.pi * t)
    signal["a_z"][:] = accel_g
    adu = np.column_stack([np.round(signal[s] * GAINS.get(s, 1.0)) for s in ptt.SIGNALS])
    head = [f"{name} {len(ptt.SIGNALS)} 500 {N}"] + [
        f"{name}.dat 212 {GAINS.get(s, 1.0)}(0)/{'mV' if s == 'ecg' else 'adu'} 12 0 0 0 0 {s}" for s in ptt.SIGNALS]
    head.append(f"# <age>: 25 <gender>: female <activity>: {activity}")
    beats = np.arange(250, N, 500)
    words = [(1 << 10) | int(d) for d in np.diff(np.concatenate([[0], beats]))] + [c << 10 for c in codes] + [0]
    return {f"{name}.hea": "\n".join(head).encode(), f"{name}.dat": pack212(adu), f"{name}.atr": np.array(words, "<u2").tobytes()}


def tree(tmp, **kw) -> tuple[Place, dict]:
    place = Place(tmp / "repo", tmp / "data")
    held = {**record("s1_sit", "sit", **kw), **record("s1_run", "run")}
    raw = place.raw(ptt.DATASET)
    raw.mkdir(parents=True)
    for name, data in held.items():
        (raw / name).write_bytes(data)
    files = pinned(held)
    ds = {"id": ptt.DATASET, "download": "https://example.org/", "people": 1, "device": ptt.PROXIMAL, "files": files,
          "digest": dataset_digest(files)}
    write_task(place.bench, {"id": "heart-rate-activity", "gives": "heart-rate", "measure": "heart-rate",
                             "at": {"kind": "windows", "width_s": 8, "step_s": 2},
                             "metric": {"id": "mae-bpm", "name": "Mean error"}, "datasets": [ds]})
    return place, ds


def test_each_activity_is_a_recording_with_both_sensors_lights_named(tmp_path):
    from bodydata import recording

    place, ds = tree(tmp_path)
    ptt.convert(place.raw(ptt.DATASET), place.recordings(ptt.DATASET), ds, say=lambda *_: None)
    assert sorted(p.name for p in place.recordings(ptt.DATASET).iterdir()) == ["s1-run", "s1-sit"]
    rec = recording.open(place.recordings(ptt.DATASET) / "s1-sit")
    assert rec.description["person"]["pseudonym"] == "s1" and rec.description["person"]["sex"] == "female"
    base = rec.stream(f"{ptt.PROXIMAL}.ppg")
    assert {c: round(float(base[c].mean())) for c in ("red", "infrared", "green")} == {"red": 400, "infrared": 500, "green": 600}
    assert round(float(rec.stream(f"{ptt.DISTAL}.ppg")["green"].mean())) == 300
    assert rec.placement(ptt.PROXIMAL)["site"] == "finger" and rec.form_factor(ptt.PROXIMAL) == "clip"
    assert np.allclose(rec.stream(f"{ptt.ECG}.r-peaks")["ms"], 1000.0)


def test_labels_are_sixty_beats_a_minute_from_the_authors_beats(tmp_path):
    place, ds = tree(tmp_path)
    ptt.convert(place.raw(ptt.DATASET), place.recordings(ptt.DATASET), ds, say=lambda *_: None)
    prepare.prepare(place, "heart-rate-activity", say=lambda *_: None)
    rows = (place.labels("heart-rate-activity", ptt.DATASET) / "s1-sit.csv").read_text().splitlines()[1:]
    assert len(rows) >= 5 and all(abs(float(r.split(",")[1]) - 60) < 1e-6 for r in rows)


def test_acceleration_not_in_metres_a_second_squared_is_refused(tmp_path):
    place, ds = tree(tmp_path, accel_g=1.0)
    with pytest.raises(Refused, match="not in m/s2"):
        ptt.convert(place.raw(ptt.DATASET), place.recordings(ptt.DATASET), ds, say=lambda *_: None, only=["s1-sit"])


def test_an_annotation_other_than_a_normal_beat_is_refused():
    with pytest.raises(Refused, match="code 5"):
        ptt.beats(record("s2_sit", "sit", codes=(5,))["s2_sit.atr"], "made up")
    assert len(ptt.beats(record("s2_sit", "sit")["s2_sit.atr"], "made up")) == 20
