import hashlib
import json
import shutil
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import yaml
from bodydata import measures, recording

from recordings import START, _stream
from selftrials_bench import sample
from selftrials_bench.datasets import dalia, prepare, walch
from selftrials_bench.files import Place, Refused, dataset_digest
from test_bench import dalia_archive, dalia_person, write_task

HEAD = "timestamp,x,y,z,annotation\n"
ORIGIN = datetime.fromisoformat(START.replace("Z", "+00:00"))


def wrist(n: int, every: int) -> str:
    rows = [f"2019-06-01 10:00:{i // 100:02d}.{i % 100:02d}0,{np.sin(i / 7):.3f},-0.9,0.2,{int(i % every == 3)}\n" for i in range(n)]
    return HEAD + "".join(rows)


def _stamped(t_s: np.ndarray) -> pa.Array:
    origin_us = (ORIGIN - datetime(1970, 1, 1, tzinfo=timezone.utc)) // timedelta(microseconds=1)
    return recording.stamps(origin_us + np.round(np.asarray(t_s, float) * 1e6).astype(np.int64), "us")


def convert(place: Place, ds: dict, pid: str, seconds: float, motion: np.ndarray, rate: float, unit: str = "g",
            ppg: np.ndarray | None = None, ppg_rate: float = 64, kind: str = "session", device: str = "wrist-band",
            extra: tuple = ()) -> Path:
    """What a converter writes for one person, replacing what it wrote before: `motion` rows (t, x, y, z) and `ppg`
    rows (t, value) as the archive holds them, t in seconds from the session's start; `extra` adds (entry, table)."""
    folder = place.recordings(ds["id"]) / pid
    if folder.exists():
        shutil.rmtree(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    streams = [_stream(f"{device}.motion", "motion", unit=unit, rate_hz=rate)]
    tables = {f"{device}.motion": pa.table({"t": _stamped(motion[:, 0]), **{c: motion[:, i + 1] for i, c in enumerate("xyz")}})}
    if ppg is not None:
        streams.append(_stream(f"{device}.ppg", "ppg", unit="channels", rate_hz=ppg_rate, channels=[{"name": "bvp", "unit": "adc", "light": "green"}]))
        tables[f"{device}.ppg"] = pa.table({"t": _stamped(ppg[:, 0]), "bvp": ppg[:, 1]})
    for entry, table in extra:
        streams.append(entry)
        tables[entry["id"]] = table
    end = (ORIGIN + timedelta(microseconds=round(seconds * 1e6))).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    first = ds["files"][0]
    description = {
        "format_version": "0.2.0", "id": f"{ds['id']}-{pid}".lower(), "person": {"pseudonym": pid, "sex": None, "age_band": None},
        "session": {"kind": kind, "start": START, "end": end, "tz_offset_min": 0},
        "devices": [{"id": "strap", "model": "A chest strap", "firmware": None, "worn": "chest", "role": "reference",
                     "route": {"name": "Bluetooth", "tool": "a logger", "tool_version": None}},
                    {"id": device, "model": "A wrist band", "firmware": None, "worn": "wrist", "role": "device", "form_factor": "band",
                     "placement": {"site": "wrist", "side": "left", "dominant": False},
                     "route": {"name": "the dataset's files", "tool": "a converter", "tool_version": None}}],
        "reference": "strap", "clocks": [{"id": "strap", "kind": "logger", "to_utc_ms": 0}, {"id": device, "kind": "device", "to_utc_ms": 0}],
        "consent": {"public": True, "basis": "dataset-licence"},
        "source": {"dataset": ds["id"], "originals": [{k: first[k] for k in ("path", "sha256", "bytes")}]},
        "streams": streams,
    }
    return recording.write(folder, description, tables, writer={"name": "bench-tests", "version": "0"})


def oxwalk_rows(text: str) -> np.ndarray:
    """A wrist file's rows as (seconds since the first, x, y, z)."""
    rows = [ln.split(",") for ln in text.splitlines()[1:] if ln.strip()]
    t = np.array([r[0] for r in rows], dtype="datetime64[ns]")
    return np.column_stack([(t - t[0]) / np.timedelta64(1, "s"), np.array([r[1:4] for r in rows], float)])


def tree(tmp: Path, people: dict[str, str], totals: dict[str, int]) -> Place:
    """A made-up task over a made-up OxWalk archive, prepared and converted, with one counter's ok run and its committed result."""
    place = Place(tmp / "repo", tmp / "data")
    raw = place.raw("oxwalk-2022")
    raw.mkdir(parents=True)
    names = {f"OxWalk_Dec2022/Wrist_100Hz/{p}_wrist100.csv": text.encode() for p, text in people.items()}
    with zipfile.ZipFile(raw / "OxWalk_Dec2022.zip", "w") as z:
        for name, data in names.items():
            z.writestr(name, data)
    archive = (raw / "OxWalk_Dec2022.zip").read_bytes()
    files = [{"path": "OxWalk_Dec2022.zip", "sha256": hashlib.sha256(archive).hexdigest(), "bytes": len(archive)}]
    members = [{"path": n, "sha256": hashlib.sha256(d).hexdigest(), "bytes": len(d)} for n, d in names.items()]
    ds = {"id": "oxwalk-2022", "download": "https://example.org/", "people": len(people), "files": files, "members": members, "digest": dataset_digest(files)}
    write_task(place.bench, {"id": "steps-walk", "measure": "steps", "at": {"kind": "spans"}, "datasets": [ds]})
    prepare.prepare(place, "steps-walk", say=lambda *_: None)
    for p, text in people.items():
        rows = oxwalk_rows(text)
        convert(place, ds, p, rows[-1, 0] + 0.01, rows, 100)
    out = place.run_dir("counter", "oxwalk-2022", "steps-walk") / "out"
    out.mkdir(parents=True)
    (out.parent / "run.json").write_text(json.dumps({"status": "ok", "digest": ds["digest"]}))
    for p, n in totals.items():
        (out / f"{p}.csv").write_text(f"t,value\n0,{n}\n")
    (place.bench / "results" / "steps-walk").mkdir(parents=True)
    (place.bench / "results" / "steps-walk" / "counter.json").write_text(json.dumps({"status": "ok", "datasets": [{"id": "oxwalk-2022"}]}))
    (place.bench / "results" / "steps-walk" / "broken.json").write_text(json.dumps({"status": "failed", "datasets": []}))
    return place


def test_sample_writes_the_contract_and_repeats_byte_for_byte(tmp_path):
    place = tree(tmp_path, {"P01": wrist(250, 10), "P02": wrist(120, 40)}, {"P01": 31, "P02": 2})
    out = sample.sample(place, "steps-walk", out=tmp_path / "samples", people=["P02", "P01"], say=lambda *_: None)
    index = json.loads((out / "index.json").read_text())
    assert index == {"task": "steps-walk", "gives": "steps", "dataset": "oxwalk-2022", "rate": 100, "people": [
        {"id": "P02", "samples": 120, "seconds": 1.2, "steps": 3}, {"id": "P01", "samples": 250, "seconds": 2.5, "steps": 25}]}
    xyz = np.frombuffer((out / "P01.f32").read_bytes(), dtype="<f4").reshape(-1, 3)
    assert xyz.shape == (250, 3) and xyz[7, 0] == pytest.approx(np.sin(1), abs=1e-3) and xyz[7, 1] == pytest.approx(-0.9)
    steps = json.loads((out / "P01.steps.json").read_text())
    assert len(steps) == 25 and steps == sorted(steps) and steps[:2] == [0.03, 0.13]
    assert json.loads((out / "P01.runs.json").read_text()) == {"counter": {"steps": 31, "times": None}}
    (out / "P99.f32").write_bytes(b"stale")
    before = {f.name: f.read_bytes() for f in out.iterdir() if f.name != "P99.f32"}
    sample.sample(place, "steps-walk", out=out, people=["P02", "P01"], say=lambda *_: None)
    assert {f.name: f.read_bytes() for f in out.iterdir()} == before


def test_sample_refuses_an_archive_off_its_pin(tmp_path):
    place = tree(tmp_path, {"P01": wrist(100, 10)}, {"P01": 9})
    zp = place.raw("oxwalk-2022") / "OxWalk_Dec2022.zip"
    good = zp.read_bytes()
    zp.write_bytes(good[:40] + bytes([good[40] ^ 1]) + good[41:])
    with pytest.raises(Refused, match="does not match its pinned sha256"):
        sample.sample(place, "steps-walk", out=tmp_path / "s", people=["P01"], say=lambda *_: None)
    zp.write_bytes(good)
    pins = place.bench / "datasets" / "oxwalk-2022.yaml"
    spec = yaml.safe_load(pins.read_text())
    spec["members"][0]["sha256"] = "0" * 64
    pins.write_text(yaml.safe_dump(spec))
    with pytest.raises(Refused, match="does not match its pinned sha256 and size"):
        sample.sample(place, "steps-walk", out=tmp_path / "s", people=["P01"], say=lambda *_: None)
    assert not (tmp_path / "s" / "P01.f32").exists()


def test_sample_refuses_marks_that_differ_from_the_scored_label(tmp_path):
    place = tree(tmp_path, {"P01": wrist(100, 10)}, {"P01": 9})
    (place.labels("steps-walk", "oxwalk-2022") / "P01.csv").write_text("t,label\n0,11\n")
    with pytest.raises(Refused, match="10 steps marked"):
        sample.sample(place, "steps-walk", out=tmp_path / "s", people=["P01"], say=lambda *_: None)


def test_sample_refuses_a_missing_answer_or_an_unknown_person(tmp_path):
    place = tree(tmp_path, {"P01": wrist(100, 10), "P02": wrist(100, 10)}, {"P01": 9})
    with pytest.raises(Refused, match="no predictions for person P02"):
        sample.sample(place, "steps-walk", out=tmp_path / "s", people=["P02"], say=lambda *_: None)
    with pytest.raises(Refused, match="no view for every sample person in oxwalk-2022"):
        sample.sample(place, "steps-walk", out=tmp_path / "s", people=["P07"], say=lambda *_: None)


def test_a_refusal_partway_leaves_the_written_samples_whole(tmp_path):
    place = tree(tmp_path, {"P01": wrist(250, 10), "P02": wrist(120, 40)}, {"P01": 31, "P02": 2})
    out = sample.sample(place, "steps-walk", out=tmp_path / "s", people=["P01", "P02"], say=lambda *_: None)
    before = {f.name: f.read_bytes() for f in out.iterdir()}
    with pytest.raises(Refused, match="no view for every sample person in oxwalk-2022"):
        sample.sample(place, "steps-walk", out=out, people=["P01", "P07"], say=lambda *_: None)
    assert {f.name: f.read_bytes() for f in out.iterdir()} == before


def test_samples_go_where_the_site_serves_them(tmp_path):
    root = tmp_path / "repo"
    assert sample.samples_dir(root, "steps-walk") == root / "web" / "public" / "bench" / "samples" / "steps-walk"


def held_task(place: Place, task: str, ds: dict, results: dict[str, str], **spec) -> None:
    """A task file for one held dataset, its files pinned as found, and a committed result per algorithm."""
    raw = place.raw(ds["id"])
    ds["files"] = [{"path": str(f.relative_to(raw)), "sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "bytes": f.stat().st_size}
                   for f in sorted(raw.rglob("*")) if f.is_file()]
    ds["digest"] = dataset_digest(ds["files"])
    write_task(place.bench, {"id": task, **spec, "datasets": [ds]})
    prepare.prepare(place, task, say=lambda *_: None)
    (place.bench / "results" / task).mkdir(parents=True, exist_ok=True)
    for alg, status in results.items():
        (place.bench / "results" / task / f"{alg}.json").write_text(json.dumps({"status": status, "datasets": [{"id": ds["id"]}] if status == "ok" else []}))


def a_run(place: Place, task: str, alg: str, ds: dict, answers: dict[str, str], log: str = "") -> None:
    out = place.run_dir(alg, ds["id"], task) / "out"
    out.mkdir(parents=True)
    (out.parent / "run.json").write_text(json.dumps({"status": "ok", "digest": ds["digest"]}))
    (out.parent / "log.txt").write_text(log)
    for pid, text in answers.items():
        (out / f"{pid}.csv").write_text(text)


def walch_night(place: Place, ds: dict, pid: str, change=None) -> None:
    """A night converted from the archive's motion file, its stamps before the lab's start kept, and the stretches to
    call as the dataset fixes them (at: given); `change` edits the motion rows first."""
    raw = place.raw(ds["id"])
    motion = np.loadtxt(raw / "motion" / f"{pid}_acceleration.txt", ndmin=2)
    if change:
        change(motion)
    convert(place, ds, pid, 150, motion, 10, kind="night")
    stages = walch.walch_person(raw, pid)[2]
    grids = place.grids("sleep-wake-night", ds["id"])
    grids.mkdir(parents=True, exist_ok=True)
    measures.write_grid(grids / f"{pid}.csv", measures.given("epochs", stages[:, 0], 30))


def walch_tree(tmp: Path) -> tuple[Place, dict]:
    """Two made-up nights: 7 has an unscored stretch and one with no motion; 8 starts with a stretch the watch missed."""
    place = Place(tmp / "repo", tmp / "data")
    raw = place.raw("walch-2019")
    for d in ("motion", "heart_rate", "labels"):
        (raw / d).mkdir(parents=True)
    t = np.round(np.arange(-100, 150, 0.1), 2)
    (raw / "motion" / "7_acceleration.txt").write_text("".join(f"{x:.2f} {np.sin(x):.3f} 0.0 1.0\n" for x in t if x < 115))
    (raw / "motion" / "8_acceleration.txt").write_text("".join(f"{x:.2f} 0.0 {0.5 * np.cos(x):.3f} 1.0\n" for x in t if x < 2 or x >= 30))
    for pid in ("7", "8"):
        (raw / "heart_rate" / f"{pid}_heartrate.txt").write_text("-50,60\n10,58\n")
    (raw / "labels" / "7_labeled_sleep.txt").write_text("0 0\n30 2\n60 -1\n90 5\n120 1\n")
    (raw / "labels" / "8_labeled_sleep.txt").write_text("0 0\n30 0\n60 3\n90 3\n120 0\n")
    ds = {"id": "walch-2019", "download": "https://example.org/", "people": 2}
    held_task(place, "sleep-wake-night", ds, {"lab-method": "ok", "broken": "failed"}, measure="sleep-wake", at="given")
    for pid in ("7", "8"):
        walch_night(place, ds, pid)
    a_run(place, "sleep-wake-night", "lab-method", ds, {"7": "t,value\n0,1\n30,1\n60,0\n90,1\n", "8": "t,value\n30,0\n60,1\n90,0\n120,0\n"})
    return place, ds


def test_sleep_samples_hold_each_second_and_each_call_and_repeat_byte_for_byte(tmp_path):
    place, _ = walch_tree(tmp_path)
    out = sample.sample(place, "sleep-wake-night", out=tmp_path / "s", people=["7", "8"], say=lambda *_: None)
    index = json.loads((out / "index.json").read_text())
    assert index == {"task": "sleep-wake-night", "gives": "sleep-wake", "dataset": "walch-2019", "bin": 1, "step": 30, "people": [
        {"id": "7", "seconds": 120, "bins": 120, "stretches": 4, "scored": 3}, {"id": "8", "seconds": 150, "bins": 150, "stretches": 5, "scored": 4}]}
    assert json.loads((out / "7.labels.json").read_text()) == {"truth": [0, 1, None, 1], "runs": {"lab-method": [1, 1, 0, 1]}}
    assert json.loads((out / "8.labels.json").read_text()) == {"truth": [None, 0, 1, 1, 0], "runs": {"lab-method": [None, 0, 1, 0, 0]}}
    pairs = np.frombuffer((out / "7.bins.f32").read_bytes(), dtype="<f4").reshape(-1, 2)
    t = np.round(np.arange(0, 115, 0.1), 2)
    mag = np.sqrt(np.round(np.sin(t), 3) ** 2 + 1)
    for k in (0, 3, 57, 114):
        inside = (t >= k) & (t < k + 1)
        assert pairs[k, 0] == pytest.approx(mag[inside].min(), abs=1e-6) and pairs[k, 1] == pytest.approx(mag[inside].max(), abs=1e-6)
    assert np.isnan(pairs[115:]).all()
    gap = np.frombuffer((out / "8.bins.f32").read_bytes(), dtype="<f4").reshape(-1, 2)
    assert not np.isnan(gap[1]).any() and np.isnan(gap[2:30]).all() and not np.isnan(gap[30]).any()
    (out / "99.bins.f32").write_bytes(b"stale")
    before = {f.name: f.read_bytes() for f in out.iterdir() if f.name != "99.bins.f32"}
    sample.sample(place, "sleep-wake-night", out=out, people=["7", "8"], say=lambda *_: None)
    assert {f.name: f.read_bytes() for f in out.iterdir()} == before


def test_sleep_samples_refuse_labels_inputs_or_runs_that_differ_and_leave_the_folder_whole(tmp_path):
    place, ds = walch_tree(tmp_path)
    out = sample.sample(place, "sleep-wake-night", out=tmp_path / "s", people=["7"], say=lambda *_: None)
    before = {f.name: f.read_bytes() for f in out.iterdir()}
    labels = place.labels("sleep-wake-night", "walch-2019") / "8.csv"
    good = labels.read_text()
    labels.write_text(good.replace("60,1", "60,0"))
    with pytest.raises(Refused, match="8: the labels scored against are not the sleep lab's scoring"):
        sample.sample(place, "sleep-wake-night", out=out, people=["7", "8"], say=lambda *_: None)
    labels.write_text(good)
    walch_night(place, ds, "8", change=lambda m: m.__setitem__((5, 1), m[5, 1] + 0.5))
    with pytest.raises(Refused, match="8: the archive's acceleration is not the recording's"):
        sample.sample(place, "sleep-wake-night", out=out, people=["7", "8"], say=lambda *_: None)
    walch_night(place, ds, "8")
    grid = place.grids("sleep-wake-night", "walch-2019") / "8.csv"
    grid.write_text(grid.read_text().replace("60,90", "61,91"))
    with pytest.raises(Refused, match="8: the stretches to call are not the archive's"):
        sample.sample(place, "sleep-wake-night", out=out, people=["7", "8"], say=lambda *_: None)
    walch_night(place, ds, "8")
    pred = place.run_dir("lab-method", "walch-2019", "sleep-wake-night") / "out" / "8.csv"
    pred.write_text("t,value\n30,0\n60,1\n120,0\n")
    with pytest.raises(Refused, match="lab-method 8: 1 of 4 scored units have no answer, first at t=90"):
        sample.sample(place, "sleep-wake-night", out=out, people=["7", "8"], say=lambda *_: None)
    (place.raw("walch-2019") / "labels" / "8_labeled_sleep.txt").write_text("0 0\n30 0\n60 3\n90 0\n120 0\n")
    with pytest.raises(Refused, match="does not match its pinned sha256"):
        sample.sample(place, "sleep-wake-night", out=out, people=["7", "8"], say=lambda *_: None)
    assert {f.name: f.read_bytes() for f in out.iterdir()} == before


HEART = {"measure": "heart-rate", "gives": "heart-rate", "at": {"kind": "windows", "width_s": 8, "step_s": 2},
         "metric": {"id": "mae-bpm", "name": "Mean error"}, "also": [{"id": "within-10-bpm", "name": "Within 10"}]}


def dalia_band(place: Place, ds: dict, person: dict, change=None, device: str = "wrist-band", extra: tuple = ()) -> None:
    """A person's band converted as the archive holds it: PPG at 64 a second, motion at 32 in the archive's 1/64 g."""
    pid, bvp, acc, _ = dalia.dalia_parts(person, f"{person['subject']}.pkl")
    if change:
        change(bvp)
    convert(place, ds, pid, len(bvp) / 64, np.column_stack([np.arange(len(acc)) / 32, acc.astype(float)]), 32, unit="g/64",
            ppg=np.column_stack([np.arange(len(bvp)) / 64, bvp.astype(float)]), device=device, extra=extra)


def dalia_tree(tmp: Path) -> tuple[Place, dict]:
    """Two made-up PPG-DaLiA people, prepared and converted, with one method's run that left S2's second window to the one before."""
    place = Place(tmp / "repo", tmp / "data")
    people = {"S1": dalia_person("S1", 20), "S2": dalia_person("S2", 12)}
    members = dalia_archive(place.raw("ppg-dalia-2019"), people)
    ds = {"id": "ppg-dalia-2019", "download": "https://example.org/", "people": 2, "members": members, "at": "given"}
    held_task(place, "heart-rate-activity", ds, {"peaks": "ok", "systole": "failed"}, **HEART)
    for person in people.values():
        dalia_band(place, ds, person)
    a_run(place, "heart-rate-activity", "peaks", ds, {"S1": "t,value\n" + "".join(f"{2 * i},{70 + i}\n" for i in range(7)), "S2": "t,value\n0,61.5\n2,61.5\n4,64\n"},
          log="S1: 7 windows, 0 without an answer of their own, median 73.0 bpm\nS2: 3 windows, 1 without an answer of their own, median 61.5 bpm\n")
    return place, ds


def test_heart_samples_hold_the_ppg_as_recorded_and_every_window_and_repeat_byte_for_byte(tmp_path):
    place, _ = dalia_tree(tmp_path)
    out = sample.sample(place, "heart-rate-activity", out=tmp_path / "s", people=["S2", "S1"], say=lambda *_: None)
    index = json.loads((out / "index.json").read_text())
    assert index == {"task": "heart-rate-activity", "gives": "heart-rate", "dataset": "ppg-dalia-2019", "rate": 64, "bin": 0.5, "step": 2, "width": 8, "people": [
        {"id": "S2", "samples": 768, "seconds": 12.0, "bins": 24, "windows": 3}, {"id": "S1", "samples": 1280, "seconds": 20.0, "bins": 40, "windows": 7}]}
    ppg = np.frombuffer((out / "S1.ppg.f32").read_bytes(), dtype="<f4")
    assert np.array_equal(ppg, np.sin(np.arange(20 * 64) / 10.0).astype(np.float32))
    motion = np.frombuffer((out / "S1.motion.f32").read_bytes(), dtype="<f4").reshape(-1, 2)
    assert motion.shape == (40, 2) and np.allclose(motion, np.sqrt(3) / 64)
    assert json.loads((out / "S2.hr.json").read_text()) == {"truth": [60.0, 61.0, 62.0], "runs": {"peaks": [61.5, 61.5, 64.0]}, "filled": {"peaks": 1}}
    before = {f.name: f.read_bytes() for f in out.iterdir()}
    sample.sample(place, "heart-rate-activity", out=out, people=["S2", "S1"], say=lambda *_: None)
    assert {f.name: f.read_bytes() for f in out.iterdir()} == before


def test_heart_samples_refuse_labels_or_signals_that_differ_and_leave_the_folder_whole(tmp_path):
    place, ds = dalia_tree(tmp_path)
    out = sample.sample(place, "heart-rate-activity", out=tmp_path / "s", people=["S1"], say=lambda *_: None)
    before = {f.name: f.read_bytes() for f in out.iterdir()}
    labels = place.labels("heart-rate-activity", "ppg-dalia-2019") / "S2.csv"
    good = labels.read_text()
    labels.write_text(good.replace("61.0000", "61.2500"))
    with pytest.raises(Refused, match="S2: the labels scored against are not the chest ECG's"):
        sample.sample(place, "heart-rate-activity", out=out, people=["S1", "S2"], say=lambda *_: None)
    labels.write_text(good)
    dalia_band(place, ds, dalia_person("S2", 12), change=lambda bvp: bvp.__setitem__(3, bvp[3] + 1))
    with pytest.raises(Refused, match="S2: the archive's wrist signals are not the recording's"):
        sample.sample(place, "heart-rate-activity", out=out, people=["S1", "S2"], say=lambda *_: None)
    with pytest.raises(Refused, match="no view for every sample person in ppg-dalia-2019"):
        sample.sample(place, "heart-rate-activity", out=out, people=["S1", "S9"], say=lambda *_: None)
    assert {f.name: f.read_bytes() for f in out.iterdir()} == before


def test_a_failed_or_other_run_is_never_shown(tmp_path):
    place, ds = dalia_tree(tmp_path)
    run = place.run_dir("peaks", "ppg-dalia-2019", "heart-rate-activity") / "run.json"
    run.write_text(json.dumps({"status": "ok", "digest": "sha256:" + "0" * 64}))
    with pytest.raises(Refused, match="peaks: its run on ppg-dalia-2019 is not an ok run"):
        sample.sample(place, "heart-rate-activity", out=tmp_path / "s", people=["S1"], say=lambda *_: None)
    assert sample.scored_methods(place, "heart-rate-activity", ds["id"]) == ["peaks"]
    assert not (tmp_path / "s").exists()


# ---- the playground's committed inputs ----

TRY = Path(__file__).resolve().parents[3] / "web" / "public" / "bench" / "try"
TRIED = sorted(p for p in TRY.glob("*/*") if (p / "view.npz").is_file())


@pytest.mark.parametrize("folder", TRIED, ids=[f"{p.parent.name}/{p.name}" for p in TRIED])
def test_playground_inputs_are_already_cut(folder):
    """Cutting a committed person's view again changes no byte, so it already hands the algorithm exactly what it read."""
    index = json.loads((folder.parent / "index.json").read_text())
    inputs, entries = sample.trimmed_inputs(folder, index["measure"])
    assert {name: (folder / name).read_bytes() for name in sample.INPUTS} == inputs
    person = next(p for p in index["people"] if p["id"] == folder.name)
    assert (entries, sum(len(b) for b in inputs.values())) == (person["entries"], person["bytes"])


@pytest.mark.skipif(not TRY.is_dir(), reason="the site's playground is not in the exported bench")
def test_playground_ships_measures_unchanged():
    assert (TRY / "measures.py").read_bytes() == Path(measures.__file__).read_bytes()


def test_handed_reads_only_what_the_simple_form_takes():
    t = np.arange(0, 20, 0.01)
    about = {"signals": {"accel": {"channels": [{"name": c} for c in "xyz"]}, "ppg": {"channels": [{"name": "g"}]}}}
    arrays = {"accel.t": t, **{f"accel.{c}": np.ones(len(t), np.float32) for c in "xyz"}, "ppg.t": t, "ppg.g": t}
    calls, kept = sample.handed("sleep-wake", measures.View(about, arrays), measures.epochs(20))
    assert sorted(kept) == ["accel.t", "accel.x", "accel.y", "accel.z"]
    assert len(calls) == 1 and sample.same(calls, [(tuple(calls[0][0]), {})])
    assert not sample.same(np.ones(3), np.ones(3, np.float32))


def test_handed_hands_a_measure_with_no_simple_form_the_whole_view():
    t = np.arange(0, 120, 0.5)
    about = {"signals": {"beats": {"channels": [{"name": "ms"}]}, "accel": {"channels": [{"name": c} for c in "xyz"]}}}
    arrays = {"beats.t": t, "beats.ms": np.full(len(t), 800.0), **{f"accel.{c}": np.zeros(len(t), np.float32) for c in "xyz"}, "accel.t": t}
    grid = measures.windows(120, 30, 30)
    calls, kept = sample.handed("af", measures.View(about, arrays), grid)
    assert kept is arrays and len(calls) == 1
    view, starts, ends = calls[0][0]
    assert isinstance(view, measures.View) and np.array_equal(starts, grid.t) and np.array_equal(ends, grid.end)


def test_the_playground_scores_af_and_the_apnea_screen_by_their_own_rules(tmp_path):
    place = Place(Path(__file__).resolve().parents[3], tmp_path)
    assert sample.rule_kind(sample.load_task(place, "af-rr")) == {"kind": "af"}
    assert sample.rule_kind(sample.load_task(place, "apnea-screen")) == {"kind": "screen", "suffix": "events-h", "tolerances": [], "cuts": [15]}
    assert sample.rule_kind(sample.load_task(place, "cadence-walk"))["tolerances"] == [[10, "pct"]]


@pytest.mark.parametrize("name, measure, function", [
    ("cadence", "cadence", "cadence"), ("active-minutes", "active-minutes", "active_minutes"), ("af-rr", "af", "af"), ("apnea", "apnea", "apnea"),
])
def test_each_playground_starter_is_read_as_its_measure_by_try(name, measure, function):
    from selftrials_bench.trying import how_called

    path = Path(__file__).resolve().parents[3] / "bench" / "examples" / f"{name}.py"
    assert how_called(path, None, None, None) == (measure, "view", function, None)
    text = path.read_text()
    assert len(text.splitlines()) <= 60 and f"try bench/examples/{name}.py" in text
    assert {ln.split()[1] for ln in text.splitlines() if ln.startswith(("import ", "from "))} == {"numpy"}
