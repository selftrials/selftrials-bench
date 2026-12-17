"""Pins, refusals, preparing and scoring, without Docker."""

import hashlib
import importlib.util
import io
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from bodydata import recording
from numpy._core import multiarray
from recordings import write_person

from selftrials_bench import cli, files, runner, score
from selftrials_bench.datasets import dalia, labels as L, oxwalk, walch
from selftrials_bench.files import Place, Refused, time_key
from selftrials_bench.runner import dockerfile

ROOT = Path(__file__).resolve().parents[3]
IMAGE = f"sha256:{'b' * 64}"
ADAPTER = """import json


def by_library(view, at):
    if view.duration_s < 90:
        json.loads("{")
    return [1] * len(at)


def simple_by_library(t, x, y, z, epochs):
    if t[-1] < 90:
        json.loads("{")
    return [1] * len(epochs)


def by_itself(view, at):
    return {}["no such key"]


def by_callback(view, at):
    return json.loads("1", parse_int=lambda s: itself())


def itself():
    raise ValueError("the adapter's own bug")


def heart_rate(ppg, accel, starts, hz, accel_hz, width=8):
    return [61.0] * len(starts)


def count_steps(t, x, y, z):
    return 10


def sleep_wake(t, x, y, z, epochs):
    return [1] * len(epochs)
"""


def load_measure_io():
    """adapters/measure_io.py as an image runs it, registered so its dataclasses can resolve their own module."""
    spec = importlib.util.spec_from_file_location("measure_io", ROOT / "py" / "bench" / "adapters" / "measure_io.py")
    module = sys.modules["measure_io"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


M = load_measure_io()


def adapter_src(tmp_path: Path) -> Path:
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    (src / "adapter.py").write_text(ADAPTER)
    return src


def write_task(bench: Path, task: dict) -> None:
    """A task whose dataset entries carry their files' fields, written as the task file and one dataset file each."""
    for sub in ("tasks", "datasets"):
        (bench / sub).mkdir(parents=True, exist_ok=True)
    for ds in task.get("datasets") or []:
        own = {k: v for k, v in ds.items() if k in files.DATASET_KEYS}
        (bench / "datasets" / f"{ds['id']}.yaml").write_text(yaml.safe_dump({"id": ds["id"], **own}))
    entries = [{k: v for k, v in ds.items() if k not in files.DATASET_KEYS} for ds in task.get("datasets") or []]
    (bench / "tasks" / f"{task['id']}.yaml").write_text(yaml.safe_dump({**task, "datasets": entries}))


def committed_task(task: str) -> dict:
    """A committed task, each dataset entry laid over its dataset file."""
    return files.load_task(files.find_place(str(ROOT)), task)


def pinned(paths: dict[str, bytes]) -> list[dict]:
    return [{"path": p, "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)} for p, b in sorted(paths.items())]


def test_digest_is_sha256sum_sorted_then_hashed():
    fl = pinned({"b.txt": b"two", "a/c.txt": b"one"})
    lines = "".join(sorted(f"{f['sha256']}  {f['path']}\n" for f in fl))
    assert files.dataset_digest(fl) == "sha256:" + hashlib.sha256(lines.encode()).hexdigest()


def test_every_committed_dataset_digest_matches_its_files():
    paths = sorted((ROOT / "bench" / "datasets").glob("*.yaml"))
    assert paths
    for path in paths:
        ds = yaml.safe_load(path.read_text())
        assert all(isinstance(f["sha256"], str) for f in ds["files"])
        files.check_pins(ds)


def test_every_task_names_dataset_files_and_each_is_pinned_once():
    place = files.find_place(str(ROOT))
    named = [d["id"] for t in (ROOT / "bench" / "tasks").glob("*.yaml") for d in files.load_task(place, t.stem)["datasets"]]
    assert sorted(set(named)) == sorted(p.stem for p in (ROOT / "bench" / "datasets").glob("*.yaml"))
    for t in (ROOT / "bench" / "tasks").glob("*.yaml"):
        assert not any(k in d for d in yaml.safe_load(t.read_text())["datasets"] for k in files.DATASET_KEYS)


def cut_sentences(node, where: str = "") -> list[str]:
    if isinstance(node, list):
        return [c for i, item in enumerate(node) for c in cut_sentences(item, f"{where}[{i}]")]
    if not isinstance(node, dict):
        return []
    found = [f"{where}.{k}" for k, v in node.items() if isinstance(k, str) and " " in k and v is None]
    return found + [c for k, v in node.items() for c in cut_sentences(v, f"{where}.{k}")]


def test_no_sentence_was_cut_at_a_comma_into_an_empty_key():
    # An unquoted sentence in a { } mapping ends at its first comma; the rest becomes a key with no value.
    paths = sorted((ROOT / "bench").glob("tasks/*.yaml")) + sorted((ROOT / "bench").glob("datasets/*.yaml")) + sorted((ROOT / "bench").glob("algorithms/*.yaml"))
    assert paths
    cut = [f"{p.name}{c}" for p in paths for c in cut_sentences(yaml.safe_load(p.read_text()))]
    assert cut == []


def test_algorithm_files_pin_everything():
    for path in (ROOT / "bench" / "algorithms").glob("*.yaml"):
        alg = yaml.safe_load(path.read_text())
        assert isinstance(alg["commit"], str) and len(alg["commit"]) == 40
        assert (ROOT / alg["entry"]).is_file()
        text = dockerfile(alg)
        assert "@sha256:" in text and "--no-deps" in text
        # a release installed from PyPI is pinned by its version among the packages instead of by the archive
        assert alg["commit"] in text or (alg.get("install") == "pypi" and any(p.startswith(alg["id"].split("-")[0]) for p in alg["env"]["packages"]))


def one_dataset_bench(tmp_path: Path, fl: list[dict], download: str, access: str = "open") -> tuple[Place, dict]:
    """A bench holding one task, t, on one dataset, d, whose files are `fl`."""
    for sub in ("tasks", "datasets"):
        (tmp_path / "bench" / sub).mkdir(parents=True, exist_ok=True)
    ds = {"id": "d", "access": access, "download": download, "files": fl, "digest": files.dataset_digest(fl)}
    (tmp_path / "bench" / "datasets" / "d.yaml").write_text(yaml.safe_dump(ds))
    (tmp_path / "bench" / "tasks" / "t.yaml").write_text(yaml.safe_dump({"id": "t", "datasets": [{"id": "d", "people": 1}]}))
    return Place(tmp_path, tmp_path / "data"), ds


def test_fetch_refuses_a_mismatch_and_keeps_nothing(tmp_path):
    src = tmp_path / "publisher"
    src.mkdir()
    (src / "a.txt").write_bytes(b"what the publisher serves")
    fl = [{"path": "a.txt", "sha256": "0" * 64, "bytes": 25}]
    place, _ = one_dataset_bench(tmp_path, fl, src.as_uri())
    with pytest.raises(Refused, match="not the pinned"):
        files.fetch(place, "t", say=lambda *_: None)
    assert list((tmp_path / "data" / "raw" / "d").iterdir()) == []
    fl[0]["sha256"] = hashlib.sha256(b"what the publisher serves").hexdigest()
    place, ds = one_dataset_bench(tmp_path, fl, src.as_uri())
    files.fetch(place, "t", say=lambda *_: None)
    assert (tmp_path / "data" / "raw" / "d" / "a.txt").read_bytes() == b"what the publisher serves"
    (tmp_path / "data" / "raw" / "d" / "a.txt").write_bytes(b"tampered after download")
    with pytest.raises(Refused, match="refusing to open"):
        files.verify_held(place, files.load_task(place, "t")["datasets"][0])


def test_fetch_one_dataset_by_its_id(tmp_path):
    src = tmp_path / "publisher"
    src.mkdir()
    (src / "a.txt").write_bytes(b"one")
    place, _ = one_dataset_bench(tmp_path, pinned({"a.txt": b"one"}), src.as_uri())
    said = []
    files.fetch(place, dataset="d", say=said.append)
    assert (tmp_path / "data" / "raw" / "d" / "a.txt").read_bytes() == b"one"
    assert said[-1].startswith("d: 1 downloaded, 0 already held")
    with pytest.raises(Refused, match="not both"):
        files.fetch(place, "t", dataset="d", say=said.append)
    with pytest.raises(Refused, match="no dataset file"):
        files.fetch(place, dataset="nope", say=said.append)


def test_fetch_from_a_folder_checks_the_pins_and_downloads_nothing(tmp_path):
    fl = pinned({"a.txt": b"one", "sub/b.txt": b"two"})
    place, ds = one_dataset_bench(tmp_path, fl, "https://example.org/never-asked/", access="credentialed")
    said = []
    files.fetch(place, dataset="d", say=said.append)
    assert "credentialed, so nothing is downloaded" in said[-1] and not (tmp_path / "data" / "raw" / "d").exists()
    mine = tmp_path / "held" / "d"
    (mine / "sub").mkdir(parents=True)
    (mine / "a.txt").write_bytes(b"one")
    with pytest.raises(Refused, match="sub/b.txt is not in"):
        files.fetch(place, dataset="d", from_dir=mine, say=said.append)
    (mine / "sub" / "b.txt").write_bytes(b"not two")
    with pytest.raises(Refused, match="does not match its pinned sha256"):
        files.fetch(place, dataset="d", from_dir=mine, say=said.append)
    assert not (tmp_path / "data" / "raw" / "d").exists()
    (mine / "sub" / "b.txt").write_bytes(b"two")
    files.fetch(place, dataset="d", from_dir=mine, say=said.append)
    assert said[-1].startswith("d: nothing fetched, 2 files")
    assert files.verify_held(place, files.load_task(place, "t")["datasets"][0]).resolve() == mine.resolve()
    files.fetch(place, "t", from_dir=tmp_path / "held", say=said.append)  # a task's folder holds one folder per dataset id
    shutil.copytree(mine, tmp_path / "mine2")
    with pytest.raises(Refused, match="already holds this dataset"):
        files.fetch(place, dataset="d", from_dir=tmp_path / "mine2", say=said.append)


def test_a_task_entry_carrying_a_pin_is_refused(tmp_path):
    place, _ = one_dataset_bench(tmp_path, pinned({"a.txt": b"one"}), "https://example.org/")
    (tmp_path / "bench" / "tasks" / "t.yaml").write_text(yaml.safe_dump({"id": "t", "datasets": [{"id": "d", "digest": "x"}]}))
    with pytest.raises(Refused, match="digest belongs in bench/datasets/d.yaml"):
        files.load_task(place, "t")


def test_pins_must_equal_the_publishers_own_list():
    fl = pinned({"x.txt": b"x"})
    ds = {"id": "d", "files": fl}
    files.check_publisher(ds, files.publisher_sums(f"{fl[0]['sha256']} x.txt\n"))
    with pytest.raises(Refused, match="differ from the publisher"):
        files.check_publisher(ds, files.publisher_sums(f"{'1' * 64} x.txt\n"))


def test_a_path_cannot_leave_the_data_folder(tmp_path):
    with pytest.raises(Refused):
        files.safe_path(tmp_path, "../escape.txt")


def labels_text(tmp: Path, folder: Path, rule, at, pid: str) -> str:
    """One person's label file, built from the recording a converter wrote."""
    L.write(tmp / "lab", L.build(recording.open(folder / pid), rule, at, pid), rule)
    return (tmp / "lab" / f"{pid}.csv").read_text()


def test_walch_labels_leave_out_unscored_stretches_and_take_motionless_ones_off_the_grid(tmp_path):
    raw = tmp_path / "raw"
    for d in ("motion", "heart_rate", "labels"):
        (raw / d).mkdir(parents=True)
    t = np.arange(-100, 150, 0.1)
    (raw / "motion" / "7_acceleration.txt").write_text("".join(f"{x:.2f} 0.0 0.0 1.0\n" for x in t if x < 115))
    (raw / "heart_rate" / "7_heartrate.txt").write_text("-50,60\n10,58\n")
    (raw / "labels" / "7_labeled_sleep.txt").write_text("0 0\n30 2\n60 -1\n90 5\n120 1\n")
    walch.convert(raw, tmp_path / "rec", {"id": "walch-2019"}, say=lambda *_: None)
    rule = walch.LABELS["sleep-wake"]
    assert labels_text(tmp_path, tmp_path / "rec", rule, "given", "7") == "t,label\n0,0\n30,1\n90,1\n"
    assert L.asked_grid(recording.open(tmp_path / "rec" / "7"), rule, "given").t.tolist() == [0, 30, 60, 90]


def test_kappa_and_accuracy_on_a_known_table():
    m = score.metrics(np.array([40, 10, 5, 45], float))  # 40 sleep/sleep, 10 sleep called wake, 5 wake called sleep
    assert m["accuracy"] == pytest.approx(0.85)
    assert m["cohen-kappa"] == pytest.approx(0.70)
    assert m["sleep-found"] == pytest.approx(0.8) and m["wake-found"] == pytest.approx(0.9)


def test_interval_comes_from_people_and_holds_the_value():
    rng = np.random.default_rng(1)
    per = np.array([rng.multinomial(200, [0.7, 0.1, 0.05, 0.15]) for _ in range(30)], float)
    out = score.with_interval(per)
    for v in out.values():
        assert v["low"] <= v["value"] <= v["high"]
    assert score.with_interval(per) == out  # a fixed seed: the same people give the same interval


def test_scoring_refuses_missing_predictions(tmp_path):
    labels, out = tmp_path / "labels", tmp_path / "out"
    labels.mkdir()
    out.mkdir()
    (labels / "about.json").write_text(json.dumps({"people": 1}))
    (labels / "p.csv").write_text("t,label\n0,1\n30,0\n")
    (out / "p.csv").write_text("t,value\n0,1\n")
    with pytest.raises(Refused, match="1 of 2 scored stretches have no prediction"):
        score.score_dataset(labels, out)
    (out / "p.csv").write_text("t,value\n0,1\n30,0\n")
    m, people, units, _ = score.score_dataset(labels, out)
    assert (people, units, m["accuracy"]["value"]) == (1, 2, 1.0)


def test_people_the_method_missed_are_scored_apart_never_as_wrong(tmp_path):
    labels, out = tmp_path / "labels", tmp_path / "out"
    labels.mkdir()
    out.mkdir()
    (labels / "about.json").write_text(json.dumps({"people": 2}))
    for pid in ("a", "b"):
        (labels / f"{pid}.csv").write_text("t,label\n0,1\n30,0\n")
    (out / "a.csv").write_text("t,value\n0,1\n30,0\n")
    (out / "missed.json").write_text(json.dumps([{"person": "b", "reason": "TypeError: no window\n(in its own code)"}]))
    m, people, units, missed = score.score_dataset(labels, out)
    assert (people, units, m["accuracy"]["value"]) == (1, 2, 1.0)
    assert missed == [{"person": "b", "reason": "TypeError: no window (in its own code)"}]
    (out / "b.csv").write_text("t,value\n0,1\n30,0\n")
    with pytest.raises(Refused, match="person b has predictions and is also listed as missed"):
        score.score_dataset(labels, out)
    (out / "b.csv").unlink()
    (out / "missed.json").write_text(json.dumps([{"person": "a", "reason": "x"}, {"person": "b", "reason": "y"}]))
    (out / "a.csv").unlink()
    with pytest.raises(Refused, match="answered for no one; for a: x"):
        score.score_dataset(labels, out)
    (out / "missed.json").write_text(json.dumps([{"person": "zed", "reason": "x"}]))
    with pytest.raises(Refused, match="names zed, who is not in the data"):
        score.score_dataset(labels, out)
    (out / "missed.json").unlink()
    (out / "missed.json").symlink_to(labels / "about.json")
    with pytest.raises(Refused, match="missed.json: can't be opened as a plain file"):
        score.score_dataset(labels, out)


def test_an_impossible_value_still_fails_a_run_that_missed_someone(tmp_path):
    labels, out = tmp_path / "labels", tmp_path / "out"
    labels.mkdir()
    out.mkdir()
    (labels / "about.json").write_text(json.dumps({"people": 2}))
    for pid in ("a", "b"):
        (labels / f"{pid}.csv").write_text("t,label\n0,60\n8,61\n")
    (out / "a.csv").write_text("t,value\n0,60\n8,-5\n")
    (out / "missed.json").write_text(json.dumps([{"person": "b", "reason": "x"}]))
    with pytest.raises(Refused, match="is not a number of zero or more"):
        score.score_dataset(labels, out, "heart-rate")


def test_only_what_the_methods_own_code_raises_becomes_a_missed_person(tmp_path):
    ds = a_dataset("d")
    inp, src = tmp_path / "in", adapter_src(tmp_path)
    for pid, seconds in (("a", 60), ("b", 120)):
        rec = recording.open(write_person(tmp_path / "rec", ds, pid, seconds=seconds))
        M.write_inputs(inp / pid, M.build_view(rec, "sleep-wake"), M.grid_for(rec, {"kind": "epochs"}))
    for call, form in (("adapter.py:by_library", "view"), ("adapter.py:simple_by_library", "simple")):
        out = tmp_path / form
        out.mkdir()
        missed = M.run(inp, out, "sleep-wake", call, form, src, say=lambda line: None)
        assert [m["person"] for m in missed] == ["a"] and (out / "b.csv").is_file() and not (out / "a.csv").exists()
        assert re.search(r"^0\.02 hours of recording: JSONDecodeError: .*json/decoder\.py, line \d+\)$", missed[0]["reason"])
        assert score.missed_people(out) == {"a": missed[0]["reason"]}
    for call, why in (("by_itself", "KeyError: 'no such key'"), ("by_callback", "ValueError: the adapter's own bug")):
        out = tmp_path / call
        out.mkdir()
        with pytest.raises(M.Refused, match=f"^{call} failed on a: {why}$"):  # the adapter's own fault, never a missed person
            M.run(inp, out, "sleep-wake", f"adapter.py:{call}", "view", src, say=lambda line: None)
        assert not (out / "missed.json").exists()


def test_time_keys_are_exact_on_both_sides():
    assert [time_key(t) for t in (0.0, 30.0, 1_000_020.0, 12.5, 0.1)] == ["0", "30", "1000020", "12.5", "0.1"]
    assert time_key("1e6") == time_key(1_000_000.0) == "1000000"
    assert f"{1_000_010.0:g}" == f"{1_000_014.0:g}"  # why the old 6-digit keys could collide


def test_scoring_reads_only_plain_files_inside_out(tmp_path):
    labels, out = tmp_path / "labels", tmp_path / "out"
    labels.mkdir()
    out.mkdir()
    (labels / "about.json").write_text(json.dumps({"people": 1}))
    (labels / "p.csv").write_text("t,label\n0,1\n30,0\n")
    (out / "p.csv").symlink_to(labels / "p.csv")
    with pytest.raises(Refused, match="is a link"):
        score.score_dataset(labels, out)
    (out / "p.csv").unlink()
    (out / "p.csv").mkdir()
    with pytest.raises(Refused, match="not a plain file inside the output folder"):
        score.score_dataset(labels, out)


def test_an_algorithm_file_can_lower_limits_but_never_raise_them():
    assert runner.clamp(None) == runner.LIMITS
    got = runner.clamp({"seconds": 99_999, "memory": "64g", "cpus": 1, "pids": 10_000, "tmp": "16m"})
    assert got == {"seconds": 3600, "memory": "2g", "cpus": 1, "pids": 256, "tmp": "16m"}
    for bad in ({"tmp": "16m,exec"}, {"tmp": "1G"}, {"memory": "-1g"}, {"cpus": "2"}, {"pids": 0}, {"network": "host"}):
        with pytest.raises(Refused):
            runner.clamp(bad)


def test_sizes_reach_docker_only_in_the_plain_form():
    assert runner.size_bytes("256m") == 256 << 20 and runner.size_bytes("2g") == 2 << 30
    for bad in ("256", "256mb", "0m", "1m,exec", " 1m", "1m\n", 256):
        with pytest.raises(Refused):
            runner.size_bytes(bad)


class Py2Style(pickle.Pickler):
    """Writes arrays as PPG-DaLiA's Python 2 files hold them: numpy's own reconstructor, the data as a latin-1 string."""

    def reducer_override(self, obj):
        if isinstance(obj, np.ndarray):
            state = (1, obj.shape, obj.dtype, False, obj.tobytes().decode("latin1"))
            return multiarray._reconstruct, (np.ndarray, (0,), "b"), state
        return NotImplemented


def py2_pickle(obj) -> bytes:
    buf = io.BytesIO()
    Py2Style(buf, protocol=2).dump(obj)
    return buf.getvalue().replace(b"numpy._core.multiarray", b"numpy.core.multiarray")


def pin_of(path: str, data: bytes) -> dict:
    return {"path": path, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def test_the_unpickler_builds_numpy_arrays():
    obj = {"label": np.array([60.0, 61.5]), "signal": {"wrist": {"BVP": np.arange(6, dtype=float).reshape(-1, 1)}}, "subject": "S1"}
    got = dalia.load_pickle(py2_pickle(obj), "S1.pkl")
    assert got["subject"] == "S1" and got["label"].tolist() == [60.0, 61.5]
    assert got["signal"]["wrist"]["BVP"].shape == (6, 1)
    with pytest.raises(Refused, match="not the mapping"):
        dalia.load_pickle(py2_pickle([1, 2]), "S1.pkl")


def test_the_unpickler_refuses_a_hostile_pickle_without_running_it(tmp_path):
    canary = tmp_path / "ran"

    class Hostile:
        def __reduce__(self):
            return os.system, (f"touch {canary}",)

    for evil in (pickle.dumps(Hostile(), protocol=0), pickle.dumps(Hostile(), protocol=4),
                 b"cbuiltins\neval\n(V__import__('os').system('touch " + str(canary).encode() + b"')\ntR.",
                 b"cnumpy\nload\n(Vx\ntR."):
        with pytest.raises(Refused, match="not one of the numpy types"):
            dalia.load_pickle(evil, "x.pkl")
    with pytest.raises(Refused, match="outside object"):
        dalia.load_pickle(b"(Pid\n.", "x.pkl")
    assert not canary.exists()


def test_score_refuses_a_task_output_it_cannot_read(tmp_path):
    with pytest.raises(Refused, match="gives glucose, which the scorer has no way to read"):
        score.score_dataset(tmp_path, tmp_path, "glucose")


def dalia_archive(raw: Path, people: dict[str, dict], extra: dict[str, bytes] | None = None) -> list[dict]:
    """A made-up PPG-DaLiA archive, laid out as UCI serves it: a stored data.zip inside ppg+dalia.zip, each person's
    band files beside their pickle; `extra` adds other members of data.zip, each pinned."""
    members, inner = [], io.BytesIO()
    with zipfile.ZipFile(inner, "w", zipfile.ZIP_DEFLATED) as z:
        for pid, obj in people.items():
            for name, data in ((f"{pid}.pkl", py2_pickle(obj)), (f"{pid}_E4.zip", dalia_e4(obj))):
                z.writestr(f"PPG_FieldStudy/{pid}/{name}", data)
                members.append(pin_of(f"data.zip/PPG_FieldStudy/{pid}/{name}", data))
        for name, data in (extra or {}).items():
            z.writestr(name, data)
            members.append(pin_of(f"data.zip/{name}", data))
    raw.mkdir(parents=True)
    with zipfile.ZipFile(raw / "ppg+dalia.zip", "w", zipfile.ZIP_STORED) as z:
        z.writestr("data.zip", inner.getvalue())
    return members


def dalia_e4(obj: dict, unix: int = 1_500_000_000) -> bytes:
    """The band's own files as Empatica writes them: a start time, a rate, then one value a line; its BVP.csv holds the
    dataset's wrist signal exactly, and its HR.csv starts ten seconds in, as the E4's does."""
    bvp = np.asarray(obj["signal"]["wrist"]["BVP"], float).ravel()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("BVP.csv", f"{unix}.000000\n64.000000\n" + "".join(f"{float(v)!r}\n" for v in bvp))
        z.writestr("HR.csv", f"{unix + 10}.000000\n1.000000\n" + "".join(f"{70 + i}.0\n" for i in range(max(len(bvp) // 64 - 10, 1))))
    return buf.getvalue()


def dalia_person(pid: str, seconds: int) -> dict:
    windows = (seconds - 8) // 2 + 1
    return {"subject": pid, "label": 60.0 + np.arange(windows), "activity": np.ones((seconds * 4, 1)),
            "signal": {"wrist": {"BVP": np.sin(np.arange(seconds * 64) / 10.0).reshape(-1, 1), "ACC": np.ones((seconds * 32, 3)) / 64.0,
                                 "EDA": np.zeros((seconds * 4, 1)), "TEMP": np.full((seconds * 4, 1), 33.0)},
                       "chest": {"ECG": np.zeros((seconds * 700, 1)),
                                 "Resp": 3 * np.sin(2 * np.pi * 0.25 * np.arange(seconds * 700) / 700).reshape(-1, 1)}}}


def test_dalia_labels_are_the_chest_ecgs_windows_and_a_member_off_its_pin_is_refused(tmp_path):
    members = dalia_archive(tmp_path / "raw", {"S1": dalia_person("S1", 20), "S2": dalia_person("S2", 12)})
    ds = {"id": "ppg-dalia-2019", "members": members}
    dalia.convert(tmp_path / "raw", tmp_path / "rec", ds, say=lambda *_: None)
    assert sorted(p.name for p in (tmp_path / "rec").iterdir()) == ["S1", "S2"]
    rule = dalia.LABELS["heart-rate"]
    assert labels_text(tmp_path, tmp_path / "rec", rule, "given", "S2") == "t,label\n0,60.0000\n2,61.0000\n4,62.0000\n"
    members[0]["sha256"] = "0" * 64
    with pytest.raises(Refused, match="does not match its pinned"):
        dalia.convert(tmp_path / "raw", tmp_path / "rec2", ds, say=lambda *_: None)


def test_dalia_counts_the_belts_breaths_two_ways_and_keeps_windows_where_they_agree():
    t = np.arange(32 * 700) / 700
    steady = 3 * np.sin(2 * np.pi * 0.25 * t)
    assert dalia.count_orig(steady, 700) == pytest.approx(15, abs=0.05)
    assert dalia.count_adv(steady, 700) == pytest.approx(15, abs=0.05)
    deep_shallow = steady * np.where(np.sin(2 * np.pi * 0.125 * t) > 0, 1, 0.15)  # every other breath shallow
    assert not abs(dalia.count_adv(deep_shallow, 700) - dalia.count_orig(deep_shallow, 700)) <= dalia.COUNTERS_AGREE
    belt = np.concatenate([steady, np.full(32 * 700, 0.01), deep_shallow, steady[:700]])
    got = dalia.belt_rates(belt)
    assert len(got) == 3 and got[0] == pytest.approx(15, abs=0.1) and np.isnan(got[1:]).all()


def test_dalia_breathing_labels_are_the_belts_windows_inside_an_activity(tmp_path):
    person = dalia_person("S1", 70)
    person["activity"][:40] = 0  # the first ten seconds are a transient walk
    members = dalia_archive(tmp_path / "raw", {"S1": person})
    dalia.convert(tmp_path / "raw", tmp_path / "rec", {"id": "ppg-dalia-2019", "members": members}, say=lambda *_: None)
    rec = recording.open(tmp_path / "rec" / "S1")
    assert rec.table("respiban.activities").to_pydict()["words"] == ["sitting still, reading"]
    assert rec.table("respiban.breathing-rate").num_rows == 2
    built = L.build(rec, dalia.LABELS["breathing"], {"kind": "windows", "width_s": 32, "step_s": 32}, "S1")
    assert built.keys == ["0", "32"] and built.why == ["outside a labelled activity", None]
    assert built.value[1] == pytest.approx(15, abs=0.1)
    person["activity"][-4:] = 9
    with pytest.raises(Refused, match="activity id 9"):
        dalia.activity_spans(np.asarray(person["activity"]).ravel(), "S1")


def test_dalia_refuses_a_member_off_its_pin_before_unpickling_it(tmp_path, monkeypatch):
    members = dalia_archive(tmp_path / "raw", {"S1": dalia_person("S1", 12)})
    members[0]["bytes"] += 1
    opened = []
    monkeypatch.setattr(dalia, "NumpyOnly", lambda *a, **k: opened.append(a) or pytest.fail("the unpickler saw an unchecked member"))
    with pytest.raises(Refused, match="does not match its pinned"):
        dalia.convert(tmp_path / "raw", tmp_path / "rec", {"id": "ppg-dalia-2019", "members": members}, say=lambda *_: None)
    assert opened == []


def oxwalk_archive(raw: Path, files: dict[str, str]) -> list[dict]:
    """A made-up OxWalk zip with the published layout; the 100-a-second wrist and hip files are pinned."""
    raw.mkdir(parents=True)
    with zipfile.ZipFile(raw / "OxWalk_Dec2022.zip", "w") as z:
        for name, text in files.items():
            z.writestr(f"OxWalk_Dec2022/{name}", text)
    return [pin_of(f"OxWalk_Dec2022/{n}", t.encode()) for n, t in files.items() if n.split("/")[0] in ("Wrist_100Hz", "Hip_100Hz")]


def ax3_rows(n: int, first_ms: int, marked) -> str:
    """A logger file: n readings 10 ms apart from 10:00:00 plus first_ms, annotated 1 where marked(i)."""
    stamp = lambda ms: f"2019-06-01 {ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}.{ms % 1000:03d}"  # noqa: E731
    return "timestamp,x,y,z,annotation\n" + "".join(f"{stamp(36_000_000 + first_ms + 10 * i)},0.1,-0.9,0.2,{marked(i):d}\n" for i in range(n))


def test_oxwalk_counts_the_steps_marked_on_video_and_refuses_an_unpinned_file_or_a_strange_mark(tmp_path):
    head = "timestamp,x,y,z,annotation\n"
    rows = [f"2019-06-01 10:00:00.{i:02d}0,0.1,-0.9,0.2,{i % 3 == 0:d}\n" for i in range(50)]
    hip = ax3_rows(50, -10, lambda i: i % 3 == 1)
    files = {"Wrist_100Hz/P01_wrist100.csv": head + "".join(rows), "Wrist_100Hz/P02_wrist100.csv": head + "".join(rows[:5]),
             "Hip_100Hz/P01_hip100.csv": hip, "Hip_25Hz/P01_hip25.csv": "anything"}
    members = oxwalk_archive(tmp_path / "raw", files)
    quiet = lambda *_: None  # noqa: E731
    oxwalk.convert(tmp_path / "raw", tmp_path / "rec", {"id": "oxwalk-2022", "members": members}, say=quiet)
    assert sorted(p.name for p in (tmp_path / "rec").iterdir()) == ["P01", "P02"]
    assert labels_text(tmp_path, tmp_path / "rec", oxwalk.LABELS["steps"], {"kind": "spans"}, "P01") == "t,label\n0,17\n"
    p01, p02 = (recording.open(tmp_path / "rec" / p) for p in ("P01", "P02"))
    assert {d["id"]: d["placement"]["site"] for d in p01.description["devices"] if d["role"] == "device"} == {
        "axivity-ax3": "wrist", "axivity-ax3-hip": "hip"}
    assert p01.table("axivity-ax3-hip.motion").num_rows == 49  # the hip's first reading is before the wrist's
    assert [d["id"] for d in p02.description["devices"]] == ["video", "axivity-ax3"]
    assert [o["path"] for o in p01.description["source"]["originals"]] == [
        "OxWalk_Dec2022/Wrist_100Hz/P01_wrist100.csv", "OxWalk_Dec2022/Hip_100Hz/P01_hip100.csv"]
    with pytest.raises(Refused, match="has no pin"):
        oxwalk.convert(tmp_path / "raw", tmp_path / "rec2", {"id": "oxwalk-2022", "members": members[:1]}, say=quiet)
    bad = oxwalk_archive(tmp_path / "raw3", {"Wrist_100Hz/P01_wrist100.csv": head + "".join(rows[:40]) + "2019-06-01 10:00:00.900,0,0,1,2\n"})
    with pytest.raises(Refused, match="not 0 or 1"):
        oxwalk.convert(tmp_path / "raw3", tmp_path / "rec3", {"id": "oxwalk-2022", "members": bad}, say=quiet)
    other = oxwalk_archive(tmp_path / "raw4", {"Wrist_100Hz/P01_wrist100.csv": head + "".join(rows), "Hip_100Hz/P01_hip100.csv": ax3_rows(50, 0, lambda i: i < 3)})
    with pytest.raises(Refused, match="the hip file marks 3 steps, the wrist file 17"):
        oxwalk.convert(tmp_path / "raw4", tmp_path / "rec4", {"id": "oxwalk-2022", "members": other}, say=quiet)


def test_oxwalk_cadence_is_scored_on_the_minutes_walked_at_sixty_steps_or_more(tmp_path):
    def marked(i):  # 70 steps in the first minute, 59 in the second, none in the last five seconds
        return i < 6000 and i % 85 == 0 and i // 85 < 70 or 6000 <= i < 12000 and (i - 6000) % 100 == 0 and (i - 6000) // 100 < 59

    files = {"Wrist_100Hz/P01_wrist100.csv": ax3_rows(12500, 0, marked), "Hip_100Hz/P01_hip100.csv": ax3_rows(12500, 0, marked)}
    members = oxwalk_archive(tmp_path / "raw", files)
    oxwalk.convert(tmp_path / "raw", tmp_path / "rec", {"id": "oxwalk-2022", "members": members}, say=lambda *_: None)
    at = {"kind": "windows", "width_s": 60, "step_s": 60}
    assert labels_text(tmp_path, tmp_path / "rec", oxwalk.LABELS["cadence"], at, "P01") == "t,label\n0,70\n"
    built = L.build(recording.open(tmp_path / "rec" / "P01"), oxwalk.LABELS["cadence"], at, "P01")
    assert built.why == [None, L.UNDER_LEAST] and list(built.asked) == [True, True]


def test_a_counter_run_once_gives_each_window_its_steps_as_steps_a_minute():
    spec = importlib.util.spec_from_file_location("steps_adapter", ROOT / "py" / "bench" / "adapters" / "steps.py")
    steps = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(steps)
    at = SimpleNamespace(t=np.array([0.0, 60.0, 120.0]), end=np.array([60.0, 120.0, 150.0]))
    when, n = np.array([0.5, 59.5, 60.0, 61.5, 149.9, 150.0]), np.array([10, 20, 1, 2, 3, 100])
    assert steps.per_window(when, n, at) == [30.0, 3.0, 6.0]
    assert set(steps.CADENCE) == set(steps.COUNTERS)


def test_heart_rate_and_step_metrics_on_known_numbers():
    rule = score.rule_for("heart-rate")
    hr = rule.of(rule.per(np.array([60.0, 80.0, 100.0]), np.array([62.0, 95.0, 100.0])))
    assert {k: hr[k] for k in ("mae-bpm", "within-10-bpm")} == {"mae-bpm": pytest.approx(17 / 3), "within-10-bpm": pytest.approx(2 / 3)}
    a, b = score.step_counts(np.array([100.0]), np.array([90.0])), score.step_counts(np.array([50.0]), np.array([60.0]))
    assert score.step_metrics(a + b) == {"mape": pytest.approx(15.0), "mae-steps": pytest.approx(10.0)}
    with pytest.raises(Refused):
        score.step_counts(np.array([0.0]), np.array([3.0]))


def test_scoring_reads_numbers_for_heart_rate(tmp_path):
    labels, out = tmp_path / "labels", tmp_path / "out"
    labels.mkdir()
    out.mkdir()
    (labels / "about.json").write_text(json.dumps({"people": 1}))
    (labels / "p.csv").write_text("t,label\n0,60.5\n2,70\n")
    (out / "p.csv").write_text("t,value\n0,61.5\n2,90\n")
    m, people, units, _ = score.score_dataset(labels, out, "heart-rate")
    assert (people, units, m["mae-bpm"]["value"], m["within-10-bpm"]["value"]) == (1, 2, 10.5, 0.5)
    (out / "p.csv").write_text("t,value\n0,nan\n2,90\n")
    with pytest.raises(Refused, match="not a number of zero or more"):
        score.score_dataset(labels, out, "heart-rate")


def test_an_archive_install_keeps_only_named_files_and_one_line_commands():
    alg = {"id": "a", "repo": "https://github.com/o/r", "commit": "1" * 40, "install": "archive", "keep": ["lib/x.so"],
           "build": ["gcc -shared -o lib/x.so x.c"], "env": {"python": "3.12", "packages": ["numpy==2.5.5"]}}
    text = dockerfile(alg)
    assert f"ADD https://github.com/o/r/archive/{'1' * 40}.tar.gz /src.tar.gz" in text
    assert "RUN cd /src && gcc -shared -o lib/x.so x.c" in text and "cp -r --parents lib/x.so /keep/" in text
    assert "COPY --from=build /keep /bench/src" in text and "archive/1111" not in text.split("pip wheel")[-1]
    for bad in ({"keep": []}, {"keep": ["../etc/passwd"]}, {"keep": ["/abs"]}, {"build": ["make\nRUN curl evil"]}, {"build": ["echo \\\nx"]}):
        with pytest.raises(Refused):
            dockerfile({**alg, **bad})


def test_an_archive_install_can_fetch_only_named_files_at_its_commit():
    alg = {"id": "a", "repo": "https://github.com/o/r", "commit": "1" * 40, "install": "archive", "keep": ["T/q.m"],
           "fetch": ["T/q.m"], "env": {"python": "3.12", "packages": ["numpy==2.5.5"]}}
    text = dockerfile(alg)
    assert f"ADD https://raw.githubusercontent.com/o/r/{'1' * 40}/T/q.m /src/T/q.m" in text and ".tar.gz" not in text
    assert "RUN cd /src && cp -r --parents T/q.m /keep/" in text
    for bad in ({"fetch": ["../x.m"]}, {"fetch": ["/abs.m"]}, {"install": "pypi", "keep": []}):
        with pytest.raises(Refused):
            dockerfile({**alg, **bad})


def test_an_image_for_one_architecture_is_never_taken_for_the_other(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("print(1)\n")
    files, alg = {"adapter.py": tmp_path / "a.py"}, {"repo": "https://github.com/x/y", "commit": "0" * 40}
    native, x86 = runner.image_tag("FROM x\n", files), runner.image_tag("FROM x\n", files, "linux/amd64")
    assert native == "selftrials-bench:" + hashlib.sha256(b"FROM x\n\0adapter.py\0print(1)\n").hexdigest()[:16]
    assert len({native, x86, runner.image_tag("FROM x\n", files, "linux/arm64")}) == 3
    store, built = {}, []

    def docker(cmd, **_):
        if cmd[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0 if cmd[-1] in store else 1, store.get(cmd[-1], ""), "")
        assert cmd[:2] == ["docker", "build"]
        built.append(cmd)
        made = cmd[cmd.index("--platform") + 1] if "--platform" in cmd else "linux/arm64"
        store[cmd[cmd.index("-t") + 1]] = f"sha256:{made} {made}"
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(runner.subprocess, "run", docker)
    monkeypatch.setattr(runner, "native_platform", lambda: "linux/arm64")
    store[x86], store[native] = "sha256:stray linux/arm64", "sha256:stray linux/amd64"
    assert runner.build_image(tmp_path / "b", "FROM x\n", files, alg, platform="linux/amd64") == "sha256:linux/amd64"
    assert runner.build_image(tmp_path / "b", "FROM x\n", files, alg) == "sha256:linux/arm64"
    assert [c[2:4] for c in built] == [["--platform", "linux/amd64"], ["--label", "selftrials-bench=1"]]
    assert all(f"{runner.DIGEST_LABEL}={native.split(':')[1]}" in c for c in built), "both carry the native tag's hash"
    assert runner.build_image(tmp_path / "b", "FROM x\n", files, alg, platform="linux/amd64") == "sha256:linux/amd64"
    assert len(built) == 2, "an image already built for the platform asked for is reused"
    assert runner.build_image(tmp_path / "b", "FROM x\n", files, alg, platform="amd64") == "sha256:linux/amd64"
    assert len(built) == 2, "a bare architecture is read as linux/<it>"


def test_an_algorithm_files_platform_reaches_the_build_and_nothing_else_does(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(runner, "build_image", lambda *a: asked.append(a[-1]) or "sha256:x")
    monkeypatch.setattr(runner, "context", lambda place, alg: {})
    place = SimpleNamespace(data=tmp_path)
    alg = {"id": "a", "repo": "https://github.com/o/r", "commit": "1" * 40, "env": {"python": "3.12", "packages": ["numpy==2.5.5"]}}
    runner.build(place, alg)
    runner.build(place, {**alg, "platform": "linux/amd64"})
    assert asked == [None, "linux/amd64"]
    with pytest.raises(Refused, match="platform"):
        runner.build(place, {**alg, "platform": "linux/amd64 --privileged"})


def test_a_docker_that_does_not_answer_fails_the_build_with_its_own_words(monkeypatch):
    down = "Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?"
    monkeypatch.setattr(runner.subprocess, "run", lambda cmd, **_: subprocess.CompletedProcess(cmd, 1, "", down))
    runner.native_platform.cache_clear()
    with pytest.raises(runner.BuildFailed, match="Is the docker daemon running"):
        runner.native_platform()
    runner.native_platform.cache_clear()


HR = {"id": "heart-rate-activity", "measure": "heart-rate", "gives": "heart-rate", "metric": {"id": "mae-bpm", "name": "Mean error"},
      "also": [{"id": "within-10-bpm", "name": "Within 10"}], "at": {"kind": "windows", "width_s": 8, "step_s": 2}}
STEPS = {"id": "steps-walk", "measure": "steps", "gives": "steps", "metric": {"id": "mape", "name": "Mean percent error"},
         "at": {"kind": "spans"}}
SLEEP = {"id": "sleep-wake-night", "measure": "sleep-wake", "gives": "sleep-wake", "metric": {"id": "accuracy", "name": "Accuracy"},
         "at": {"kind": "epochs"}}
CALLS = {"heart-rate": {"call": "adapter.py:heart_rate", "form": "simple"}, "steps": {"call": "adapter.py:count_steps", "form": "simple"},
         "sleep-wake": {"call": "adapter.py:sleep_wake", "form": "simple"}}


def quiet(*_):
    pass


def a_dataset(name: str) -> dict:
    fl = pinned({f"{name}.bin": name.encode()})
    return {"id": name, "download": "https://example.org/", "files": fl, "digest": files.dataset_digest(fl)}


def an_algorithm(place: Place, name: str, measures: dict, **more) -> None:
    (place.bench / "algorithms").mkdir(parents=True, exist_ok=True)
    (place.bench / "algorithms" / f"{name}.yaml").write_text(yaml.safe_dump({
        "id": name, "repo": "https://github.com/o/r", "commit": "0" * 40, "entry": "py/bench/adapters/steps.py", "measures": measures, **more}))


def run_bench(tmp_path: Path, tasks: list[dict], measures: list[str], **more) -> Place:
    """Tasks on held datasets and one algorithm, alg, answering the measures named with the adapter in src/."""
    place = Place(tmp_path / "repo", tmp_path / "data")
    for task in tasks:
        write_task(place.bench, task)
    an_algorithm(place, "alg", {m: CALLS[m] for m in measures}, **more)
    return place


def person(place: Place, ds: dict, pid: str, **kw) -> Path:
    folder = place.recordings(ds["id"]) / pid
    if folder.exists():
        shutil.rmtree(folder)
    return write_person(place.data / "recordings", ds, pid, **{"seconds": 60, **kw})


def without(folder: Path, kind: str) -> None:
    """The recording written again with its streams of one kind dropped, as a device that never carried them."""
    rec = recording.open(folder)
    keep = [s for s in rec.description["streams"] if s["kind"] != kind]
    tables = {s["id"]: rec.table(s["id"]) for s in keep}
    shutil.rmtree(folder)
    recording.write(folder, {**rec.description, "streams": keep}, tables, writer={"name": "bench-tests", "version": "0"})


@pytest.fixture
def docker_free(tmp_path, monkeypatch):
    """No Docker: building counts the builds, and a run answers in this process with measure_io.run on src/adapter.py."""
    src, seen = adapter_src(tmp_path), {"built": [], "ran": []}

    def run_container(image, inputs, out, args, limits, log=None):
        a = dict(zip(args[::2], args[1::2]))
        seen["ran"].append((image, a["--measure"], inputs.parent.parent.name))
        out.mkdir(parents=True, exist_ok=True)
        try:
            M.run(inputs, out, a["--measure"], a["--call"], a["--form"], src, say=quiet, classes=int(a.get("--classes", 0)) or None)
        except M.Refused as e:
            return {"status": "failed", "error": f"exit code 1: {e}", "seconds": 1}
        return {"status": "ok", "error": None, "seconds": 1}

    monkeypatch.setattr(runner, "run_container", run_container)
    monkeypatch.setattr(runner, "build", lambda place, alg, **_: seen["built"].append(alg["id"]) or IMAGE)
    return seen


def labelled(place: Place, task: dict, ds: dict, value) -> None:
    """True labels for everyone whose view was built: value(pid) at every entry of the grid in their view."""
    views, labels = place.views(task["id"], ds["id"]) / "in", place.labels(task["id"], ds["id"])
    labels.mkdir(parents=True, exist_ok=True)
    people = sorted(p.name for p in views.iterdir())
    (labels / "about.json").write_text(json.dumps({"people": len(people)}))
    for pid in people:
        starts = [ln.split(",")[0] for ln in (views / pid / "at.csv").read_text().splitlines()[1:]]
        (labels / f"{pid}.csv").write_text("t,label\n" + "".join(f"{t},{value(pid)}\n" for t in starts))


def test_a_run_writes_one_run_record_per_task_and_dataset_with_who_wore_what(tmp_path, docker_free):
    one, two = a_dataset("one"), a_dataset("two")
    place = run_bench(tmp_path, [{**HR, "datasets": [one, two]}], ["heart-rate"])
    for ds, pid in ((one, "a"), (one, "b"), (two, "c")):
        person(place, ds, pid)
    recs = runner.run_algorithm(place, "alg", say=quiet)
    assert [(r["task"], r["measure"], r["dataset"], r["status"], r["image"]) for r in recs] == [
        ("heart-rate-activity", "heart-rate", ds, "ok", IMAGE) for ds in ("one", "two")]
    assert docker_free["built"] == ["alg"], "the image is built once and reused for every dataset"
    for rec in recs:
        rd = place.data / "runs" / "alg" / "heart-rate-activity" / rec["dataset"]
        assert json.loads((rd / "run.json").read_text()) == rec and rec["digest"] == (one if rec["dataset"] == "one" else two)["digest"]
    assert recs[0]["people"] == {pid: {"device": "watch", "placement": "wrist", "rate_hz": 25} for pid in ("a", "b")}
    assert (place.run_dir("alg", "one", "heart-rate-activity") / "out" / "a.csv").read_text().startswith("t,value\n0,61.00\n2,61.00\n")
    for ds in (one, two):
        labelled(place, HR, ds, lambda pid: 60)
    [got] = score.score(place, "alg", say=quiet)
    assert [(d["id"], d["people"], d["placement"], d["metrics"]["mae-bpm"]["value"]) for d in got["datasets"]] == [
        ("one", 2, "wrist", 1.0), ("two", 1, "wrist", 1.0)]
    assert not any("splits" in d for d in got["datasets"]) and got["runner"]["image"] == IMAGE


def test_a_dataset_whose_recordings_hold_nothing_the_measure_reads_is_skipped_and_left_out(tmp_path, docker_free):
    one, quiet_ds = a_dataset("one"), a_dataset("quiet")
    place = run_bench(tmp_path, [{**HR, "datasets": [one, quiet_ds]}], ["heart-rate"])
    person(place, one, "a")
    without(person(place, quiet_ds, "b"), "ppg")
    recs = runner.run_algorithm(place, "alg", say=quiet)
    assert [r["dataset"] for r in recs] == ["one"] and [r[2] for r in docker_free["ran"]] == ["one"]
    skipped = json.loads((place.run_dir("alg", "quiet", "heart-rate-activity") / "run.json").read_text())
    assert (skipped["status"], skipped["error"], skipped["image"]) == ("skipped", "its recordings hold nothing heart-rate reads", None)
    labelled(place, HR, one, lambda pid: 60)
    [got] = score.score(place, "alg", say=quiet)
    assert [d["id"] for d in got["datasets"]] == ["one"] and "failed" not in got
    with pytest.raises(Refused, match="^quiet is not a dataset alg is run on$"):
        score.score(place, "alg", say=quiet, only="quiet")


def test_a_rate_under_what_the_algorithm_fits_fails_that_dataset_unrun(tmp_path, docker_free, capsys):
    fast, slow = a_dataset("fast"), a_dataset("slow")
    place = run_bench(tmp_path, [{**HR, "datasets": [slow, fast]}], ["heart-rate"], fits={"rate_hz_min": 32})
    person(place, slow, "a")
    person(place, fast, "b", ppg_hz=64)
    recs = runner.run_algorithm(place, "alg", say=quiet)
    why = "not run: needs 32 a second, and the recordings give 25"
    assert [(r["dataset"], r["status"], r["error"], r["image"]) for r in recs] == [("slow", "failed", why, None), ("fast", "ok", None, IMAGE)]
    assert [r[2] for r in docker_free["ran"]] == ["fast"] and recs[1]["people"]["b"]["rate_hz"] == 64
    labelled(place, HR, fast, lambda pid: 60)
    [got] = score.score(place, "alg", say=quiet)
    assert [d["id"] for d in got["datasets"]] == ["fast"] and got["failed"] == [{"id": "slow", "error": why}]
    assert cli.main(["--root", str(place.root), "--data", str(place.data), "run", "alg"]) == 1
    assert f"alg on heart-rate-activity/slow: run failed: {why}" in capsys.readouterr().err


def test_views_are_built_again_only_when_a_recording_or_the_grid_changes(tmp_path):
    ds = a_dataset("one")
    place = run_bench(tmp_path, [{**HR, "datasets": [ds]}], ["heart-rate"])
    for pid in ("a", "b"):
        person(place, ds, pid)
    views = place.views(HR["id"], "one")

    def build(said=None):
        task = files.load_task(place, HR["id"])
        return runner.views_for(place, task, task["datasets"][0], said.append if said is not None else quiet)

    def rebuilt() -> bool:
        said = []
        build(said)
        gone = not (views / "kept").exists()
        assert gone == bool(said), "a rebuild says what it built, a reuse says nothing"
        (views / "kept").write_text("")
        return gone

    first = build()
    (views / "kept").write_text("")
    assert not rebuilt() and build() == first
    write_task(place.bench, {**HR, "at": {**HR["at"], "width_s": 10}, "datasets": [ds]})
    assert rebuilt() and (views / "in" / "a" / "at.csv").read_text().startswith("t,end\n0,10\n")
    assert not rebuilt()
    person(place, ds, "b", seconds=90)
    assert rebuilt() and not rebuilt()
    write_task(place.bench, {**HR, "datasets": [{**ds, "at": "given"}]})
    with pytest.raises(Refused, match="no converter for one"):
        build()
    place.grids(HR["id"], "one").mkdir(parents=True)
    for pid in ("a", "b"):
        (place.grids(HR["id"], "one") / f"{pid}.csv").write_text("t,end\n0,8\n4,12\n")
    assert rebuilt() and (views / "in" / "b" / "at.csv").read_text() == "t,end\n0,8\n4,12\n" and not rebuilt()
    (place.grids(HR["id"], "one") / "b.csv").write_text("t,end\n0,8\n")
    assert rebuilt() and not rebuilt()


def test_an_algorithm_with_two_measures_runs_and_scores_on_both_tasks(tmp_path, docker_free):
    committed = files.load_algorithm(files.find_place(str(ROOT)), "kraepelin")
    assert set(committed["measures"]) == {"steps", "sleep-wake", "cadence"}
    ds = a_dataset("walks")
    place = run_bench(tmp_path, [{**STEPS, "datasets": [ds]}, {**SLEEP, "datasets": [ds]}], ["steps", "sleep-wake"])
    for pid in ("a", "b"):
        person(place, ds, pid)
    recs = runner.run_algorithm(place, "alg", say=quiet)
    assert sorted((r["task"], r["measure"], r["status"]) for r in recs) == [
        ("sleep-wake-night", "sleep-wake", "ok"), ("steps-walk", "steps", "ok")]
    assert docker_free["built"] == ["alg"] and len(docker_free["ran"]) == 2
    for task in ("steps-walk", "sleep-wake-night"):
        assert json.loads((place.data / "runs" / "alg" / task / "walks" / "run.json").read_text())["task"] == task
    assert (place.run_dir("alg", "walks", "steps-walk") / "out" / "a.csv").read_text() == "t,value\n0,10\n"
    labelled(place, STEPS, ds, lambda pid: 12)
    labelled(place, SLEEP, ds, {"a": 1, "b": 0}.get)
    got = {r["task"]: r for r in score.score(place, "alg", say=quiet)}
    assert set(got) == {"steps-walk", "sleep-wake-night"}
    assert got["steps-walk"]["datasets"][0]["metrics"]["mape"]["value"] == pytest.approx(16.6667)
    assert got["sleep-wake-night"]["datasets"][0]["metrics"]["accuracy"]["value"] == 0.5
    for task, result in got.items():
        assert json.loads(place.result(task, "alg").read_text()) == result


def test_placements_split_a_dataset_only_when_its_people_were_worn_at_two_sites(tmp_path, docker_free):
    same, mixed = a_dataset("same"), a_dataset("mixed")
    place = run_bench(tmp_path, [{**HR, "datasets": [same, mixed]}], ["heart-rate"], fits={"placement": ["wrist"]})
    for ds, pid, site in ((same, "a", "wrist"), (same, "b", "wrist"), (mixed, "c", "wrist"), (mixed, "d", "ankle")):
        person(place, ds, pid, site=site)
    runner.run_algorithm(place, "alg", say=quiet)
    truth = {"a": 60, "b": 59, "c": 60, "d": 55}
    for ds in (same, mixed):
        labelled(place, HR, ds, truth.get)
    [got] = score.score(place, "alg", say=quiet)
    whole = {d["id"]: d for d in got["datasets"]}
    assert (whole["same"]["placement"], "splits" in whole["same"]) == ("wrist", False)
    assert whole["mixed"]["placement"] == "mixed" and whole["mixed"]["metrics"]["mae-bpm"]["value"] == 3.5
    split = whole["mixed"]["splits"]["placement"]
    assert {s: (e["people"], e["total"], e["metrics"]["mae-bpm"]["value"], e.get("outside_fits")) for s, e in split.items()} == {
        "ankle": (1, 1, 6.0, True), "wrist": (1, 1, 1.0, None)}
    assert all(e["metrics"].keys() == whole["mixed"]["metrics"].keys() for e in split.values())
    hr = score.rule_for("heart-rate")
    rows = {"a": hr.per(np.array([60.0, 62.0]), np.array([61.0, 61.0])), "c": hr.per(np.array([60.0]), np.array([70.0]))}
    worn = {"a": {"placement": "wrist"}, "b": {"placement": None}, "c": {"placement": "wrist"}}
    by = score.splits(rows, {"b": "it raised"}, worn, hr, None)["placement"]
    assert by["wrist"]["metrics"] == score.with_interval(np.array([rows["a"], rows["c"]]), of=hr.of)
    assert by["unknown"] == {"people": 0, "total": 1, "missed": [{"person": "b", "reason": "it raised"}], "metrics": {}}
    assert score.splits(rows, {}, {"a": worn["a"], "c": worn["c"]}, hr, None) is None


def test_an_algorithm_file_naming_no_measures_is_refused(tmp_path):
    place = Place(tmp_path, tmp_path / "data")
    for measures in (None, {}):
        an_algorithm(place, "old", measures, task="heart-rate-activity", args=["--method", "x"])
        with pytest.raises(Refused, match="^old: the algorithm file names no measures it answers$"):
            files.load_algorithm(place, "old")


def test_a_recording_off_its_datasets_pin_is_refused(tmp_path, docker_free):
    ds = a_dataset("one")
    place = run_bench(tmp_path, [{**HR, "datasets": [ds]}], ["heart-rate"])
    write_person(place.data / "recordings", {**ds, "files": pinned({"other.bin": b"not the pinned file"})}, "a", seconds=60)
    with pytest.raises(Refused, match="other.bin is not a file one pins; convert it again from the pinned data"):
        runner.run_algorithm(place, "alg", say=quiet)
    shutil.rmtree(place.recordings("one") / "a")
    shutil.move(write_person(tmp_path / "elsewhere", {**ds, "id": "two"}, "a", seconds=60), place.recordings("one") / "a")
    with pytest.raises(Refused, match="the recording says it came from 'two', not one"):
        runner.run_algorithm(place, "alg", say=quiet)
    assert docker_free["built"] == [] and docker_free["ran"] == []


def two_dataset_place(tmp_path: Path) -> Place:
    """A heart-rate task with two held datasets, one person in each, and an algorithm run on both."""
    place = Place(tmp_path / "repo", tmp_path / "data")
    held = [{"id": f"{name}-2020", "download": "https://example.org/", "digest": f"sha256:{n * 64}"} for name, n in (("one", "1"), ("two", "2"))]
    write_task(place.bench, {**HR, "datasets": held})
    an_algorithm(place, "counter", {"heart-rate": CALLS["heart-rate"]})
    for ds in held:
        labels = place.labels("heart-rate-activity", ds["id"])
        labels.mkdir(parents=True)
        (labels / "about.json").write_text(json.dumps({"people": 1}))
        (labels / "a.csv").write_text("t,label\n0,60\n8,62\n")
    return place


def a_held_run(place: Place, dataset: str, answers: str | None, error: str = "exit code 1: no heart rate for any window") -> None:
    rd = place.run_dir("counter", dataset, "heart-rate-activity")
    shutil.rmtree(rd, ignore_errors=True)
    (rd / "out").mkdir(parents=True)
    digest = f"sha256:{('1' if dataset.startswith('one') else '2') * 64}"
    run = {"task": "heart-rate-activity", "measure": "heart-rate", "status": "ok" if answers else "failed",
           "error": None if answers else error, "digest": digest, "ran_at": "2026-12-14T10:00:00Z", "seconds": 3, "image": f"sha256:{'a' * 64}"}
    (rd / "run.json").write_text(json.dumps(run))
    if answers:
        (rd / "out" / "a.csv").write_text(answers)


def test_a_method_that_fails_on_one_dataset_keeps_its_scores_on_the_other(tmp_path):
    place = two_dataset_place(tmp_path)
    a_held_run(place, "one-2020", "t,value\n0,61\n8,62\n")
    a_held_run(place, "two-2020", None)
    [got] = score.score(place, "counter", say=lambda *_: None)
    assert (got["status"], got["error"], [d["id"] for d in got["datasets"]]) == ("ok", None, ["one-2020"])
    assert got["failed"] == [{"id": "two-2020", "error": "exit code 1: no heart rate for any window", "image": f"sha256:{'a' * 64}"}]
    a_held_run(place, "one-2020", None, "exit code 1: out of memory")
    [whole] = score.score(place, "counter", say=lambda *_: None)
    assert (whole["status"], whole["error"], whole["datasets"], "failed" in whole) == ("failed", "exit code 1: out of memory", [], False)


def test_scoring_one_dataset_alone_keeps_every_other_entry_as_committed(tmp_path):
    place = two_dataset_place(tmp_path)
    a_held_run(place, "one-2020", "t,value\n0,61\n8,62\n")
    a_held_run(place, "two-2020", "t,value\n0,70\n8,70\n")
    [committed] = score.score(place, "counter", say=lambda *_: None)
    a_held_run(place, "one-2020", "t,value\n0,90\n8,90\n")
    a_held_run(place, "two-2020", None)
    [got] = score.score(place, "counter", say=lambda *_: None, only="two-2020")
    assert got["datasets"] == committed["datasets"][:1] and (got["ran_at"], got["seconds"], got["runner"]) == (
        committed["ran_at"], committed["seconds"], committed["runner"])
    assert got["failed"] == [{"id": "two-2020", "error": "exit code 1: no heart rate for any window", "image": f"sha256:{'a' * 64}"}]
    a_held_run(place, "two-2020", "t,value\n0,62\n8,62\n")
    [again] = score.score(place, "counter", say=lambda *_: None, only="two-2020")
    assert [d["id"] for d in again["datasets"]] == ["one-2020", "two-2020"] and "failed" not in again
    assert again["datasets"][0] == committed["datasets"][0] and again["datasets"][1]["metrics"]["mae-bpm"]["value"] == 1.0
    with pytest.raises(Refused, match="^three-2020 is not a dataset counter is run on"):
        score.score(place, "counter", say=lambda *_: None, only="three-2020")


def test_scoring_one_dataset_alone_refuses_another_commit_and_a_failure_on_data_no_longer_held(tmp_path):
    place = two_dataset_place(tmp_path)
    a_held_run(place, "one-2020", "t,value\n0,61\n8,62\n")
    a_held_run(place, "two-2020", None)
    path = place.result("heart-rate-activity", "counter")
    [committed] = score.score(place, "counter", say=lambda *_: None)
    path.write_text(json.dumps({**committed, "algorithm": {**committed["algorithm"], "commit": "1" * 40}}))
    with pytest.raises(Refused, match=f"^counter's committed result ran commit {'1' * 40}, the algorithm file names {'0' * 40}; score it whole$"):
        score.score(place, "counter", say=lambda *_: None, only="two-2020")
    path.write_text(json.dumps({**committed, "failed": [{"id": "three-2020", "error": "x"}]}))
    with pytest.raises(Refused, match="^counter's committed result names three-2020 as failed, which the task no longer holds; score it whole$"):
        score.score(place, "counter", say=lambda *_: None, only="two-2020")


def test_scoring_one_dataset_alone_fails_the_result_whole_when_nothing_is_left_scored(tmp_path):
    place = two_dataset_place(tmp_path)
    a_held_run(place, "one-2020", None, "exit code 1: out of memory")
    a_held_run(place, "two-2020", "t,value\n0,62\n8,62\n")
    score.score(place, "counter", say=lambda *_: None)
    a_held_run(place, "two-2020", None)
    [got] = score.score(place, "counter", say=lambda *_: None, only="two-2020")
    assert (got["status"], got["error"], got["datasets"], "failed" in got) == ("failed", "exit code 1: out of memory", [], False)
