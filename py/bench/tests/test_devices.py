"""A task entry that reads several devices per person: one run and one set of views per device, the first ranked, and
the others beside it by side, placement or hand, with the difference over the people who wore both."""

import json
from pathlib import Path

import numpy as np
import pytest
from test_bench import IMAGE, M, SLEEP, a_dataset, quiet, run_bench
from recordings import write_person

from selftrials_bench import check, runner, score
from selftrials_bench.files import Place, Refused

# Calls a stretch asleep where the wrist barely moves: the left logger's gentle swing (0.1 g) reads asleep, the same
# swing at five times the gain on the right reads awake.
STILL = """import numpy as np


def sleep_wake(t, x, y, z, epochs):
    return [1 if np.abs(x).max() < 0.2 else 0] * len(epochs)
"""
WRISTS = ["left-logger", "right-logger"]


@pytest.fixture
def docker_free(tmp_path, monkeypatch):
    """No Docker: a run answers in this process with measure_io.run on the adapter above."""
    src = tmp_path / "src"
    src.mkdir()
    (src / "adapter.py").write_text(STILL)
    ran = []

    def run_container(image, inputs, out, args, limits, log=None):
        a = dict(zip(args[::2], args[1::2]))
        ran.append(inputs.parent.name)
        out.mkdir(parents=True, exist_ok=True)
        M.run(inputs, out, a["--measure"], a["--call"], a["--form"], src, say=quiet)
        return {"status": "ok", "error": None, "seconds": 1}

    monkeypatch.setattr(runner, "run_container", run_container)
    monkeypatch.setattr(runner, "build", lambda place, alg, **_: IMAGE)
    return ran


def wrists(place: Place, ds: dict, pid: str, right: bool = True, **kw):
    """A person with the left logger and, unless `right` is false, the right one at five times the swing."""
    return write_person(place.data / "recordings", ds, pid, seconds=120, device="left-logger", side="left",
                        also=(("right-logger", kw.pop("right_site", "wrist"), "right", kw.pop("right_dominant", None), 5.0),) if right else (),
                        **kw)


def label_all(place: Place, ds: str, value: int) -> None:
    """True labels for everyone, on the grid of the ranked device's views, which hold everyone."""
    views, labels = place.views(SLEEP["id"], ds) / "left-logger" / "in", place.labels(SLEEP["id"], ds)
    labels.mkdir(parents=True)
    people = sorted(p.name for p in views.iterdir())
    (labels / "about.json").write_text(json.dumps({"people": len(people)}))
    for pid in people:
        starts = [ln.split(",")[0] for ln in (views / pid / "at.csv").read_text().splitlines()[1:]]
        (labels / f"{pid}.csv").write_text("t,label\n" + "".join(f"{t},{value}\n" for t in starts))


def two_wrist_place(tmp_path: Path, devices=WRISTS, people=("a", "b", "c")) -> tuple[Place, dict]:
    ds = {**a_dataset("both"), "devices": devices}
    place = run_bench(tmp_path, [{**SLEEP, "datasets": [ds]}], ["sleep-wake"])
    for pid in people:
        wrists(place, ds, pid, right=pid != "c")
    return place, ds


def test_each_listed_device_gets_its_own_views_run_and_record(tmp_path, docker_free):
    place, ds = two_wrist_place(tmp_path)
    recs = runner.run_algorithm(place, "alg", say=quiet)
    assert [(r["device"], r["status"], sorted(r["people"])) for r in recs] == [("left-logger", "ok", ["a", "b", "c"]), ("right-logger", "ok", ["a", "b"])]
    assert docker_free == WRISTS, "one run per device, each from its own views"
    assert recs[1]["absent"] == [{"person": "c", "reason": "no right-logger in the recording"}]
    assert recs[1]["people"]["a"] == {"device": "right-logger", "placement": "wrist", "rate_hz": 25, "side": "right"}
    for d in WRISTS:
        rd = place.run_dir("alg", "both", SLEEP["id"]) / d
        assert json.loads((rd / "run.json").read_text())["device"] == d
        assert (place.views(SLEEP["id"], "both") / d / "in").is_dir()
    assert (place.run_dir("alg", "both", SLEEP["id"]) / "left-logger" / "out" / "a.csv").read_text().endswith(",1\n")
    assert (place.run_dir("alg", "both", SLEEP["id"]) / "right-logger" / "out" / "a.csv").read_text().endswith(",0\n")


def test_the_ranked_device_is_the_figure_and_the_others_sit_beside_it_by_side(tmp_path, docker_free):
    place, ds = two_wrist_place(tmp_path)
    runner.run_algorithm(place, "alg", say=quiet)
    label_all(place, "both", 1)
    [got] = score.score(place, "alg", say=quiet)
    [d] = got["datasets"]
    assert (d["device"], d["placement"], d["people"], d["total"], d["missed"]) == ("left-logger", "wrist", 3, 3, [])
    assert d["metrics"]["accuracy"]["value"] == 1.0
    side = d["splits"]["side"]
    assert list(d["splits"]) == ["side"] and list(side) == ["left", "right", "paired"]
    assert side["left"] == {"device": "left-logger", "people": 3, "total": 3, "missed": [], "metrics": d["metrics"]}
    assert (side["right"]["people"], side["right"]["total"], side["right"]["metrics"]["accuracy"]["value"]) == (2, 3, 0.0)
    assert side["right"]["missed"] == [{"person": "c", "reason": "no right-logger in the recording"}]
    assert side["paired"]["of"] == "right - left" and side["paired"]["people"] == 2
    assert side["paired"]["metrics"]["accuracy"] == {"value": -1.0, "low": -1.0, "high": -1.0}
    assert check.check_result(got, SLEEP["id"], "alg", {**TASK, "id": SLEEP["id"]}, ALG) == {"status": "ok"}


def test_one_bootstrap_scores_both_devices_on_each_draw():
    rule = score.rule_for("sleep-wake")
    rng = np.random.default_rng(1)
    a = {f"p{i}": rule.per(rng.integers(0, 2, 40), rng.integers(0, 2, 40)) for i in range(12)}
    b = {p: rule.per(rng.integers(0, 2, 40), rng.integers(0, 2, 40)) for p in list(a)[2:]}
    got = score.paired(a, b, rule, ["cohen-kappa"], "right - left")
    common = list(b)
    whole = lambda rows: rule.of(np.array([rows[p] for p in common]).sum(axis=0))["cohen-kappa"]
    assert got["people"] == 10 and list(got["metrics"]) == ["cohen-kappa"]
    k = got["metrics"]["cohen-kappa"]
    assert k["value"] == round(whole(b) - whole(a), 4) and k["low"] <= k["value"] <= k["high"]
    assert score.paired(a, {}, rule, None, "right - left") is None


def test_devices_at_different_sites_split_by_placement_and_the_entry_keeps_the_ranked_site(tmp_path, docker_free):
    ds = {**a_dataset("apart"), "devices": WRISTS}
    place = run_bench(tmp_path, [{**SLEEP, "datasets": [ds]}], ["sleep-wake"], fits={"placement": ["wrist"]})
    for pid in ("a", "b"):
        wrists(place, ds, pid, right_site="finger")
    runner.run_algorithm(place, "alg", say=quiet)
    label_all(place, "apart", 0)
    [got] = score.score(place, "alg", say=quiet)
    [d] = got["datasets"]
    assert (d["placement"], list(d["splits"])) == ("wrist", ["placement"])
    split = d["splits"]["placement"]
    assert list(split) == ["wrist", "finger", "paired"] and split["finger"]["outside_fits"] is True and "outside_fits" not in split["wrist"]
    assert (split["wrist"]["device"], split["finger"]["device"], split["paired"]["of"]) == ("left-logger", "right-logger", "finger - wrist")
    assert split["paired"]["metrics"]["accuracy"]["value"] == 1.0


def test_handedness_where_recorded_splits_by_the_dominant_wrist(tmp_path, docker_free):
    ds = {**a_dataset("hands"), "devices": WRISTS}
    place = run_bench(tmp_path, [{**SLEEP, "datasets": [ds]}], ["sleep-wake"])
    for pid, left_dominant in (("a", True), ("b", False), ("c", False)):
        wrists(place, ds, pid, dominant=left_dominant, right_dominant=not left_dominant)
    runner.run_algorithm(place, "alg", say=quiet)
    label_all(place, "hands", 1)
    [got] = score.score(place, "alg", say=quiet)
    hands = got["datasets"][0]["splits"]["dominant"]
    assert list(hands) == ["yes", "no", "paired"] and "device" not in hands["yes"]
    assert (hands["yes"]["people"], hands["no"]["people"], hands["paired"]["of"], hands["paired"]["people"]) == (3, 3, "no - yes", 3)
    # a's dominant wrist is the still left (asleep, right); b's and c's the swinging right (awake, wrong)
    assert hands["yes"]["metrics"]["accuracy"]["value"] == pytest.approx(1 / 3, abs=1e-4)
    assert hands["no"]["metrics"]["accuracy"]["value"] == pytest.approx(2 / 3, abs=1e-4)


def test_a_listed_device_no_recording_holds_is_refused(tmp_path, docker_free):
    place, _ = two_wrist_place(tmp_path, devices=["left-logger", "ankle-logger"])
    with pytest.raises(Refused, match="^both: no recording holds ankle-logger, which the task's entry lists$"):
        runner.run_algorithm(place, "alg", say=quiet)


def test_a_failed_run_on_another_device_is_named_in_its_split_and_the_ranked_figure_stands(tmp_path, docker_free):
    place, ds = two_wrist_place(tmp_path, people=("a", "b"))
    runner.run_algorithm(place, "alg", say=quiet)
    rd = place.run_dir("alg", "both", SLEEP["id"]) / "right-logger"
    run = json.loads((rd / "run.json").read_text())
    (rd / "run.json").write_text(json.dumps({**run, "status": "failed", "error": "exit code 1: it stopped"}))
    label_all(place, "both", 1)
    [got] = score.score(place, "alg", say=quiet)
    side = got["datasets"][0]["splits"]["side"]
    assert side["right"] == {"device": "right-logger", "error": "exit code 1: it stopped"} and "paired" not in side
    assert got["datasets"][0]["metrics"]["accuracy"]["value"] == 1.0


TASK = {"id": "t", "metric": {"id": "accuracy"}, "also": [], "measure": "sleep-wake", "datasets": [{"id": "both", "download": "x", "devices": WRISTS}]}
ALG = {"measures": ["sleep-wake"], "repo": "https://github.com/o/r", "placement": [], "unanswered": None}
PART = {"people": 2, "total": 2, "missed": [], "metrics": {"accuracy": {"value": 0.5, "low": 0.4, "high": 0.6}}}


def a_result(**entry) -> dict:
    return {"task": "t", "algorithm": {"id": "alg", "repo": "https://github.com/o/r", "commit": "0" * 40}, "by": "selftrials",
            "status": "ok", "error": None, "ran_at": "2026-12-16T00:00:00Z", "seconds": 1, "runner": {"version": "0.1.0", "image": IMAGE},
            "datasets": [{"id": "both", "digest": "sha256:" + "a" * 64, "people": 2, "total": 2, "missed": [], "units": 4,
                          "metrics": PART["metrics"], **entry}]}


def test_the_checker_reads_a_task_entry_listing_devices():
    def problems(entry: dict) -> list[str]:
        return check._dataset(c := check.Check(), {"id": "d", "people": 1, "reference": "r", "split": {"kind": "all", "note": "n"}, **entry},
                              "datasets[0]", {"d": {"download": "x"}}) and c.errors

    assert problems({"devices": WRISTS}) == []
    assert problems({"devices": ["left-logger"], "device": "left-logger"}) == [
        "datasets[0].devices takes the place of device: an entry names one or the other",
        "datasets[0].devices should list two devices or more: one alone goes in device"]
    assert problems({"devices": ["a", "a", "B"]}) == ["datasets[0].devices[2] should be a device id from the recordings", "datasets[0].devices names a twice"]


def test_the_checker_ties_a_result_entry_to_the_ranked_device_and_reads_side_splits():
    ok = {"side": {"left": {"device": "left-logger", **PART}, "right": {"device": "right-logger", **PART},
                   "paired": {"of": "right - left", "people": 2, "metrics": {"accuracy": {"value": 0.0, "low": -0.1, "high": 0.1}}}}}
    assert check.check_result(a_result(device="left-logger", placement="wrist", splits=ok), "t", "alg", TASK, ALG) == {"status": "ok"}
    assert check.check_result(a_result(placement="wrist"), "t", "alg", TASK, ALG) == [
        "datasets[0].device is missing: the task’s entry lists devices, and left-logger is ranked"]
    bad = {"side": {"left": {"device": "left-logger", **PART}, "middle": {**PART}, "paired": {"of": "right - left", "people": 0, "metrics": {}}}}
    assert check.check_result(a_result(device="right-logger", placement="mixed", splits=bad), "t", "alg", TASK, ALG) == [
        "datasets[0].device should be left-logger, the first device the task’s entry lists",
        "datasets[0].splits.side.middle is not a side split: it should be left or right",
        "datasets[0].splits.side.middle.device is missing",
        "datasets[0].splits.side.paired.of should be two of left, middle as \"<b> - <a>\"",
        "datasets[0].splits.side.paired.people should be at least 1",
        "datasets[0].placement should be the ranked device’s placement: the entry names its device"]
    one = {**TASK, "datasets": [{"id": "both", "download": "x", "devices": []}]}
    assert check.check_result(a_result(placement="wrist", splits=ok), "t", "alg", one, ALG) == [
        "datasets[0].splits.side should be left out: a split by side or hand needs the entry to name its device",
        "datasets[0].splits.side.left.device should be left out: the entry names no device",
        "datasets[0].splits.side.right.device should be left out: the entry names no device",
        "datasets[0].placement should be mixed exactly when the entry has splits"]
    failed = {"side": {"left": {"device": "left-logger", **PART}, "right": {"device": "right-logger", "error": "it stopped", "people": 1}}}
    assert check.check_result(a_result(device="left-logger", placement="wrist", splits=failed), "t", "alg", TASK, ALG) == [
        "datasets[0].splits.side.right.people should be left out: a device whose run failed has no scores"]
