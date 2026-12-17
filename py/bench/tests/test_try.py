"""`selftrials-bench try`: a contributor's own file, or algorithm file, on a task's prepared data, scored as a run is and
written as an unverified result outside bench/results; each refusal it gives; and every starter in bench/examples."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from recordings import write_person
from selftrials_bench.check import check_result
from selftrials_bench.cli import main
from selftrials_bench.files import Place, Refused
from selftrials_bench.runner import build_image, context, dockerfile, run_container, views_for
from selftrials_bench.trying import BY, how_called, try_algorithm_file, try_file
from test_plain import DATASET, PEAKS, counter, place  # noqa: F401 - place is a fixture
from test_walls import docker_up

ROOT = Path(__file__).resolve().parents[3]
EXAMPLES = ROOT / "bench" / "examples"
HR_TASK = {"id": "heart-rate-activity", "title": "Heart rate", "gives": "heart-rate", "measure": "heart-rate",
           "at": {"kind": "windows", "width_s": 8, "step_s": 4},
           "metric": {"id": "mae-bpm", "name": "Mean error, beats per minute", "better": "lower"},
           "also": [{"id": "within-10-bpm", "name": "Within 10", "better": "higher"}], "datasets": [{"id": "tiny-walk", "people": 2}]}


def labelled(place, task, rows):
    """The labels prepare would write: about.json and each person's t,value rows."""
    labels = place.labels(task, "tiny-walk")
    labels.mkdir(parents=True, exist_ok=True)
    (labels / "about.json").write_text(json.dumps({"people": len(rows)}))
    for pid, text in rows.items():
        (labels / f"{pid}.csv").write_text("t,value\n" + text)


@pytest.fixture
def steps(place):
    labelled(place, "steps-walk", {"P01": "0,40\n", "P02": "0,10\n"})
    return place


def test_your_file_is_scored_as_a_run_and_written_unverified_beside_it(steps, tmp_path):
    said = []
    [r] = try_file(steps, str(counter(steps, PEAKS)), say=said.append)
    [d] = r["datasets"]
    assert d["people"] == 2 and d["metrics"]["mae-steps"]["value"] == 5.0  # 0 off for P01, 10 off for P02
    assert (r["by"], r["verified"], r["status"], r["runner"]["image"]) == (BY, False, "ok", None)
    assert r["algorithm"]["file"] == "counter.py" and r["algorithm"]["sha256"].startswith("sha256:")
    written = steps.data / "src" / "results" / "steps-walk" / "counter.json"
    assert json.loads(written.read_text()) == r
    assert any(line.startswith("counter on tiny-walk: ") and "2 people" in line for line in said)
    assert not (steps.bench / "results").exists()
    assert "by should be selftrials: only runs selftrials made are shown" in " ".join(check_result(r, "steps-walk", "counter", None, None))


def test_a_bad_answer_fails_the_run_with_one_line(steps):
    [r] = try_file(steps, str(counter(steps, "def count_steps(t, x, y, z):\n    return 1.5\n")), say=lambda line: None)
    assert r["status"] == "failed" and r["datasets"] == []
    assert r["error"] == "count_steps returned 1.5, a float; return a whole number, for example int(round(steps))"
    assert main(["--root", str(steps.root), "--data", str(steps.data), "try", str(steps.data / "src" / "counter.py")]) == 1


def test_answers_off_the_grid_are_refused(steps):
    [r] = try_file(steps, str(counter(steps, "def steps(view, at):\n    return [3, 4]\n", "two.py")), form="view", say=lambda line: None)
    assert (r["status"], r["error"]) == ("failed", "steps should give 1 answers, one per span, each steps")
    off = counter(steps, "def sleep_wake(t, x, y, z, epochs):\n    return [1]\n", "off.py")
    with pytest.raises(Refused, match="no task scores sleep-wake yet"):
        try_file(steps, str(off), say=lambda line: None)


@pytest.mark.parametrize("args, says", [
    ({"measure": "breathing"}, "no task scores breathing yet; the tasks score steps"),
    ({"measure": "pulse"}, "no measure 'pulse'; the measures are heart-rate, "),
    ({"measure": "steps", "task": "sleep-wake-night"}, "no task 'sleep-wake-night'; steps is scored on steps-walk"),
    ({"measure": "steps", "function": "steps_of"}, r"counter.py has no function steps_of: steps in its simple form is called as count_steps\(t, x, y, z\)"),
    ({"measure": "steps", "form": "view"}, r"has no function steps: steps in its view form is called as steps\(view, at\), or count_steps"),
    ({"measure": "steps", "out": "BENCH"}, "try never writes in bench/results"),
])
def test_each_refusal_says_what_was_wanted(steps, args, says):
    if args.get("out") == "BENCH":
        args = {**args, "out": str(steps.bench / "results" / "mine")}
    with pytest.raises(Refused, match=says):
        try_file(steps, str(counter(steps, PEAKS)), say=lambda line: None, **args)


def test_a_task_of_another_measure_and_a_file_with_no_function(steps):
    (steps.bench / "tasks" / "heart-rate-activity.yaml").write_text(yaml.safe_dump(HR_TASK))
    with pytest.raises(Refused, match="heart-rate-activity scores heart-rate, not steps; steps is scored on steps-walk"):
        try_file(steps, str(counter(steps, PEAKS)), task="heart-rate-activity", say=lambda line: None)
    with pytest.raises(Refused, match="defines none of heart_rate .heart-rate., rmssd .hrv., .*say which measure with --measure"):
        try_file(steps, str(counter(steps, "X = 1\n", "empty.py")), say=lambda line: None)


def test_nothing_prepared_names_the_commands(place):
    with pytest.raises(Refused, match="no dataset of steps-walk is prepared here: run `selftrials-bench fetch steps-walk`, then `prepare steps-walk`"):
        try_file(place, str(counter(place, PEAKS)), say=lambda line: None)


@pytest.fixture
def pulse(tmp_path):
    """A pulse of 1.2 a second for 40 seconds at 25 a second, on two people, with the chest's 72 as the true rate."""
    root = tmp_path / "repo"
    for sub, doc in (("tasks", HR_TASK), ("datasets", DATASET)):
        (root / "bench" / sub).mkdir(parents=True)
        (root / "bench" / sub / f"{doc['id']}.yaml").write_text(yaml.safe_dump(doc))
    p = Place(root, tmp_path / "data")
    for pid in ("P01", "P02"):
        write_person(p.data / "recordings", DATASET, pid, seconds=40, ppg_hz=25, accel_hz=25)
    labelled(p, "heart-rate-activity", {pid: "".join(f"{t},72\n" for t in range(0, 33, 4)) for pid in ("P01", "P02")})
    return p


def test_heart_rate_runs_the_starter_through_the_same_loader(pulse, tmp_path):
    [r] = try_file(pulse, str(EXAMPLES / "heart-rate.py"), out=str(tmp_path / "mine"), say=lambda line: None)
    [d] = r["datasets"]
    assert r["status"] == "ok" and d["units"] == 18 and d["metrics"]["mae-bpm"]["value"] < 1.0
    assert (tmp_path / "mine" / "heart-rate-activity" / "heart-rate.json").is_file()


@pytest.mark.skipif(not docker_up(), reason="needs a running Docker")
def test_a_starter_runs_behind_the_walls_with_the_loader_as_its_entry(pulse):
    """The guide's algorithm file for a measure other than steps: entry is the loader, and the call names src/<file>."""
    alg = {"id": "mine", "repo": "https://github.com/selftrials/mine", "commit": "0" * 40, "install": "none",
           "entry": "py/bench/adapters/measure_io.py", "env": {"python": "3.12", "packages": ["numpy==2.5.5"]}}
    files = {**context(Place(ROOT, pulse.data), alg), "src/heart-rate.py": EXAMPLES / "heart-rate.py"}
    image = build_image(pulse.data / "build", dockerfile(alg, extra=("COPY src /bench/src",)), files, alg)
    inputs = views_for(pulse, HR_TASK, DATASET, say=lambda line: None)[0]
    args = ["--measure", "heart-rate", "--call", "src/heart-rate.py:heart_rate", "--form", "simple", "--src", "/bench"]
    try:
        rec = run_container(image, inputs, pulse.data / "out", args, {})
        assert rec["status"] == "ok", rec
        rows = (pulse.data / "out" / "P01.csv").read_text().splitlines()
        assert rows[0] == "t,value" and len(rows) == 10 and all(abs(float(r.split(",")[1]) - 72) < 2 for r in rows[1:])
    finally:
        subprocess.run(["docker", "rmi", "-f", image], capture_output=True)


@pytest.mark.parametrize("name, measure, form, function, classes", [
    ("heart-rate", "heart-rate", "simple", "heart_rate", None),
    ("hrv", "hrv", "simple", "rmssd", None),
    ("resting-hr", "resting-hr", "view", "resting_hr", None),
    ("sleep-wake", "sleep-wake", "simple", "sleep_wake", None),
    ("sleep-stages", "sleep-stages", "simple", "sleep_stages", 3),
    ("steps", "steps", "simple", "count_steps", None),
    ("af-signal", "af", "view", "af", None),
    ("af-rr", "af", "view", "af", None),
    ("active-minutes", "active-minutes", "view", "active_minutes", None),
    ("activity", "activity", "view", "activity", None),
    ("apnea", "apnea", "view", "apnea", None),
    ("breathing", "breathing", "view", "breathing", None),
    ("cadence", "cadence", "view", "cadence", None),
    ("energy", "energy", "view", "energy", None),
    ("stress", "stress", "view", "stress", None),
    ("training-load", "training-load", "view", "training_load", None),
])
def test_every_starter_is_read_as_its_measure(name, measure, form, function, classes):
    path = EXAMPLES / f"{name}.py"
    assert how_called(path, None, None, None) == (measure, form, function, classes)
    text = path.read_text()
    assert len(text.splitlines()) <= 60 and f"try bench/examples/{name}.py" in text
    assert {ln.split()[1] for ln in text.splitlines() if ln.startswith(("import ", "from "))} <= {"numpy"}


def test_the_steps_starter_is_the_guides_counter():
    guide = (ROOT / "bench" / "CONTRIBUTING.md").read_text()
    counter_text = guide.split("```python\n", 1)[1].split("```", 1)[0]
    assert (EXAMPLES / "steps.py").read_text().endswith(counter_text)


def test_an_algorithm_file_is_checked_before_anything_is_built(steps, tmp_path, capsys):
    bad = tmp_path / "mine.yaml"
    bad.write_text(yaml.safe_dump({"id": "mine", "measures": {"steps": {"call": "src/c.py:count_steps", "form": "simple"}}}))
    with pytest.raises(Refused, match="mine.yaml does not check out: .*commit"):
        try_algorithm_file(steps, str(bad), say=lambda line: None)
    good = yaml.safe_load((ROOT / "bench" / "algorithms" / "kraepelin.yaml").read_text())
    (tmp_path / "kraepelin.yaml").write_text(yaml.safe_dump(good, sort_keys=False))
    with pytest.raises(Refused, match="kraepelin.yaml answers steps, sleep-wake, cadence, not hrv"):
        try_algorithm_file(steps, str(tmp_path / "kraepelin.yaml"), measure="hrv", say=lambda line: None)
    cli = ["--root", str(steps.root), "--data", str(steps.data), "try", str(tmp_path / "kraepelin.yaml")]
    assert main([*cli, "--form", "view"]) == 2
    assert "--form, --function and --classes are for a .py file" in capsys.readouterr().err
    assert main([*cli, "--task", "nope"]) == 2
    assert "no task 'nope'; kraepelin.yaml answers steps, sleep-wake" in capsys.readouterr().err
