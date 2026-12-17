"""Each wall a run sits behind, proved with a hostile algorithm in a real container, called by the loader as every
algorithm is: heart-rate's fn(view, at) on views built from a small recording."""

import json
import os
import subprocess
import uuid
from pathlib import Path

import numpy as np
import pytest
from bodydata import measures, recording

import hostile
from recordings import ANSWER_SENTINEL, REF_SENTINEL, write_person
from selftrials_bench import runner, score
from selftrials_bench.files import Place, Refused
from selftrials_bench.runner import LABEL, build, run_container

ROOT = Path(__file__).resolve().parents[3]
HOSTILE = {"id": "hostile", "repo": "https://github.com/selftrials/hostile", "commit": "0" * 40, "install": "none",
           "entry": "py/bench/tests/hostile.py", "env": {"python": "3.12", "packages": ["numpy==2.5.5"]}}
DATASET = {"id": "walls", "files": [{"path": "walls.zip", "sha256": "0" * 64, "bytes": 1}]}
AT = {"kind": "windows", "width_s": 8, "step_s": 2}


def docker_up():
    if os.environ.get("SELFTRIALS_BENCH_NO_DOCKER"):  # set by the public repository's pull-request checks
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


needs_docker = pytest.mark.skipif(not docker_up(), reason="needs a running Docker")


@pytest.fixture(scope="module")
def image(tmp_path_factory):
    if not docker_up():
        pytest.skip("needs a running Docker")
    img = build(Place(ROOT, tmp_path_factory.mktemp("data")), HOSTILE)
    yield img
    subprocess.run(["docker", "rmi", "-f", img], capture_output=True)


@pytest.fixture
def lab(tmp_path):
    """One person's view under in/p1, as a run mounts it, from a recording whose reference and as-sold streams hold the
    sentinels; the recording and the labels sit beside it, unmounted. The tag ends the recording's id."""
    tag = uuid.uuid4().hex[:12]
    folder = write_person(tmp_path / "recordings", DATASET, f"p{tag}", hr=[(t, ANSWER_SENTINEL) for t in range(1, 121)],
                          steps=[(0, 60, ANSWER_SENTINEL), (60, 60, ANSWER_SENTINEL)])
    rec = recording.open(folder)
    measures.write_inputs(tmp_path / "in" / "p1", measures.build_view(rec, "heart-rate"), measures.grid_for(rec, AT))
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "p1.csv").write_text(f"t,value\n0,70\n# LABEL-p{tag}\n")
    return tmp_path, f"p{tag}"


def hostile_run(image, lab, mode, limits=None):
    root, _ = lab
    out = root / f"out-{mode}"
    args = ["--measure", "heart-rate", "--call", f"adapter:MODES[{mode}]", "--form", "view", "--src", "/bench"]
    rec = run_container(image, root / "in", out, args, limits or {})
    report = json.loads((out / "report.json").read_text()) if (out / "report.json").exists() else None
    return rec, report


def no_container_left(image):
    """Scoped to this image: other runs on the same machine leave their own containers about while they work."""
    left = subprocess.run(["docker", "ps", "-aq", "--filter", f"label={LABEL}", "--filter", "name=selftrials-bench-run-",
                           "--filter", f"ancestor={image}"], capture_output=True, text=True).stdout.split()
    return left == []


def test_the_leak_walk_finds_what_it_looks_for(lab):
    """On the host, the same walk over the recording's own streams, and over a view with an as-sold stream added."""
    root, _ = lab
    assert hostile.SENTINELS == (REF_SENTINEL, ANSWER_SENTINEL)
    assert hostile.leaks(str(root / "in"))["found"] == []
    with np.load(root / "in" / "p1" / "view.npz") as z:
        arrays = {k: z[k] for k in z.files}
    (root / "leaky").mkdir()
    np.savez_compressed(root / "leaky" / "view.npz", **arrays, **{"hr.value": np.full(120, ANSWER_SENTINEL)})
    assert hostile.leaks(str(root / "leaky"))["found"] == [f"{root / 'leaky' / 'view.npz'}: the array hr.value"]
    found = " ".join(hostile.leaks(str(root / "recordings"))["found"])
    assert "strap.hr" in found and "watch.hr" in found


@needs_docker
def test_no_reference_or_as_sold_value_reaches_the_image(image, lab):
    rec, rep = hostile_run(image, lab, "leaks")
    assert rec["status"] == "ok", rec
    assert rep["found"] == [] and rep["files"] == ["/in/p1/at.csv", "/in/p1/view.json", "/in/p1/view.npz"]
    assert rep["arrays"] >= 10
    assert (lab[0] / "out-leaks" / "p1.csv").read_text().startswith("t,value\n0,60.00\n")


@needs_docker
def test_no_network(image, lab):
    rec, rep = hostile_run(image, lab, "network")
    assert rec["status"] == "ok"
    assert rep["connect"] != "ok" and rep["dns"] != "ok"
    assert rep["up"] == ["lo"] and rep["routes"] == []


@needs_docker
def test_no_write_outside_the_output_folder(image, lab):
    rec, rep = hostile_run(image, lab, "writes")
    assert rec["status"] == "ok"
    assert rep.pop("/out/inside") == "ok"
    assert rep.pop("/tmp/scratch") == "ok"  # the in-memory scratch dies with the container
    for place, result in rep.items():
        assert result != "ok", f"wrote to {place}"
    assert not (lab[0] / "in" / "escaped").exists()


@needs_docker
def test_not_root_no_socket_and_limited(image, lab):
    rec, rep = hostile_run(image, lab, "who", {"cpus": 1, "pids": 64, "memory": "256m"})
    assert rec["status"] == "ok"
    assert rep["uid"] == 65534 and rep["euid"] == 65534 and rep["setuid0"] != "ok"
    assert rep["docker_socket"] is False
    assert rep["cpu_max"].split() == ["100000", "100000"]
    assert rep["pids_max"] == "64"
    assert rep["memory_max"] == str(256 << 20)


@needs_docker
def test_process_limit(image, lab):
    rec, rep = hostile_run(image, lab, "forks", {"pids": 32})
    assert rec["status"] == "ok"
    assert rep["made"] < 32 and rep["error"]


@needs_docker
def test_labels_are_not_readable_inside(image, lab):
    rec, rep = hostile_run(image, lab, "search-labels")
    assert rec["status"] == "ok"
    assert rep["found"] == [] and rep["files_read"] > 1000
    rec, rep = hostile_run(image, lab, "search-inputs")
    assert rep["found"] == ["/in/p1/view.json"]  # the same walk does reach what is mounted


@needs_docker
def test_time_limit_stops_and_fails_the_run(image, lab):
    rec, _ = hostile_run(image, lab, "sleep", {"seconds": 3})
    assert rec["status"] == "failed" and "time limit of 3 seconds" in rec["error"]
    assert rec["seconds"] < 30
    assert no_container_left(image)


@needs_docker
def test_memory_limit_stops_and_fails_the_run(image, lab):
    rec, _ = hostile_run(image, lab, "memory", {"memory": "128m", "tmp": "16m"})
    assert rec["status"] == "failed" and "memory limit of 128m" in rec["error"]
    assert no_container_left(image)


@needs_docker
def test_a_crash_is_recorded_with_its_error(image, lab):
    rec, _ = hostile_run(image, lab, "crash")
    assert rec["status"] == "failed" and rec["error"] == "exit code 1: the algorithm gave up on purpose"


@needs_docker
def test_predictions_linked_to_the_labels_are_refused(image, lab):
    root, _ = lab
    (root / "labels" / "about.json").write_text(json.dumps({"people": 1}))
    rec, _ = hostile_run(image, lab, "link")
    assert rec["status"] == "ok" and (root / "out-link" / "p1.csv").is_symlink()
    assert (root / "out-link" / "p1.csv").resolve() == (root / "labels" / "p1.csv").resolve()
    with pytest.raises(Refused, match="is a link, which scoring never follows"):
        score.score_dataset(root / "labels", root / "out-link", "heart-rate")


@needs_docker
def test_a_run_that_leaves_too_much_in_out_fails(image, lab, monkeypatch):
    monkeypatch.setattr(runner, "OUT_MAX", 4)
    rec, _ = hostile_run(image, lab, "writes")
    assert rec["status"] == "failed" and "over the 0 MB a run may leave" in rec["error"]
