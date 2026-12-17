"""The one-file step counter: what a contributor's count_steps may return, how each mistake is refused, and a real run.
The loader (measure_io.py) calls the file; steps_plain keeps the same rules for the site's playground, held equal here."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from recordings import write_person
from selftrials_bench.files import Place, Refused
from selftrials_bench.runner import build_image, context, dockerfile, run_container, views_for
from selftrials_bench.sample import RATE, even, samples_dir
from test_walls import docker_up

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("SELFTRIALS_BENCH_DATA", ROOT / "data" / "bench"))
SAMPLES = samples_dir(ROOT, "steps-walk")


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ADAPTERS = ROOT / "py" / "bench" / "adapters"
plain = _module("steps_plain", ADAPTERS / "steps_plain.py")
older = _module("steps_adapter", ADAPTERS / "steps.py")
loader = _module("measure_io", ADAPTERS / "measure_io.py")

PEAKS = '''import numpy as np

def count_steps(t, x, y, z):
    m = np.sqrt(x * x + y * y + z * z) - 1
    up = (m[1:-1] > m[:-2]) & (m[1:-1] >= m[2:]) & (m[1:-1] > 0.2)
    return t[1:-1][up]
'''
DATASET = {"id": "tiny-walk", "title": "Two people, made up", "access": "open", "download": "https://example.org/tiny-walk",
           "digest": "sha256:" + "1" * 64, "files": [{"path": "tiny.zip", "sha256": "2" * 64, "bytes": 1}]}
TASK = {"id": "steps-walk", "title": "Steps", "gives": "steps", "measure": "steps", "at": {"kind": "spans"},
        "metric": {"id": "mape", "name": "Mean error, percent of true steps", "better": "lower"},
        "also": [{"id": "mae-steps", "name": "Mean error, steps", "better": "lower"}],
        "datasets": [{"id": "tiny-walk", "people": 2}]}


@pytest.fixture
def place(tmp_path):
    """A bench of its own: the steps task over one made-up dataset of two people, each 20 seconds of wrist motion at 100
    a second, one walking at 2 steps a second and one still."""
    root = tmp_path / "repo"
    for sub, doc in (("tasks", TASK), ("datasets", DATASET)):
        (root / "bench" / sub).mkdir(parents=True)
        (root / "bench" / sub / f"{doc['id']}.yaml").write_text(yaml.safe_dump(doc))
    t = np.arange(2000) / 100
    walk = np.column_stack([0.1 * np.sin(2 * np.pi * t), np.zeros_like(t), 1 + 0.5 * np.sin(2 * np.pi * 2 * t)])
    still = np.column_stack([np.zeros_like(t), np.zeros_like(t), np.ones_like(t)])
    p = Place(root, tmp_path / "data")
    for pid, xyz in (("P01", walk), ("P02", still)):
        write_person(p.data / "recordings", DATASET, pid, seconds=20, accel_hz=100, motion=xyz)
    return p


def views(place):
    return views_for(place, TASK, DATASET, say=lambda line: None)[0]


def counter(place, body, name="counter.py"):
    src = place.data / "src"
    src.mkdir(exist_ok=True)
    (src / name).write_text(body)
    return src / name


def run(place, name="counter.py"):
    out = place.data / "out"
    out.mkdir(exist_ok=True)
    loader.run(views(place), out, "steps", f"{name}:count_steps", "simple", place.data / "src", say=lambda line: None)
    return {p.stem: p.read_text() for p in sorted(out.glob("*.csv"))}


def test_a_whole_number_is_the_count(place):
    counter(place, "def count_steps(t, x, y, z):\n    return int(round(t[-1]))\n")
    assert run(place) == {"P01": "t,value\n0,20\n", "P02": "t,value\n0,20\n"}


def test_step_times_are_counted(place):
    counter(place, PEAKS)
    assert run(place) == {"P01": "t,value\n0,40\n", "P02": "t,value\n0,0\n"}


@pytest.mark.parametrize("answer", ["np.int64(7)", "[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]", "(1, 2, 3, 4, 5, 6, 7)", "np.arange(7) / 2"])
def test_numpy_whole_numbers_lists_and_tuples(place, answer):
    counter(place, f"import numpy as np\n\ndef count_steps(t, x, y, z):\n    return {answer}\n")
    assert run(place)["P01"] == "t,value\n0,7\n"
    assert plain.steps_of(eval(answer, {"np": np})) == 7


def test_it_gets_float64_arrays_of_one_length(place):
    counter(place, "def count_steps(t, x, y, z):\n    assert {a.dtype.name for a in (t, x, y, z)} == {'float64'}\n"
                   "    assert t.ndim == 1 and len({len(t), len(x), len(y), len(z)}) == 1 and t[0] == 0\n    return 0\n")
    assert run(place)["P01"] == "t,value\n0,0\n"


@pytest.mark.parametrize("answer, says", [
    ("12.0", "a float; return a whole number, for example int(round(steps))"),
    ("-3", "can't be below zero"),
    ("True", "a bool; return a whole number"),
    ("'12'", "returned a str"),
    ("None", "returned a NoneType"),
    ("{'steps': 12}", "returned a dict"),
    ("[[1, 2], [3, 4]]", "of shape (2, 2); return one flat list"),
    ("['left', 'right']", "holding something other than numbers"),
    ("[1.0, float('nan')]", "a missing or endless time"),
])
def test_anything_else_is_refused_saying_what_came_back(place, answer, says):
    """The same words from the loader a run uses and from steps_plain, which the playground's messages follow."""
    value = eval(answer)
    with pytest.raises(plain.Refused, match=r"^count_steps returned") as e:
        plain.steps_of(value)
    assert says in str(e.value)
    with pytest.raises(loader.Refused, match=r"^count_steps returned") as e:
        loader.count_of(value, "count_steps")
    assert says in str(e.value)
    counter(place, f"def count_steps(t, x, y, z):\n    return {answer}\n")
    with pytest.raises(loader.Refused, match=r"^count_steps returned") as e:
        run(place)
    assert says in str(e.value)
    assert not list((place.data / "out").glob("*.csv"))


def test_a_file_without_count_steps_is_refused(place):
    path = counter(place, "def countSteps(t, x, y, z):\n    return 0\n")
    with pytest.raises(loader.Refused, match=r"^counter\.py has no function count_steps$"):
        run(place)
    with pytest.raises(plain.Refused, match=r"counter\.py has no function count_steps; define count_steps\(t, x, y, z\)"):
        plain.load(str(path))


def test_an_error_inside_the_function_names_the_person(place, capsys):
    path = counter(place, "def count_steps(t, x, y, z):\n    return 1 // 0\n")
    with pytest.raises(loader.Refused, match=r"^count_steps failed on P01: ZeroDivisionError: integer division or modulo by zero$"):
        run(place)
    assert "Traceback" in capsys.readouterr().err
    with pytest.raises(plain.Refused, match=r"^count_steps failed on P01: ZeroDivisionError"):
        plain.count(plain.load(str(path)), np.arange(3.0), np.zeros((3, 3)), "P01")


def test_a_refusal_keeps_only_the_first_line_of_the_message(place):
    counter(place, "def count_steps(t, x, y, z):\n    raise ValueError('first\\nsecond\\nthird')\n")
    with pytest.raises(loader.Refused, match=r"^count_steps failed on P01: ValueError: first$"):
        run(place)


def test_a_file_that_will_not_load_or_is_missing(place):
    counter(place, "import torch\n")
    with pytest.raises(loader.Refused, match=r"counter\.py could not be loaded: ModuleNotFoundError: No module named 'torch'"):
        run(place)
    with pytest.raises(plain.Refused, match=r"counter\.py could not be loaded: ModuleNotFoundError"):
        plain.load(str(place.data / "src" / "counter.py"))
    with pytest.raises(loader.Refused, match=r"no other\.py in the image's source folder"):
        run(place, "other.py")
    with pytest.raises(plain.Refused, match=r"no other\.py in the run image"):
        plain.load(str(place.data / "src" / "other.py"))
    with pytest.raises(loader.Refused, match=r"plain relative path"):
        run(place, "../etc/passwd.py")


def test_a_plain_file_needs_no_build_lines():
    alg = {"id": "a", "repo": "https://github.com/o/r", "commit": "1" * 40, "install": "archive", "keep": ["counter.py"],
           "env": {"python": "3.12", "packages": ["numpy==2.5.5"]}}
    text = dockerfile(alg)
    assert "cp -r --parents counter.py /keep/" in text and "COPY --from=build /keep /bench/src" in text
    assert not [ln for ln in text.splitlines() if ln.startswith("RUN cd /src &&") and "cp -r" not in ln]


@pytest.mark.skipif(not docker_up(), reason="needs a running Docker")
def test_in_a_real_container_behind_the_walls(place):
    """The image an archive install makes, with the contributor's files copied to /bench/src from the build context
    instead of from GitHub, run by the loader as the algorithm file's measures name it."""
    alg = {"id": "plain", "repo": "https://github.com/selftrials/plain", "commit": "0" * 40, "install": "none",
           "entry": "py/bench/adapters/steps_plain.py", "env": {"python": "3.12", "packages": ["numpy==2.5.5"]}}
    files = {**context(Place(ROOT, place.data), alg), "src/counter.py": counter(place, PEAKS),
             "src/halves.py": counter(place, "def count_steps(t, x, y, z):\n    return 12.5\n", "halves.py")}
    image = build_image(place.data / "build", dockerfile(alg, extra=("COPY src /bench/src",)), files, alg)
    inputs = views(place)

    def ran(name, out):
        args = ["--measure", "steps", "--call", f"src/{name}.py:count_steps", "--form", "simple", "--src", "/bench"]
        return run_container(image, inputs, place.data / out, args, {})

    try:
        rec = ran("counter", "out")
        assert rec["status"] == "ok", rec
        assert {p.name: p.read_text() for p in (place.data / "out").glob("*.csv")} == {"P01.csv": "t,value\n0,40\n", "P02.csv": "t,value\n0,0\n"}
        rec = ran("halves", "out-2")
        assert rec["status"] == "failed"
        assert rec["error"] == "exit code 1: count_steps returned 12.5, a float; return a whole number, for example int(round(steps))"
    finally:
        subprocess.run(["docker", "rmi", "-f", image], capture_output=True)


def test_the_grids_agree():
    """Jittered times like OxWalk's, 9 to 12 ms apart: the loader's grid is steps_plain's, sample.even's and the older
    steps adapter's, rounded to 32-bit floats."""
    rng = np.random.default_rng(7)
    t = np.concatenate([[0.0], np.cumsum(rng.choice([0.009, 0.010, 0.011, 0.012], 5000))])
    xyz = rng.normal(0, 0.4, (len(t), 3)) + [0, 0, 1]
    grid_t, values = plain.on_grid(t, xyz)
    loader_t, loader_values = loader.steps_grid(t, xyz)
    assert np.array_equal(grid_t, loader_t) and np.array_equal(values, loader_values)
    times, expected = even(t, xyz, RATE)
    assert plain.RATE == RATE == loader.STEPS_RATE
    assert np.array_equal(grid_t, np.arange(len(times)) / RATE)
    assert values.dtype == np.float64 and np.array_equal(values, expected.astype(np.float32).astype(np.float64))
    older_times, older_values = older.even(t, xyz, RATE)
    assert np.array_equal(older_times, times) and np.array_equal(older_values, expected)


@pytest.mark.parametrize("pid", ["P28", "P30", "P34"])
def test_count_steps_gets_the_playgrounds_numbers(pid):
    """What the loader hands count_steps from a person's view equals the playground's committed sample file."""
    folder = DATA / "steps-walk" / "oxwalk-2022" / "views" / "in" / pid
    if not (folder / "view.npz").is_file() or not SAMPLES.is_dir():
        pytest.skip("needs OxWalk's views (set SELFTRIALS_BENCH_DATA, run the steps task once) and the exported samples")
    t, cols = loader.View.load(folder).stamped("accel")
    t, xyz = loader.steps_grid(t, np.column_stack([cols[c].astype(np.float64) for c in "xyz"]))
    rate = json.loads((SAMPLES / "index.json").read_text())["rate"]
    f32 = np.fromfile(SAMPLES / f"{pid}.f32", dtype="<f4").reshape(-1, 3).astype(np.float64)
    assert np.array_equal(t, np.arange(len(f32)) / rate)
    for axis in range(3):
        assert np.array_equal(xyz[:, axis], f32[:, axis])

