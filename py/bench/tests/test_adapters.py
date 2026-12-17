"""The loader every image runs, and the count adapter's conversions checked inside the pinned pyActigraphy image on
made-up counts (no dataset, no build)."""

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from selftrials_bench.files import Place
from selftrials_bench.runner import MEASURE_IO, context, dockerfile, image_tag
from test_walls import docker_up

ROOT = Path(__file__).resolve().parents[3]
ADAPTER = ROOT / "py" / "bench" / "adapters" / "actigraphy.py"

CHECKS = r'''
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/adapter")
import actigraphy as A

rng = np.random.default_rng(7)
c = np.where(rng.random(240) < 0.7, 0.0, rng.choice([10.0, 49.0, 60.0, 99.0, 150.0, 400.0, 2500.0, 31000.0], 240))
out = {}

# ActiLife Cole-Kripke: A = min(axis1 / 100, 300), 1-minute weights, zero padding, SI < 1 asleep, no rescoring
a = np.concatenate([np.zeros(4), np.minimum(c / 100, 300), np.zeros(2)])
si = 0.001 * (106 * a[0:-6] + 54 * a[1:-5] + 58 * a[2:-4] + 76 * a[3:-3] + 230 * a[4:-2] + 74 * a[5:-1] + 67 * a[6:])
got = A.calls("cole-kripke-actigraph", 0.0, c)
out["ck_actigraph_len"] = [len(got), len(c)]
out["ck_actigraph_equal"] = bool((got.to_numpy() == (si < 1).astype(int)).all())

# ActiLife Sadeh input (counts capped at 300, threshold -4) through pyActigraphy's own formula
# (pyActigraphy counts NAT as 50 < x < 100 and takes the log of the next minute, as the 1994 paper's notation does)
x = np.minimum(c, 300)
p = np.concatenate([np.zeros(5), x, np.zeros(5)])
avg = np.array([p[i:i + 11].mean() for i in range(len(x))])
nat = np.array([((p[i:i + 11] > 50) & (p[i:i + 11] < 100)).sum() for i in range(len(x))])
sd = np.array([np.std(p[i:i + 6], ddof=1) for i in range(len(x))])
lg = np.log(1 + p[6:len(x) + 6])
ps = 7.601 - 0.065 * avg - 1.08 * nat - 0.056 * sd - 0.703 * lg
got = A.calls("sadeh-actigraph", 0.0, c)
out["sadeh_actigraph_equal"] = bool((got.to_numpy() == (ps > -4).astype(int)).all())
out["sadeh_capped_differs_from_uncapped"] = bool((A.calls("sadeh", 0.0, c).to_numpy() != got.to_numpy()).any())

# one-minute calls cover both 30-second stretches of their minute
minute = pd.Series([1, 0, 1], index=pd.date_range(A.ORIGIN, periods=3, freq="60s"))
out["expand"] = A.expand(minute, np.array([0, 30, 60, 90, 120, 150])).tolist()
out["ck_default_freq"] = str(A.calls("cole-kripke", 0.0, np.zeros(40)).index.freq)

# axes: movement on the x axis alone gives y-axis counts of zero and vector-magnitude counts above zero
t = np.arange(0, 600, 0.02)
xyz = np.column_stack([0.5 * np.sin(2 * np.pi * 1.5 * t), np.zeros_like(t), np.ones_like(t)])
out["y_counts"] = float(A.counts(t, xyz, 60, "y")[1].sum())
out["vm_counts"] = float(A.counts(t, xyz, 60, "vm")[1].sum())
print(json.dumps(out))
'''


def pyactigraphy_image():
    """The image `run` builds for this exact file and adapter; other images can carry the same commit label."""
    alg = yaml.safe_load((ROOT / "bench" / "algorithms" / "cole-kripke-pyactigraphy.yaml").read_text())
    tag = image_tag(dockerfile(alg), context(Place(ROOT, ROOT / "data" / "bench"), alg))
    have = subprocess.run(["docker", "image", "inspect", "-f", "{{.Id}}", tag], capture_output=True, text=True)
    return have.stdout.strip() if have.returncode == 0 else None


def test_the_loader_is_bodydatas_measures_byte_for_byte():
    assert (ROOT / MEASURE_IO).read_bytes() == (ROOT / "py" / "client" / "bodydata" / "measures.py").read_bytes()


def test_every_image_copies_in_the_loader_beside_its_adapter():
    alg = yaml.safe_load((ROOT / "bench" / "algorithms" / "cole-kripke-pyactigraphy.yaml").read_text())
    files = context(Place(ROOT, ROOT / "data" / "bench"), alg)
    assert files == {"adapter.py": ADAPTER, "measure_io.py": ROOT / MEASURE_IO}
    assert "COPY measure_io.py /bench/measure_io.py" in dockerfile(alg)


@pytest.fixture(scope="module")
def checks():
    if not docker_up():
        pytest.skip("needs a running Docker")
    image = pyactigraphy_image()
    if not image:
        pytest.skip("needs the pyActigraphy image; `selftrials-bench run cole-kripke-pyactigraphy` builds it")
    out = subprocess.run(["docker", "run", "--rm", "--network", "none", "--read-only", "--user", "65534:65534",
                          "--label", "selftrials-bench=1", "--tmpfs", "/tmp", "-e", "NUMBA_CACHE_DIR=/tmp", "-e", "MPLCONFIGDIR=/tmp",
                          "--mount", f"type=bind,src={ADAPTER},dst=/adapter/actigraphy.py,readonly",
                          "--entrypoint", "python", image, "-W", "ignore", "-c", CHECKS], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_actigraph_cole_kripke_is_actilifes_formula(checks):
    assert checks["ck_actigraph_len"][0] == checks["ck_actigraph_len"][1]
    assert checks["ck_actigraph_equal"]


def test_actigraph_sadeh_caps_counts_and_uses_minus_four(checks):
    assert checks["sadeh_actigraph_equal"]
    assert checks["sadeh_capped_differs_from_uncapped"]


def test_minute_calls_cover_both_stretches(checks):
    assert checks["expand"] == [1, 1, 0, 0, 1, 1]
    assert checks["ck_default_freq"] == "<60 * Seconds>"


def test_axis_choice(checks):
    assert checks["y_counts"] == 0.0 and checks["vm_counts"] > 0
