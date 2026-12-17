"""LifeSnaps and the usefulness pilot: the check-ins read from the hourly file, Fitbit's daily score read per day with
no filling in, the pilot's per-person AUROC and its verdict rule, and the held data against the committed figures."""

import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from selftrials_bench import extract, usefulness
from selftrials_bench.check import check_dataset
from selftrials_bench.composites import verdict_of
from selftrials_bench.datasets import lifesnaps
from selftrials_bench.files import Place, Refused

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("SELFTRIALS_BENCH_DATA", ROOT / "data" / "bench"))
HEAD = ",id,date,hour," + ",".join(lifesnaps.MOODS) + "\n"


def held(tmp: Path, hourly: str) -> tuple[Path, dict]:
    daily = ",id,date,stress_score,resting_hr,gender\n0,p1,2021-06-01,80.0,60.0,FEMALE\n1,p1,2021-06-02,0.0,,FEMALE\n"
    files = []
    for name, text in ((lifesnaps.DAILY, daily), (lifesnaps.HOURLY, HEAD + hourly)):
        (tmp / name).write_text(text)
        files.append({"path": name, "sha256": hashlib.sha256(text.encode()).hexdigest(), "bytes": len(text)})
    return tmp, {"id": lifesnaps.DATASET, "files": files}


def test_each_check_in_is_one_word_and_a_day_s_rating_is_its_share_of_tense_answers(tmp_path):
    one = lambda m: ",".join("1.0" if x == m else "0.0" for x in lifesnaps.MOODS)  # noqa: E731
    rows = f"0,p1,2021-06-01,10.0,{one('TENSE/ANXIOUS')}\n1,p1,2021-06-01,15.0,{one('HAPPY')}\n2,p1,2021-06-01,16.0,{',' * 6}\n"
    raw, ds = held(tmp_path, rows)
    h = lifesnaps.Held(raw, ds)
    assert h.people() == ["p1"] and h.answers["p1"] == [("2021-06-01", 10, "TENSE/ANXIOUS"), ("2021-06-01", 15, "HAPPY")]
    _, tables = lifesnaps.person(h, "p1", ds)
    assert tables["checkins.tense"]["value"].to_pylist() == [0.5]
    assert tables["fitbit-sense.daily"]["type"].to_pylist() == ["stress.fitbit", "hr.resting"]  # the 0 score is no score
    bad = rows.replace("2021-06-01,15.0,0.0,1.0", "2021-06-01,15.0,1.0,1.0")
    with pytest.raises(Refused, match="not one word"):
        lifesnaps.Held(*held(tmp_path, bad))


def test_a_day_without_a_score_is_unanswered_never_filled_in():
    class Grid:
        t, end = np.array([0.0, 86400.0, 172800.0]), np.array([86400.0, 172800.0, 259200.0])
    t = np.array([0, 2 * 86400 * 10 ** 6])
    cols = {"type": np.array(["stress.fitbit", "stress.fitbit"]), "value": np.array([80.0, 70.0])}
    got = extract.daily_record(t, cols, Grid, {}, record="stress.fitbit")
    assert got[0] == 80.0 and np.isnan(got[1]) and got[2] == 70.0
    assert extract.RULES["stress"][2](80.0) == 20.0


def test_a_person_s_auroc_needs_a_tense_and_a_calm_morning_and_the_verdict_follows_the_interval():
    assert usefulness.per_person([(1.0, 5.0, 1), (2.0, 4.0, 1)]) is None
    s, b = usefulness.per_person([(3.0, 2.0, 1), (1.0, 2.0, 0), (2.0, 1.0, 0)])
    assert s == 1.0 and b == 0.75  # a tie counts half
    assert [verdict_of(d) for d in ({"low": 0.01, "high": 1}, {"low": -1, "high": -0.01}, {"low": -0.1, "high": 0.2})] == \
        ["better", "worse", "no clear difference"]


def test_a_file_read_out_of_an_archive_names_its_member_and_the_archive_s_address():
    ds = {"id": "x", "title": "x", "url": "https://x.org/a", "licence": {"name": "CC BY 4.0", "url": "https://x.org/l"},
          "access": "open", "cite": "x", "version": "1", "download": "https://x.org/f/",
          "files": [{"path": "a.csv", "member": "dir/a.csv", "sha256": "0" * 64, "bytes": 1}]}
    ds["digest"] = "sha256:" + hashlib.sha256(("0" * 64 + "  a.csv\n").encode()).hexdigest()
    assert any("member" in r for r in check_dataset(ds, "x"))
    ds["files"][0]["url"] = "https://x.org/f/a.zip"
    assert not any("member" in r for r in check_dataset(ds, "x"))


@pytest.mark.skipif(not (DATA / "recordings" / lifesnaps.DATASET).is_dir(), reason="lifesnaps-2022 recordings not held")
def test_the_held_recordings_give_the_committed_pilot(tmp_path):
    shutil.copytree(ROOT / "bench", tmp_path / "bench")
    out = usefulness.usefulness(Place(tmp_path, DATA), "stress-daily", say=lambda *_: None)
    committed = json.loads((ROOT / "bench" / "composites" / "usefulness" / "fitbit-stress-management.json").read_text())
    assert out["comparisons"] == committed["comparisons"]
    assert committed["registered_in"] and committed["registered"] == "2026-12-16"
