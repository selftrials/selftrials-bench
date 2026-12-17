"""Larcher 2026: a made-up archive of session files read in place, the clock rules applied, the copy and the repeated
file dropped, then prepared, extracted and scored for both watches."""

import io
import json
import os
import zipfile
from pathlib import Path

import pytest
import yaml

from selftrials_bench import extract, score
from selftrials_bench.datasets import larcher as lr, prepare
from selftrials_bench.files import Place, Refused, dataset_digest, sha256_file
from test_bench import committed_task, pinned, write_task

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("SELFTRIALS_BENCH_DATA", ROOT / "data" / "bench"))
USER = {"sex": "female", "age": 41, "moderate_heart_rate": 113}


def at(day: str, s: int) -> str:
    h, rest = divmod(s, 3600)
    return f"{day}T{10 + h:02d}:{rest // 60:02d}:{rest % 60:02d}"


def session(day: str, watch: str, strap: list[float], theirs: list[tuple[int, float]] | None = None, shift: int = 0) -> dict:
    """A session at 10:00 on `day`: the strap once a second, and the watch's (second, value) rows on its own clock,
    `shift` seconds ahead of the strap's."""
    rec = {"heart_rate_times": [] if theirs is None else [at(day, s + shift) for s, _ in theirs],
           "heart_rate_values": [] if theirs is None else [v for _, v in theirs]}
    return {"associated_device_name": watch, "activity_type": "RUNNING", "active": True,
            "heart_rate_times": [at(day, s) for s in range(len(strap))], "heart_rate_values": strap,
            "associated_device_records": rec}


def archive(people: dict[str, dict[str, dict]], users: dict[str, dict] | None = None) -> tuple[bytes, list[dict]]:
    files = {}
    for pid, sessions in people.items():
        files[f"{lr.ROOT}{pid}/user.json"] = json.dumps((users or {}).get(pid, USER)).encode()
        for name, s in sessions.items():
            files[f"{lr.ROOT}{pid}/reports/sessions/records/{name}.json"] = json.dumps(s).encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue(), pinned(files)


def larcher_tree(tmp: Path, people: dict) -> tuple[Place, dict]:
    place = Place(tmp / "repo", tmp / "data")
    raw = place.raw("larcher-2026")
    raw.mkdir(parents=True)
    data, members = archive(people)
    (raw / lr.ARCHIVE).write_bytes(data)
    files = [{"path": lr.ARCHIVE, "sha256": sha256_file(raw / lr.ARCHIVE), "bytes": len(data)}]
    ds = {"id": "larcher-2026", "download": "https://example.org/", "at": "given", "people": len(set(people) - set(lr.COPIES)),
          "files": files, "members": members, "digest": dataset_digest(files)}
    task = {"id": "heart-rate-activity", "gives": "heart-rate", "measure": "heart-rate", "metric": {"id": "mae-bpm", "name": "Mean error"},
            "also": [{"id": "within-10-bpm", "name": "Within 10"}], "datasets": [ds]}
    write_task(place.bench, task)
    (place.bench / "devices").mkdir(parents=True, exist_ok=True)
    for dev, model, maker, _ in lr.WATCHES.values():
        (place.bench / "devices" / f"{dev}.yaml").write_text(yaml.safe_dump({"id": dev, "title": model, "maker": maker, "about": "A watch.",
            "outputs": [{"task": "heart-rate-activity", "dataset": "larcher-2026", "source": "S.", "made_by": "M.", "how": "H."}], "measured": []}))
    prepare.prepare(place, "heart-rate-activity", say=lambda *_: None)
    return place, ds


FITBIT = session("2025-10-01", "FitbitFile", [0, 80, 82, 84, 86, 88], [(-30, 60), (1, 81), (3, 80), (4, 90), (9, 70)])
GARMIN_AFTER = session("2025-11-02", "GarminFile", [100, 101, 102, 103], [(1, 99), (3, 100)], shift=3600)


def test_watch_rows_pair_with_the_strap_at_the_same_second_after_the_clock_rule(tmp_path):
    people = {"aaaa": {"s1": FITBIT, "s2": GARMIN_AFTER, "s2-again": GARMIN_AFTER,
                       "s3": session("2025-11-03", "NoneType", [70, 71])}, "bbbb": {"s1": FITBIT}}
    place, _ = larcher_tree(tmp_path, people)
    labels = place.labels("heart-rate-activity", "larcher-2026")
    fit = (labels / "fitbit-charge-6" / "aaaa.csv").read_text().splitlines()
    assert [float(r.split(",")[1]) for r in fit[1:]] == [80.0, 84.0, 86.0]
    assert json.loads((labels / "garmin-venu-3" / "about.json").read_text())["units"] == 2
    extract.extract(place, "garmin-venu-3", say=lambda *_: None)
    [d] = score.score_device(place, "garmin-venu-3", say=lambda *_: None)[0]["datasets"]
    assert (d["people"], d["units"], d["placement"]) == (1, 2, "wrist") and d["metrics"]["mae-bpm"]["value"] == 2.5
    extract.extract(place, "fitbit-charge-6", say=lambda *_: None)
    [d] = score.score_device(place, "fitbit-charge-6", say=lambda *_: None)[0]["datasets"]
    assert (d["people"], d["units"]) == (2, 6) and d["metrics"]["mae-bpm"]["value"] == 3.0


def test_the_copy_is_left_out_and_a_strap_hour_off_is_not_scored(tmp_path):
    copy, kept = next(iter(lr.COPIES.items()))
    off = next(iter(lr.CLOCK_OFF))
    people = {kept: {"s1": FITBIT}, copy: {"s1": FITBIT}, off: {"s1": session("2025-10-05", "FitbitFile", [80, 81, 82], [(1, 81)]),
                                                                "s2": session("2025-10-20", "FitbitFile", [80, 81, 82], [(2, 82)])}}
    place, _ = larcher_tree(tmp_path, people)
    assert sorted(p.name for p in place.recordings("larcher-2026").iterdir()) == sorted([kept, off])
    about = json.loads((place.labels("heart-rate-activity", "larcher-2026") / "fitbit-charge-6" / "about.json").read_text())
    assert about["people"] == 2 and about["unscored"]["strap_clock_off"] == 1


def test_a_copy_that_differs_is_refused(tmp_path):
    copy, kept = next(iter(lr.COPIES.items()))
    data, members = archive({kept: {"s1": FITBIT}, copy: {"s1": FITBIT}}, users={kept: {**USER, "age": 42}})
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / lr.ARCHIVE).write_bytes(data)
    with pytest.raises(Refused, match="user.json files differ"):
        lr.Held(raw, {"members": members}).people()


@pytest.mark.parametrize("change, says", [
    ({"associated_device_name": "AppleFile"}, "which the README does not give"),
    ({"heart_rate_values": [80]}, "differ in length"),
    ({"heart_rate_times": ["2025-10-01T10:00:00+02:00"] * 6}, "carries a zone"),
    ({"heart_rate_values": [80, -1, 80, 80, 80, 80]}, "negative or not finite"),
])
def test_session_rows_refuse_what_the_readme_does_not_give(change, says):
    with pytest.raises(Refused, match=says):
        lr.session_rows("made up", {**FITBIT, **change})


def test_a_second_given_two_values_is_refused():
    import numpy as np

    with pytest.raises(Refused, match="two different heart rates"):
        lr.merged([(np.array([5, 6]), np.array([80.0, 81.0])), (np.array([6]), np.array([82.0]))], "made up")


@pytest.mark.skipif(not (DATA / "raw" / "larcher-2026" / lr.ARCHIVE).is_file(), reason="needs the Larcher archive (set SELFTRIALS_BENCH_DATA)")
def test_the_real_archive_holds_twenty_one_people_after_the_copy():
    task = committed_task("heart-rate-activity")
    ds = next(d for d in task["datasets"] if d["id"] == "larcher-2026")
    held = lr.Held(DATA / "raw" / "larcher-2026", ds)
    assert len(held.everyone()) == 22 and len(held.people()) == ds["people"] == 21
