"""GalaxyPPG: the reference rule, the coverage rule, the conversion and a device's answers, on a made-up archive in the
published layout, and on the held archive when SELFTRIALS_BENCH_DATA holds it."""

import hashlib
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml

from bodydata import recording
from selftrials_bench import extract, score
from selftrials_bench.datasets import galaxyppg, labels as L
from selftrials_bench.datasets.galaxyppg import LEFT_OUT, POLAR_AHEAD_MS
from selftrials_bench.files import Place, Refused, sha256_file
from test_bench import committed_task, pin_of, write_task
from test_sample import held_task

ROOT = Path(__file__).resolve().parents[3]
S = 1_700_000_000_000  # the protocol's first event, unix milliseconds
SECONDS = 20  # windows start at 0, 2, ... 12


def beats_every(ms: int, first: int, last: int) -> np.ndarray:
    return np.arange(first, last, ms, dtype=np.int64)


def reference(beats_ms, start_ms) -> tuple[np.ndarray, list]:
    """The labels' beat rule on one 8-second window per start, in the milliseconds these cases are written in."""
    starts = np.asarray(start_ms, np.int64) * 1000
    return L.hr_from_beats(np.asarray(beats_ms, np.int64) * 1000, starts, starts + 8_000_000)


def test_the_reference_is_the_mean_instantaneous_rate_of_the_beats_inside_each_window():
    beats = np.array([-1000, 0, 1000, 2000, 2800, 3600, 4600, 5600, 6600, 7600, 8000, 9000])
    hr, why = reference(beats, [0])
    rates = 60000 / np.array([1000, 1000, 1000, 800, 800, 1000, 1000, 1000, 1000])
    assert why == [None] and hr[0] == pytest.approx(rates.mean())


def test_a_beat_at_the_window_start_counts_and_one_at_its_end_does_not():
    hr, why = reference(beats_every(1000, -2000, 12000), [0, 500])
    assert why == [None, None] and hr.tolist() == [60.0, 60.0]
    assert reference([0, 1000, 2000, 3000, 8000], [0])[1] == ["too few beats"]  # four inside, the first with none before it


@pytest.mark.parametrize("beats, why", [
    ([0, 1000, 2000, 3000, 4000, 5000, 7000, 8000], "an irregular interval"),   # a missed beat doubles one interval
    ([0, 1000, 2000, 2400, 3000, 4000, 5000, 6000, 7000], "an irregular interval"),  # an extra one splits one
    ([-2100, 0, 2100, 4200, 6300], "an interval out of range"),  # under 30 a minute
    ([-200, 0, 200, 400, 600], "an interval out of range"),  # 300 a minute
    ([0, 2000, 4000, 6000, 9000], "too few beats"),
    ([], "too few beats"),
])
def test_a_window_whose_beats_fail_the_rule_is_left_out(beats, why):
    hr, got = reference(beats, [0])
    assert got == [why] and np.isnan(hr[0])


def test_the_beat_to_beat_spread_allowed_is_thirty_percent_of_the_median():
    assert reference([0, 1000, 2000, 3000, 4000, 5000, 6300, 7300], [500])[1] == [None]
    assert reference([0, 1000, 2000, 3000, 4000, 5000, 6301, 7301], [500])[1] == ["an irregular interval"]


def test_a_gap_over_half_a_second_leaves_out_every_window_it_touches():
    starts = (S + 2000 * np.arange(7)) * 1000
    t = np.array([S - 40, S, S + 500, S + 1001, *range(S + 1041, S + 30000, 40)]) * 1000
    assert (~L.covered(t, starts, starts + 8_000_000)).tolist() == [True, False, False, False, False, False, False]
    t = np.arange(S + 1, S + 20000, 40) * 1000
    assert (~L.covered(t, starts[:2], starts[:2] + 8_000_000)).tolist() == [True, False]


def table(cols: list[str], rows: list[list]) -> bytes:
    return (",".join(cols) + "\n" + "".join(",".join(str(v) for v in r) + "\n" for r in rows)).encode()


def person(watch_hr_from: int | None = 500, ppg_gap: tuple[int, int] | None = (10000, 11000)) -> dict[str, bytes]:
    """One made-up person: the watch's PPG every 40 ms with a run of status -999, the strap's ECG every 8 ms on its clock
    nine hours ahead with a beat every second, and the devices' heart rates."""
    end = S + SECONDS * 1000
    t = np.arange(S - 2000, end + 2000, 40)
    bad = (t >= S + ppg_gap[0]) & (t <= S + ppg_gap[1]) if ppg_gap else np.zeros(len(t), bool)
    files = {
        "Event.csv": table(["timestamp", "session", "status"], [[S, "baseline", "ENTER"], [end, "baseline", "EXIT"]]),
        "GalaxyWatch/PPG.csv": table(["dataReceived", "timestamp", "ppg", "status"], [[x + 9, x, x - S, -999 if b else 0] for x, b in zip(t, bad)]),
        "GalaxyWatch/ACC.csv": table(["dataReceived", "timestamp", "x", "y", "z"], [[x + 9, x, 0, 0, 9.80665] for x in t]),
        "PolarH10/ECG.csv": table(["phoneTimestamp", "sensorTimestamp", "ecg"], [[x + POLAR_AHEAD_MS, 7 * x, 0] for x in range(S - 3000, end + 3000, 8)]),
        "PolarH10/HR.csv": table(["phoneTimestamp", "hr", "hrv"], [[x + POLAR_AHEAD_MS, 61, ""] for x in range(S - 3000, end + 3000, 1000)]),
        "E4/HR.csv": table(["value", "timestamp"], [[80 + k, (S - 1000 + 1000 * k) * 1000] for k in range(SECONDS + 3)]),
    }
    if watch_hr_from is not None:
        rows = [[x + 300, x, 0, -10, "[]", "[]"] for x in range(S - 1500, S + watch_hr_from, 1000)]
        rows += [[x + 300, x, 70 + k, 1, '"[800,810]"', '"[0,0]"'] for k, x in enumerate(range(S + watch_hr_from, end + 2000, 1000))]
        files["GalaxyWatch/HR.csv"] = table(["dataReceived", "timestamp", "hr", "hrStatus", "ibi", "ibiStatus"], rows)
    return files


def whole_person(**kw) -> dict[str, bytes]:
    """person() with the rest of the files the converter reads: the strap's beats and motion, the band's signals."""
    files = person(**kw)
    end = S + SECONDS * 1000
    beats = range(S - 3000, end + 3000, 1000)
    us = [x * 1000 for x in range(S - 1000, end + 1000, 250)]
    return {**files,
            "PolarH10/IBI.csv": table(["phoneTimestamp", "duration"], [[x + POLAR_AHEAD_MS, 1000] for x in beats]),
            "PolarH10/ACC.csv": table(["phoneTimestamp", "sensorTimestamp", "X", "Y", "Z"], [[x + POLAR_AHEAD_MS, 7 * x, 0, 0, 1000] for x in beats]),
            "E4/IBI.csv": table(["timestamp", "duration"], [[x * 1000, 1000000] for x in beats]),
            "E4/BVP.csv": table(["value", "timestamp"], [[0.5, t] for t in us]),
            "E4/ACC.csv": table(["x", "y", "z", "timestamp"], [[0, 0, 64, t] for t in us]),
            "E4/TEMP.csv": table(["value", "timestamp"], [[33.0, t] for t in us])}


def archive(raw: Path, people: dict[str, dict[str, bytes]], meta: bytes | None = None) -> list[dict]:
    raw.mkdir(parents=True, exist_ok=True)
    members = []
    with zipfile.ZipFile(raw / "GalaxyPPG.zip", "w", zipfile.ZIP_DEFLATED) as z:
        if meta is not None:
            z.writestr("Dataset/Meta.csv", meta)
            members.append(pin_of("Dataset/Meta.csv", meta))
        for pid, files in people.items():
            for name, data in files.items():
                z.writestr(f"Dataset/{pid}/{name}", data)
                members.append(pin_of(f"Dataset/{pid}/{name}", data))
    return members


def one_beat_a_second(ecg: np.ndarray) -> np.ndarray:
    return np.arange(0, len(ecg), 125)


META = table(["UID", "AGE", "GENDER", "TSST", "SSST", "GalaxyWatch"], [[p, 30, "F", "", "", "L"] for p in ("P01", "P02", "P03", "P07")])
HEART = {"kind": "windows", "width_s": 8, "step_s": 2}


def converted(tmp: Path, people: dict) -> tuple[dict, dict]:
    """The made-up people written as recordings with a beat a second found in the strap's ECG; returns them opened."""
    ds = {"id": "galaxyppg-2025", "members": archive(tmp / "raw", people, META)}
    galaxyppg.convert(tmp / "raw", tmp / "rec", ds, say=lambda *_: None, detect=one_beat_a_second)
    return {p.name: recording.open(p) for p in sorted((tmp / "rec").iterdir())}, ds


def test_labels_score_only_windows_the_watch_and_the_strap_both_cover_on_the_datasets_clocks(tmp_path):
    no_watch = {k: v for k, v in whole_person().items() if k.startswith(("PolarH10", "E4"))}
    recs, ds = converted(tmp_path, {"P01": no_watch, "P02": whole_person()})
    assert list(recs) == ["P02"]
    rule = galaxyppg.LABELS["heart-rate"]
    people, units, built = L.write_all(tmp_path / "lab", recs, rule, HEART)
    assert (people, units) == (["P02"], 2)
    assert (tmp_path / "lab" / "P02.csv").read_text() == "t,label\n0,60.0000\n12,60.0000\n"
    galaxyppg.about_labels(tmp_path / "lab", built, recs, ds)
    about = json.loads((tmp_path / "lab" / "reference.json").read_text())
    assert about["left_out"] == {**dict.fromkeys(LEFT_OUT, 0), "watch signal missing": 5}
    assert about["strap_agreement"] == {"windows": 2, "mae_bpm": 1.0, "within_5_bpm": 1.0}


def test_conversion_refuses_a_member_off_its_pin_and_a_watch_status_the_readme_does_not_give(tmp_path):
    members = archive(tmp_path / "raw", {"P02": whole_person()}, META)
    bad = [{**m, "sha256": "0" * 64} if m["path"].endswith("GalaxyWatch/PPG.csv") else m for m in members]
    with pytest.raises(Refused, match="GalaxyWatch/PPG.csv does not match its pinned sha256"):
        galaxyppg.convert(tmp_path / "raw", tmp_path / "rec", {"id": "galaxyppg-2025", "members": bad},
                          say=lambda *_: None, detect=one_beat_a_second)
    odd = whole_person()
    odd["GalaxyWatch/PPG.csv"] = odd["GalaxyWatch/PPG.csv"].replace(b",0\n", b",7\n", 1)
    with pytest.raises(Refused, match="status 7, which the dataset's README does not give"):
        converted(tmp_path / "b", {"P02": odd})


def test_the_detector_finds_the_beats_of_a_simulated_ecg_at_the_straps_rate():
    import neurokit2 as nk

    ecg = nk.ecg_simulate(duration=60, sampling_rate=galaxyppg.ECG_HZ, heart_rate=72, noise=0.02, random_state=3)
    peaks = galaxyppg.r_peaks(ecg)
    rate = 60 * galaxyppg.ECG_HZ / np.median(np.diff(peaks))
    assert 70 <= len(peaks) <= 74 and rate == pytest.approx(72, abs=1.5)


WATCH = {"id": "samsung-galaxy-watch-5", "title": "Samsung Galaxy Watch 5", "maker": "Samsung", "about": "A watch.",
         "outputs": [{"task": "heart-rate-activity", "dataset": "galaxyppg-2025", "source": "HR.csv.", "made_by": "The watch.", "how": "The latest."}],
         "measured": []}


def test_a_device_is_scored_on_the_people_its_answer_covers(tmp_path, monkeypatch):
    monkeypatch.setattr(galaxyppg, "r_peaks", one_beat_a_second)
    place = Place(tmp_path / "repo", tmp_path / "data")
    meta = table(["UID", "AGE", "GENDER", "TSST", "SSST", "GalaxyWatch"], [[p, 30, "F", "", "", "L"] for p in ("P02", "P03", "P07")])
    members = archive(place.raw("galaxyppg-2025"), {"P02": whole_person(), "P03": whole_person(watch_hr_from=9000),
                                                    "P07": whole_person(watch_hr_from=None)}, meta)
    ds = {"id": "galaxyppg-2025", "download": "https://example.org/", "people": 3, "members": members, "device": "samsung-galaxy-watch-5"}
    grid = {"measure": "heart-rate", "at": {"kind": "windows", "width_s": 8, "step_s": 2}}
    held_task(place, "heart-rate-activity", ds, {}, **grid)
    task = {"id": "heart-rate-activity", "gives": "heart-rate", "metric": {"id": "mae-bpm", "name": "Mean error"},
            "also": [{"id": "within-10-bpm", "name": "Within 10"}], **grid, "datasets": [ds]}
    write_task(place.bench, task)
    (place.bench / "devices").mkdir()
    (place.bench / "devices" / "samsung-galaxy-watch-5.yaml").write_text(yaml.safe_dump(WATCH))
    [rec] = extract.extract(place, "samsung-galaxy-watch-5", say=lambda *_: None)
    assert rec["people"] == ["P02"]
    log = (place.run_dir("samsung-galaxy-watch-5", "galaxyppg-2025", "heart-rate-activity") / "log.txt").read_text()
    assert log == ("P02: 7 windows, 0 without an answer of their own\n"
                   "P03: left out, the samsung-galaxy-watch-5 gives no heart-rate for the unit at t=0\n"
                   "P07: left out, the recording holds no heart-rate streams of the samsung-galaxy-watch-5's own\n")
    [result] = score.score_device(place, "samsung-galaxy-watch-5", say=lambda *_: None)
    [d] = result["datasets"]
    assert d["people"] == d["total"] == 1 and d["missed"] == [] and d["units"] == 2 and d["placement"] == "wrist"
    assert d["metrics"]["mae-bpm"]["value"] == pytest.approx(np.mean([77 - 60, 89 - 60]))


HELD = Path(os.environ.get("SELFTRIALS_BENCH_DATA", ROOT / "data" / "bench")) / "raw" / "galaxyppg-2025"


def held_dataset() -> dict:
    task = committed_task("heart-rate-activity")
    ds = next(d for d in task["datasets"] if d["id"] == "galaxyppg-2025")
    pin = ds["files"][0]
    if not (HELD / pin["path"]).is_file() or sha256_file(HELD / pin["path"]) != pin["sha256"]:
        pytest.skip("needs the held GalaxyPPG archive (set SELFTRIALS_BENCH_DATA)")
    return ds


def test_the_held_archive_holds_the_people_its_readme_says():
    ds = held_dataset()
    people = galaxyppg.Held(HELD, ds).people()
    assert len(people) == ds["people"] == 23 and "P01" not in people


def test_every_member_of_the_held_archive_is_pinned():
    ds = held_dataset()
    with zipfile.ZipFile(HELD / ds["files"][0]["path"]) as z:
        found = {i.filename: hashlib.sha256(z.read(i)).hexdigest() for i in z.infolist() if not i.is_dir()}
    assert found == {m["path"]: m["sha256"] for m in ds["members"]}
