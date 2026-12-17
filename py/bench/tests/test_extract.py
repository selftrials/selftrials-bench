"""extract: a closed device's own answers read off its as-sold streams in made-up recordings, then scored and sampled like a run."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import yaml
from bodydata import measures, recording

from recordings import T0_MS, _stream, write_person
from selftrials_bench import cli, compare, extract, runner, sample, score
from selftrials_bench.files import Place, Refused, dataset_digest
from test_bench import dalia_archive, dalia_person, write_task
from test_sample import HEART, dalia_band, held_task

ROOT = Path(__file__).resolve().parents[3]
DS, BAND = "band-2020", "empatica-e4"
TASKS = {
    "heart-rate": {"id": "heart-rate-activity", **HEART},
    "steps": {"id": "steps-walk", "measure": "steps", "gives": "steps", "at": {"kind": "windows", "width_s": 30, "step_s": 30}},
    "sleep-wake": {"id": "sleep-wake-night", "measure": "sleep-wake", "gives": "sleep-wake", "at": {"kind": "epochs"}},
    "sleep-stages": {"id": "sleep-stages-night", "measure": "sleep-stages", "at": {"kind": "epochs"}},
}
WRITTEN = ("file", "rows", "sha256", "first", "last")
quiet = {"say": lambda *_: None}


def device_file(place: Place, outputs: list[tuple[str, str]]) -> None:
    (place.bench / "devices").mkdir(parents=True, exist_ok=True)
    (place.bench / "devices" / f"{BAND}.yaml").write_text(yaml.safe_dump({
        "id": BAND, "title": "Empatica E4", "maker": "Empatica", "about": "A band.", "measured": [],
        "outputs": [{"task": t, "dataset": d, "source": "Its own stream.", "made_by": "The band.", "how": "By the rule."} for t, d in outputs]}))


def device_place(tmp: Path, measure: str, people: dict[str, dict], datasets: tuple[str, ...] = (DS,)) -> Place:
    """Held datasets of made-up recordings, one task scoring `measure` on them and the device file naming each; every
    person's keywords go to write_person."""
    place = Place(tmp / "repo", tmp / "data")
    held = []
    for d in datasets:
        raw = place.raw(d)
        raw.mkdir(parents=True)
        (raw / "band.zip").write_bytes(d.encode())
        files = [{"path": "band.zip", "sha256": hashlib.sha256(d.encode()).hexdigest(), "bytes": len(d)}]
        held.append({"id": d, "download": "https://example.org/", "people": len(people), "files": files, "digest": dataset_digest(files)})
    write_task(place.bench, {**TASKS[measure], "datasets": held})
    device_file(place, [(TASKS[measure]["id"], d) for d in datasets])
    for ds in held:
        for pid, kw in people.items():
            write_person(place.data / "recordings", ds, pid, **{"device": BAND, **kw})
    return place


def answers(place: Place, measure: str, pid: str, dataset: str = DS) -> str:
    return (place.run_dir(BAND, dataset, TASKS[measure]["id"]) / "out" / f"{pid}.csv").read_text()


def rewrite(place: Place, pid: str, change, dataset: str = DS) -> None:
    """A person's recording written anew after `change(description, tables)`, as a converter run again would."""
    folder = place.recordings(dataset) / pid
    rec = recording.open(folder)
    tables = {s["id"]: rec.table(s["id"]) for s in rec.streams()}
    description = json.loads(json.dumps(rec.description))
    description["streams"] = [{k: v for k, v in s.items() if k not in WRITTEN} for s in description["streams"]]
    change(description, tables)
    shutil.rmtree(folder)
    recording.write(folder, description, tables, writer={"name": "bench-tests", "version": "0"})


def hr_each_second(seconds: int = 20, first: int = 1) -> list:
    return [(k, 50.0 + k) for k in range(first, seconds + 1)]


def test_heart_rate_is_the_latest_value_stamped_at_or_before_each_window_end(tmp_path):
    place = device_place(tmp_path, "heart-rate", {"S1": {"seconds": 20, "hr": hr_each_second()}})
    [rec] = extract.extract(place, BAND, **quiet)
    assert rec["people"] == ["S1"] and rec["task"] == "heart-rate-activity"
    assert answers(place, "heart-rate", "S1") == "t,value\n" + "".join(f"{t},{58.0 + t}\n" for t in range(0, 13, 2))


def test_a_value_stamped_at_a_window_end_is_taken_and_one_a_microsecond_later_is_not():
    grid = measures.windows(12, 8, 2)
    t = np.array([8_000_000, 8_000_001], np.int64)
    assert extract.latest(t, {"value": np.array([70.0, 80.0])}, grid, {}) == [70.0, 80.0, 80.0]
    assert extract.latest(t[1:], {"value": np.array([80.0])}, grid, {}) == [None, 80.0, 80.0]


def test_steps_are_the_counts_whose_grain_lies_wholly_inside_each_span(tmp_path):
    place = device_place(tmp_path, "steps", {"P1": {"steps": [(10 * k, 10, k + 1) for k in range(12)]},
                                             "P2": {"steps": [(20 * k, 20, 5 + k) for k in range(6)]}})
    extract.extract(place, BAND, **quiet)
    assert answers(place, "steps", "P1") == "t,value\n0,6.0\n30,15.0\n60,24.0\n90,33.0\n"
    assert answers(place, "steps", "P2") == "t,value\n0,5.0\n30,7.0\n60,8.0\n90,10.0\n"


@pytest.mark.parametrize("measure, want", [("sleep-wake", [0, 1, 1, 1]), ("sleep-stages", ["wake", "light", "deep", "rem"])])
def test_sleep_is_the_stage_at_each_epochs_middle_collapsed(tmp_path, measure, want):
    stages = [(0, 40, "wake"), (40, 45, "n1"), (45, 70, "n2"), (70, 100, "n3"), (100, 120, "rem")]
    place = device_place(tmp_path, measure, {"N1": {"stages": stages, "kind": "night"}})
    extract.extract(place, BAND, **quiet)
    assert answers(place, measure, "N1") == "t,value\n" + "".join(f"{30 * i},{v}\n" for i, v in enumerate(want))


def test_a_person_the_device_gives_no_answer_for_is_left_out_never_filled(tmp_path):
    def second_hr(description, tables):
        description["streams"].append(_stream(f"{BAND}.hr-again", "heart-rate", unit="bpm", grain_s=1, stamp="end"))
        tables[f"{BAND}.hr-again"] = tables[f"{BAND}.hr"]

    place = device_place(tmp_path, "heart-rate", {"S1": {"seconds": 20, "hr": hr_each_second()}, "S2": {"seconds": 20},
                                                   "S3": {"seconds": 20, "hr": hr_each_second(first=9)},
                                                   "S4": {"seconds": 20, "device": "another-band", "hr": hr_each_second()},
                                                   "S5": {"seconds": 20, "hr": hr_each_second()}})
    rewrite(place, "S5", second_hr)
    [rec] = extract.extract(place, BAND, **quiet)
    assert rec["people"] == ["S1"] and rec["placements"] == {"S1": "wrist"}
    rd = place.run_dir(BAND, DS, "heart-rate-activity")
    assert sorted(f.name for f in (rd / "out").iterdir()) == ["S1.csv"]
    assert (rd / "log.txt").read_text() == (
        "S1: 7 windows, 0 without an answer of their own\n"
        f"S2: left out, the recording holds no heart-rate streams of the {BAND}'s own\n"
        f"S3: left out, the {BAND} gives no heart-rate for the unit at t=0\n"
        f"S4: left out, the recording holds nothing from the {BAND}\n"
        f"S5: left out, the recording holds 2 heart-rate streams of the {BAND}'s own\n")


def test_a_device_that_answers_for_no_one_is_refused(tmp_path):
    place = device_place(tmp_path, "heart-rate", {"S1": {"seconds": 20}})
    with pytest.raises(Refused, match=f"{DS}: {BAND} answers for no one"):
        extract.extract(place, BAND, **quiet)
    assert not place.run_dir(BAND, DS, "heart-rate-activity").exists()


@pytest.mark.parametrize("measure, kw, says", [
    ("heart-rate", {"hr": [(k, -5.0 if k == 8 else 60.0) for k in range(1, 21)]}, f"S1: the {BAND}'s heart-rate holds a value that is not heart-rate"),
    ("heart-rate", {"hr": [(k, float("nan") if k == 8 else 60.0) for k in range(1, 21)]}, "below zero or not a number"),
    ("steps", {"steps": [(10 * k, 10, -10 if k == 4 else 3) for k in range(12)]}, f"S1: the {BAND}'s steps holds a value that is not steps"),
])
def test_a_value_that_is_not_the_measure_is_refused(tmp_path, measure, kw, says):
    place = device_place(tmp_path, measure, {"S1": {"seconds": 20 if measure == "heart-rate" else 120, **kw}})
    with pytest.raises(Refused, match=says):
        extract.extract(place, BAND, **quiet)


@pytest.mark.parametrize("change, says", [
    (lambda d: d["source"]["originals"][0].update(sha256="0" * 64), f"band.zip is not a file {DS} pins; convert it again"),
    (lambda d: d["source"].update(dataset="other-2020"), f"the recording says it came from 'other-2020', not {DS}"),
])
def test_a_recording_off_the_datasets_pins_is_refused(tmp_path, change, says):
    place = device_place(tmp_path, "heart-rate", {"S1": {"seconds": 20, "hr": hr_each_second()}})
    rewrite(place, "S1", lambda d, _: change(d))
    with pytest.raises(Refused, match=says):
        extract.extract(place, BAND, **quiet)


def labelled(place: Place, truth: dict[str, list[float]]) -> None:
    labels = place.labels("heart-rate-activity", DS)
    labels.mkdir(parents=True)
    (labels / "about.json").write_text(json.dumps({"people": len(truth)}))
    for pid, values in truth.items():
        (labels / f"{pid}.csv").write_text("t,label\n" + "".join(f"{2 * i},{v}\n" for i, v in enumerate(values)))


def test_extract_then_score_writes_a_device_result_with_where_it_was_worn(tmp_path):
    place = device_place(tmp_path, "heart-rate", {p: {"seconds": 20, "hr": hr_each_second()} for p in ("S1", "S2")})
    labelled(place, {"S1": [58.0 + t for t in range(0, 13, 2)], "S2": [60.0 + t for t in range(0, 13, 2)]})
    with pytest.raises(Refused, match=f"answers have not been read out of {DS}; run extract {BAND} first"):
        score.score_device(place, BAND, **quiet)
    [rec] = extract.extract(place, BAND, **quiet)
    rd = place.run_dir(BAND, DS, "heart-rate-activity")
    assert rec == json.loads((rd / "run.json").read_text())
    digest = yaml.safe_load((place.bench / "datasets" / f"{DS}.yaml").read_text())["digest"]
    assert {k: rec[k] for k in ("task", "device", "dataset", "digest", "status", "error", "people", "placements")} == {
        "task": "heart-rate-activity", "device": BAND, "dataset": DS, "digest": digest, "status": "ok", "error": None,
        "people": ["S1", "S2"], "placements": {"S1": "wrist", "S2": "wrist"}}
    assert "image" not in rec and rec["seconds"] >= 0 and rec["ran_at"].endswith("Z") and rec["runner"] == runner.RUNNER_VERSION
    [result] = score.score_device(place, BAND, **quiet)
    assert list(result) == ["task", "device", "by", "status", "error", "ran_at", "seconds", "runner", "interval", "datasets"]
    assert result["device"] == {"id": BAND} and result["by"] == "selftrials" and result["runner"] == {"version": runner.RUNNER_VERSION}
    [d] = result["datasets"]
    assert (d["missed"], d["people"], d["total"], d["units"], d["placement"], "splits" in d) == ([], 2, 2, 14, "wrist", False)
    assert d["metrics"]["mae-bpm"]["value"] == 1.0
    assert json.loads(place.result("heart-rate-activity", BAND).read_text()) == result


def test_a_device_worn_at_two_sites_is_scored_whole_and_split_by_site(tmp_path):
    place = device_place(tmp_path, "heart-rate", {"S1": {"seconds": 20, "hr": hr_each_second()},
                                                   "S2": {"seconds": 20, "hr": hr_each_second(), "site": "upper-arm"}})
    labelled(place, {"S1": [58.0 + t for t in range(0, 13, 2)], "S2": [60.0 + t for t in range(0, 13, 2)]})
    [rec] = extract.extract(place, BAND, **quiet)
    assert rec["placements"] == {"S1": "wrist", "S2": "upper-arm"}
    [d] = score.score_device(place, BAND, **quiet)[0]["datasets"]
    assert d["placement"] == "mixed" and d["people"] == 2
    sites = d["splits"]["placement"]
    assert sorted(sites) == ["upper-arm", "wrist"] and sites["wrist"]["people"] == sites["upper-arm"]["people"] == 1
    assert (sites["wrist"]["metrics"]["mae-bpm"]["value"], sites["upper-arm"]["metrics"]["mae-bpm"]["value"]) == (0.0, 2.0)


def test_the_score_command_scores_a_device_by_its_id(tmp_path):
    place = device_place(tmp_path, "heart-rate", {"S1": {"seconds": 20, "hr": hr_each_second()}})
    labelled(place, {"S1": [58.0 + t for t in range(0, 13, 2)]})
    extract.extract(place, BAND, **quiet)
    assert cli.main(["--root", str(place.root), "--data", str(place.data), "score", BAND]) == 0
    assert json.loads(place.result("heart-rate-activity", BAND).read_text())["device"] == {"id": BAND}
    assert cli.main(["--root", str(place.root), "--data", str(place.data), "score", BAND, "--only", DS]) == 2


def test_a_refused_extract_leaves_the_earlier_one_whole(tmp_path):
    place = device_place(tmp_path, "heart-rate", {p: {"seconds": 20, "hr": hr_each_second()} for p in ("S1", "S2")})
    extract.extract(place, BAND, **quiet)
    rd = place.run_dir(BAND, DS, "heart-rate-activity")
    before = {f.relative_to(rd): f.read_bytes() for f in sorted(rd.rglob("*")) if f.is_file()}
    assert {str(f) for f in before} == {"out/S1.csv", "out/S2.csv", "log.txt", "run.json"}

    def negative(_, tables):
        hr = tables[f"{BAND}.hr"]
        tables[f"{BAND}.hr"] = hr.set_column(1, "value", pa.array([-1.0] * hr.num_rows))
    rewrite(place, "S2", negative)
    with pytest.raises(Refused, match="S2: .* holds a value that is not heart-rate"):
        extract.extract(place, BAND, **quiet)
    assert {f.relative_to(rd): f.read_bytes() for f in sorted(rd.rglob("*")) if f.is_file()} == before


def test_a_refusal_in_a_later_output_writes_no_output(tmp_path):
    place = device_place(tmp_path, "heart-rate", {"S1": {"seconds": 20, "hr": hr_each_second()}}, datasets=(DS, "band-2021"))
    rewrite(place, "S1", lambda d, _: d["source"].update(dataset=DS), dataset="band-2021")
    with pytest.raises(Refused, match=f"the recording says it came from '{DS}', not band-2021"):
        extract.extract(place, BAND, **quiet)
    assert not place.run_dir(BAND, DS, "heart-rate-activity").exists()


def dalia_with_band(tmp: Path) -> Place:
    """A made-up PPG-DaLiA person whose band's recording also holds its own heart rate, each second 50 + the second."""
    place = Place(tmp / "repo", tmp / "data")
    person = dalia_person("S1", 20)
    ds = {"id": "ppg-dalia-2019", "download": "https://example.org/", "people": 1, "at": "given",
          "members": dalia_archive(place.raw("ppg-dalia-2019"), {"S1": person})}
    held_task(place, "heart-rate-activity", ds, {}, **HEART)
    hr = pa.table({"t": recording.stamps([T0_MS + 1000 * k for k in range(1, 21)]), "value": [50.0 + k for k in range(1, 21)]})
    dalia_band(place, ds, person, device=BAND, extra=((_stream(f"{BAND}.hr", "heart-rate", unit="bpm", grain_s=1, stamp="end"), hr),))
    device_file(place, [("heart-rate-activity", "ppg-dalia-2019")])
    return place


def test_sample_draws_the_devices_line_beside_the_truth(tmp_path):
    place = dalia_with_band(tmp_path)
    extract.extract(place, BAND, **quiet)
    score.score_device(place, BAND, **quiet)
    out = sample.sample(place, "heart-rate-activity", out=tmp_path / "s", people=["S1"], **quiet)
    hr = json.loads((out / "S1.hr.json").read_text())
    assert hr["truth"] == [60.0 + i for i in range(7)] and hr["runs"] == {BAND: [58.0 + t for t in range(0, 13, 2)]}


def test_sample_counts_no_filled_window_for_a_device(tmp_path):
    place = dalia_with_band(tmp_path)
    extract.extract(place, BAND, **quiet)
    score.score_device(place, BAND, **quiet)
    out = sample.sample(place, "heart-rate-activity", out=tmp_path / "s", people=["S1"], **quiet)
    assert json.loads((out / "S1.hr.json").read_text())["filled"] == {BAND: 0}


def test_run_and_lock_refuse_a_device_and_compare_reads_algorithms_only(tmp_path):
    place = device_place(tmp_path, "heart-rate", {"S1": {"seconds": 20, "hr": hr_each_second()}})
    for step in (runner.run_algorithm, runner.lock):
        with pytest.raises(Refused, match=f"{BAND} is a closed device, not an algorithm: nothing of it is built or run here"):
            step(place, BAND)
    assert {r["algorithm"] for r in compare.rows(ROOT / "bench")} == {p.stem for p in (ROOT / "bench" / "algorithms").glob("*.yaml")}
