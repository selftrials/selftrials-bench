"""Neudorfer 2024: made-up SPSS files read, paired by the fixed rules, prepared, extracted and scored for one device."""

import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest
import yaml

from selftrials_bench import extract, runner, sample, score
from selftrials_bench.datasets import neudorfer as nd, prepare
from selftrials_bench.files import Place, Refused, dataset_digest, sha256_file
from test_bench import committed_task, write_task

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("SELFTRIALS_BENCH_DATA", ROOT / "data" / "bench"))
T0 = 13873980216.000002  # 2022-06-07 11:23:36 on the SPSS clock, as the real files write it
UNIX0 = 1654601016


def sav(columns: dict[str, list], widths: dict[str, int]) -> bytes:
    """An SPSS system file, bytecode-compressed as SPSS writes it: numbers, or text of the width given."""
    names = list(columns)
    cases = len(columns[names[0]])
    slots = {n: (widths[n] + 7) // 8 if n in widths else 1 for n in names}
    head = (b"$FL2" + b"@(#) made up".ljust(60) + struct.pack("<iiiiid", 2, sum(slots.values()), 1, 0, cases, 100.0)
            + b"01 Jan 2400:00:00" + b"".ljust(64) + b"\0" * 3)
    recs = b""
    for i, n in enumerate(names):
        short = f"V{i}".ljust(8).encode()
        recs += struct.pack("<iiiiii", 2, widths.get(n, 0), 0, 0, 0, 0) + short
        recs += b"".join(struct.pack("<iiiiii", 2, -1, 0, 0, 0, 0) + b" " * 8 for _ in range(slots[n] - 1))
    long = "\t".join(f"V{i}={n}" for i, n in enumerate(names)).encode()
    recs += struct.pack("<iiii", 7, 13, 1, len(long)) + long + struct.pack("<ii", 999, 0)
    codes, raw, blocks = [], [], []

    def put(code: int, data: bytes = b"") -> None:
        codes.append(code)
        raw.append(data)
        if len(codes) == 8:
            blocks.append(bytes(codes) + b"".join(raw))
            codes.clear(), raw.clear()

    for row in range(cases):
        for n in names:
            v = columns[n][row]
            if n in widths:
                text = v.encode().ljust(8 * slots[n])
                for k in range(slots[n]):
                    part = text[8 * k:8 * k + 8]
                    put(254) if part == b" " * 8 else put(253, part)
            elif v is None:
                put(255)
            elif float(v).is_integer() and -99 <= v <= 151:
                put(int(v) + 100)
            else:
                put(253, struct.pack("<d", v))
    body = b"".join(blocks) + (bytes(codes + [0] * (8 - len(codes))) + b"".join(raw) if codes else b"")
    return head + recs + body


def device_file(rows: list[tuple]) -> bytes:
    """Rows of (file name, seconds after T0 or None, ECG, device), as the authors' files hold them."""
    cols = {"Source.Name": [r[0] for r in rows], "local_time": [None if r[1] is None else T0 + r[1] for r in rows],
            "second": [r[1] for r in rows], "ecg": [r[2] for r in rows], "device": [r[3] for r in rows],
            "activities": ["no_activity"] * len(rows)}
    return sav(cols, {"Source.Name": 18, "activities": 31})


def test_read_sav_unpacks_numbers_missing_values_and_text():
    got = nd.read_sav(sav({"name": ["P01_x.xlsx", "P02_yy.xlsx", ""], "n": [5, 1e10 + 0.5, None]}, {"name": 18}))
    assert got["name"].tolist() == ["P01_x.xlsx", "P02_yy.xlsx", ""]
    assert got["n"][:2].tolist() == [5.0, 1e10 + 0.5] and np.isnan(got["n"][2])
    assert list(nd.read_sav(sav({"a": [1], "b": [2]}, {}), keep=("b",))) == ["b"]


def with_record(record: bytes = b"", header: dict[int, int] | None = None) -> bytes:
    """A one-number file with `record` set before its last dictionary record, and header fields at byte offsets changed."""
    buf = sav({"a": [0.5]}, {})
    end = buf.index(struct.pack("<ii", 999, 0))
    buf = bytearray(buf[:end] + record + buf[end:])
    for at, v in (header or {}).items():
        buf[at:at + 4] = struct.pack("<i", v)
    return bytes(buf)


@pytest.mark.parametrize("buf, says", [
    (b"$FL3" + b"\0" * 300, "is not an SPSS system file of the kind this reader takes"),
    (sav({"a": [1]}, {})[:-8], "more than the rest of the file could hold"),
    (sav({"a": [0.5]}, {})[:-8], "ends inside a value"),
    (sav({"a": [1]}, {})[:200], "ends inside a record"),
    (with_record(header={72: 0}), "the header is not one this reader takes .layout 2, compression 0."),
    (with_record(header={80: 10 ** 9}), "its header gives 1000000000 cases of 1 slots, more than the rest of the file could hold"),
    (with_record(struct.pack("<ii", 6, -1)), "a record gives a negative length or count"),
    (with_record(struct.pack("<iiii", 7, 3, 4, -2)), "a record gives a negative length or count"),
    (with_record(struct.pack("<ii", 3, -1)), "a record gives a negative length or count"),
    (with_record(struct.pack("<iiiiii", 2, 0, 1, 0, 0, 0) + b"V9      " + struct.pack("<i", -5)), "a record gives a negative length or count"),
    (with_record(struct.pack("<iiii", 7, 3, 4, 10 ** 6)), "ends inside a record"),
    (with_record(struct.pack("<ii", 6, 10 ** 6)), "ends inside a record"),
    (with_record(struct.pack("<iiiiii", 2, 300, 0, 0, 0, 0) + b"V9      "), "a width, label or missing-value count no SPSS file has"),
    (with_record(struct.pack("<iiiiii", 2, 0, 0, 7, 0, 0) + b"V9      "), "a width, label or missing-value count no SPSS file has"),
])
def test_read_sav_refuses_what_it_does_not_take(buf, says):
    with pytest.raises(Refused, match=says):
        nd.read_sav(buf)


def test_every_timed_row_is_kept_with_its_missing_values_and_an_untimed_one_is_counted():
    rows = [("P01_sosche_S1.xlsx", 0, 60, 62), ("P01_sosche_S1.xlsx", 1, 61, None), ("P01_sosche_S1.xlsx", 2, 62, 0),
            ("P01_sosche_S1.xlsx", 3, None, 70), ("P01_sosche_S2.xlsx", 86400, 70, 71), ("P02_sosche_S1.xlsx", None, None, None)]
    people = nd.rows_of(nd.read_sav(device_file(rows)), "made up")
    seconds = {k - UNIX0: v for k, v in people["P01"]["seconds"].items()}
    assert sorted(seconds) == [0, 1, 2, 3, 86400] and people["P01"]["untimed"] == 0
    assert seconds[0] == (60.0, 62.0) and seconds[2] == (62.0, 0.0) and np.isnan(seconds[1][1]) and np.isnan(seconds[3][0])
    assert people["P02"] == {"seconds": {}, "untimed": 1}


@pytest.mark.parametrize("rows, says", [
    ([("P01_g.xlsx", 0, 60, 62), ("P01_g.xlsx", 0, 60, 63)], "P01 has the second 1654601016 twice"),
    ([("P01_g.xlsx", 0, None, None), ("P01_g.xlsx", 0, None, 63)], "P01 has the second 1654601016 twice"),
    ([("P01_g.xlsx", 0.5, 60, 62)], "not a whole second"),
    ([("P01_g.xlsx", 0.5, None, None)], "not a whole second"),
    ([("P01_g.xlsx", None, None, 62)], "P01 has a heart rate on a row with no time"),
    ([("P01_g.xlsx", 0, 60, -1)], "a device heart rate of -1"),
    ([("P01_g.xlsx", 0, 0, 60)], "an ECG heart rate of 0"),
    ([("someone.xlsx", 0, 60, 62)], "not a person's file"),
])
def test_reading_refuses_rows_the_rules_do_not_cover(rows, says):
    with pytest.raises(Refused, match=says):
        nd.rows_of(nd.read_sav(device_file(rows)), "made up")


DEVICE = {"id": "scosche-rhythm24", "title": "Scosche Rhythm24", "maker": "Scosche", "about": "An arm band.",
          "outputs": [{"task": "heart-rate-activity", "dataset": "neudorfer-2024", "source": "S.", "made_by": "M.", "how": "H."}],
          "measured": []}


def neudorfer_tree(tmp: Path, silent: str | None = None, zero: int = 3) -> tuple[Place, dict]:
    """Two people in every device's file, the task holding only this dataset, converted and prepared. P02 gives the
    `silent` device's file nothing but zeros; every device reads 0 at second `zero`."""
    place = Place(tmp / "repo", tmp / "data")
    raw = place.raw("neudorfer-2024")
    raw.mkdir(parents=True)
    for n, (device, f) in enumerate(nd.FILES.items()):
        rows = [(f"P0{p}_d.xlsx", s, 60 + s + p, 0 if s == zero or (p == 2 and device == silent) else 62 + s * (n + 1)) for p in (1, 2) for s in range(6)]
        (raw / f).write_bytes(device_file(rows))
    files = [{"path": f.name, "sha256": sha256_file(f), "bytes": f.stat().st_size} for f in sorted(raw.iterdir())]
    ds = {"id": "neudorfer-2024", "download": "https://example.org/", "at": "given", "people": 2, "files": files,
          "digest": dataset_digest(files)}
    task = {"id": "heart-rate-activity", "gives": "heart-rate", "measure": "heart-rate", "metric": {"id": "mae-bpm", "name": "Mean error"},
            "also": [{"id": "within-10-bpm", "name": "Within 10"}], "datasets": [ds]}
    write_task(place.bench, task)
    (place.bench / "devices").mkdir(parents=True, exist_ok=True)
    (place.bench / "devices" / "scosche-rhythm24.yaml").write_text(yaml.safe_dump(DEVICE))
    prepare.prepare(place, "heart-rate-activity", say=lambda *_: None)
    return place, ds


@pytest.mark.parametrize("zero", [3, 0])
def test_prepare_extract_and_score_use_each_devices_own_seconds(tmp_path, zero):
    place, ds = neudorfer_tree(tmp_path, zero=zero)
    labels = place.labels("heart-rate-activity", "neudorfer-2024")
    assert not place.inputs("heart-rate-activity", "neudorfer-2024").exists()
    assert sorted(p.name for p in labels.iterdir()) == ["about.json", *sorted(nd.FILES)]
    about = json.loads((labels / "scosche-rhythm24" / "about.json").read_text())
    assert about["people"] == 2 and about["units"] == 10 and about["unscored"] == {"no_ecg": 0, "no_device": 0, "zero": 2}
    first_s = 1 if zero == 0 else 0
    assert (labels / "scosche-rhythm24" / "P01.csv").read_text().splitlines()[:2] == ["t,label", f"{UNIX0 + first_s},{61.0 + first_s}"]
    extract.extract(place, "scosche-rhythm24", say=lambda *_: None)
    rd = place.run_dir("scosche-rhythm24", "neudorfer-2024", "heart-rate-activity")
    assert (rd / "out" / "P01.csv").read_text().splitlines()[:3] == [
        "t,value", f"{UNIX0 + first_s},{62.0 + 4 * first_s}", f"{UNIX0 + first_s + 1},{66.0 + 4 * first_s}"]
    assert (rd / "log.txt").read_text().splitlines()[0] == f"P01: {6 - first_s} windows, 0 without an answer of their own"
    first = score.score_device(place, "scosche-rhythm24", say=lambda *_: None)[0]["datasets"]
    assert score.score_device(place, "scosche-rhythm24", say=lambda *_: None)[0]["datasets"] == first
    [d] = first
    errors = [abs(62 + s * 4 - (60 + s + p)) for p in (1, 2) for s in range(6) if s != zero]
    assert d["people"] == d["total"] == 2 and d["units"] == 10 and d["missed"] == [] and d["placement"] == "upper-arm"
    assert d["metrics"]["mae-bpm"]["value"] == round(sum(errors) / 10, 4)


def test_a_device_with_no_second_scored_for_someone_is_scored_on_the_rest(tmp_path):
    place, ds = neudorfer_tree(tmp_path, silent="scosche-rhythm24")
    assert sorted(p.name for p in (place.labels("heart-rate-activity", "neudorfer-2024") / "scosche-rhythm24").glob("*.csv")) == ["P01.csv"]
    [rec] = extract.extract(place, "scosche-rhythm24", say=lambda *_: None)
    log = (place.run_dir("scosche-rhythm24", "neudorfer-2024", "heart-rate-activity") / "log.txt").read_text().splitlines()
    assert rec["people"] == ["P01"] and log[1] == "P02: left out, the scosche-rhythm24 marks every one of its own heart-rate rows bad"
    [d] = score.score_device(place, "scosche-rhythm24", say=lambda *_: None)[0]["datasets"]
    assert (d["people"], d["total"], d["units"], d["missed"]) == (1, 1, 5, [])


def test_an_algorithm_finds_nothing_to_read_in_a_dataset_of_devices_answers_only(tmp_path):
    place, ds = neudorfer_tree(tmp_path)
    (place.bench / "algorithms").mkdir()
    alg = {"id": "some-ppg", "measures": {"heart-rate": {"call": "adapter:hr", "form": "simple"}}, "commit": "a" * 40}
    (place.bench / "algorithms" / "some-ppg.yaml").write_text(yaml.safe_dump(alg))
    with pytest.raises(Refused, match="no held dataset of a task its measures name holds what they read"):
        runner.run_algorithm(place, "some-ppg", say=lambda *_: None)
    run = json.loads((place.run_dir("some-ppg", "neudorfer-2024", "heart-rate-activity") / "run.json").read_text())
    assert (run["status"], run["error"]) == ("skipped", "its recordings hold nothing heart-rate reads")
    with pytest.raises(Refused, match="samples are written for one held dataset"):
        sample.sample(place, "heart-rate-activity", out=tmp_path / "s", people=["P01"], say=lambda *_: None)


@pytest.mark.skipif(not (DATA / "raw" / "neudorfer-2024" / "Scosche.sav").is_file(),
                    reason="needs the Neudorfer files (set SELFTRIALS_BENCH_DATA)")
def test_the_real_files_hold_every_person_for_every_device():
    task = committed_task("heart-rate-activity")
    ds = next(d for d in task["datasets"] if d["id"] == "neudorfer-2024")
    for f in ds["files"]:
        assert sha256_file(DATA / "raw" / "neudorfer-2024" / f["path"]) == f["sha256"]
    for name in nd.FILES.values():
        people = nd.rows_of(nd.read_sav((DATA / "raw" / "neudorfer-2024" / name).read_bytes(), name, nd.COLUMNS), name)
        assert len(people) == ds["people"] == 32
