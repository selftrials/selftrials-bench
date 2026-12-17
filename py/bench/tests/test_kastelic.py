"""Kastelic 2021: three watches' own step totals read out of a made-up workbook, summed per person over the tasks the
rule bench/README.md fixes, and scored; then the real pinned workbook, when a data root holds it."""

import hashlib
import io
import json
import os
import re
import shutil
import zipfile
from pathlib import Path

import pytest
import yaml

from selftrials_bench import extract, runner, score
from selftrials_bench.datasets import prepare
from selftrials_bench.datasets import kastelic
from selftrials_bench.datasets.kastelic import COLUMNS
from selftrials_bench.files import Place, Refused, load_task
from test_bench import write_task
from test_sample import held_task

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("SELFTRIALS_BENCH_DATA", ROOT / "data" / "bench"))
MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
DOC = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE = "http://schemas.openxmlformats.org/package/2006/relationships"
WATCHES = ("polar-vantage-m", "garmin-vivoactive-4s", "garmin-vivosport")
GRID = {"measure": "steps", "at": {"kind": "spans"}}


def letters(i: int) -> str:
    return letters(i // 26 - 1) + chr(65 + i % 26) if i >= 26 else chr(65 + i)


def workbook(rows: list[list], header=kastelic.KASTELIC_HEADER) -> bytes:
    """An .xlsx holding Data_controled as the real one does: words as shared strings, numbers as plain values."""
    words = sorted({v for r in [header, *rows] for v in r if isinstance(v, str) and v})
    cells = []
    for n, r in enumerate([list(header), *rows], start=1):
        cs = "".join(f'<c r="{letters(i)}{n}" t="s"><v>{words.index(v)}</v></c>' if isinstance(v, str) and v else
                     f'<c r="{letters(i)}{n}"><v>{v}</v></c>' if isinstance(v, int) else f'<c r="{letters(i)}{n}"/>' for i, v in enumerate(r))
        cells.append(f'<row r="{n}">{cs}</row>')
    files = {
        "xl/workbook.xml": f'<workbook xmlns="{MAIN}" xmlns:r="{DOC}"><sheets><sheet name="Participants_controled" sheetId="1" r:id="rId1"/>'
                           f'<sheet name="Data_controled" sheetId="2" r:id="rId2"/></sheets></workbook>',
        "xl/_rels/workbook.xml.rels": f'<Relationships xmlns="{PACKAGE}"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
                                      f'<Relationship Id="rId2" Target="worksheets/sheet2.xml"/></Relationships>',
        "xl/sharedStrings.xml": f'<sst xmlns="{MAIN}">' + "".join(f"<si><t>{w}</t></si>" for w in words) + "</sst>",
        "xl/worksheets/sheet1.xml": f'<worksheet xmlns="{MAIN}"><sheetData/></worksheet>',
        "xl/worksheets/sheet2.xml": f'<worksheet xmlns="{MAIN}"><sheetData>{"".join(cells)}</sheetData></worksheet>',
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
    return buf.getvalue()


def person(pid: str, polar=(600, 500, 300, 20), vivoactive=(560, 470, 50, 0), vivosport=(570, 480, 90, 10), video=(560, 480, 40, 0)) -> list:
    return [pid, *polar, *vivoactive, *vivosport, *video]


def held(tmp: Path, rows: list[list], **kw) -> tuple[Place, dict]:
    """The workbook pinned, member by member, under a steps task with OxWalk beside it, converted to recordings and
    prepared, with the watches' files."""
    place = Place(tmp / "repo", tmp / "data")
    raw = place.raw("kastelic-2021")
    raw.mkdir(parents=True)
    (raw / kastelic.KASTELIC_FILE).write_bytes(workbook(rows, **kw))
    with zipfile.ZipFile(raw / kastelic.KASTELIC_FILE) as z:
        members = [{"path": n, "sha256": hashlib.sha256(z.read(n)).hexdigest(), "bytes": len(z.read(n))} for n in z.namelist()]
    ds = {"id": "kastelic-2021", "download": "https://example.org/", "people": len(rows), "members": members}
    held_task(place, "steps-walk", ds, {}, **GRID)
    oxwalk = {"id": "oxwalk-2022", "download": "https://example.org/", "people": 1}
    task = {"id": "steps-walk", "gives": "steps", "metric": {"id": "mape", "name": "Percent"}, "also": [{"id": "mae-steps", "name": "Steps"}],
            **GRID, "datasets": [ds, oxwalk]}
    write_task(place.bench, task)
    (place.bench / "devices").mkdir(exist_ok=True)
    for w in WATCHES:
        out = {"task": "steps-walk", "dataset": "kastelic-2021", "source": "s", "made_by": "m", "how": "h"}
        (place.bench / "devices" / f"{w}.yaml").write_text(yaml.safe_dump({"id": w, "title": w, "maker": "m", "about": "a", "outputs": [out], "measured": []}))
    return place, ds


def quiet(*_):
    pass


def test_each_person_is_one_label_row_and_each_watch_is_scored_on_the_sum_over_their_tasks(tmp_path):
    place, ds = held(tmp_path, [person("S01"), person("S02", polar=(500, 500, 0, 0), video=(500, 400, 100, 0))])
    assert (place.labels("steps-walk", "kastelic-2021") / "S01.csv").read_text() == "t,label\n0,1080\n"
    assert sorted(p.name for p in place.labels("steps-walk", "kastelic-2021").glob("S*.csv")) == ["S01.csv", "S02.csv"]
    extract.extract(place, "polar-vantage-m", say=quiet)
    rd = place.run_dir("polar-vantage-m", "kastelic-2021", "steps-walk")
    assert (rd / "out" / "S01.csv").read_text() == "t,value\n0,1420.0\n"
    assert (rd / "log.txt").read_text().splitlines()[0] == "S01: 1 spans, 0 without an answer of their own"
    [result] = score.score_device(place, "polar-vantage-m", say=quiet)
    [d] = result["datasets"]
    assert (d["people"], d["total"], d["units"], d["missed"], d["placement"]) == (2, 2, 2, [], "wrist")
    # S01: 1420 against 1080, 340 off (31.48%); S02: 1000 against 1000, exact.
    assert d["metrics"]["mae-steps"]["value"] == 170.0 and d["metrics"]["mape"]["value"] == round(100 * 340 / 1080 / 2, 4)


def test_the_vivoactive_reads_the_gargrey_column_for_the_walk_at_its_own_pace(tmp_path):
    assert COLUMNS["garmin-vivoactive-4s"][0] == "GARgrey_prefwalk (steps)"
    assert all(c.startswith("GARMINvivosport_") for c in COLUMNS["garmin-vivosport"])
    place, _ = held(tmp_path, [person("S01", vivoactive=(111, 2, 3, 4))])
    extract.extract(place, "garmin-vivoactive-4s", say=quiet)
    assert (place.run_dir("garmin-vivoactive-4s", "kastelic-2021", "steps-walk") / "out" / "S01.csv").read_text() == "t,value\n0,120.0\n"


@pytest.mark.parametrize("slow", ["", 450])
def test_a_task_without_a_video_count_is_left_out_of_labels_and_answers_alike(tmp_path, slow):
    place, _ = held(tmp_path, [person("S01", polar=(600, slow, 300, 20), video=(560, "NA", 40, 0))])
    assert (place.labels("steps-walk", "kastelic-2021") / "S01.csv").read_text() == "t,label\n0,600\n"
    extract.extract(place, "polar-vantage-m", say=quiet)
    rd = place.run_dir("polar-vantage-m", "kastelic-2021", "steps-walk")
    assert (rd / "out" / "S01.csv").read_text() == "t,value\n0,920.0\n"
    assert score.score_device(place, "polar-vantage-m", say=quiet)[0]["datasets"][0]["units"] == 1


def test_a_watch_total_missing_where_the_video_has_a_count_refuses_the_extract(tmp_path):
    place, _ = held(tmp_path, [person("S01", vivosport=(570, "NA", 90, 10))])
    with pytest.raises(Refused, match="^S01: the garmin-vivosport gives no steps for 300 to 600 s, where the reference counted"):
        extract.extract(place, "garmin-vivosport", say=quiet)
    assert not place.run_dir("garmin-vivosport", "kastelic-2021", "steps-walk").exists()


@pytest.mark.parametrize("change, says", [
    (lambda rows: rows[0].__setitem__(3, "about 300"), "S01 POLAR_dish \\(steps\\): 'about 300' is not a whole number of steps"),
    (lambda rows: rows[0].__setitem__(0, "P1"), "a row's ID is 'P1'"),
    (lambda rows: rows.append(person("S01")), "or is a second row for one"),
])
def test_a_count_that_is_not_a_whole_number_or_a_row_that_is_no_one_s_refuses(tmp_path, change, says):
    rows = [person("S01")]
    change(rows)
    with pytest.raises(Refused, match=says):
        place, _ = held(tmp_path, rows)
        extract.extract(place, "polar-vantage-m", say=quiet)


def test_a_header_other_than_the_one_the_rule_was_fixed_on_refuses(tmp_path):
    header = list(kastelic.KASTELIC_HEADER)
    header[5] = "GARMINvivoactive_prefwalk (steps)"
    with pytest.raises(Refused, match="header is not the 17 columns the dataset was read with"):
        held(tmp_path, [person("S01")], header=header)


@pytest.mark.parametrize("index", ["-1", "999"])
def test_a_shared_string_the_workbook_does_not_hold_is_refused(tmp_path, index):
    raw = tmp_path / "raw"
    raw.mkdir()
    with zipfile.ZipFile(io.BytesIO(workbook([person("S01")]))) as z:
        files = {n: z.read(n) for n in z.namelist()}
    files["xl/worksheets/sheet2.xml"] = re.sub(rb'(<c r="A1" t="s"><v>)\d+', rb"\g<1>" + index.encode(), files["xl/worksheets/sheet2.xml"], count=1)
    with zipfile.ZipFile(raw / kastelic.KASTELIC_FILE, "w") as z:
        for n, data in files.items():
            z.writestr(n, data)
    members = [{"path": n, "sha256": hashlib.sha256(d).hexdigest(), "bytes": len(d)} for n, d in files.items()]
    with pytest.raises(Refused, match=f"cell A1 names shared string '{index}', which the workbook does not hold"):
        kastelic.kastelic_sheet(raw, {"members": members})


def test_a_member_off_its_pin_is_refused_before_it_is_read(tmp_path):
    place, ds = held(tmp_path, [person("S01")])
    ds["members"][-1]["sha256"] = "0" * 64
    with pytest.raises(Refused, match="xl/worksheets/sheet2.xml does not match its pinned sha256"):
        kastelic.kastelic_sheet(place.raw("kastelic-2021"), ds)


def test_an_algorithm_skips_a_dataset_of_devices_answers_only(tmp_path):
    task = load_task(Place(ROOT, DATA), "steps-walk")
    assert [d["id"] for d in task["datasets"]] == ["oxwalk-2022", "kastelic-2021"]
    place, _ = held(tmp_path, [person("S01")])
    (place.bench / "algorithms").mkdir()
    alg = {"id": "counter", "measures": {"steps": {"call": "adapter:count", "form": "view"}},
           "repo": "https://example.org/counter", "commit": "0" * 40}
    (place.bench / "algorithms" / "counter.yaml").write_text(yaml.safe_dump(alg))
    with pytest.raises(Refused, match="^oxwalk-2022: no recordings at"):
        runner.run_algorithm(place, "counter", say=quiet)
    run = json.loads((place.run_dir("counter", "kastelic-2021", "steps-walk") / "run.json").read_text())
    assert (run["status"], run["error"]) == ("skipped", "its recordings hold nothing steps reads")
    with pytest.raises(Refused, match="^counter has not been run on oxwalk-2022 for steps-walk"):
        score.score(place, "counter", say=quiet)


@pytest.mark.skipif(not (DATA / "raw" / "kastelic-2021" / kastelic.KASTELIC_FILE).is_file(),
                    reason="needs the fetched Kastelic workbook (set SELFTRIALS_BENCH_DATA)")
def test_the_real_workbook_gives_the_committed_results_on_every_extract(tmp_path):
    place = Place(tmp_path / "repo", tmp_path / "data")
    shutil.copytree(ROOT / "bench", place.bench)
    shutil.copytree(DATA / "raw" / "kastelic-2021", place.raw("kastelic-2021"))
    task = load_task(place, "steps-walk")
    write_task(place.bench, {**task, "datasets": [d for d in task["datasets"] if d["id"] == "kastelic-2021"]})
    prepare.prepare(place, "steps-walk", say=quiet)
    about = json.loads((place.labels("steps-walk", "kastelic-2021") / "about.json").read_text())
    assert (about["people"], about["units"]) == (28, 28)
    for w in WATCHES:
        committed = json.loads(place.result("steps-walk", w).read_text())["datasets"]
        for _ in range(2):
            extract.extract(place, w, say=quiet)
            [result] = score.score_device(place, w, say=quiet)
            assert result["datasets"] == committed and committed[0]["placement"] == "wrist"
            assert committed[0]["people"] == committed[0]["total"] == committed[0]["units"] == 28
