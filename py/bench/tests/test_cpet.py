"""Lab VO2max: Lambe's two Apple Watch sheets and Carrier's fēnix 6 workbook, made up here, read into one pair a person,
labelled from the cart's 30-second value and scored against each watch's own estimate; then the real pinned files."""

import hashlib
import io
import json
import os
import shutil
import zipfile
from pathlib import Path

import pytest
import yaml

from selftrials_bench import extract, score
from selftrials_bench.datasets import cpet, prepare
from selftrials_bench.files import Place, Refused, load_task
from test_bench import write_task
from test_sample import held_task

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("SELFTRIALS_BENCH_DATA", ROOT / "data" / "bench"))
MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
DOC = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE = "http://schemas.openxmlformats.org/package/2006/relationships"
TASK = {"measure": "vo2max", "gives": "vo2max", "at": {"kind": "spans"},
        "metric": {"id": "mae-ml-kg-min", "name": "Mean error"}, "also": [{"id": "within-1-met", "name": "Within"},
                                                                         {"id": "bias-ml-kg-min", "name": "Bias"}]}
SERIES_9 = [",".join(cpet.SERIES_9),
            "participant01,Ultra 2,Y,yes,54.46,58.4",
            "participant02 ,Series 9,Y,yes,40,43.5",
            "participant03,Series 9,N,no,50.76,58.5"]
SERIES_10 = [",".join(cpet.SERIES_10),
             "participant01,f,S10,Yes,yes,50,45,80",
             "partcipant19,m,S10,Yes,yes,60,50,90",
             "participant13,m,S10,Yes,no,50.07,not_obtained_within_timeframe,60"]


def quiet(*_):
    pass


def held(tmp: Path, dataset: str, put) -> Place:
    """A dataset's files under raw/, pinned, prepared under a one-dataset task, with the watch's device file."""
    place = Place(tmp / "repo", tmp / "data")
    raw = place.raw(dataset)
    put(raw)
    ds = {"id": dataset, "download": "https://example.org/", "people": 2}
    if dataset == "carrier-2025":
        with zipfile.ZipFile(raw / cpet.STUDIES[dataset].file) as z:
            ds["members"] = [{"path": n, "sha256": hashlib.sha256(z.read(n)).hexdigest(), "bytes": len(z.read(n))} for n in z.namelist()]
    held_task(place, "vo2max-lab-test", ds, {}, **TASK)
    (place.bench / "devices").mkdir(exist_ok=True)
    out = {"task": "vo2max-lab-test", "dataset": dataset, "source": "s", "made_by": "m", "how": "h"}
    dev = cpet.STUDIES[dataset].device
    (place.bench / "devices" / f"{dev}.yaml").write_text(yaml.safe_dump({"id": dev, "title": dev, "maker": "m", "about": "a",
                                                                         "outputs": [out], "measured": []}))
    return place


def sheet(raw: Path, name: str, lines: list[str]) -> None:
    (raw / name).parent.mkdir(parents=True, exist_ok=True)
    (raw / name).write_text("\n".join(lines) + "\n")


def letters(i: int) -> str:
    return chr(65 + i)


def workbook(rows: list[list], header=cpet.CARRIER_HEADER) -> bytes:
    """An .xlsx holding the sheet VO2max Data as the real one does: words as shared strings, numbers as plain values."""
    words = list(header)
    cells = []
    for n, r in enumerate([[i for i in range(len(header))], *rows], start=1):
        cs = "".join(f'<c r="{letters(i)}{n}" t="s"><v>{i}</v></c>' if n == 1 else
                     f'<c r="{letters(i)}{n}"><v>{v}</v></c>' if v != "" else f'<c r="{letters(i)}{n}"/>' for i, v in enumerate(r))
        cells.append(f'<row r="{n}">{cs}</row>')
    files = {
        "xl/workbook.xml": f'<workbook xmlns="{MAIN}" xmlns:r="{DOC}"><sheets><sheet name="VO2max Data" sheetId="1" r:id="rId1"/>'
                           f'</sheets></workbook>',
        "xl/_rels/workbook.xml.rels": f'<Relationships xmlns="{PACKAGE}"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
        "xl/sharedStrings.xml": f'<sst xmlns="{MAIN}">' + "".join(f"<si><t>{w}</t></si>" for w in words) + "</sst>",
        "xl/worksheets/sheet1.xml": f'<worksheet xmlns="{MAIN}"><sheetData>{"".join(cells)}</sheetData></worksheet>',
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
    return buf.getvalue()


def carrier_raw(rows: list[list], **kw):
    def put(raw: Path):
        raw.mkdir(parents=True)
        (raw / cpet.STUDIES["carrier-2025"].file).write_bytes(workbook(rows, **kw))
    return put


def scored(place: Place, device: str) -> dict:
    extract.extract(place, device, say=quiet)
    [result] = score.score_device(place, device, say=quiet)
    return result["datasets"][0]


def test_lambe_keeps_the_people_the_authors_include_under_their_own_numbers(tmp_path):
    place = held(tmp_path, "lambe-2025", lambda raw: sheet(raw, "series9/vo2max_data.csv", SERIES_9))
    labels = place.labels("vo2max-lab-test", "lambe-2025")
    assert sorted(p.name for p in labels.glob("P*.csv")) == ["P01.csv", "P02.csv"]
    assert (labels / "P01.csv").read_text() == "t,label\n0,54.46\n"
    d = scored(place, "apple-watch-mixed-models")
    assert (place.run_dir("apple-watch-mixed-models", "lambe-2025", "vo2max-lab-test") / "out" / "P02.csv").read_text() == "t,value\n0,43.5\n"
    # P01 reads 3.94 high, P02 3.5 high: one MET is within, a hair more is not.
    assert d["metrics"]["within-1-met"]["value"] == 0.5 and d["metrics"]["bias-ml-kg-min"]["value"] == pytest.approx(3.72)
    assert (d["people"], d["placement"]) == (2, "wrist")


def test_series_10_reads_the_misspelt_ids_and_each_person_s_sex(tmp_path):
    place = held(tmp_path, "lambe-2026", lambda raw: sheet(raw, "series10/vo2max_data.csv", SERIES_10))
    from bodydata import recording

    rec = recording.open(place.recordings("lambe-2026") / "P19")
    assert rec.description["person"] == {"pseudonym": "P19", "sex": "male"}
    assert rec.device("apple-watch-series-10")["model"] == "Apple Watch Series 10"
    assert scored(place, "apple-watch-series-10")["metrics"]["mae-ml-kg-min"]["value"] == 7.5


@pytest.mark.parametrize("line, says", [
    ("participant04,Series 9,N,yes,50,45", "included, though the lab test did not reach VO2max"),
    ("participant04,Series 9,Y,yes,50,no_prediction_obtained", "'no_prediction_obtained' is not a VO2max"),
    ("participant01,Series 9,Y,yes,50,45", "P01 is given twice"),
    ("participant04,Series 9,Y,maybe,50,45", "the inclusion flags are not yes or no"),
])
def test_a_row_the_flags_or_numbers_contradict_refuses(tmp_path, line, says):
    with pytest.raises(Refused, match=says):
        held(tmp_path, "lambe-2025", lambda raw: sheet(raw, "series9/vo2max_data.csv", [*SERIES_9, line]))


def test_carrier_scores_the_outdoor_run_estimate_against_the_30_second_window(tmp_path):
    rows = [[1, 52, 53, 54.8, 50.4, 49.8, 47.5, 0.85], [30, 43, "", "", "", "", "", ""], [13, 43, 44, 44.7, 39.5, 39.3, 39.1, 0.74]]
    place = held(tmp_path, "carrier-2025", carrier_raw(rows))
    assert (place.labels("vo2max-lab-test", "carrier-2025") / "P13.csv").read_text() == "t,label\n0,39.3\n"
    from bodydata import recording

    windows = recording.open(place.recordings("carrier-2025") / "P01").table("cpet.vo2max-windows").to_pylist()
    assert [(json.loads(r["attrs"])["averaging"], r["value"]) for r in windows] == [("4 breaths", 54.8), ("15 s", 50.4), ("1 min", 47.5)]
    d = scored(place, "garmin-fenix-6")
    assert d["metrics"]["bias-ml-kg-min"]["value"] == pytest.approx((2.2 + 3.7) / 2) and d["people"] == 2


def test_carrier_refuses_a_header_it_was_not_read_with(tmp_path):
    header = list(cpet.CARRIER_HEADER)
    header[1], header[2] = header[2], header[1]
    with pytest.raises(Refused, match="VO2max Data's header is not the one the dataset was read with"):
        held(tmp_path, "carrier-2025", carrier_raw([[1, 52, 53, 54.8, 50.4, 49.8, 47.5, 0.85]], header=tuple(header)))


PAPERS = {  # each device's mean difference and limits as its paper gives them, watch less lab
    "apple-watch-mixed-models": ("lambe-2025", 28, -6.07, -18.26, 6.11),
    "apple-watch-series-10": ("lambe-2026", 35, -6.25, -18.23, 5.73),
    "garmin-fenix-6": ("carrier-2025", 19, 0.75, None, None),
}


@pytest.mark.skipif(not all((DATA / "raw" / d).is_dir() for d, *_ in PAPERS.values()),
                    reason="needs the fetched VO2max datasets (set SELFTRIALS_BENCH_DATA)")
def test_the_real_files_give_the_committed_results_and_the_papers_figures(tmp_path):
    place = Place(tmp_path / "repo", tmp_path / "data")
    shutil.copytree(ROOT / "bench", place.bench)
    for d, *_ in PAPERS.values():
        shutil.copytree(DATA / "raw" / d, place.raw(d))
    write_task(place.bench, load_task(place, "vo2max-lab-test"))
    prepare.prepare(place, "vo2max-lab-test", say=quiet)
    for device, (dataset, people, bias, low, high) in PAPERS.items():
        d = scored(place, device)
        assert d == json.loads(place.result("vo2max-lab-test", device).read_text())["datasets"][0]
        m = {k: v["value"] for k, v in d["metrics"].items()}
        assert (d["id"], d["people"], round(m["bias-ml-kg-min"], 2)) == (dataset, people, bias)
        assert low is None or (round(m["loa-low-ml-kg-min"], 2), round(m["loa-high-ml-kg-min"], 2)) == (low, high)
