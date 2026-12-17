"""The two Holter AF databases' reader on made-up annotation files written in WFDB's MIT format, and on the held data
when it is there: beats and rhythm labels read to the sample, rhythm spans on the reference so a view holds the beat
intervals alone, and each 30-second window called AF where the annotators' AF covers more than half of it."""

import os
from pathlib import Path

import numpy as np
import pytest
from bodydata import measures, recording

from selftrials_bench.datasets import holter_af, labels
from selftrials_bench.files import Refused

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("SELFTRIALS_BENCH_DATA", ROOT / "data" / "bench"))
DATASET = {"id": "mitbih-af-1983", "licence": {"name": "ODC-By"}, "files": []}


def annotations(rows: list[tuple[int, int, str | None]], extra: bool = False) -> bytes:
    """WFDB MIT-format bytes for (sample, code, aux) rows: a step over 1023 samples goes in a SKIP, and `extra` adds a
    NUM and a CHN field the reader must pass over."""
    words, t = [], 0
    for sample, code, aux in rows:
        step = sample - t
        if step > 1023:
            words += [holter_af.SKIP << 10, (step >> 16) & 0xFFFF, step & 0xFFFF]
            step = 0
        words.append((code << 10) | step)
        if extra:
            words += [(holter_af.NUM << 10) | 1, (holter_af.CHN << 10) | 0]
        if aux is not None:
            b = aux.encode() + (b"\0" if len(aux) % 2 else b"")
            words.append((holter_af.AUX << 10) | len(aux))
            words += list(np.frombuffer(b, "<u2"))
        t = sample
    return np.array(words + [0], "<u2").tobytes()


def record(folder: Path, pid: str = "r1", seconds: int = 300, fs: int = 250, header: str = " 9:00:00",
           rhythm: tuple = ((10, "(N"), (100, "(AFIB"), (200, "(N"))) -> np.ndarray:
    """A record of beats every 0.8 s, irregular from 100 s to 200 s, with these rhythm labels (seconds, code)."""
    rng = np.random.default_rng(3)
    t, beats = 0.4, []
    while t < seconds - 0.5:
        beats.append(int(round(t * fs)))
        t += 0.8 if not 100 <= t < 200 else rng.uniform(0.4, 1.2)
    beats = np.array(beats)
    (folder / f"{pid}.hea").write_text(f"{pid} 2 {fs} {seconds * fs}{header}\n{pid}.dat 212 200 11 1024 0 0 0 ECG1\n")
    (folder / f"{pid}.qrs").write_bytes(annotations([(int(b), 1, None) for b in beats]))
    (folder / f"{pid}.atr").write_bytes(annotations([(s * fs, holter_af.RHYTHM, a) for s, a in rhythm]))
    (folder / "RECORDS").write_text(f"{pid}\n")
    return beats


def test_annotations_are_read_to_the_sample_with_skips_and_aux(tmp_path: Path):
    rows = [(5, 1, None), (3000, 28, "(AFIB"), (3001, 5, None), (2_000_000, 28, "(N")]
    (tmp_path / "x.atr").write_bytes(annotations(rows, extra=True))
    got = holter_af.read_annotations(tmp_path / "x.atr")
    assert got.sample.tolist() == [5, 3000, 3001, 2_000_000] and got.code.tolist() == [1, 28, 5, 28]
    assert got.beats().tolist() == [5, 3001] and got.rhythms() == [(3000, "(AFIB"), (2_000_000, "(N")]


def test_headers_give_rate_length_and_start(tmp_path: Path):
    (tmp_path / "a.hea").write_text("00 2 128 9661440  9:30:00 31/01/2003\n")
    (tmp_path / "b.hea").write_text("04015 2 250 9205760  9:00:00\n")
    (tmp_path / "c.hea").write_text("00735 0 250 0\n")
    fs, n, start = holter_af.read_header(tmp_path / "a.hea")
    assert (fs, n, start.isoformat()) == (128.0, 9661440, "2003-01-31T09:30:00+00:00")
    assert holter_af.read_header(tmp_path / "b.hea")[2].isoformat() == "1970-01-01T09:00:00+00:00"
    assert holter_af.read_header(tmp_path / "c.hea") == (250.0, 0, None)


def test_a_record_becomes_beats_on_the_chest_and_rhythm_on_the_reference(tmp_path: Path):
    beats = record(tmp_path)
    desc, tables = holter_af.person(tmp_path, "r1", DATASET)
    rec = recording.open(recording.write(tmp_path / "out", desc, tables))
    ms = rec.table("holter-beats.beats")["ms"].to_numpy()
    assert np.allclose(ms, np.diff(beats) * 4.0) and len(ms) == len(beats) - 1
    rh = rec.table("holter.rhythm").to_pydict()
    assert rh["rhythm"] == ["sinus", "atrial-fibrillation", "sinus"] and rh["words"] == ["(N", "(AFIB", "(N"]
    assert desc["session"]["start"] == "1970-01-01T09:00:00.000000Z" and desc["references"] == {"af": "holter"}
    view = measures.build_view(rec, "af")
    assert set(view.signals) == {"beats"} and view.device["id"] == "holter-beats"


def test_windows_are_af_by_majority_and_unscored_before_the_first_label(tmp_path: Path):
    record(tmp_path, rhythm=((40, "(N"), (105, "(AFIB"), (214, "(N")))
    desc, tables = holter_af.person(tmp_path, "r1", DATASET)
    rec = recording.open(recording.write(tmp_path / "out", desc, tables))
    built = labels.build(rec, holter_af.LABELS["af"], {"kind": "windows", "width_s": 30, "step_s": 30}, "r1")
    assert built.keys[:8] == ["0", "30", "60", "90", "120", "150", "180", "210"]
    assert built.why[0] == labels.UNSCORED and built.why[1] is None  # 0-30 has no label; 30-60 is two thirds sinus
    assert built.value[1:8].tolist() == [0, 0, 0, 1, 1, 1, 0]  # 90-120 is half AF, not more


def test_an_unknown_rhythm_code_is_refused(tmp_path: Path):
    record(tmp_path, rhythm=((10, "(N"), (50, "(XYZ")))
    with pytest.raises(Refused, match="rhythm '\\(XYZ'"):
        holter_af.person(tmp_path, "r1", DATASET)


@pytest.mark.skipif(not (DATA / "af-rr" / "ltaf-2007" / "labels" / "about.json").is_file(), reason="af-rr is not prepared here")
def test_the_held_databases_give_their_windows_and_af_share():
    import json

    for ds, people, units, af in (("mitbih-af-1983", 25, 29895, 11221), ("ltaf-2007", 84, 225738, 120936)):
        folder = DATA / "af-rr" / ds / "labels"
        about = json.loads((folder / "about.json").read_text())
        assert (about["people"], about["units"]) == (people, units)
        rows = [ln.split(",") for f in folder.glob("*.csv") for ln in f.read_text().splitlines()[1:]]
        assert sum(int(r[1]) for r in rows) == af


def _adapter():
    import importlib.util

    spec = importlib.util.spec_from_file_location("af_rr", ROOT / "py" / "bench" / "adapters" / "af_rr.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _View:
    """Just enough of a bodydata view: beat intervals closing at `t` seconds."""

    def __init__(self, t: np.ndarray, ms: np.ndarray):
        self.t, self.ms = t, ms

    def has(self, name: str) -> bool:
        return name == "beats"

    def stamped(self, name: str):
        return self.t, {"ms": self.ms}


def test_a_window_is_af_where_most_of_its_intervals_are():
    af = _adapter()
    t = np.array([1.0, 2.0, 3.0, 31.0, 32.0, 33.0, 34.0])
    at = measures.windows(90, 30, 30)
    assert np.allclose(af.by_majority(t, np.array([1, 1, 0, 1, 0, 1, 0]), at), [1, 0, np.nan], equal_nan=True)


def test_dash_calls_scattered_beats_af_and_steady_ones_not():
    af = _adapter()
    rng = np.random.default_rng(1)
    steady = 800 + rng.normal(0, 10, 300)
    scattered = rng.uniform(400, 1200, 300)
    ms = np.concatenate([steady, scattered])
    t = np.cumsum(ms) / 1000
    at = measures.windows(float(t[-1]), 30, 30)
    got = np.array(af.dash(_View(t, ms), at))
    assert np.isnan(got[0]) and np.nansum(got[: int(t[299] // 30)]) == 0  # under 128 intervals so far, then steady
    assert np.all(got[-5:] == 1)
    assert af.entropy(np.full(128, 0.8)) == 0.0 and af.entropy(rng.uniform(0.4, 1.2, 128)) > 0.9
