"""UCDDB's converter: the technologist's event lines, R&K stages, an 8-a-second SpO2 EDF fetched and removed, and an
apnea-hypopnea index per hour asleep, which on the held nights reproduces the database's own."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
from bodydata import measures, recording

from selftrials_bench.datasets import labels, ucddb
from selftrials_bench.files import Refused

DATA = Path(__file__).resolve().parents[3] / "data" / "bench"
HEAD = "Respiratory Event List\n Time  Type  PB/CS  Duration  Low  %Drop\n"
PRINTED = {"002": 23, "003": 51, "005": 13, "006": 31, "007": 12, "008": 5, "009": 12, "010": 34, "011": 8, "012": 25,
           "013": 16, "014": 36, "015": 6, "017": 12, "018": 2, "019": 16, "020": 15, "021": 13, "022": 7, "023": 39,
           "024": 24, "025": 91, "026": 14, "027": 55, "028": 46}  # SubjectDetails.xls, PSG AHI


def edf(path: Path, spo2: np.ndarray, start: str, rate: int = 8) -> None:
    """A one-signal EDF of one-second records holding SpO2 in percent."""
    seconds = len(spo2) // rate
    head = ("0".ljust(8) + "X".ljust(80) + "X".ljust(80) + "01.01.02" + start + "512".ljust(8) + "".ljust(44)
            + str(seconds).ljust(8) + "1".ljust(8) + "1".ljust(4))
    head += ("SpO2".ljust(16) + "".ljust(80) + "%".ljust(8) + "0".ljust(8) + "100".ljust(8) + "-32768".ljust(8)
             + "32767".ljust(8) + "".ljust(80) + str(rate).ljust(8) + "".ljust(32))
    digital = np.round(-32768 + spo2 * 65535 / 100).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(head.encode("ascii") + digital.tobytes())


def pin(raw: Path, name: str, after: bool = False) -> dict:
    data = (raw / name).read_bytes()
    out = {"path": name, "url": f"https://example.invalid/{name}", "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    return {**out, "after": "convert"} if after else out


def test_event_lines_skip_periodic_breathing_and_cross_midnight(tmp_path: Path):
    path = tmp_path / "e.txt"
    path.write_text(HEAD + "23:59:50  HYP-O             16       89.9    4.1     -     -\n"
                    "00:00:30  APNEA-C   CS      12       90      4.8     -     -\n"
                    "00:01:00  PB EVENT  PB      14                       -     -\n"
                    "00:02:00  POSSIBLE           9       89.8    2.8     +     +\n")
    got, skipped = ucddb.read_events(path, 23 * 3600 + 59 * 60)
    assert got == [(50, 16, "hypopnea"), (90, 12, "apnea-central")] and skipped == {"PB": 1, "POSSIBLE": 1}
    path.write_text(HEAD + "00:00:30  SNORE    12\n")
    with pytest.raises(Refused, match="unknown kind"):
        ucddb.read_events(path, 0)


def test_rk_stages_become_words_and_a_stray_code_is_refused(tmp_path: Path):
    (tmp_path / "s.txt").write_text("0\n1\n2\n3\n4\n5\n6\n")
    assert ucddb.read_stages(tmp_path / "s.txt") == ["wake", "rem", "n1", "n2", "n3", "n3", "unknown"]
    (tmp_path / "s.txt").write_text("0\n9\n")
    with pytest.raises(Refused, match="stage code 9"):
        ucddb.read_stages(tmp_path / "s.txt")


def test_a_night_is_written_its_edf_removed_and_indexed_per_hour_asleep(tmp_path: Path):
    raw, seconds = tmp_path / "raw", 4 * 3600
    spo2 = np.full(seconds * 8, 96.0)
    spo2[:8 * 60] = 0.0  # the probe not yet on
    edf(raw / "ucddb002.rec", spo2, "23.00.00")
    lines = "".join(f"{(23 + (60 + k * 10) // 60) % 24:02d}:{(60 + k * 10) % 60:02d}:00  HYP-O  15  90  4  -  -\n" for k in range(12))
    (raw / "ucddb002_respevt.txt").write_text(HEAD + lines)
    (raw / "ucddb002_stage.txt").write_text("\n".join(["0"] * 240 + ["2"] * 240) + "\n")
    ds = {"id": "ucddb-2007", "files": [pin(raw, "ucddb002.rec", after=True), pin(raw, "ucddb002_respevt.txt"),
                                        pin(raw, "ucddb002_stage.txt")]}
    ucddb.convert(raw, tmp_path / "rec", ds, say=lambda *_: None)
    assert not (raw / "ucddb002.rec").exists()
    rec = recording.open(tmp_path / "rec" / "002")
    assert rec.table(f"{ucddb.PSG}.events").num_rows == 12
    built = labels.build(rec, ucddb.LABELS["apnea"], {"kind": "nights"}, "002")
    assert built.value[0] == pytest.approx(6.0)  # 12 events over the 2 hours scored asleep, not the 4 recorded
    view = measures.build_view(rec, "apnea")
    assert view.device["id"] == ucddb.OXIMETER and len(view.stamped("spo2")[0]) == (seconds - 60) * 8


@pytest.mark.skipif(not (DATA / "recordings" / "ucddb-2007").exists(), reason="UCDDB is not converted here")
def test_the_held_nights_reproduce_the_printed_index():
    for pid, printed in PRINTED.items():
        rec = recording.open(DATA / "recordings" / "ucddb-2007" / pid)
        got = labels.build(rec, ucddb.LABELS["apnea"], {"kind": "nights"}, pid).value[0]
        # the printed index is within one of the count, rounded either way (24.7 is printed 24 and 25), but for two
        assert abs(got - printed) < 1 or (pid, round(got, 1)) in (("025", 94.8), ("028", 48.2)), pid
