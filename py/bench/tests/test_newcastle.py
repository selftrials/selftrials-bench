"""The Newcastle reader on made-up GENEActiv pages and RemLogic exports, and on the held archive the converted nights."""

import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from bodydata import recording

from selftrials_bench.datasets import newcastle as N
from selftrials_bench.files import Refused

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("SELFTRIALS_BENCH_DATA", ROOT / "data" / "bench"))
HEADER = ("Device Identity\nDevice Unique Serial Code:012870\n\nCalibration Data\nx gain:25600\nx offset:0\ny gain:25600\n"
          "y offset:-2560\nz gain:12800\nz offset:0\nVolts:300\nLux:800\n\nMemory Status\nNumber of Pages:{pages}\n\n")


def page(n: int, at: str, sample: str) -> str:
    return (f"Recorded Data\nDevice Unique Serial Code:012870\nSequence Number:{n}\nPage Time:{at}\nUnassigned:\nTemperature:20.1\n"
            f"Battery voltage:4.1\nDevice Status:Recording\nMeasurement Frequency:85.7\n{sample * N.PAGE}\n")


def test_a_geneactiv_page_is_twelve_bit_twos_complement_by_the_files_own_calibration():
    data = HEADER.format(pages=2) + page(0, "2013-06-10 19:30:00:500", "100F00800000") + page(1, "2013-06-10 19:30:04:000", "100f00800000")
    header, starts, xyz = N.read_bin(data.replace("\n", "\r\n").encode("latin-1"), "made-up")
    assert header["_t0"] == datetime(2013, 6, 10, 19, 30, 0, 500_000)
    assert starts.tolist() == [0, 3_500_000] and xyz.shape == (600, 3)
    assert xyz[0].tolist() == [1.0, -0.9, -16.0]  # x 0x100 = 256; y 0xF00 = -256, offset -2560; z 0x800 = -2048
    times, rate = N.sample_times(header["_t0"], starts)
    assert rate == pytest.approx(600 / 7) and np.all(np.diff(times) > 0)
    assert times[300] - times[0] == 3_500_000 and times[1] - times[0] == 11_667


@pytest.mark.parametrize("broken, why", [(lambda d: d.replace("Sequence Number:1", "Sequence Number:2"), "numbered"),
                                          (lambda d: d.replace("Number of Pages:2", "Number of Pages:3"), "header says"),
                                          (lambda d: d.replace("100F00800000\n", "100F0080000G\n", 1), "not hex")])
def test_a_geneactiv_file_whose_pages_dont_add_up_is_refused(broken, why):
    data = HEADER.format(pages=2) + page(0, "2013-06-10 19:30:00:500", "100F00800000") + page(1, "2013-06-10 19:30:04:000", "100F00800000")
    with pytest.raises(Refused, match=why):
        N.read_bin(broken(data).encode("latin-1"), "made-up")


def export(rows: list[tuple[str, str]], position: bool = True) -> str:
    head = "Sleep Stage\tPosition\tTime [hh:mm:ss]\tEvent\tDuration[s]" if position else "Sleep Stage\tTime [hh:mm:ss]\tEvent\tDuration[s]"
    body = [f"{s}\tSupine\t{t}\t{s}\t30" if position else f"{s}\t{t}\t{s}\t30" for s, t in rows]
    return "\r\n".join(["RemLogic Event Export", "Recording Date:\t10/06/2013", "", head, *body, ""])


@pytest.mark.parametrize("position", [True, False])
def test_a_remlogic_export_runs_across_midnight_with_or_without_its_position_column(position):
    t, stages = N.read_psg(export([("W", "23:59:30"), ("N2", "00:00:00"), ("R", "00:00:30")], position), "made-up")
    assert stages == ["wake", "n2", "rem"]
    assert N._local(int(t[0])) == datetime(2013, 6, 10, 23, 59, 30) and N._local(int(t[2])) == datetime(2013, 6, 11, 0, 0, 30)


def test_a_remlogic_export_with_a_stretch_missing_or_an_unknown_stage_is_refused():
    with pytest.raises(Refused, match="every 30 seconds"):
        N.read_psg(export([("W", "23:59:30"), ("N2", "00:00:30")]), "made-up")
    with pytest.raises(Refused, match="does not list"):
        N.read_psg(export([("W", "23:59:30"), ("N4", "00:00:00")]), "made-up")


def test_newcastle_wall_time_moves_to_utc_by_the_offset_of_that_night():
    summer, winter = datetime(2013, 6, 10, 21, 0), datetime(2013, 11, 18, 21, 0)
    assert N.utc_us(3_600_000_000, summer) == (0, 60) and N.utc_us(3_600_000_000, winter) == (3_600_000_000, 0)


def test_the_held_nights_are_28_people_with_both_wrists_but_one_and_the_loggers_bound_each_session():
    folder = DATA / "recordings" / "newcastle-2015"
    if not (DATA / "raw" / "newcastle-2015" / N.ARCHIVE).is_file() or not folder.is_dir():
        pytest.skip("newcastle-2015 is not held and converted (set SELFTRIALS_BENCH_DATA)")
    recs = {p.name: recording.open(p) for p in sorted(folder.iterdir()) if p.is_dir()}
    assert len(recs) == 28 and all(recording.check(r.folder) == [] for r in recs.values())
    sides = {pid: sorted(d["placement"]["side"] for d in r.description["devices"] if d["role"] == "device") for pid, r in recs.items()}
    assert sides.pop("MECSLEEP10") == ["left"] and all(s == ["left", "right"] for s in sides.values())
    first = recs["MECSLEEP01"].description["session"]  # loggers set for 12 hours stop at 07:29:36, before the clinic did
    assert (first["start"], first["end"], first["tz_offset_min"]) == ("2013-06-10T20:22:40.000000Z", "2013-06-11T06:29:10.000000Z", 60)
    assert recs["MECSLEEP29"].description["session"]["start"] == "2014-02-06T20:25:57.000000Z"  # the export's date, a day early
