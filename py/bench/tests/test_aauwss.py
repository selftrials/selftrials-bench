"""AAUWSS: the EDF reader, the clocks, the scoring sheet, Empatica's files and the night rules on made-up inputs; the
rules the adapters and the device reader share with the reference held equal; and the held archive's recordings when
SELFTRIALS_BENCH_DATA holds it."""

import hashlib
import importlib.util
import io
import os
import zipfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from selftrials_bench import extract
from selftrials_bench.datasets import aauwss
from selftrials_bench.datasets.labels import hr_from_beats
from selftrials_bench.files import Refused

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("SELFTRIALS_BENCH_DATA", ROOT / "data" / "bench"))
_spec = importlib.util.spec_from_file_location("ppg_hr", ROOT / "py" / "bench" / "adapters" / "ppg_hr.py")
ppg_hr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ppg_hr)


def edf(channels: dict[str, tuple[int, np.ndarray, float, float]], start=b"24.03.23", clock=b"22.48.39", seconds=10) -> bytes:
    """A small EDF+C file: per label, samples per record, digital values, and the physical range."""
    ns, records = len(channels), len(next(iter(channels.values()))[1]) // next(iter(channels.values()))[0]
    head = (b"0".ljust(8) + b"X X X X".ljust(80) + b"Startdate X".ljust(80) + start + clock + str(256 * (ns + 1)).encode().ljust(8)
            + b"EDF+C".ljust(44) + str(records).encode().ljust(8) + str(seconds).encode().ljust(8) + str(ns).encode().ljust(4))
    col = lambda vals, w: b"".join(str(v).encode().ljust(w) for v in vals)  # noqa: E731
    labels = list(channels)
    sig = (col(labels, 16) + col([""] * ns, 80) + col(["V"] * ns, 8) + col([c[2] for c in channels.values()], 8)
           + col([c[3] for c in channels.values()], 8) + col([-32767] * ns, 8) + col([32767] * ns, 8) + col([""] * ns, 80)
           + col([c[0] for c in channels.values()], 8) + col([""] * ns, 32))
    body = b"".join(np.concatenate([c[1][r * c[0]:(r + 1) * c[0]] for c in channels.values()]).astype("<i2").tobytes() for r in range(records))
    return head + sig + body


def zipped(name: str, data: bytes) -> tuple[zipfile.ZipFile, dict]:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, data)
    return zipfile.ZipFile(buf), {"path": name, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def test_the_edf_reader_takes_the_wanted_channels_record_by_record_in_physical_units():
    ecg = np.arange(-6, 6, dtype=np.int16).repeat(5)
    data = edf({"ECG": (20, ecg, -1.0, 1.0), "Heart Rate": (1, np.array([100, 200, 300], np.int16), -327.67, 327.67),
                "Other": (4, np.zeros(12, np.int16), 0, 1)})
    z, pin = zipped("edfs/subject_01.edf", data)
    started, got = aauwss.edf_channels(z, pin["path"], pin, ("ECG", "Heart Rate"))
    assert started == datetime(2023, 3, 24, 22, 48, 39)
    rate, values = got["ECG"]
    assert rate == 2.0 and len(values) == 60 and values == pytest.approx((ecg.astype(float) + 32767) / 65534 * 2 - 1)
    assert got["Heart Rate"][0] == 0.1 and got["Heart Rate"][1] == pytest.approx([1.0, 2.0, 3.0], abs=1e-9)
    with pytest.raises(Refused, match="pinned sha256"):
        aauwss.edf_channels(z, pin["path"], {**pin, "sha256": "0" * 64}, ("ECG",))
    with pytest.raises(Refused, match="exactly one"):
        aauwss.edf_channels(z, pin["path"], pin, ("EEG",))


def test_danish_wall_time_moves_to_utc_by_that_nights_offset():
    winter, before = aauwss.to_utc_us(datetime(2023, 3, 24, 22, 48, 39))
    summer, after = aauwss.to_utc_us(datetime(2023, 4, 4, 23, 0, 0))
    assert (before, after) == (60, 120)
    assert winter == 1679694519 * 10**6 and summer == 1680642000 * 10**6


def sheet(rows: list[tuple[float, str]], header=aauwss.HEADER, inline: bool = False) -> bytes:
    """A scoring workbook as the archive holds them: words as shared strings (2 sheets) or inline (11 sheets)."""
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    words = list(header) + sorted({s for _, s in rows})
    word = lambda r, w: f'<c r="{r}" t="inlineStr"><is><t>{w}</t></is></c>' if inline else f'<c r="{r}" t="s"><v>{words.index(w)}</v></c>'  # noqa: E731
    cells = ['<row r="1">' + "".join(word(f"{c}1", h) for c, h in zip("BCDE", header)) + "</row>"]
    for n, (when, stage) in enumerate(rows, start=2):
        cells.append(f'<row r="{n}"><c r="A{n}"><v>{n - 2}</v></c><c r="B{n}"><v>{when}</v></c>{word(f"C{n}", stage)}<c r="D{n}"><v>{n - 1}</v></c></row>')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        if not inline:
            z.writestr("xl/sharedStrings.xml", f'<sst xmlns="{main}">' + "".join(f"<si><t>{w}</t></si>" for w in words) + "</sst>")
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{main}"><sheetData>{"".join(cells)}</sheetData></worksheet>')
    return buf.getvalue()


@pytest.mark.parametrize("inline", [False, True])
def test_the_scoring_sheet_gives_whole_seconds_of_wall_time_and_the_formats_stages(inline):
    got = aauwss.stages_sheet(sheet([(45009.980555555558, "Wake"), (45009.980902777781, "N3"), (45009.98125, "Missing")], inline=inline), "S01")
    assert [w for w, _ in got] == [datetime(2023, 3, 24, 23, 32, 0), datetime(2023, 3, 24, 23, 32, 30), datetime(2023, 3, 24, 23, 33, 0)]
    assert [s for _, s in got] == ["wake", "n3", "unknown"]
    with pytest.raises(Refused, match="stage 'N4'"):
        aauwss.stages_sheet(sheet([(45009.98, "N4")]), "S01")
    with pytest.raises(Refused, match="columns"):
        aauwss.stages_sheet(sheet([(45009.98, "N1")], header=("Time", "Stage", "Epoch", "Subject")), "S01")


def test_empatica_files_are_stamped_from_their_start_and_rate_and_beats_at_their_closing_beat():
    start, rate, values = aauwss.e4_rate_file("1679692444.000000, 1679692444.000000, 1679692444.000000\n32.000000, 32.000000, 32.000000\n1,2,3\n4,5,6\n", "ACC.csv")
    assert start == 1679692444 * 10**6 and rate == 32 and values.tolist() == [[1, 2, 3], [4, 5, 6]]
    assert aauwss.e4_stamps(start, 64, 3).tolist() == [start, start + 15625, start + 31250]
    t, ms = aauwss.e4_beats("1679692444.000000, IBI\n54.640625,0.421875\n55.031250,0.390625\n", "IBI.csv")
    assert t.tolist() == [1679692498640625, 1679692499031250] and ms.tolist() == [421.875, 390.625]
    with pytest.raises(Refused, match="IBI"):
        aauwss.e4_beats("1679692444.0\n1,2\n", "IBI.csv")


def beats_us(rr_ms) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(np.round(np.asarray(rr_ms) * 1000).astype(np.int64))])


def test_rmssd_is_the_root_mean_square_of_normal_neighbours_differences_and_a_bad_window_is_left_out():
    rr = np.tile([980.0, 1020.0], 150)  # every difference 40 ms
    starts, ends = np.array([0, 300_000_000]), np.array([300_000_000, 600_000_000])
    got, why = aauwss.rmssd(beats_us(rr), starts, ends)
    assert got[0] == pytest.approx(40.0) and why[0] is None and why[1] == "too few beats"
    noisy = rr.copy()
    noisy[::10] = 1600  # 10% of intervals far from the median
    got, why = aauwss.rmssd(beats_us(noisy), starts[:1], ends[:1])
    assert np.isnan(got[0]) and why == ["an irregular interval"]


def test_neighbours_must_share_a_beat_so_a_gap_in_the_bands_beats_is_not_a_difference():
    rr = np.tile([990.0, 1010.0], 40)
    closes = np.cumsum(np.round(rr * 1000)).astype(np.int64)
    closes[40:] += 5_000_000  # the band left beats out here: interval 40 does not open where 39 closed
    got, _ = aauwss.rmssd_of_intervals(closes, rr, np.array([0]), np.array([300_000_000]))
    assert got[0] == pytest.approx(20.0)
    slow = np.round(closes * (1 - 1500e-6)).astype(np.int64)  # a band retimed onto the lab's clock
    assert aauwss.rmssd_of_intervals(slow, rr, np.array([0]), np.array([300_000_000]))[0][0] == pytest.approx(20.0)


def test_the_lowest_sustained_heart_rate_needs_five_minutes_in_a_row():
    per = np.array([60, 50, 50, np.nan, 50, 50, 55, 56, 57, 58, 59, 70.0])
    assert aauwss.lowest_sustained(per) == pytest.approx(np.mean([50, 50, 55, 56, 57]))
    assert np.isnan(aauwss.lowest_sustained(per[:4]))


def test_the_adapters_rules_are_the_references_on_a_clean_night():
    rng = np.random.default_rng(1)
    rr = 900 + rng.normal(0, 25, 2400) + 120 * np.sin(np.arange(2400) / 400)
    b = beats_us(rr)
    starts = np.arange(0, b[-1] - 300_000_000, 300_000_000)
    ref, _ = aauwss.rmssd(b, starts, starts + 300_000_000)
    got = ppg_hr.rmssd_of(b / 1e6, starts / 1e6, 300.0)
    assert np.isfinite(ref).sum() > 3 and got[np.isfinite(ref)] == pytest.approx(ref[np.isfinite(ref)])
    a, e = aauwss.minutes(0, int(b[-1]))
    per, _ = hr_from_beats(b, a, e)
    assert ppg_hr.lowest_sustained(b / 1e6, 0.0, e[-1] / 1e6) == pytest.approx(aauwss.lowest_sustained(per))


def test_a_long_night_is_read_in_pieces_and_gives_the_beats_it_would_whole():
    hz = 64
    t = np.arange(int(4 * 3600 * hz)) / hz
    ppg = np.sin(2 * np.pi * (0.9 * t + 0.05 * np.sin(t / 50)))

    def find(x, hz):
        return np.flatnonzero((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:])) / hz + 1 / hz
    whole = find(ppg, hz)
    got = ppg_hr.beats_in_pieces(find, ppg, hz)
    assert len(ppg_hr.pieces(len(ppg) / hz)) == 8 and np.array_equal(got, whole)
    assert ppg_hr.pieces(2.5 * 3600) == [(0.0, np.inf, 0.0, 2.5 * 3600)]


def test_light_is_brought_down_by_bin_means_and_onto_the_hrs3300s_counts():
    assert ppg_hr.bin_means(np.arange(64.0), 64, 10).tolist() == [3.0, 9.5, 16.0, 22.5, 28.5, 35.0, 41.5, 48.0, 54.5, 60.5]
    assert np.array_equal(ppg_hr.bin_means(np.arange(50.0), 25, 25), np.arange(50.0))
    t = np.arange(600) / 10
    hrs = ppg_hr.hrs_counts(1e6 + 4000 * np.sin(2 * np.pi * 1.2 * t))
    assert hrs.dtype == np.uint16 and abs(int(np.median(hrs)) - ppg_hr.HRS_MID) <= 1
    assert np.median(np.abs(np.diff(hrs.astype(float)))) == pytest.approx(ppg_hr.HRS_STEP, abs=0.5)
    assert np.array_equal(ppg_hr.hrs_counts(np.full(30, 7.0)), np.full(30, ppg_hr.HRS_MID))


def test_beat_rates_take_the_mean_rate_of_the_beats_closing_in_each_window():
    beats = np.array([0.0, 1.0, 2.0, 2.5, 3.0, 10.0])
    got = ppg_hr.beat_rates(beats, np.array([0.0, 2.0, 20.0]), 2.0)
    assert got[0] == pytest.approx(60.0) and got[1] == pytest.approx(100.0) and np.isnan(got[2])


def test_the_bands_own_answers_by_the_tasks_rules():
    grid = SimpleNamespace(t=np.array([0.0, 300.0]), end=np.array([300.0, 600.0]))
    closes = beats_us(np.tile([980.0, 1020.0], 150))[1:]
    got = extract.rmssd_windows(closes, {"ms": np.tile([980.0, 1020.0], 150)}, grid, {})
    assert got[0] == pytest.approx(40.0) and np.isnan(got[1])
    t = np.arange(0, 600) * 1_000_000
    hr = np.where((t >= 120_000_000) & (t < 420_000_000), 50.0, 60.0)
    night = SimpleNamespace(t=np.array([0.0]), end=np.array([600.0]))
    assert extract.lowest_of_minutes(t, {"value": hr}, night, {}) == [pytest.approx(50.0)]
    assert extract.lowest_of_minutes(t[:200], {"value": hr[:200]}, night, {}) == [None]


def test_the_bands_clock_is_fitted_as_a_line_and_its_stamps_moved_onto_the_psgs():
    rng = np.random.default_rng(3)
    ref = np.cumsum(rng.normal(1_000_000, 40_000, 25_000)).astype(np.int64)
    origin = int(ref[0])
    kept = ref[rng.random(len(ref)) > 0.3]
    band = kept + np.round(4_000_000 + 1500 * (kept - origin) / 1e6 + rng.normal(0, 8_000, len(kept))).astype(np.int64)
    at0, slope, used, _ = aauwss.band_clock(ref, band, origin)
    assert abs(at0 - 4_000_000) < 30_000 and abs(slope - 1500) < 10 and used >= 30
    back = aauwss.retime(band, at0, slope, origin)
    assert np.median(np.abs(back - kept)) < 30_000
    with pytest.raises(Refused, match="clear of chance"):
        aauwss.band_clock(ref, np.sort(rng.integers(ref[0], ref[-1], 5000)), origin)


@pytest.mark.skipif(not (DATA / "recordings" / "aauwss-2025").is_dir(), reason="aauwss-2025 recordings not held (set SELFTRIALS_BENCH_DATA)")
def test_every_held_recording_checks_as_format_0_2_with_a_reference_for_each_night_measure():
    from bodydata import recording

    folders = sorted(p for p in (DATA / "recordings" / "aauwss-2025").iterdir() if p.is_dir() and not p.name.startswith("."))
    assert len(folders) == 13
    for f in folders:
        assert recording.check(f) == []
        rec = recording.open(f)
        assert {s["id"] for s in rec.streams(device="psg")} >= {"psg.ecg", "psg.r-peaks", "psg.rmssd", "psg.resting-hr", "psg.stages"}
        assert rec.description["references"]["hrv"] == "psg"
        fit = next(c for c in rec.description["clocks"] if c["id"] == "e4")["fit"]
        assert fit["stretches"] >= 6 and abs(fit["drift_ppm"]) < 2000
