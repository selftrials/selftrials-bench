"""BOAS's converter on a made-up night written as the dataset writes one (two EDFs and two BIDS events files): the
stage codes, the belts' breathing rate and its flat-belt rule, each person's first night, and the EDFs fetched for a
night removed once it is written."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
from bodydata import measures, recording

from selftrials_bench.datasets import boas
from selftrials_bench.extract import carried
from selftrials_bench.runner import only_signals
from selftrials_bench.files import Refused

RATE = 256
BASE = "sub-1/eeg/sub-1_task-Sleep_acq-"


def edf(path: Path, signals: dict[str, np.ndarray], ranges: dict[str, tuple[float, float]], start=("15.03.23", "23.10.00")) -> None:
    """An EDF of one-second records at 256 a second, each signal scaled into 16 bits across its physical range."""
    names, ns = list(signals), len(signals)
    seconds = len(next(iter(signals.values()))) // RATE

    def cells(values, width):
        return "".join(str(v).ljust(width)[:width] for v in values)
    head = ("0".ljust(8) + "X".ljust(80) + "X".ljust(80) + start[0] + start[1] + str(256 * (ns + 1)).ljust(8) + "".ljust(44)
            + str(seconds).ljust(8) + "1".ljust(8) + str(ns).ljust(4))
    lo, hi = [ranges[n][0] for n in names], [ranges[n][1] for n in names]
    head += (cells(names, 16) + cells([""] * ns, 80) + cells(["uV"] * ns, 8) + cells(lo, 8) + cells(hi, 8)
             + cells([-32768] * ns, 8) + cells([32767] * ns, 8) + cells([""] * ns, 80) + cells([RATE] * ns, 8) + cells([""] * ns, 32))
    digital = [np.round(-32768 + (signals[n] - ranges[n][0]) * 65535 / ((ranges[n][1] - ranges[n][0]) or 1)).astype("<i2") for n in names]
    blocks = np.stack([d.reshape(seconds, RATE) for d in digital], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(head.encode("ascii") + blocks.tobytes())


def events(path: Path, hum: list[str], ai: list[str]) -> None:
    rows = [f"{30 * i}\t30\t{7680 * i + 1}\t{7680 * (i + 1)}\t0\t{h}\t{a}" for i, (h, a) in enumerate(zip(hum, ai))]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("onset\tduration\tbegsample\tendsample\toffset\tstage_hum\tstage_ai\n" + "\n".join(rows) + "\n")


def pin(raw: Path, rel: str) -> dict:
    return {"path": rel, "sha256": hashlib.sha256((raw / rel).read_bytes()).hexdigest(), "bytes": (raw / rel).stat().st_size,
            "url": "https://example.invalid/" + rel, "after": "convert"}


@pytest.fixture
def night(tmp_path: Path) -> tuple[Path, dict]:
    """sub-1's four 30-second stretches with both EDFs held, as a breathing night; sub-2 is the same person's second night."""
    raw, n = tmp_path / "raw", 4 * 30 * RATE
    wave = 100 * np.sin(np.arange(n) * 2 * np.pi / RATE)
    edf(raw / f"{BASE}headband_eeg.edf", {"HB_1": wave, "HB_2": -wave, "HB_PULSE": wave / 10},
        {"HB_1": (-400, 400), "HB_2": (-400, 400), "HB_PULSE": (-50, 50)})
    edf(raw / f"{BASE}psg_eeg.edf", {"PSG_THOR": wave, "PSG_ABD": wave, "PSG_PULSE": np.zeros(n)},
        {"PSG_THOR": (-400, 400), "PSG_ABD": (-400, 400), "PSG_PULSE": (0, 0)})
    events(raw / f"{BASE}psg_events.tsv", ["0", "2", "3", "8"], ["0", "1", "4", "-2"])
    events(raw / f"{BASE}headband_events.tsv", ["0", "2", "3", "8"], ["0", "1", "4", "-2"])
    (raw / "participants.tsv").write_text("participant_id\tage\tsex\tbmi\tpid\nsub-1\t27\tF\t19.8\t89\nsub-2\t27\tF\t19.8\t89\n")
    ds = {"id": "boas-2024", "files": [pin(raw, f"{BASE}headband_eeg.edf"), pin(raw, f"{BASE}psg_eeg.edf")]}
    return raw, ds


def every_four_seconds(x: np.ndarray, rate: float) -> tuple[np.ndarray, np.ndarray]:
    return np.arange(0, len(x), 4 * int(rate)), np.asarray(x, float)


def test_an_edf_is_read_in_its_units_from_its_own_start(night):
    raw, _ = night
    got, start, ranges = boas.edf_signals(raw / f"{BASE}psg_eeg.edf", ("PSG_THOR", "PSG_SPO2"))
    assert set(got) == {"PSG_THOR"} and got["PSG_THOR"][1] == RATE
    assert start.isoformat() == "2023-03-15T23:10:00" and ranges["PSG_PULSE"] == 0
    assert np.allclose(got["PSG_THOR"][0][:RATE], 100 * np.sin(np.arange(RATE) * 2 * np.pi / RATE), atol=0.02)


def test_stage_codes_become_words_and_a_gap_is_refused(tmp_path: Path):
    events(tmp_path / "e.tsv", ["0", "1", "2", "3", "4", "8", "-2"], ["0"] * 7)
    assert boas.read_events(tmp_path / "e.tsv", "stage_hum") == ["wake", "n1", "n2", "n3", "rem", "unknown", "unknown"]
    events(tmp_path / "e.tsv", ["5"], ["0"])
    with pytest.raises(Refused, match="does not list"):
        boas.read_events(tmp_path / "e.tsv", "stage_hum")
    (tmp_path / "e.tsv").write_text("onset\tduration\tstage_hum\n0\t30\t0\n60\t30\t0\n")
    with pytest.raises(Refused, match="back to back"):
        boas.read_events(tmp_path / "e.tsv", "stage_hum")


def test_belts_count_only_where_they_agree_and_a_dead_belt_gives_no_night():
    rate, minutes = 16.0, 3
    a = np.r_[np.arange(0, 60, 4), 60 + np.arange(0, 60, 4), 120 + np.arange(0, 60, 2)] * rate
    b = np.r_[np.arange(0, 60, 4), 60 + np.arange(0, 60, 3), 120 + np.arange(0, 60, 2)] * rate
    loud = 50 * np.sin(np.arange(int(minutes * 60 * rate)))
    fixed = iter([(a.astype(int), loud), (b.astype(int), loud)])
    got = boas.breathing_reference(loud, loud, rate, minutes, peaks=lambda x, r: next(fixed))
    assert got[0] == pytest.approx(15) and np.isnan(got[1]) and got[2] == pytest.approx(30)
    quiet = np.r_[loud[: int(60 * rate)], np.zeros(int(120 * rate))]
    fixed = iter([(a.astype(int), loud), (a.astype(int), quiet)])
    assert boas.breathing_reference(loud, quiet, rate, minutes, peaks=lambda x, r: next(fixed)) is None


def test_each_person_counts_once_on_their_first_night(night):
    raw, _ = night
    (raw / "participants.tsv").write_text("participant_id\tsex\tpid\nsub-3\tM\t7\nsub-1\tF\t89\nsub-10\tM\t7\nsub-2\tF\t89\n")
    assert boas.people(raw) == ["sub-1", "sub-3"]


def test_a_night_is_written_and_its_fetched_edfs_removed(night, tmp_path: Path):
    raw, ds = night
    boas.convert(raw, tmp_path / "out", ds, say=lambda *_: None, only=["sub-1"], peaks=every_four_seconds)
    rec = recording.open(tmp_path / "out" / "sub-1")
    assert rec.table("psg.stages")["stage"].to_pylist() == ["wake", "n2", "n3", "unknown"]
    assert rec.table("bitbrain-ikon-sleep.stages")["stage"].to_pylist() == ["wake", "n1", "rem", "unknown"]
    assert rec.table("bitbrain-ikon-sleep.eeg").column_names == ["t", "af7", "af8"]
    assert rec.table("psg.breathing-rate")["value"].to_pylist() == [15.0, 15.0]
    assert rec.description["session"]["tz_offset_min"] == 60 and rec.description["session"]["start"] == "2023-03-15T22:10:00.000000Z"
    assert "bitbrain-ikon-sleep.ppg" in tables_of(rec) and "finger-oximeter.ppg" not in tables_of(rec)
    assert not (raw / f"{BASE}headband_eeg.edf").exists() and not (raw / f"{BASE}psg_eeg.edf").exists()
    assert (raw / f"{BASE}psg_events.tsv").exists()


def test_a_stretch_the_headband_left_unscored_takes_its_last_stage():
    assert carried([None, "rem", None, None, "wake"]) == (["rem", "rem", "rem", "rem", "wake"], 3)
    assert carried([None, None]) == ([None, None], 0)


def test_an_eeg_stager_gets_a_view_without_the_light_signal(night, tmp_path: Path):
    raw, ds = night
    boas.convert(raw, tmp_path / "out", ds, say=lambda *_: None, only=["sub-1"], peaks=every_four_seconds)
    view = measures.build_view(recording.open(tmp_path / "out" / "sub-1"), "sleep-stages", "bitbrain-ikon-sleep")
    assert set(view.signals) == {"eeg", "ppg"}
    kept = only_signals(view, ["eeg"])
    assert list(kept.signals) == ["eeg"] and {k.split(".")[0] for k in kept.arrays} == {"eeg"}


def tables_of(rec) -> set[str]:
    return {s["id"] for s in rec.description["streams"]}
