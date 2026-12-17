"""ScientISST MOVE: made-up EDF+C files read in place, each file put on the chest's clock by the shared marks, written as
one recording per light sensor, and labelled only inside the marked activities."""

import io
import zipfile
from pathlib import Path

import numpy as np
import pytest

from selftrials_bench import score
from selftrials_bench.datasets import prepare, scientisst as sc
from selftrials_bench.files import Place, Refused, dataset_digest, sha256_file
from test_bench import pinned, write_task

SUBJECTS = "Subject Code,Age,Sex,Clinical History\nAA11,24,M,Nothing to report.\nBB22,31,F,Nothing to report.\n"


def edf(start_s: int, channels: dict[str, tuple[int, np.ndarray]], marks: list[tuple[float, float, str]], tail: int = 0) -> bytes:
    """An EDF+C file of 1-second records: each channel (rate, physical values in -1 to 1) stored as 16-bit numbers,
    the marks as annotations in the first record, and `tail` stray bytes after the last record."""
    seconds = min(len(v) // r for r, v in channels.values())
    labels = [*channels, "EDF Annotations"]
    nsamp = [r for r, _ in channels.values()] + [60]
    ns = len(labels)
    head = (b"0".ljust(8) + b"X".ljust(80) + b"Startdate 01-JAN-2000".ljust(80) + b"01.01.00"
            + f"{start_s // 3600:02d}.{start_s // 60 % 60:02d}.{start_s % 60:02d}".encode() + str(256 * (ns + 1)).encode().ljust(8)
            + b"EDF+C".ljust(44) + str(seconds).encode().ljust(8) + b"1".ljust(8) + str(ns).encode().ljust(4))
    cols = lambda vals: b"".join(str(v).encode().ljust(8) for v in vals)  # noqa: E731
    head += (b"".join(x.encode().ljust(16) for x in labels) + b" " * 80 * ns + b" " * 8 * ns + cols([-1] * ns) + cols([1] * ns)
             + cols([-32768] * ns) + cols([32767] * ns) + b" " * 80 * ns + cols(nsamp) + b" " * 32 * ns)
    body = b""
    for r in range(seconds):
        for rate, v in channels.values():
            body += np.round((v[r * rate:(r + 1) * rate] + 1) / 2 * 65535 - 32768).astype("<i2").tobytes()
        tal = f"+{r}\x14\x14\x00".encode() + (b"".join(f"+{on}\x15{d}\x14{t}\x14\x00".encode() for on, d, t in marks) if r == 0 else b"")
        body += tal.ljust(120, b"\x00")
    return head + body + b"\x00" * tail


def pulse(rate: int, seconds: int, bpm: float, lag_s: float = 0.0) -> np.ndarray:
    t = np.arange(rate * seconds) / rate
    return 0.5 * np.sin(2 * np.pi * bpm / 60 * (t - lag_s))


def subject(code: str, finger: bool = True, band: bool = True) -> dict[str, bytes]:
    """Chest at 00:00:10, finger at 00:00:08 and the band at 00:00:00, marks placing the finger 1.6 s and the band
    10.3 s behind the chest; a walk from 10 s to 50 s on the chest's clock."""
    out = {f"{sc.PREFIX}{code}/scientisst_chest.edf": edf(10, {"ecg:gel": (500, pulse(500, 60, 60)), "ecg:dry": (500, pulse(500, 60, 60))},
                                                           [(0.0, 5.0, "baseline"), (10.0, 40.0, "walk_before")])}
    if finger:
        out[f"{sc.PREFIX}{code}/scientisst_forearm.edf"] = edf(8, {"ppg:finger": (500, pulse(500, 64, 60))},
                                                               [(0.4, 5.0, "baseline"), (10.4, 40.0, "walk_before")])
    if band:
        acc = (32, np.zeros(32 * 72))
        out[f"{sc.PREFIX}{code}/empatica.edf"] = edf(0, {"acc_e4:x": acc, "acc_e4:y": acc, "acc_e4:z": acc, "ppg:wrist": (64, pulse(64, 72, 60))},
                                                     [(10.3, 5.0, "baseline"), (20.3, 40.0, "walk_before")], tail=100)
    return out


def tree(tmp: Path) -> tuple[Place, dict]:
    place = Place(tmp / "repo", tmp / "data")
    members = {f"{sc.PREFIX}subject-info.csv": SUBJECTS.encode(), **subject("AA11"), **subject("BB22", finger=False)}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    raw = place.raw(sc.DATASET)
    raw.mkdir(parents=True)
    (raw / sc.ARCHIVE).write_bytes(buf.getvalue())
    files = [{"path": sc.ARCHIVE, "sha256": sha256_file(raw / sc.ARCHIVE), "bytes": len(buf.getvalue())}]
    ds = {"id": sc.DATASET, "download": "https://example.org/", "people": 2, "files": files, "members": pinned(members),
          "digest": dataset_digest(files)}
    write_task(place.bench, {"id": "heart-rate-activity", "gives": "heart-rate", "measure": "heart-rate", "at": {"kind": "windows", "width_s": 8, "step_s": 2},
                             "metric": {"id": "mae-bpm", "name": "Mean error"}, "datasets": [ds]})
    return place, ds


def ticks(ecg: np.ndarray) -> np.ndarray:
    return np.arange(250, len(ecg), 500)  # one beat a second, as the made-up pulse has


def test_each_light_sensor_is_its_own_recording_on_the_chest_clock(tmp_path):
    place, ds = tree(tmp_path)
    sc.convert(place.raw(sc.DATASET), place.recordings(sc.DATASET), ds, say=lambda *_: None, detect=ticks)
    from bodydata import recording

    found = sorted(p.name for p in place.recordings(sc.DATASET).iterdir())
    assert found == ["AA11-finger", "AA11-wrist", "BB22-wrist"]
    finger, wrist = (recording.open(place.recordings(sc.DATASET) / k) for k in ("AA11-finger", "AA11-wrist"))
    assert finger.description["person"]["pseudonym"] == wrist.description["person"]["pseudonym"] == "AA11"
    first = lambda rec, sid: rec.table(sid)["t"].cast("int64").to_numpy()[0] - sc.DAY0_US  # noqa: E731
    assert first(finger, f"{sc.FINGER}.ppg") == 8_000_000 + 1_600_000 and first(wrist, f"{sc.BAND}.bvp") == -300_000
    assert {d["id"]: d["placement"]["site"] for d in finger.description["devices"]}[sc.FINGER] == "finger"
    assert {d["id"]: d["placement"]["site"] for d in wrist.description["devices"]}[sc.BAND] == "wrist"
    assert f"{sc.BAND}.motion" in {s["id"] for s in wrist.streams()} and len(finger.streams(device=sc.FINGER)) == 1


def test_labels_fall_inside_the_marks_and_people_are_counted_once(tmp_path):
    place, ds = tree(tmp_path)
    sc.convert(place.raw(sc.DATASET), place.recordings(sc.DATASET), ds, say=lambda *_: None, detect=ticks)
    prepare.prepare(place, "heart-rate-activity", say=lambda *_: None)
    labels = place.labels("heart-rate-activity", sc.DATASET)
    rows = (labels / "AA11-wrist.csv").read_text().splitlines()[1:]
    keys = [float(r.split(",")[0]) for r in rows]
    assert (min(keys), max(keys), len(keys)) == (10.0, 42.0, 17)  # the walk, 10 s to 50 s from the first mark; baseline is too short
    assert all(abs(float(r.split(",")[1]) - 60) < 1e-6 for r in rows)
    assert sorted(p.stem for p in labels.glob("*.csv")) == ["AA11-finger", "AA11-wrist", "BB22-wrist"]


def test_scoring_sums_a_persons_recordings_before_resampling():
    rows = {"AA11-finger": np.array([2.0, 4.0]), "AA11-wrist": np.array([1.0, 1.0]), "BB22-wrist": np.array([3.0, 3.0])}
    who = {"AA11-finger": "AA11", "AA11-wrist": "AA11", "BB22-wrist": "BB22"}
    got = score.by_person(rows, who)
    assert list(got) == ["AA11", "BB22"] and got["AA11"].tolist() == [3.0, 5.0]
    assert score.by_person(rows, {}) is not rows and all(score.by_person(rows, {})[k] is v for k, v in rows.items())


def test_a_file_that_is_not_continuous_or_holds_an_extra_record_is_refused():
    good = edf(0, {"ppg:finger": (500, pulse(500, 3, 60))}, [])
    sc.Edf(good + b"\x00" * 100, "made up")
    with pytest.raises(Refused, match="EDF\\+C"):
        sc.Edf(good.replace(b"EDF+C", b"EDF+D", 1), "made up")
    with pytest.raises(Refused, match="header gives 3 records"):
        sc.Edf(good + b"\x00" * 2000, "made up")


def test_marks_that_disagree_from_one_to_the_next_are_refused():
    chest = sc.Edf(edf(10, {"ecg:gel": (500, pulse(500, 3, 60))}, [(0.0, 1.0, "a"), (2.0, 1.0, "b")]), "c")
    other = sc.Edf(edf(8, {"ppg:finger": (500, pulse(500, 3, 60))}, [(0.4, 1.0, "a"), (2.5, 1.0, "b")]), "f")
    with pytest.raises(Refused, match="apart from the chest's"):
        sc.shift_onto(chest, other, "f")
    lone = sc.Edf(edf(8, {"ppg:finger": (500, pulse(500, 3, 60))}, []), "f")
    assert sc.shift_onto(chest, lone, "f") == (0.0, 0)
