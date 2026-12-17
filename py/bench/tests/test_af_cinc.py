"""The 2017 challenge entries' adapter, outside its image: how a recording is cut, written as a WFDB record and read
back as an answer, and how the long-lived Octave and Python 3.5 processes are spoken to (no build, no models)."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]


def _adapter():
    spec = importlib.util.spec_from_file_location("af_cinc", ROOT / "py" / "bench" / "adapters" / "af_cinc.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _view(x: np.ndarray, gap: np.ndarray, rate: float = 300.0):
    return SimpleNamespace(signals={"ecg": {}}, has=lambda n: n == "ecg", even=lambda n: (rate, {"lead": x}, gap))


def test_a_span_is_its_whole_samples_and_none_outside_the_recording():
    af = _adapter()
    assert af.span(0, 30, 300, 9000) == (0, 9000)
    assert af.span(0, 9000 / 300 - 1e-7, 300, 9000) == (0, 8999)
    assert af.span(0, 30.01, 300, 9000) is None
    assert af.span(1, 1, 300, 9000) is None


def test_a_is_af_n_and_o_are_not_and_too_noisy_is_no_answer():
    af = _adapter()
    assert (af.af_of("A"), af.af_of("N"), af.af_of("O")) == (1.0, 0.0, 0.0)
    assert np.isnan(af.af_of("~"))
    with pytest.raises(RuntimeError, match="none of N, A, O or ~"):
        af.af_of("X")


def test_each_span_with_a_gap_or_a_nan_gets_no_answer_and_the_rest_are_asked():
    af = _adapter()
    x, gap = np.zeros(900), np.zeros(900, bool)
    asked = []
    at = SimpleNamespace(t=[0.0], end=[3.0])
    assert af._each(_view(x, gap), at, lambda s, r: asked.append((len(s), r)) or "A") == [1.0]
    assert asked == [(900, 300.0)]
    assert np.isnan(af._each(_view(x, np.r_[gap[:-1], True]), at, lambda s, r: "A")[0])
    assert np.isnan(af._each(_view(np.r_[x[:-1], np.nan], gap), at, lambda s, r: "A")[0])
    with pytest.raises(ValueError, match="one lead"):
        af.ecg_of(SimpleNamespace(signals={"ecg": {}}, has=lambda n: True, even=lambda n: (300.0, {"a": x, "b": x}, gap)))


def test_a_recording_is_written_as_the_challenge_wrote_its_records():
    af = _adapter()
    x = np.array([0.1, -0.127, 32.767, -0.001])
    head, data = af.wfdb_record(x, 300.0)
    adu = np.frombuffer(data, "<i2")
    assert adu.tolist() == [100, -127, 32767, -1]
    total = 100 - 127 + 32767 - 1
    assert head == f"r 1 300 4 05:05:15 1/05/2000 \r\nr.dat 16 1000/mV 16 0 100 {total - 65536 if total > 32767 else total} 0 ECG \r\n"
    with pytest.raises(ValueError, match="32.767"):
        af.wfdb_record(np.array([33.0]), 300.0)


def test_a_long_lived_process_answers_each_request_past_its_chatter_and_its_death_says_why(tmp_path):
    af = _adapter()
    echo = "import sys\nfor line in sys.stdin:\n    print('chatter'); print('@@' + line.strip(), flush=True)\n"
    p = af.Pipe([sys.executable, "-c", echo], str(tmp_path), "@@")
    assert p.ask("one") == "@@one" and p.ask("two") == "@@two"
    dies = af.Pipe([sys.executable, "-c", "import sys; sys.stderr.write('no models here\\n'); sys.exit(3)"], str(tmp_path), "@@")
    with pytest.raises(RuntimeError, match="no models here"):
        dies.read()


def test_the_entries_own_failures_reach_the_runner_as_not_answered(monkeypatch):
    af = _adapter()

    class NotAnswered(Exception):
        pass

    monkeypatch.setattr(sys.modules["__main__"], "NotAnswered", NotAnswered, raising=False)
    with pytest.raises(NotAnswered, match="preprocess_sub"):
        af.not_answered("preprocess_sub.m: index out of bound")
