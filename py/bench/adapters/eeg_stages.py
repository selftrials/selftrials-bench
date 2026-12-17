"""Adapter: sleep stages from forehead EEG with YASA (Vallat and Walker 2021, BSD-3-Clause) and GSSC (Hanna and Flöel
2023, AGPL-3.0), each with the model its package ships.

STAGERS[<name>] is sleep-stages' view form, fn(view, at). The view's EEG on its even grid becomes an MNE Raw in volts
from the view's origin; each stager calls every 30 seconds from there in five stages, and each asked stretch takes the
call of the 30 seconds it starts at. N1 and N2 are answered light and N3 deep. YASA reads one channel, AF8: the
headband is referenced to the left mastoid, so AF8 against it is the nearest the headband has to the C4-M1 YASA was
trained on. GSSC reads both channels and takes its own vote over them, as its authors recommend for several."""

import numpy as np

EPOCH = 30
WORDS = {"W": "wake", "WAKE": "wake", "N1": "light", "N2": "light", "N3": "deep", "R": "rem", "REM": "rem"}
GSSC_CODES = {0: "wake", 1: "light", 2: "light", 3: "deep", 4: "rem"}


def raw_of(view, channels: list[str], pad: int = 0):
    """The view's EEG channels as an MNE Raw in volts; `pad` repeats the last sample that many times."""
    import mne

    if not view.has("eeg"):
        raise ValueError("this device gives no EEG")
    rate, chans, gap = view.even("eeg")
    if gap.any():
        raise ValueError(f"the EEG has {int(gap.sum())} samples in gaps; these stagers read one unbroken night")
    data = np.vstack([np.concatenate([chans[c], np.repeat(chans[c][-1:], pad)]) * 1e-6 for c in channels])
    return mne.io.RawArray(data, mne.create_info([c.upper() for c in channels], rate, "eeg"), verbose="error")


def lattice(at, called: int) -> np.ndarray:
    """Each asked stretch's index among the stager's 30-second calls from the origin."""
    index = np.round(np.asarray(at.t) / EPOCH).astype(int)
    if np.any(np.abs(index * EPOCH - np.asarray(at.t)) > 1e-6):
        raise ValueError("these stagers call 30-second stretches from the recording's start; the grid is not on that lattice")
    if index.max() >= called:
        raise ValueError(f"the stager called {called} stretches, the grid asks for stretch {index.max()}")
    return index


def yasa_stages(view, at) -> list[str]:
    import yasa

    hyp = yasa.SleepStaging(raw_of(view, ["af8"]), eeg_name="AF8").predict()
    called = [str(s) for s in getattr(hyp, "hypno", hyp)]
    return [WORDS[called[i]] for i in lattice(at, len(called))]


def gssc_stages(view, at) -> list[str]:
    from gssc.infer import EEGInfer

    stages, _, _ = EEGInfer(use_cuda=False).mne_infer(raw_of(view, ["af7", "af8"], pad=1), eeg=["AF7", "AF8"], eog=[])
    return [GSSC_CODES[int(stages[i])] for i in lattice(at, len(stages))]


STAGERS = {"yasa": yasa_stages, "gssc": gssc_stages}
