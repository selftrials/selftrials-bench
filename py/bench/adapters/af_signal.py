"""Adapter: atrial fibrillation (AF) or not in each window or recording, from the light signal (PPG) or a single-lead
ECG itself, by two published networks with their authors' own weights.

SIAMAF runs SiamAF (Guo et al. 2023, chengstark/SiamAF, MIT): one ResNet-34 trained on bedside ECG and PPG together,
which reads either alone as 2,400 samples spanning 30 seconds. As its model card does, an ECG is first band-pass
filtered (first-order Butterworth, 0.67 to 40 Hz, one forward pass), then any signal is resampled to 2,400 samples by
FFT and scaled to between 0 and 1; the class with the larger output is the answer. A window takes its own 30 seconds;
a whole recording is read in 30-second pieces from its start, the last ending at its end, and is AF where the mean of
the pieces' AF probabilities passes a half. Under 30 seconds, a gap, or a flat signal: no answer.

DEEPBEAT runs DeepBeat (Torres-Soto and Ashley 2020, AshleyLab/deepbeat, GPL-3.0), the multi-task network the authors
fine-tuned after pretraining (deepbeat.h5), which reads 25 seconds of wrist light at 32 a second. Its paper scales each
window to [0, 1] and downsamples by four from 128 a second; it names a band-pass filter without its band, so none is
added here. Each 30-second window's first 25 seconds are resampled to 32 a second (polyphase) and scaled to [0, 1];
the rhythm output's larger class is the answer, whatever its quality output says."""

import functools

import numpy as np

SIAMAF_N, SIAMAF_S, DEEPBEAT_HZ, DEEPBEAT_S = 2400, 30.0, 32, 25
SRC = "/bench/src"


def _scaled(x: np.ndarray) -> np.ndarray | None:
    lo, hi = float(np.min(x)), float(np.max(x))
    return None if not np.all(np.isfinite(x)) or hi <= lo else (x - lo) / (hi - lo)


def _signal(view) -> tuple[str, float, np.ndarray, np.ndarray]:
    """The view's one signal (ppg or ecg), its rate, its samples on the even grid and where that grid has a gap."""
    names = [n for n in ("ppg", "ecg") if view.has(n)]
    if len(names) != 1:
        raise ValueError(f"the view should hold one of ppg or ecg, and holds {', '.join(view.signals) or 'nothing'}")
    rate, chans, gap = view.even(names[0])
    if len(chans) != 1:
        raise ValueError(f"{names[0]} has {len(chans)} channels; these networks read one")
    return names[0], rate, next(iter(chans.values())), gap


def _pieces(t: float, end: float, rate: float, width: float) -> list[tuple[int, int]]:
    """[start, stop) sample indices of 30-second pieces covering [t, end): from t, the last ending at end."""
    n, w = int(np.floor((end - t) * rate + 1e-6)), int(round(width * rate))  # whole samples: a span ends between two
    if n < w:
        return []
    starts = list(range(0, n - w + 1, w))
    if starts[-1] + w < n:
        starts.append(n - w)
    a = int(round(t * rate))
    return [(a + s, a + s + w) for s in starts]


def _siamaf_input(kind: str, rate: float, x: np.ndarray) -> np.ndarray | None:
    from scipy.signal import butter, lfilter, resample

    if not np.all(np.isfinite(x)):
        return None
    if kind == "ecg":
        b, a = butter(1, [0.67 / (rate / 2), 40 / (rate / 2)], btype="band")
        x = lfilter(b, a, x)
    return _scaled(resample(x, SIAMAF_N))


@functools.cache
def _siamaf_model():
    import sys
    from collections import OrderedDict

    import torch

    torch.set_num_threads(2)
    sys.path.insert(0, f"{SRC}/proposed")
    from resnet1d import Res34SimSiam

    state = torch.load(f"{SRC}/proposed/saved_models/final_model.pt", map_location="cpu", weights_only=True)
    model = Res34SimSiam(512, 128, single_source_mode=True)
    model.load_state_dict(OrderedDict((k.removeprefix("module."), v) for k, v in state.items()))
    return model.eval()


def siamaf_af(model, batch: list[np.ndarray]) -> np.ndarray:
    """Each 2,400-sample input's probability of AF (class 1)."""
    import torch

    if not batch:
        return np.zeros(0)
    with torch.no_grad():
        x = torch.tensor(np.stack(batch)[:, None, :], dtype=torch.float32)
        return torch.softmax(model(x, x)[-1], dim=1)[:, 1].numpy()


def siamaf(view, at) -> list[float]:
    kind, rate, x, gap = _signal(view)
    model = _siamaf_model()
    out = []
    for t, end in zip(np.asarray(at.t, float), np.asarray(at.end, float)):
        pieces = _pieces(t, end, rate, SIAMAF_S)
        if not pieces or any(a < 0 or b > len(x) or gap[a:b].any() for a, b in pieces):
            out.append(float("nan"))
            continue
        batch = [_siamaf_input(kind, rate, x[a:b]) for a, b in pieces]
        if any(p is None for p in batch):
            out.append(float("nan"))
            continue
        out.append(float(np.mean(siamaf_af(model, batch)) > 0.5))
    return out


def deepbeat(view, at) -> list[float]:
    import tensorflow as tf
    from scipy.signal import resample_poly

    kind, rate, x, gap = _signal(view)
    if kind != "ppg":
        raise ValueError("DeepBeat reads a light signal only")
    model = tf.keras.models.load_model(f"{SRC}/deepbeat.h5", compile=False)
    batch, where = [], []
    out = [float("nan")] * len(at.t)
    for k, t in enumerate(np.asarray(at.t, float)):
        a = int(round(t * rate))
        b = a + int(round(DEEPBEAT_S * rate))
        if b > len(x) or gap[a:b].any():
            continue
        y = _scaled(resample_poly(x[a:b], DEEPBEAT_HZ, int(round(rate))))
        if y is not None:
            batch.append(y[: DEEPBEAT_HZ * DEEPBEAT_S])
            where.append(k)
    if batch:
        _, rhythm = model.predict(np.stack(batch)[:, :, None], verbose=0)
        for k, r in zip(where, np.argmax(rhythm, axis=1)):
            out[k] = float(r == 1)
    return out
