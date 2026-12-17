"""Adapter: energy spent each minute, in kcal, from heart rate or from raw acceleration and the person's own body.

KEYTEL is Keytel and colleagues' heart rate equation (J Sports Sci 2005;23(3):289-297, the form without VO2max),
written here from the paper, on beats NeuroKit2 finds in the light signal where the view holds no heart rate or beat
intervals. HILDEBRAND[linear] and HILDEBRAND[nonlinear] source accelEE's own R files at the pinned commit (Hibbing,
MIT): Hildebrand and colleagues' 2014 linear equations and Ellingson and colleagues' 2017 power curve, both on each
second's ENMO. accelEE answers kcal per kilogram per minute; the answer here is that times the person's
mass. Each is energy's view form, fn(view, at); a minute with no answer is NaN, as the measure allows. ACTIVE[linear]
and ACTIVE[nonlinear] are active-minutes' view form on the same per-second answers: the span's whole minutes whose
energy is at least 3 METs, one MET being 1 kcal per kg an hour, the reference's own definition.
"""

import os
import subprocess
import tempfile

import numpy as np

SRC = "/bench/src/R"
KJ_PER_KCAL = 4.184
LUSK_085 = 4.862  # kcal per litre of oxygen at an exchange ratio of 0.85 (Lusk), PAutilities' value for accelEE's default
MEN = (-55.0969, 0.6309, 0.1988, 0.2017)  # Keytel 2005, kJ/min: constant, heart rate, mass in kg, age in years
WOMEN = (-20.4022, 0.4472, -0.1263, 0.074)
MIN_HR_S = 30  # of a minute's 60, the heart rate must give at least this many seconds


def body(view) -> tuple[str | None, float | None, float | None]:
    """The person's sex, mass in kg and age in years, the middle of their age band (40-44 gives 42)."""
    p = view.person
    band = str(p.get("age_band") or "")
    lo, _, hi = band.partition("-")
    age = (float(lo) + float(hi)) / 2 if lo.isdigit() and hi.isdigit() else None
    mass = p.get("mass_kg")
    return p.get("sex"), float(mass) if mass else None, age


def heart_rate(view) -> tuple[np.ndarray, np.ndarray] | None:
    """Heart rate stamped at each reading or beat: the view's own, its beat intervals, or the beats NeuroKit2's
    ppg_process finds at its defaults in the light signal, an interval across a gap in the light left out."""
    if view.has("hr"):
        t, cols = view.stamped("hr")
        return t, cols["value"].astype(float)
    if view.has("beats"):
        t, cols = view.stamped("beats")
        return t, 60_000.0 / next(iter(cols.values())).astype(float)
    if not view.has("ppg"):
        return None
    import neurokit2 as nk

    rate, chans, gap = view.even("ppg")
    info = view.signals["ppg"]["channels"]
    light = np.asarray(chans[next((c["name"] for c in info if c.get("light") == "green"), info[0]["name"])], float)
    peaks = np.asarray(nk.ppg_process(light, sampling_rate=rate)[1]["PPG_Peaks"], int)
    gaps = np.cumsum(gap)
    whole = (gaps[peaks[1:]] == gaps[peaks[:-1]]) & ~np.asarray(gap, bool)[peaks[:-1]]
    return peaks[1:][whole] / rate, 60.0 * rate / np.diff(peaks)[whole]


def keytel(view, at) -> list[float]:
    """Each minute's mean heart rate in Keytel's equation for the person's sex, mass and age; below zero is zero."""
    sex, mass, age = body(view)
    n = len(at.t)
    if sex not in ("female", "male") or mass is None or age is None or (rated := heart_rate(view)) is None:
        print(f"no answer: needs sex, mass, age and heart rate, and has sex={sex}, mass={mass}, age={age}, "
              f"heart rate={any(view.has(s) for s in ('hr', 'beats', 'ppg'))}")
        return [float("nan")] * n
    t, hr = rated
    c, k_hr, k_mass, k_age = MEN if sex == "male" else WOMEN
    out = []
    for a, b in zip(np.asarray(at.t), np.asarray(at.end)):
        inside = (t > a) & (t <= b) & np.isfinite(hr) & (hr > 0)
        if inside.sum() < MIN_HR_S * (b - a) / 60:
            out.append(float("nan"))
            continue
        kj = c + k_hr * hr[inside].mean() + k_mass * mass + k_age * age
        out.append(max(kj, 0.0) / KJ_PER_KCAL)
    return out


R = """
library(magrittr)
for (f in c('globals.R', 'zz_utils.R', 'predict_model.R', 'vo2_EE.R', 'generic_features.R', 'Hildebrand.R'))
  eval(parse(text = gsub('PAutilities::', '', readLines(file.path('{src}', f)))), envir = globalenv())
get_kcal_vo2_conversion <- function(RER, method) {{ stopifnot(RER == 0.85, method == 'Lusk'); {lusk} }}
epoch_length_sec <- function(timestamps, digits) round(stats::median(diff(as.numeric(timestamps))), digits)
v <- matrix(readBin('{data}', 'double', n = {count}, size = 4), ncol = 3, byrow = TRUE)
d <- data.frame(Timestamp = as.POSIXct((seq_len(nrow(v)) - 0.5) / {rate}, origin = '1970-01-01', tz = 'UTC'),
                Accelerometer_X = v[, 1], Accelerometer_Y = v[, 2], Accelerometer_Z = v[, 3])
r <- {call}
k <- grep('^kcal_kgmin', names(r))
write.table(data.frame(as.numeric(r$Timestamp), r[[k[1]]]), '{out}', sep = ',', row.names = FALSE, col.names = FALSE)
"""
CALLS = {"linear": "hildebrand_linear(d, age = 'adult', monitor = 'ActiGraph', location = '{site}', warn_high_low = FALSE)",
         "nonlinear": "hildebrand_nonlinear(d, warn_high_low = FALSE)"}
SITES = {"wrist": "wrist", "hip": "hip", "waist": "hip"}
ACTIVE_KCAL_KG_MIN = 3.0 / 60  # 3 METs at 1 kcal per kg an hour


def tens(view) -> tuple[int, np.ndarray]:
    """Acceleration in g on an even grid at a whole multiple of 10 a second, which accelEE requires: the device's own
    rate where it is one (20, 60), else straight lines onto the multiple of 10 below it (the E4's 32 to 30)."""
    rate, chans, _ = view.even("accel")
    xyz = np.column_stack([chans[c].astype(np.float64) for c in "xyz"])
    to = int(rate // 10 * 10)
    if to == rate:
        return to, xyz
    t, grid = np.arange(len(xyz)) / rate, np.arange(int(len(xyz) * to / rate)) / to
    return to, np.column_stack([np.interp(grid, t, xyz[:, i]) for i in range(3)])


def per_second(method: str, view) -> dict[int, float]:
    """accelEE's kcal per kg per minute for each whole second from the origin."""
    site = SITES.get(view.placement or "")
    rate, xyz = tens(view)
    with tempfile.TemporaryDirectory() as tmp:
        data, out = os.path.join(tmp, "acc.f32"), os.path.join(tmp, "ee.csv")
        xyz.astype("<f4").tofile(data)
        script = R.format(src=SRC, lusk=LUSK_085, data=data, count=xyz.size, rate=rate, out=out,
                          call=CALLS[method].format(site=site))
        got = subprocess.run(["Rscript", "--vanilla", "-e", script], capture_output=True, text=True)
        if got.returncode != 0:
            raise SystemExit(f"Rscript failed: {got.stderr.strip()[-400:]}")
        rows = np.loadtxt(out, delimiter=",", ndmin=2)
    return dict(zip(np.round(rows[:, 0]).astype(int).tolist(), rows[:, 1]))


def ready(method: str, view) -> float | None:
    """The person's mass, or None (having said why) where accelEE can't answer for this view."""
    _, mass, _ = body(view)
    if mass is None or SITES.get(view.placement or "") is None and method == "linear":
        print(f"no answer: needs mass and a wrist or hip, and has mass={mass}, placement={view.placement}")
        return None
    return mass


def seconds(per_s: dict[int, float], a: float, b: float, ok: bool) -> list[float] | None:
    secs = [per_s.get(s) for s in range(int(round(a)), int(round(b)))]
    return secs if ok and secs and all(v is not None and np.isfinite(v) for v in secs) else None


def hildebrand(method: str):
    def fn(view, at) -> list[float]:
        n = len(at.t)
        if (mass := ready(method, view)) is None:
            return [float("nan")] * n
        per_s = per_second(method, view)
        whole = view.covered("accel", at)
        answers = []
        for a, b, ok in zip(np.asarray(at.t), np.asarray(at.end), whole):
            secs = seconds(per_s, a, b, ok)
            answers.append(float(np.mean(secs)) * mass if secs else float("nan"))
        return answers
    fn.__name__ = f"hildebrand_{method}"
    return fn


def active(method: str):
    def fn(view, at) -> list[float]:
        n = len(at.t)
        if ready(method, view) is None:
            return [float("nan")] * n
        per_s = per_second(method, view)
        answers = []
        for a, b, ok in zip(np.asarray(at.t), np.asarray(at.end), view.covered("accel", at)):
            secs = seconds(per_s, a, b, ok)
            mins = [np.mean(secs[k:k + 60]) for k in range(0, len(secs) - 59, 60)] if secs else []
            answers.append(float(sum(m >= ACTIVE_KCAL_KG_MIN for m in mins)) if mins else float("nan"))
        return answers
    fn.__name__ = f"active_{method}"
    return fn


HILDEBRAND = {m: hildebrand(m) for m in CALLS}
ACTIVE = {m: active(m) for m in CALLS}
