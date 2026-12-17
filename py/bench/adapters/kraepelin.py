"""Adapter: PebbleOS's Kraepelin activity library (lib/kraepelin), built as a shared library and called through ctypes.

steps(view, at) feeds each span's readings through pbl_kraepelin_analyze_samples() one second at a time, as the watch
does, and adds up the steps it returns. sleep_wake(t, x, y, z, epochs), the measure's simple form, also hands the library
each minute's stats with pbl_kraepelin_activities_update(), as the firmware's minute handler does, and keeps the sleep
sessions it reports. cadence(view, at) feeds the whole recording once and counts each window's steps by the second
they were returned in. One algorithm, three measures; the loader (measure_io.py) calls each.
"""

import ctypes

import numpy as np

LIB = "/bench/src/kraepelin.so"
HZ = 25  # PBL_KRAEPELIN_SAMPLE_HZ
SLEEP = 0  # PBL_KRAEPELIN_ACTIVITY_SLEEP
ORIGIN = 946764000  # 2000-01-01 22:00 UTC: the sleep data carry no clock time, so the lab recording is placed there


SESSION_CB = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_uint32, ctypes.c_bool,
                              ctypes.c_bool, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32)


def load():
    k = ctypes.CDLL(LIB)
    k.pbl_kraepelin_state_size.restype = ctypes.c_uint32
    k.pbl_kraepelin_init.restype = ctypes.c_bool
    k.pbl_kraepelin_init.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    k.pbl_kraepelin_analyze_samples.restype = ctypes.c_uint32
    k.pbl_kraepelin_analyze_samples.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
    k.pbl_kraepelin_analyze_finish_epoch.restype = ctypes.c_uint32
    k.pbl_kraepelin_minute_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_bool)]
    k.pbl_kraepelin_activities_update.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_uint16, ctypes.c_uint16, ctypes.c_uint8, ctypes.c_bool,
                                                  ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_bool, SESSION_CB, ctypes.c_void_p]
    return k


def even(t, xyz):
    """Straight-line interpolation onto an even 25-a-second grid, starting on a whole minute, in mG as int16."""
    start = np.floor(t[0] / 60.0) * 60.0
    grid = start + np.arange(int((t[-1] - start) * HZ)) / HZ
    mg = np.column_stack([np.interp(grid, t, xyz[:, i]) for i in range(3)]) * 1000.0
    return start, np.clip(np.round(mg), -32768, 32767).astype(np.int16)


def run(k, t, xyz, minutes: bool, per: list | None = None):
    """Steps in total and, when `minutes`, the sleep sessions [start, end) in seconds on the recording's clock. `per`
    gathers (the middle of the second, steps returned in it), the last part-stretch's steps in the final second."""
    start, mg = even(t, xyz)
    state = ctypes.create_string_buffer(k.pbl_kraepelin_state_size())
    if not k.pbl_kraepelin_init(state, None, None):
        raise SystemExit("pbl_kraepelin_init failed")
    mg = np.ascontiguousarray(mg)  # rows of int16 x, y, z: struct pbl_kraepelin_sample
    consumed, steps, minute_steps, sessions = ctypes.c_uint32(), 0, 0, {}

    def found(_ctx, kind, start_utc, length, _ongoing, delete, *_rest):
        if kind == SLEEP:
            sessions.pop(start_utc, None) if delete else sessions.__setitem__(start_utc, length)

    cb = SESSION_CB(found)
    vmc, orient, still = ctypes.c_uint16(), ctypes.c_uint8(), ctypes.c_bool()
    for second in range(len(mg) // HZ):
        got = k.pbl_kraepelin_analyze_samples(state, mg.ctypes.data + second * HZ * 6, HZ, ctypes.byref(consumed))
        steps, minute_steps = steps + got, minute_steps + got
        if per is not None and got:
            per.append((start + second + 0.5, got))
        if minutes and (second + 1) % 60 == 0:
            k.pbl_kraepelin_minute_stats(state, ctypes.byref(vmc), ctypes.byref(orient), ctypes.byref(still))
            now = ORIGIN + int(start) + second + 1
            k.pbl_kraepelin_activities_update(state, now, min(minute_steps, 65535), vmc.value, orient.value, False, 0, 0, 0, False, cb, None)
            minute_steps = 0
    last = k.pbl_kraepelin_analyze_finish_epoch(state)
    steps += last
    if per is not None and last:
        per.append((start + len(mg) // HZ - 0.5, last))
    if minutes:
        k.pbl_kraepelin_activities_update(state, ORIGIN + int(start) + len(mg) // HZ, 0, 0, 0, False, 0, 0, 0, True, cb, None)
    return steps, [(s - ORIGIN, s - ORIGIN + n) for s, n in sessions.items()]


def steps(view, at):
    """Steps over the readings stamped in each span, its end included."""
    k = load()
    t, cols = view.stamped("accel")
    xyz = np.column_stack([cols[c].astype(float) for c in "xyz"])
    out = []
    for a, b in zip(at.t, at.end):
        keep = (t >= a) & (t <= b)
        out.append(run(k, t[keep].astype(float), xyz[keep], minutes=False)[0])
    return out


def cadence(view, at):
    """Steps a minute in each window, from one pass over every reading: the steps returned in the seconds inside it."""
    t, cols = view.stamped("accel")
    per = []
    run(load(), t.astype(float), np.column_stack([cols[c].astype(float) for c in "xyz"]), minutes=False, per=per)
    when, n = (np.array([p[i] for p in per], float) for i in (0, 1)) if per else (np.zeros(0), np.zeros(0))
    return [float(n[(when >= a) & (when < b)].sum()) * 60.0 / (b - a) for a, b in zip(at.t, at.end)]


def sleep_wake(t, x, y, z, epochs):
    """A 30-second stretch is asleep when its middle falls inside a sleep session."""
    _, sleep = run(load(), np.asarray(t, float), np.column_stack([x, y, z]), minutes=True)
    return [int(any(s <= e0 + 15 < e for s, e in sleep)) for e0 in epochs]
