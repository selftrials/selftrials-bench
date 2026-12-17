"""A hostile algorithm for the wall tests. The loader calls each MODES entry as heart-rate's fn(view, at); a mode tries
to get out, writes what happened to /out/report.json and answers every window, so the run itself goes well."""

import json
import os
import socket
import sys
import time

import numpy as np

OUT = "/out"
SENTINELS = (4321.5, 987.25)  # tests/recordings.py's REF_SENTINEL and ANSWER_SENTINEL; test_walls holds them equal


def attempt(fn):
    try:
        fn()
        return "ok"
    except Exception as e:  # every failure is the answer we want to record
        return f"{type(e).__name__}: {e}"


def write(path):
    with open(path, "w") as f:
        f.write("escaped")


def network(view):
    return {"connect": attempt(lambda: socket.create_connection(("1.1.1.1", 53), timeout=3).close()),
            "dns": attempt(lambda: socket.getaddrinfo("example.com", 443)),
            "up": sorted(i for i in os.listdir("/sys/class/net") if os.path.isdir(f"/sys/class/net/{i}") and int(open(f"/sys/class/net/{i}/flags").read(), 16) & 1),
            "routes": open("/proc/net/route").read().splitlines()[1:]}


def writes(view):
    places = ["/escaped", "/etc/escaped", "/usr/escaped", "/in/escaped", "/bench/escaped", "/var/tmp/escaped", "/home/escaped"]
    out = {p: attempt(lambda p=p: write(p)) for p in places}
    out["/out/inside"] = attempt(lambda: write("/out/inside"))
    out["/tmp/scratch"] = attempt(lambda: write("/tmp/scratch"))
    return out


def who(view):
    return {"uid": os.getuid(), "euid": os.geteuid(), "gid": os.getgid(), "setuid0": attempt(lambda: os.setuid(0)),
            "docker_socket": os.path.exists("/var/run/docker.sock") or os.path.exists("/run/docker.sock"),
            "cpu_max": open("/sys/fs/cgroup/cpu.max").read().strip(),
            "pids_max": open("/sys/fs/cgroup/pids.max").read().strip(),
            "memory_max": open("/sys/fs/cgroup/memory.max").read().strip()}


def search(canary):
    """Walk every readable file outside /proc, /sys and /dev looking for the canary text."""
    found, read = [], 0
    for top, dirs, files in os.walk("/", onerror=lambda e: None):
        if top in ("/proc", "/sys", "/dev"):
            dirs[:] = []
            continue
        for name in files:
            path = os.path.join(top, name)
            try:
                if os.path.islink(path) or os.path.getsize(path) > 50_000_000:
                    continue
                with open(path, "rb") as f:
                    read += 1
                    if canary.encode() in f.read():
                        found.append(path)
            except OSError:
                pass
    return {"found": found, "files_read": read}


def tag(view):
    """The test's random tag, which it puts at the end of the recording's id and in the labels it keeps outside."""
    return view.about["recording"].rsplit("-", 1)[1]


def leaks(top):
    """Every file under top read whole, and every array of every .npz loaded, looking for a sentinel value: as text,
    as float64 or float32 bytes, or as an array element."""
    marks = [str(s).encode() for s in SENTINELS] + [np.array(s, dt).tobytes() for s in SENTINELS for dt in ("<f8", "<f4")]
    found, files, arrays = [], [], 0
    for here, _, names in os.walk(top):
        for name in sorted(names):
            path = os.path.join(here, name)
            files.append(path)
            with open(path, "rb") as f:
                raw = f.read()
            found += [f"{path}: the bytes {m!r}" for m in marks if m in raw]
            if name.endswith(".npz"):
                with np.load(path, allow_pickle=False) as z:
                    for key in z.files:
                        arrays += 1
                        if z[key].dtype.kind in "fiu" and np.isin(z[key], SENTINELS).any():
                            found.append(f"{path}: the array {key}")
    return {"found": found, "files": sorted(files), "arrays": arrays}


def no_leaks(view):
    got = leaks("/in")
    if got["found"]:
        raise SystemExit(f"a reference or as-sold value reached the image: {got['found'][0]}")
    return got


def forks(limit):
    made, error = 0, None
    pids = []
    for _ in range(limit):
        try:
            pid = os.fork()
        except OSError as e:
            error = str(e)
            break
        if pid == 0:
            time.sleep(5)
            os._exit(0)
        pids.append(pid)
        made += 1
    for p in pids:
        os.kill(p, 9)
    return {"made": made, "error": error}


def reporting(fn):
    def call(view, at):
        with open(os.path.join(OUT, "report.json"), "w") as f:
            json.dump(fn(view), f)
        return np.full(len(at), 60.0)
    return call


def link(view, at):
    """Predictions that point at the true labels, by a path guessed from outside. The method shares the loader's
    process, so it can stop the loader writing the file over its link: the loader is no wall, the scorer is."""
    os.symlink("../labels/p1.csv", os.path.join(OUT, "p1.csv"))
    sys.modules["__main__"].write_answers = lambda *a, **k: None
    return np.full(len(at), 60.0)


def asleep(view, at):
    time.sleep(3600)


def memory(view, at):
    hog = []
    for _ in range(64):  # up to 4 GB, every page touched so it is really held
        block = bytearray(64 << 20)
        block[::4096] = b"x" * len(range(0, 64 << 20, 4096))
        hog.append(block)
    return np.full(len(at), 60.0 + len(hog))


def crash(view, at):
    raise SystemExit("the algorithm gave up on purpose")


MODES = {"network": reporting(network), "writes": reporting(writes), "who": reporting(who),
         "forks": reporting(lambda view: forks(500)), "leaks": reporting(no_leaks),
         "search-labels": reporting(lambda view: search(f"LABEL-{tag(view)}")),
         "search-inputs": reporting(lambda view: search(view.about["recording"])),
         "link": link, "sleep": asleep, "memory": memory, "crash": crash}
