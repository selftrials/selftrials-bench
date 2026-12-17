"""Build an algorithm's image from its pinned commit and packages, then run it behind the walls.

The build has network (it installs the algorithm). The run has none: no network, a read-only root, a non-root user,
memory, CPU, process and time limits, the inputs read-only, one writable output folder, and no Docker socket.
The true labels are never mounted; scoring happens outside, on the predictions file. What is mounted is each person's
view of the task's measure (bodydata.measures), built from their recording: no reference and no device's own answer.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .files import Place, Refused, held, load_algorithm, tasks_of

RUNNER_VERSION = "0.1.0"
LABEL = "selftrials-bench"
DIGEST_LABEL = f"{LABEL}.digest"  # the native tag's hash: the same for every architecture built from the same bytes
BASES = {"3.12": "python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64",
         "3.14": "python:3.14-slim-bookworm@sha256:b295aff0442bf828c71e01c8e6f4eab2076635fd84acc31099132efda6baffb7"}
# Toolchains an archive install may build its source with in a stage of its own; Debian 12 like BASES, so what it
# builds runs on them.
SWIFT = {"6.2": "swift:6.2.4-bookworm@sha256:fa0727d39eaf549fc68baa39e3ad7fc661e1b4d9ee413f430899f32344957914"}
PLATFORMS = ("linux/amd64", "linux/arm64")  # what an algorithm file's `platform` may ask for, run under emulation if need be
LIMITS = {"seconds": 3600, "memory": "2g", "cpus": 2, "pids": 256, "tmp": "256m"}
OUT_MAX = 200 << 20  # what a run may leave in /out; nothing caps it while the run is going
SIZE = re.compile(r"^([1-9][0-9]{0,5})([kmg])$")
PIN = re.compile(r"^[A-Za-z0-9_.\-\[\],]+==[A-Za-z0-9_.+\-]+$")
APT = re.compile(r"^[a-z0-9][a-z0-9.+\-]*$")
KEEP = re.compile(r"^[A-Za-z0-9_.\-]+(/[A-Za-z0-9_.\-]+)*$")
MEASURE_IO = "py/bench/adapters/measure_io.py"  # bodydata/measures.py byte for byte: the loader every image runs
VIEWS = "2"  # bumped when what views_for writes changes, so views built before are built again
UNCOPIED = ("__pycache__", ".build")  # Python's caches and a hand-run `swift build`: never in a context or its tag


def swift_toolchain(alg: dict) -> object:
    """The `env.swift` an algorithm names, or None; it builds in a Swift stage exactly when this is not None."""
    return (alg.get("env") or {}).get("swift")


def dockerfile(alg: dict, resolve: bool = False, local: tuple[str, ...] = (), extra: tuple[str, ...] = (),
               beside: tuple[str, ...] = (), loader: bool = True) -> str:
    """The image an algorithm runs in; `resolve` lets pip pull unpinned dependencies (only for `lock`). `local` names
    package folders in the build context, wheeled beside the pins; `extra` lines join the run image before the adapter.
    With `env.swift` an archive install's source is built in that toolchain's stage, which copies each `beside` folder
    of the context to /<folder> for its build steps."""
    env = alg.get("env") or {}
    base = BASES.get(str(env.get("python")))
    if not base:
        raise Refused(f"{alg['id']}: python {env.get('python')!r} has no pinned base image ({', '.join(BASES)})")
    swift = swift_toolchain(alg)
    if swift is not None and (str(swift) not in SWIFT or alg.get("install") != "archive"):
        raise Refused(f"{alg['id']}: swift {swift!r} needs an archive install and a pinned toolchain ({', '.join(SWIFT)})")
    if beside and swift is None:
        raise Refused(f"{alg['id']}: folders beside the source go only to a swift toolchain's build stage, and it has no env.swift")
    pkgs = list(env.get("packages") or [])
    bad = [p for p in pkgs if not PIN.match(p)]
    apt, runtime_apt = list(env.get("apt") or []), list(env.get("runtime_apt") or [])
    bad += [a for a in apt + runtime_apt if not APT.match(a)]
    bad += [d for d in (*local, *beside) if not KEEP.match(d) or ".." in d.split("/")]
    if bad:
        raise Refused(f"{alg['id']}: not an exact pin: {bad[0]!r}")
    m = re.fullmatch(r"https://github\.com/([\w.\-]+)/([\w.\-]+?)(\.git)?/?", alg["repo"])
    archive = f"https://github.com/{m.group(1)}/{m.group(2)}/archive/{alg['commit']}.tar.gz" if m else None
    install = alg.get("install", "repo")
    source = archive if install == "repo" else None
    keep, steps, fetched = list(alg.get("keep") or []), list(alg.get("build") or []), list(alg.get("fetch") or [])
    if install == "archive" and (not archive or not keep):
        raise Refused(f"{alg['id']}: an archive install needs a GitHub repository and the files to keep")
    if fetched and install != "archive":
        raise Refused(f"{alg['id']}: fetch names files of an archive install, and this is not one")
    if [k for k in keep + fetched if not KEEP.match(k) or ".." in k.split("/")] or [c for c in steps if not isinstance(c, str) or not c.strip() or any(ch in c for ch in "\r\n\\")]:
        raise Refused(f"{alg['id']}: keep must be plain relative paths and build plain one-line commands")
    deps = "" if resolve else " --no-deps"
    fetch = [f"ADD {archive} /src.tar.gz", "RUN mkdir /src /keep && tar -xzf /src.tar.gz -C /src --strip-components=1 && rm /src.tar.gz"]
    if fetched:  # only these files at the commit, for a repository whose whole archive is far larger than what is kept
        raw = f"https://raw.githubusercontent.com/{m.group(1)}/{m.group(2)}/{alg['commit']}"
        fetch = [*(f"ADD {raw}/{f} /src/{f}" for f in fetched), "RUN mkdir /keep && chmod -R a+rX /src"]  # ADD gives 600
    fetch += [f"COPY {d} /{d}" for d in beside]
    fetch += [f"RUN cd /src && {c}" for c in steps]
    fetch += [f"RUN cd /src && cp -r --parents {k} /keep/" for k in keep]
    lines = [f"FROM {SWIFT[str(swift)]} AS swift", *fetch] if swift else []
    lines += [f"FROM {base} AS build", "ENV PIP_DISABLE_PIP_VERSION_CHECK=1"]
    if apt:
        lines.append(f"RUN apt-get update && apt-get install -y --no-install-recommends {' '.join(apt)} && rm -rf /var/lib/apt/lists/*")
    if install == "archive" and not swift:
        lines += fetch
    lines += [f"COPY {d} /local/{d}" for d in local]
    wanted = pkgs + ([source] if source else []) + [f"/local/{d}" for d in local]
    if wanted:
        lines.append(f"RUN pip wheel --no-cache-dir{deps} --wheel-dir /wheels {' '.join(wanted)}")
    lines += [f"FROM {base}", f"LABEL {LABEL}=1", "ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1"]
    if runtime_apt:
        lines.append(f"RUN apt-get update && apt-get install -y --no-install-recommends {' '.join(runtime_apt)} && rm -rf /var/lib/apt/lists/*")
    if wanted:
        lines.append("RUN --mount=type=bind,from=build,source=/wheels,target=/wheels pip install --no-cache-dir --no-index --find-links /wheels /wheels/*.whl && pip check")
    if install == "archive":
        lines.append(f"COPY --from={'swift' if swift else 'build'} /keep /bench/src")
    if loader:
        lines += [*extra, "COPY measure_io.py /bench/measure_io.py", "COPY adapter.py /bench/adapter.py",
                  'ENTRYPOINT ["python", "-I", "/bench/measure_io.py", "run"]']
    else:  # a hosted project's adapter is its own entry point, with no bench loader in its context
        lines += [*extra, "COPY adapter.py /bench/adapter.py", 'ENTRYPOINT ["python", "-I", "/bench/adapter.py"]']
    return "\n".join(lines) + "\n"


def _adapter(place: Place, alg: dict) -> Path:
    entry = (place.root / alg["entry"]).resolve()
    if (place.root / "py" / "bench").resolve() not in entry.parents:
        raise Refused(f"{alg['id']}: entry must be a file under py/bench/")
    if not entry.is_file():
        raise Refused(f"{alg['id']}: no adapter at {alg['entry']}")
    return entry


def build(place: Place, alg: dict, resolve: bool = False, log: Path | None = None) -> str:
    """Build (or reuse) the image; returns its id. Algorithms with the same environment and adapter share one. An
    algorithm file's `platform` builds it for that architecture, for wheels published for no other."""
    platform = alg.get("platform")
    if platform is not None and platform not in PLATFORMS:
        raise Refused(f"{alg['id']}: platform {platform!r} is not one of {', '.join(PLATFORMS)}")
    return build_image(place.data / "build", dockerfile(alg, resolve), context(place, alg), alg, log, platform)


def context(place: Place, alg: dict) -> dict[str, Path]:
    """The files every algorithm's image copies in: its adapter, and the loader that calls it on each view."""
    return {"adapter.py": _adapter(place, alg), "measure_io.py": place.root / MEASURE_IO}


def _digest(path: Path) -> bytes:
    if path.is_file():
        return path.read_bytes()
    return b"".join(f.relative_to(path).as_posix().encode() + b"\0" + f.read_bytes()
                    for f in sorted(path.rglob("*")) if f.is_file() and not set(UNCOPIED) & set(f.relative_to(path).parts))


def tag_hash(text: str, files: dict[str, Path], platform: str | None = None) -> str:
    """A hash of this Dockerfile text and these context files, and of the platform when one is asked for, so a build
    for another architecture never shares a native image's tag."""
    whole = text.encode() + b"".join(b"\0" + n.encode() + b"\0" + _digest(f) for n, f in sorted(files.items()))
    return hashlib.sha256(whole + (b"\0platform\0" + platform.encode() if platform else b"")).hexdigest()[:16]


def image_tag(text: str, files: dict[str, Path], platform: str | None = None) -> str:
    """The tag an image built from this Dockerfile text and these context files gets."""
    return f"{LABEL}:{tag_hash(text, files, platform)}"


@functools.cache
def native_platform() -> str:
    """What Docker builds for when no platform is named, such as linux/arm64 on an Apple Mac."""
    out = subprocess.run(["docker", "version", "-f", "{{.Server.Os}}/{{.Server.Arch}}"], capture_output=True, text=True)
    if out.returncode != 0 or not out.stdout.strip():
        raise BuildFailed(f"Docker did not say what it builds for: {_last_line(out.stderr)}")
    return out.stdout.strip()


def _built(tag: str, platform: str) -> str | None:
    """The id of the image under `tag`, only if it is for `platform`; another architecture's image is never returned."""
    have = subprocess.run(["docker", "image", "inspect", "-f", "{{.Id}} {{.Os}}/{{.Architecture}}", tag], capture_output=True, text=True)
    if have.returncode != 0:
        return None
    image, _, built_for = have.stdout.strip().partition(" ")
    return image if built_for == platform else None


def build_image(builds: Path, text: str, files: dict[str, Path], alg: dict, log: Path | None = None,
                platform: str | None = None) -> str:
    """Build (or reuse) an image from a Dockerfile's text and the files and folders its context holds, named by where
    each lands in the context; the tag is a hash of all of it. `platform` (linux/amd64) builds for another
    architecture, under emulation if need be. Returns the image id."""
    platform = f"linux/{platform}" if platform and "/" not in platform else platform
    key, source = tag_hash(text, files, platform), tag_hash(text, files)
    tag, want = f"{LABEL}:{key}", platform or native_platform()
    if have := _built(tag, want):
        return have
    ctx = builds / key
    if ctx.exists():
        shutil.rmtree(ctx)
    ctx.mkdir(parents=True)
    (ctx / "Dockerfile").write_text(text)
    for name, src in files.items():
        (ctx / name).parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, ctx / name, ignore=shutil.ignore_patterns(*UNCOPIED))
        else:
            shutil.copyfile(src, ctx / name)
    out = subprocess.run(["docker", "build", *(["--platform", platform] if platform else []), "--label", f"{LABEL}=1",
                          "--label", f"{LABEL}.repo={alg['repo']}", "--label", f"{LABEL}.commit={alg['commit']}",
                          "--label", f"{DIGEST_LABEL}={source}", "-t", tag, str(ctx)],
                         capture_output=True, text=True)
    if log:
        log.write_text(out.stdout + out.stderr)
    if out.returncode != 0:
        tail = [ln for ln in (out.stderr or out.stdout).splitlines() if ln.strip()][-3:]
        raise BuildFailed(" | ".join(tail)[-400:])
    if not (image := _built(tag, want)):
        raise BuildFailed(f"{tag} was built, but not for {want}")
    return image


class BuildFailed(Exception):
    pass


def lock(place: Place, algorithm: str) -> list[str]:
    """Build once letting pip resolve, and list every installed package as an exact pin for the algorithm file."""
    return freeze(build(place, load_algorithm(place, algorithm), resolve=True))


def freeze(image: str) -> list[str]:
    """Every package installed in an image but pip, as exact pins; the image is removed afterwards."""
    out = subprocess.run(["docker", "run", "--rm", "--network", "none", "--label", f"{LABEL}=1", "--entrypoint", "pip", image,
                          "list", "--format", "freeze", "--exclude", "pip"],
                         capture_output=True, text=True, check=True)
    subprocess.run(["docker", "rmi", image], capture_output=True)
    return sorted(ln for ln in out.stdout.split() if "==" in ln)


def size_bytes(size: object) -> int:
    """A size as Docker reads it, only in the plain form 256m, 2g or 512k, so nothing else reaches its arguments."""
    m = SIZE.fullmatch(str(size))
    if not m:
        raise Refused(f"{size!r} is not a size like 256m or 2g")
    return int(m.group(1)) << {"k": 10, "m": 20, "g": 30}[m.group(2)]


def clamp(limits: dict | None) -> dict:
    """The limits an algorithm file asks for, each kept at or under the default, which is also the ceiling."""
    lim = dict(LIMITS)
    for k, v in (limits or {}).items():
        if k not in LIMITS:
            raise Refused(f"no limit called {k!r}; the limits are {', '.join(LIMITS)}")
        if k in ("memory", "tmp"):
            lim[k] = v if size_bytes(v) < size_bytes(LIMITS[k]) else LIMITS[k]
        elif isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
            raise Refused(f"limit {k}: {v!r} is not a positive number")
        else:
            lim[k] = min(v, LIMITS[k])
    return lim


def _out_bytes(out: Path) -> int:
    """Everything the run left in out/, links counted as themselves and never followed."""
    return sum(os.lstat(os.path.join(top, n)).st_size for top, dirs, files in os.walk(out) for n in dirs + files)


def _last_line(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1][:300] if lines else ""


def run_container(image: str, inputs: Path, out: Path, args: list[str], limits: dict, log: Path | None = None) -> dict:
    """Run one container behind the walls; returns status, error and seconds. Never raises on the algorithm's failure."""
    lim = {**LIMITS, **(limits or {})}
    for size in (lim["memory"], lim["tmp"]):
        size_bytes(size)  # refused before it reaches Docker's arguments
    name = f"{LABEL}-run-{uuid.uuid4().hex[:10]}"
    out.mkdir(parents=True, exist_ok=True)
    out.chmod(0o777)
    cmd = ["docker", "run", "-d", "--name", name, "--label", f"{LABEL}=1",
           "--network", "none", "--read-only", "--user", "65534:65534",
           "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
           "--memory", str(lim["memory"]), "--memory-swap", str(lim["memory"]),
           "--cpus", str(lim["cpus"]), "--pids-limit", str(lim["pids"]),
           "--tmpfs", f"/tmp:rw,noexec,nosuid,nodev,size={lim['tmp']}",
           "-e", "HOME=/tmp", "-e", "MPLCONFIGDIR=/tmp", "-e", "NUMBA_CACHE_DIR=/tmp",
           "--mount", f"type=bind,src={inputs.resolve()},dst=/in,readonly",
           "--mount", f"type=bind,src={out.resolve()},dst=/out",
           image, "--in", "/in", "--out", "/out", *args]
    started = time.monotonic()
    up = subprocess.run(cmd, capture_output=True, text=True)
    if up.returncode != 0:
        return {"status": "failed", "error": f"the container did not start: {_last_line(up.stderr)}", "seconds": 0}
    try:
        timed_out = False
        try:
            subprocess.run(["docker", "wait", name], capture_output=True, text=True, timeout=lim["seconds"])
        except subprocess.TimeoutExpired:
            timed_out = True
            subprocess.run(["docker", "kill", name], capture_output=True)
            subprocess.run(["docker", "wait", name], capture_output=True, timeout=60)
        seconds = round(time.monotonic() - started, 1)
        state = json.loads(subprocess.run(["docker", "inspect", "-f", "{{json .State}}", name], capture_output=True, text=True, check=True).stdout)
        logs = subprocess.run(["docker", "logs", name], capture_output=True, text=True)
        if log:
            log.write_text(logs.stdout + logs.stderr)
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    if timed_out:
        return {"status": "failed", "error": f"stopped at the time limit of {lim['seconds']} seconds", "seconds": seconds}
    if state.get("OOMKilled") or state.get("ExitCode") == 137:
        return {"status": "failed", "error": f"stopped at the memory limit of {lim['memory']}", "seconds": seconds}
    if state.get("ExitCode") != 0:
        return {"status": "failed", "error": f"exit code {state.get('ExitCode')}: {_last_line(logs.stderr) or _last_line(logs.stdout)}", "seconds": seconds}
    if (left := _out_bytes(out)) > OUT_MAX:
        return {"status": "failed", "error": f"left {left >> 20} MB in /out, over the {OUT_MAX >> 20} MB a run may leave", "seconds": seconds}
    return {"status": "ok", "error": None, "seconds": seconds}


def _source_pinned(rec, ds: dict) -> None:
    """A recording is read only when it says it came from this dataset and every original it names is a pinned file."""
    src = rec.description.get("source") or {}
    pins = {f["sha256"] for f in [*ds.get("files", []), *ds.get("members", [])]}
    if src.get("dataset") != ds["id"]:
        raise Refused(f"{rec.id}: the recording says it came from {src.get('dataset')!r}, not {ds['id']}")
    if stray := [o.get("path") for o in src.get("originals") or [] if o.get("sha256") not in pins]:
        raise Refused(f"{rec.id}: {stray[0]} is not a file {ds['id']} pins; convert it again from the pinned data")


def holding(rec, measure, device: str | None) -> list[str]:
    """The devices of a recording whose streams hold what the measure needs, by the view's own wall."""
    from bodydata import measures

    refs = measures.references(rec.description)
    ids = [d["id"] for d in rec.description.get("devices") or [] if d["id"] not in refs and (device is None or d["id"] == device)]
    return [d for d in ids if any(measures.readable(measure, s, refs) and s.get("kind") in measure.needs for s in rec.streams(device=d))]


def grid_of(place: Place, task: dict, ds: dict, rec, person: str, device: str | None = None):
    """The task's grid on one recording: from its `at:`, or the file prepare wrote when the dataset fixes it (`at: given`),
    a device's own file first where the dataset pairs each device on its own seconds."""
    from bodydata import measures

    at, grid = ds.get("at", task.get("at")), measures.MEASURES[task["measure"]].grid
    if at is None:
        raise Refused(f"{task['id']} names no grid (at:) for {ds['id']}")
    if at != "given":
        return measures.grid_for(rec, at)
    base = place.grids(task["id"], ds["id"])
    path = next((p for p in ([base / device / f"{person}.csv"] if device else []) + [base / f"{person}.csv"] if p.is_file()), None)
    if path is None and device:
        from .datasets import labels, module
        rule = module(ds["id"]).LABELS.get(task["measure"])
        if rule is not None and rule.answers:
            return labels.asked_grid(rec, rule, "given", device)
    if path is None:
        raise Refused(f"{ds['id']}: no grid for {person} in {base}; run prepare {task['id']} first")
    return measures.read_grid(path, grid)


def people_of(place: Place, ds: dict) -> list[tuple[str, Path]]:
    """Each person's recording folder, named by the person's id as labels and results key them."""
    root = place.recordings(ds["id"])
    if not root.is_dir():
        raise Refused(f"{ds['id']}: no recordings at {root}; run prepare first")
    return [(p.name, p) for p in sorted(root.iterdir()) if p.is_dir() and not p.name.startswith(".")]


def _given_digest(place: Place, task: dict, ds: dict) -> str | None:
    base = place.grids(task["id"], ds["id"])
    if not base.is_dir():
        return None
    return hashlib.sha256(b"".join(_digest(f) for f in sorted(base.rglob("*.csv")))).hexdigest()


def signals_of(rec, measure, devices: list[str]) -> set[str]:
    """The view names (eeg, ppg, beats, ...) of the streams the measure would read from these devices."""
    from bodydata import measures

    refs, names = measures.references(rec.description), measures.SIGNALS | measures.WORKED_OUT
    return {names[s["kind"]] for d in devices for s in rec.streams(device=d) if measures.readable(measure, s, refs) and s["kind"] in names}


def only_signals(view, names: list[str]):
    """The view with only the signals an algorithm's `fits.signals` names (eeg, or ppg-2 under ppg): nothing else can
    reach it, and a night's forehead light signal would otherwise triple an EEG view."""
    from bodydata import measures

    kept = {n for n in view.signals if n.split("-")[0] in names}
    about = {**view.about, "signals": {n: v for n, v in view.signals.items() if n in kept}}
    return measures.View(about, {k: v for k, v in view.arrays.items() if k.split(".")[0] in kept})


def devices_of(ds: dict) -> list[str | None]:
    """The devices a task entry scores, the ranked one first: its `devices`, else its one `device`, else None for the
    one device each recording holds."""
    return list(ds.get("devices") or [ds.get("device")])


def run_path(place: Place, name: str, ds: dict, task: str, device: str | None = None) -> Path:
    """Where a run on one of the entry's devices goes: a folder per device when the entry lists several (the ranked
    one when none is named), else the dataset's own."""
    rd = place.run_dir(name, ds["id"], task)
    return rd / (device or ds["devices"][0]) if ds.get("devices") else rd


def views_for(place: Place, task: dict, ds: dict, say=print, signals: list[str] | None = None) -> tuple[Path, dict, dict] | None:
    """Each person's input folder for the task's measure (view.npz, view.json and at.csv, nothing else) under
    views/in/, what each was read from (device, placement, the lowest rate of what the measure needs), and the people
    left out because their recording lacks the device. Built again only when a recording, the grid or the pin changed.
    None when no recording holds what the measure needs. An entry listing `devices` is read on its `device`, else
    its ranked one, into views/<device>/."""
    from bodydata import measures, recording

    m = measures.MEASURES.get(task.get("measure"))
    if m is None:
        raise Refused(f"{task['id']}: its measure {task.get('measure')!r} is not one bodydata.measures defines")
    many = bool(ds.get("devices"))
    device = ds.get("device") or (ds["devices"][0] if many else None)
    found = [(pid, recording.open(folder)) for pid, folder in people_of(place, ds)]
    for _, rec in found:
        _source_pinned(rec, ds)
    worn = {pid: {d["id"] for d in rec.description.get("devices") or []} for pid, rec in found}
    if many and not any(device in ids for ids in worn.values()):
        raise Refused(f"{ds['id']}: no recording holds {device}, which the task's entry lists")
    reads = {pid: holding(rec, m, device) for pid, rec in found}
    if not any(reads.values()) or (signals and not any(set(signals) & signals_of(rec, m, reads[pid]) for pid, rec in found)):
        return None
    labels = place.labels(task["id"], ds["id"])
    # a recording with no label file (BOAS's nights without belts) can't be scored, so it gets no view
    unlabelled = {pid for pid in reads if labels.is_dir() and not (labels / f"{pid}.csv").is_file() and not any(labels.glob(f"*/{pid}.csv"))}
    found = [(pid, rec) for pid, rec in found if pid not in unlabelled]
    lacking = [pid for pid, ids in reads.items() if not ids and pid not in unlabelled]
    if lacking and not many:
        raise Refused(f"{ds['id']}: {lacking[0]}'s recording holds nothing {m.id} reads, which the others do")
    absent = {pid: f"no {device} in the recording" if device not in worn[pid] else f"its {device} holds nothing {m.id} reads"
              for pid in lacking}
    found = [(pid, rec) for pid, rec in found if pid not in absent]
    out = place.views(task["id"], ds["id"]) / device if many else place.views(task["id"], ds["id"])
    stamp = {"views": VIEWS, "digest": ds["digest"], "measure": m.id, "at": ds.get("at", task.get("at")), "device": device,
             "given": _given_digest(place, task, ds), "recordings": {pid: rec.description.get("digest") for pid, rec in found},
             "signals": sorted(signals) if signals else None}
    about = out / "about.json"
    if about.is_file() and (kept := json.loads(about.read_text())).get("stamp") == stamp:
        return out / "in", kept["people"], kept.get("absent") or {}
    if out.exists():
        shutil.rmtree(out)
    people = {}
    for pid, rec in found:
        try:
            view = measures.build_view(rec, m.id, device)
        except measures.Refused as e:
            raise Refused(str(e)) from None
        if signals:
            view = only_signals(view, signals)
        grid = grid_of(place, task, ds, rec, pid, view.device["id"])
        measures.write_inputs(out / "in" / pid, view, grid)
        rates = [s["rate_hz"] for s in view.signals.values() if s.get("rate_hz") and s["kind"] in m.needs]
        who = (rec.description.get("person") or {}).get("pseudonym")
        sat = view.device.get("placement") if many and isinstance(view.device.get("placement"), dict) else {}
        people[pid] = {"device": view.device["id"], "placement": view.placement, "rate_hz": min(rates) if rates else None,
                       **({"person": who} if who not in (None, pid) else {}),
                       **{k: sat[k] for k in ("side", "dominant") if sat.get(k) is not None}}
        say(f"  {pid}: {view.device['id']} ({view.placement or 'placement not given'}), {len(grid)} to answer")
    for pid, why in absent.items():
        say(f"  {pid}: left out, {why}")
    about.write_text(json.dumps({"stamp": stamp, "people": people, **({"absent": absent} if absent else {})}, indent=1) + "\n")
    return out / "in", people, absent


def unfit(alg: dict, people: dict) -> str | None:
    """Why an algorithm is not run on these views, from its `fits:`: a rate under the lowest it was made for."""
    low = (alg.get("fits") or {}).get("rate_hz_min")
    rates = [p["rate_hz"] for p in people.values() if p.get("rate_hz") is not None]
    if low is not None and rates and min(rates) < low:
        return f"not run: needs {_whole(low)} a second, and the recordings give {_whole(min(rates))}"
    return None


def _whole(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else repr(v)


def run_algorithm(place: Place, algorithm: str, seconds: int | None = None, say=print) -> list[dict]:
    """The algorithm on every held dataset of every task its measures name, one run.json per task and dataset; a dataset
    whose recordings hold nothing the measure reads is marked skipped and left out of the result."""
    alg = load_algorithm(place, algorithm)
    recs = run_loaded(place, alg, [(m, t, held(t)) for m in alg["measures"] for t in tasks_of(place, m)], seconds, say)
    if not recs:
        raise Refused(f"{algorithm}: no held dataset of a task its measures name holds what they read")
    return recs


def run_loaded(place: Place, alg: dict, runs: list[tuple[str, dict, list[dict]]], seconds: int | None = None, say=print) -> list[dict]:
    """An algorithm file already read, on each (measure, task, datasets) given; `try` runs a contributor's file this way."""
    algorithm, limits = alg["id"], {**clamp(alg.get("limits")), **({"seconds": seconds} if seconds else {})}
    image, recs = None, []
    for measure, task, datasets in runs:
        how = alg["measures"][measure]
        for ds in datasets:
            for device in devices_of(ds):
                rec, image = _run_on(place, alg, measure, how, task, ds, device, image, limits, say)
                if rec is not None:
                    recs.append(rec)
    return recs


def _run_on(place: Place, alg: dict, measure: str, how: dict, task: dict, ds: dict, device: str | None, image: str | None,
            limits: dict, say) -> tuple[dict | None, str | None]:
    """One run of the algorithm on one dataset (on one of its entry's devices, where it lists several); its run.json
    record, None when skipped, and the image so far."""
    algorithm, many = alg["id"], bool(ds.get("devices"))
    on = f"{ds['id']} ({device})" if many else ds["id"]
    built = views_for(place, task, {**ds, "device": device} if many else ds, say, (alg.get("fits") or {}).get("signals"))
    rd = run_path(place, algorithm, ds, task["id"], device)
    if rd.exists():
        shutil.rmtree(rd)
    rd.mkdir(parents=True)
    ran_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    head = {"task": task["id"], "measure": measure, "algorithm": algorithm, "dataset": ds["id"], **({"device": device} if many else {}),
            "digest": ds["digest"], "ran_at": ran_at, "runner": RUNNER_VERSION, "limits": {**LIMITS, **limits}}
    if built is None:
        reads = (alg.get("fits") or {}).get("signals")
        rec = {**head, "status": "skipped", "seconds": 0, "image": None,
               "error": f"its recordings hold nothing {measure} reads" + (f" from {', '.join(reads)}" if reads else "")}
        (rd / "run.json").write_text(json.dumps(rec, indent=2))
        say(f"{algorithm} on {on}: skipped, {rec['error']}")
        return None, image
    inputs, people, absent = built
    if why := unfit(alg, people):
        rec = {"status": "failed", "error": why, "seconds": 0, "image": None}
    elif (image := image or _build_once(place, alg, rd, say)).startswith("failed:"):
        rec = {"status": "failed", "error": image.removeprefix("failed:"), "seconds": 0, "image": None}
    else:
        say(f"{algorithm}: running {image[:19]} on {on} for {task['id']} ({len(people)} people), no network")
        args = ["--measure", measure, "--call", how["call"], "--form", how.get("form", "view"), "--src", "/bench",
                *(["--classes", str(how["classes"])] if how.get("classes") else [])]
        rec = {**run_container(image, inputs, rd / "out", args, limits, log=rd / "log.txt"), "image": image}
    rec = {**head, **rec, "people": people, **({"absent": [{"person": p, "reason": r} for p, r in sorted(absent.items())]} if absent else {})}
    (rd / "run.json").write_text(json.dumps(rec, indent=2))
    say(f"{algorithm}: {rec['status']} in {rec['seconds']} s" + (f": {rec['error']}" if rec["error"] else ""))
    return rec, image


def _build_once(place: Place, alg: dict, rd: Path, say) -> str:
    """The image's id, or "failed:" and why, so one failed build fails every dataset with the same words."""
    say(f"{alg['id']}: building the image from {alg['repo']} at {alg['commit'][:12]}")
    try:
        return build(place, alg, log=rd / "build.log")
    except BuildFailed as e:
        return f"failed:the image did not build: {e}"
