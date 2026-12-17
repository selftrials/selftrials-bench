"""Where the benchmark's files live, how a task and an algorithm are read, and how a dataset is fetched and checked."""

from __future__ import annotations

import hashlib
import http.client
import io
import os
import re
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import yaml

USER_AGENT = "selftrials-bench/0.1 (+https://selftrials.com)"
SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")


class Refused(Exception):
    """A check failed: the step stops before anything is opened or written."""


def time_key(t: float | str) -> str:
    """A stretch's start as prepare writes it and scoring matches it: exact, an integer where it is one, else repr."""
    v = float(t)
    return str(int(v)) if v.is_integer() else repr(v)


@dataclass(frozen=True)
class Place:
    root: Path  # the repository: bench/ holds tasks, algorithms and results
    data: Path  # data/bench: downloads, prepared inputs, labels and runs (never committed)

    @property
    def bench(self) -> Path:
        return self.root / "bench"

    def raw(self, dataset: str) -> Path:
        return self.data / "raw" / dataset

    def inputs(self, task: str, dataset: str) -> Path:
        return self.data / task / dataset / "inputs"

    def labels(self, task: str, dataset: str) -> Path:
        return self.data / task / dataset / "labels"

    def recordings(self, dataset: str) -> Path:
        return self.data / "recordings" / dataset

    def views(self, task: str, dataset: str) -> Path:
        """Each person's view of the task's measure and its grid, built from the recordings: what a run mounts as /in."""
        return self.data / task / dataset / "views"

    def grids(self, task: str, dataset: str) -> Path:
        """Grids a dataset fixes itself (a task entry's `at: given`), one t,end file per person, prepare writes them."""
        return self.data / task / dataset / "at"

    def run_dir(self, name: str, dataset: str, task: str | None = None) -> Path:
        return self.data / "runs" / name / dataset if task is None else self.data / "runs" / name / task / dataset

    def result(self, task: str, algorithm: str) -> Path:
        return self.bench / "results" / task / f"{algorithm}.json"


def find_place(root: str | None = None, data: str | None = None) -> Place:
    if root:
        top = Path(root).resolve()
    else:
        top = Path.cwd().resolve()
        while not (top / "bench" / "tasks").is_dir():
            if top.parent == top:
                raise Refused("no bench/tasks folder above the current folder; pass --root")
            top = top.parent
    return Place(top, Path(data).resolve() if data else top / "data" / "bench")


def _load(path: Path, kind: str, name: str) -> dict:
    if not SLUG.match(name):
        raise Refused(f"{name!r} is not a {kind} id (lowercase letters, digits and dashes)")
    if not path.is_file():
        raise Refused(f"no {kind} file at {path}")
    doc = yaml.safe_load(path.read_text())
    if doc.get("id") != name:
        raise Refused(f"{path.name} says its id is {doc.get('id')!r}, not {name!r}")
    return doc


# What a dataset file holds: where the data comes from, on what terms, and every file's pin. A task's own entry adds how it uses it.
DATASET_KEYS = ("title", "url", "doi", "licence", "access", "cite", "version", "download", "sums", "digest", "files", "members")


def load_dataset(bench: Path, dataset: str) -> dict:
    return _load(bench / "datasets" / f"{dataset}.yaml", "dataset", dataset)


def with_datasets(bench: Path, task: dict) -> dict:
    """The task with each dataset entry laid over its dataset file, so every step reads one dataset as one mapping."""
    merged = []
    for entry in task.get("datasets") or []:
        if stray := [k for k in DATASET_KEYS if k in entry]:
            raise Refused(f"{task['id']}: {entry['id']}'s {stray[0]} belongs in bench/datasets/{entry['id']}.yaml, not the task file")
        merged.append({**load_dataset(bench, entry["id"]), **entry})
    return {**task, "datasets": merged}


def load_task(place: Place, task: str) -> dict:
    return with_datasets(place.bench, _load(place.bench / "tasks" / f"{task}.yaml", "task", task))


def is_device(place: Place, name: str) -> bool:
    return bool(SLUG.match(name)) and (place.bench / "devices" / f"{name}.yaml").is_file()


def load_device(place: Place, device: str) -> dict:
    """A closed device's file: where in a held dataset its own answer sits, and figures others measured."""
    doc = _load(place.bench / "devices" / f"{device}.yaml", "device", device)
    if not isinstance(doc.get("outputs"), list):
        raise Refused(f"{device}: the device file has no outputs list")
    return doc


def held(task: dict) -> list[dict]:
    """The task's held datasets; an algorithm runs on those whose recordings hold what its measure reads."""
    return [ds for ds in task["datasets"] if ds.get("download")]


def tasks_of(place: Place, measure: str) -> list[dict]:
    """Every task scoring this measure, in file order: an algorithm runs on each one its measures name."""
    names = sorted(p.stem for p in (place.bench / "tasks").glob("*.yaml"))
    return [t for t in map(lambda n: load_task(place, n), names) if t.get("measure") == measure]


def load_algorithm(place: Place, algorithm: str) -> dict:
    if is_device(place, algorithm) and not (place.bench / "algorithms" / f"{algorithm}.yaml").is_file():
        raise Refused(f"{algorithm} is a closed device, not an algorithm: nothing of it is built or run here, and "
                      f"`extract {algorithm}` reads its own answer out of the dataset instead")
    doc = _load(place.bench / "algorithms" / f"{algorithm}.yaml", "algorithm", algorithm)
    if not re.fullmatch(r"[0-9a-f]{40}", str(doc.get("commit", ""))):
        raise Refused(f"{algorithm}: commit must be a full 40-character hash")
    if not isinstance(doc.get("measures"), dict) or not doc["measures"]:
        raise Refused(f"{algorithm}: the algorithm file names no measures it answers")
    return doc


def dataset_digest(files: list[dict]) -> str:
    """The digest of a dataset: sha256 over its sorted "sha256  path" lines, each ending in a newline."""
    lines = sorted(f"{f['sha256']}  {f['path']}\n" for f in files)
    return "sha256:" + hashlib.sha256("".join(lines).encode()).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def safe_path(base: Path, rel: str) -> Path:
    out = (base / rel).resolve()
    if rel.startswith("/") or ".." in Path(rel).parts or base.resolve() not in out.parents:
        raise Refused(f"{rel!r} would land outside {base}")
    return out


def check_pins(dataset: dict) -> None:
    """The pins in the dataset file must agree with the digest it claims."""
    got = dataset_digest(dataset["files"])
    if got != dataset["digest"]:
        raise Refused(f"{dataset['id']}: the files listed give digest {got}, the dataset file says {dataset['digest']}")


def publisher_sums(text: str) -> dict[str, str]:
    sums = {}
    for line in text.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and re.fullmatch(r"[0-9a-f]{64}", parts[0]):
            sums[parts[1].lstrip("*")] = parts[0]
    return sums


def check_publisher(dataset: dict, sums: dict[str, str]) -> None:
    wrong = [f["path"] for f in dataset["files"] if sums.get(f["path"]) != f["sha256"]]
    if wrong:
        raise Refused(f"{dataset['id']}: {len(wrong)} pinned digests differ from the publisher's own list, first {wrong[0]}")


def _retrying(url: str, read, tries: int = 4, headers: dict | None = None, method: str = "GET"):
    """Call read(response); a 5xx, 429 or dropped connection is tried again after 5, 10 and 20 seconds."""
    for n in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})}, method=method)
            with urllib.request.urlopen(req, timeout=60) as r:
                return read(r)
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code < 500 and e.code != 429:
                raise Refused(f"{url}: {e}") from None
            if n == tries - 1:
                raise Refused(f"{url}: still failing after {tries} tries ({e})") from None
            time.sleep(5 * 2 ** n)


def _download(url: str, to: Path, sha256: str, size: int | None) -> None:
    part = to.with_name(to.name + ".part")

    def save(r):
        h = hashlib.sha256()
        with open(part, "wb") as f:
            for block in iter(lambda: r.read(1 << 20), b""):
                h.update(block)
                f.write(block)
        return h

    try:
        h = _retrying(url, save)
    except Refused:
        part.unlink(missing_ok=True)
        raise
    if h.hexdigest() != sha256:
        part.unlink()
        raise Refused(f"{to.name}: downloaded sha256 {h.hexdigest()} is not the pinned {sha256}; nothing kept")
    if size is not None and part.stat().st_size != size:
        part.unlink()
        raise Refused(f"{to.name}: {part.stat().st_size} bytes, the pin says {size}")
    os.replace(part, to)


class _Ranged(io.RawIOBase):
    """A file at an address read by HTTP range requests, so zipfile can take one member out without the whole archive."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        self.size = _retrying(url, lambda r: int(r.headers["Content-Length"]), method="HEAD")

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def readinto(self, b) -> int:
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        got = _retrying(self.url, lambda r: r.read(), headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        b[: len(got)] = got
        self.pos += len(got)
        return len(got)


def _download_member(f: dict, to: Path) -> None:
    """One pinned member of a zip archive at f["url"], read by range requests and kept only if it matches its pin."""
    with zipfile.ZipFile(io.BufferedReader(_Ranged(f["url"]), 1 << 20)) as z:
        try:
            data = z.read(f["member"])
        except KeyError:
            raise Refused(f"{f['path']}: the archive at {f['url']} holds no {f['member']}") from None
    if hashlib.sha256(data).hexdigest() != f["sha256"] or len(data) != f["bytes"]:
        raise Refused(f"{f['path']}: the member read is not its pinned sha256 and size; nothing kept")
    part = to.with_name(to.name + ".part")
    part.write_bytes(data)
    os.replace(part, to)


def fetch_for_convert(raw: Path, f: dict) -> Path:
    """A file pinned `after: convert`, downloaded and checked against its pin for the converter, which removes it once
    read: a dataset too large to hold whole is held a person at a time."""
    to = safe_path(raw, f["path"])
    if not (to.is_file() and sha256_file(to) == f["sha256"]):
        to.parent.mkdir(parents=True, exist_ok=True)
        _download(f["url"], to, f["sha256"], f.get("bytes"))
    return to


def _check_folder(ds: dict, folder: Path) -> None:
    """Every pinned file of the dataset is in the folder and matches its pin; nothing is downloaded."""
    if not folder.is_dir():
        raise Refused(f"{ds['id']}: no folder at {folder}")
    for f in ds["files"]:
        p = safe_path(folder, f["path"])
        if not p.is_file():
            raise Refused(f"{ds['id']}: {f['path']} is not in {folder}")
        if sha256_file(p) != f["sha256"]:
            raise Refused(f"{ds['id']}: {f['path']} in {folder} does not match its pinned sha256")


def fetch_dataset(place: Place, ds: dict, say=print, from_dir: Path | None = None) -> None:
    """Downloads one dataset's files and checks each against its pin, or with `from_dir` checks a folder the user
    downloaded under their own agreement and uses it in place, fetching nothing."""
    check_pins(ds)
    raw = place.raw(ds["id"])
    if from_dir is not None:
        folder = from_dir.resolve()
        _check_folder(ds, folder)
        if raw.is_symlink() or raw.exists():
            if raw.resolve() != folder:
                raise Refused(f"{ds['id']}: {raw} already holds this dataset; remove it to use {folder} instead")
        else:
            raw.parent.mkdir(parents=True, exist_ok=True)
            raw.symlink_to(folder, target_is_directory=True)
        say(f"{ds['id']}: nothing fetched, {len(ds['files'])} files in {folder} match their pins ({ds['digest']})")
        return
    if ds.get("access") == "credentialed":
        say(f"{ds['id']}: credentialed, so nothing is downloaded: get it from {ds.get('download') or ds['url']} under your own "
            f"agreement, then run fetch --dataset {ds['id']} --from <its folder>")
        return
    base = ds["download"].rstrip("/") + "/"
    if ds.get("sums"):
        check_publisher(ds, publisher_sums(_retrying(base + ds["sums"], lambda r: r.read().decode())))
        say(f"{ds['id']}: every pin equals the publisher's {ds['sums']}")
    got = kept = later = 0
    for f in ds["files"]:
        if f.get("after") == "convert":
            later += 1
            continue
        to = safe_path(raw, f["path"])
        to.parent.mkdir(parents=True, exist_ok=True)
        if to.exists() and sha256_file(to) == f["sha256"]:
            kept += 1
            continue
        if f.get("member"):
            _download_member(f, to)
        else:
            _download(f.get("url") or base + f["path"], to, f["sha256"], f.get("bytes"))
        got += 1
    say(f"{ds['id']}: {got} downloaded, {kept} already held, {len(ds['files']) - later} files match their pins ({ds['digest']})"
        + (f"; {later} more are fetched by the converter, one person at a time" if later else ""))


def fetch(place: Place, task: str | None = None, say=print, dataset: str | None = None, from_dir: Path | None = None) -> None:
    """A task's datasets, or the one dataset named. With `from_dir`, a task's folder holds one folder per dataset id."""
    if (task is None) == (dataset is None):
        raise Refused("name a task, or a dataset with --dataset, not both")
    if dataset is not None:
        fetch_dataset(place, load_dataset(place.bench, dataset), say, from_dir)
        return
    for ds in load_task(place, task)["datasets"]:
        if not ds.get("download"):
            say(f"{ds['id']}: listed, not held")
            continue
        fetch_dataset(place, ds, say, None if from_dir is None else from_dir / ds["id"])


def verify_held(place: Place, dataset: dict) -> Path:
    """Refuse a held dataset unless every file is present and matches its pin; returns its folder."""
    check_pins(dataset)
    raw = place.raw(dataset["id"])
    for f in dataset["files"]:
        p = safe_path(raw, f["path"])
        if f.get("after") == "convert" and not p.is_file():
            continue
        if not p.is_file():
            raise Refused(f"{dataset['id']}: {f['path']} is not held; run fetch first")
        if sha256_file(p) != f["sha256"]:
            raise Refused(f"{dataset['id']}: {f['path']} does not match its pinned sha256; refusing to open it")
    return raw


def read_member(z: zipfile.ZipFile, name: str, pin: dict | None) -> bytes:
    """One file out of an archive, refused unless its bytes equal its pin in the dataset file's members."""
    if not pin:
        raise Refused(f"{name} has no pin in the dataset file's members")
    data = z.read(name)
    if hashlib.sha256(data).hexdigest() != pin["sha256"] or len(data) != pin["bytes"]:
        raise Refused(f"{pin['path']} does not match its pinned sha256 and size")
    return data
