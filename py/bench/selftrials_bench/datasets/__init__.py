"""The held bench datasets, each converted once into paired recordings (format 0.2, bodydata.recording) under
data/bench/recordings/<dataset>/<person>/, the folder named by the person's bench id. One module per dataset holds its
converter, `convert(raw, out, dataset)`, and the rule its labels are read by (`LABELS`, see labels.py), beside the
reader the bench prepared it with before recordings, kept until the new path is shown to give the same files."""

from __future__ import annotations

import importlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import Callable

from ..files import Place, Refused

FORMAT_VERSION = "0.2.0"
CONVERTER = {"name": "selftrials-bench convert", "version": "0.2.0"}
MODULES = {"galaxyppg-2025": "galaxyppg", "ppg-dalia-2019": "dalia", "walch-2019": "walch", "oxwalk-2022": "oxwalk",
           "kastelic-2021": "kastelic", "neudorfer-2024": "neudorfer",
           "aauwss-2025": "aauwss", "hmc-2021": "hmc", "newcastle-2015": "newcastle",
           "larcher-2026": "larcher", "scientisst-move-2024": "scientisst", "boas-2024": "boas",
           "lambe-2025": "cpet", "lambe-2026": "cpet", "carrier-2025": "cpet",
           "osasud-2022": "osasud", "mimic-perform-af-2022": "af_wear", "cinc-2017": "af_wear",
           "habitslab-2025": "habitslab", "weee-2022": "weee",
           "ptt-ppg-2022": "ptt", "healthring-2026": "healthring", "healthring-study1-2026": "healthring_study1",
           "mitbih-af-1983": "holter_af", "ltaf-2007": "holter_af",
           "hongn-2025": "hongn", "cogwear-2023": "cogwear", "lifesnaps-2022": "lifesnaps",
           "ucddb-2007": "ucddb"}
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
NO_CLOCK = ("The dataset gives no clock time, so its own seconds are stored from 1970-01-01T00:00:00Z: a stand-in for "
            "the start of its time axis, not a date anything happened on.")


def module(dataset_id: str) -> ModuleType:
    if dataset_id not in MODULES:
        raise Refused(f"no converter for {dataset_id}")
    return importlib.import_module(f".{MODULES[dataset_id]}", __name__)


def recordings(place: Place, dataset_id: str) -> Path:
    return place.data / "recordings" / dataset_id


def iso(us: int) -> str:
    """Whole microseconds since 1970 as a format time, 2026-12-14T23:00:00.000000Z."""
    return (EPOCH + timedelta(microseconds=int(us))).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def device(id: str, model: str, maker: str, role: str, worn: str, placement: dict | None, form_factor: str,
           route: str, tool: str, sensors: list[dict] | None = None) -> dict:
    """One device entry; a placement of None is left for the writer to work out from `worn`."""
    out = {"id": id, "model": model, "maker": maker, "firmware": None, "worn": worn, "role": role,
           "form_factor": form_factor, "route": {"name": route, "tool": tool, "tool_version": None}}
    if placement is not None:
        out["placement"] = placement
    if sensors:
        out["sensors"] = sensors
    return out


def place_on(site: str, side: str | None = None, dominant: bool | None = None, detail: str | None = None) -> dict:
    out = {"site": site, "side": side, "dominant": dominant}
    return {**out, "detail": detail} if detail else out


def describe(dataset: dict, pid: str, *, person: dict, session: dict, devices: list[dict], references: dict[str, str],
             clocks: list[dict], streams: list[dict], members: list[dict], consent: str) -> dict:
    """A person's description in format 0.2; `references` names each measure's reference device, the first being the
    recording's main one. The originals are the pinned members (or files) the converter read for this person."""
    licence = dataset.get("licence") or {}
    return {
        "format_version": FORMAT_VERSION,
        "id": f"{dataset['id']}-{pid.lower()}",
        "person": {"pseudonym": pid, **person},
        "session": session,
        "devices": devices,
        "reference": next(iter(references.values())),
        "references": references,
        "clocks": clocks,
        "streams": streams,
        "licence": {"id": licence.get("name", "see the dataset"), "url": licence.get("url")},
        "consent": {"public": True, "basis": "dataset-licence", "note": consent},
        "source": {"dataset": dataset["id"], "doi": dataset.get("doi"), "cite": dataset.get("cite"),
                   "version": dataset.get("version"), "converted_by": CONVERTER,
                   "originals": [{"path": m["path"], "sha256": m["sha256"], "bytes": m["bytes"]} for m in members]},
    }


def write_people(out: Path, people: list[str], person: Callable[[str], tuple[dict, dict]], say=print,
                 only: list[str] | None = None) -> list[Path]:
    """One recording folder per person under `out`, named by the person's id; a folder already written is left as it is."""
    from bodydata import recording

    if stray := sorted(set(only or []) - set(people)):
        raise Refused(f"{stray[0]} is not one of this dataset's people")
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for pid in only or people:
        folder = out / pid
        if folder.exists():
            say(f"  {pid}: {folder} is already written; left as it is")
        else:
            description, tables = person(pid)
            recording.write(folder, description, tables, writer=CONVERTER)
            say(f"  {pid}: {len(tables)} streams written to {folder}")
        written.append(folder)
    return written


def convert(place: Place, dataset: dict, say=print, only: list[str] | None = None) -> list[Path]:
    """Every person of a held dataset not yet converted, written to data/bench/recordings/<dataset>/."""
    return module(dataset["id"]).convert(place.raw(dataset["id"]), recordings(place, dataset["id"]), dataset, say=say, only=only)
