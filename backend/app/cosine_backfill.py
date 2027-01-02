"""Adds the cosine to runs that were saved before predictions carried one.

Each run is predicted again from its own image and settings. The cosine is kept
only if that gives the saved places, in the saved order, with the saved `prob`;
otherwise the run stays as it is. Nothing else in a saved run changes.

Runs with a cosine are skipped, so a pass that stops halfway goes on at the next
start of the server.
"""
import json
import logging
import math
from collections.abc import Callable

from .history import HistoryStore

log = logging.getLogger(__name__)
RUNS = ("baseline", "intervention")


def _has_cosine(result: dict) -> bool:
    return all("cosine" in p for name in RUNS for p in result[name]["predictions"])


def _add_cosine(result: dict, rerun: dict) -> bool:
    """False if the two are not the same predictions; `result` is then not to be used."""
    for name in RUNS:
        saved, again = result[name]["predictions"], rerun[name]["predictions"]
        if len(saved) != len(again):
            return False
        for old, new in zip(saved, again):
            if (old["lat"], old["lon"]) != (new["lat"], new["lon"]):
                return False
            # The same places can come out of slightly different settings, for
            # instance if somebody moved a slider between running and saving.
            if not math.isclose(old["prob"], new["prob"], rel_tol=1e-3):
                return False
            old["cosine"] = new["cosine"]
    return True


def _fill(store: HistoryStore, run_id: int, rerun: Callable[[bytes, dict], dict]) -> bool:
    files = {name: json.loads(store.read(run_id, name)) for name in ("state.json", "summary.json")}
    results = [content["result"] for content in files.values()]
    if all(_has_cosine(result) for result in results):
        return True
    again = rerun(store.read(run_id, "image"), files["state.json"])
    if not all(_add_cosine(result, again) for result in results):
        return False
    store.replace(run_id, {name: json.dumps(content).encode() for name, content in files.items()})
    return True


def fill_missing(store: HistoryStore, rerun: Callable[[bytes, dict], dict]):
    for run_id in store.ids():
        try:
            if not _fill(store, run_id, rerun):
                log.warning("Saved run %s keeps no cosine: predicting it again gave another result", run_id)
        except Exception as exc:  # noqa: BLE001 -- one damaged run must not stop the others
            log.warning("Saved run %s keeps no cosine: %s: %s", run_id, type(exc).__name__, exc)
