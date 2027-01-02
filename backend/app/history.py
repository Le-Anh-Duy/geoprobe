"""Saved runs on this server's disk, the same for everybody who opens the page.

One folder per run, named by the time it was saved (in milliseconds):
`summary.json` for the list, `state.json` with everything else on the page, and
`image`. Deleting moves the folder to `deleted/`; moving it back restores it.
"""
import json
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, Header, HTTPException, Response, UploadFile
from fastapi import Path as PathParam

from .image_metadata import strip_metadata

MAX_RUNS = 200
MAX_TOTAL_BYTES = 2 * 1024**3  # deleted runs included
MAX_IMAGE_BYTES = 50 * 1024**2
MAX_STATE_BYTES = 4 * 1024**2
MAX_SUMMARY_BYTES = 64 * 1024


def default_folder() -> Path:
    if folder := os.environ.get("GEOPROBE_HISTORY_DIR"):
        return Path(folder)
    if os.environ.get("GEOPROBE_PUBLIC_HOST"):
        # Beside the releases, not inside one: deployment deletes old releases.
        return Path.home() / ".local/share/geoprobe-host/history"
    return Path(__file__).resolve().parents[2] / "history"


class HistoryFull(Exception):
    pass


class HistoryStore:
    def __init__(self, folder: Path):
        self.folder = folder
        self.deleted = folder / "deleted"
        self._lock = threading.Lock()

    def _runs(self) -> list[Path]:
        if not self.folder.is_dir():
            return []
        return [run for run in self.folder.iterdir() if re.fullmatch(r"[0-9]+", run.name, re.ASCII)]

    def summaries(self) -> list[dict]:
        """Newest first."""
        found = []
        for run in self._runs():
            try:
                found.append({**json.loads((run / "summary.json").read_bytes()), "id": int(run.name)})
            except (OSError, ValueError, TypeError):
                continue  # one damaged run must not hide the others
        return sorted(found, key=lambda summary: summary["id"], reverse=True)

    def add(self, summary: bytes, state: bytes, image: bytes) -> int:
        with self._lock:
            runs = self._runs()
            used = sum(file.stat().st_size for file in self.folder.rglob("*") if file.is_file())
            if len(runs) >= MAX_RUNS:
                raise HistoryFull(f"the history holds {MAX_RUNS} runs, delete some first")
            if used + len(summary) + len(state) + len(image) > MAX_TOTAL_BYTES:
                raise HistoryFull("the history has no space left")
            run_id = max([time.time_ns() // 1_000_000, *(int(run.name) + 1 for run in runs)])
            # Written under another name first, so that nobody sees half a run.
            pending = self.folder / f"saving-{run_id}"
            pending.mkdir(parents=True)
            try:
                (pending / "summary.json").write_bytes(summary)
                (pending / "state.json").write_bytes(state)
                (pending / "image").write_bytes(image)
                pending.rename(self.folder / str(run_id))
            except OSError:
                shutil.rmtree(pending, ignore_errors=True)
                raise
            return run_id

    def read(self, run_id: int, name: str) -> bytes:
        return (self.folder / str(run_id) / name).read_bytes()

    def ids(self) -> list[int]:
        """Newest first."""
        return sorted((int(run.name) for run in self._runs()), reverse=True)

    def replace(self, run_id: int, files: dict[str, bytes]):
        """Each file changes in one step, so a reader, or a server that stops
        here, finds the old one or the new one, never a part."""
        with self._lock:
            run = self.folder / str(run_id)  # missing if somebody deleted it: stays deleted
            for name, data in files.items():
                pending = run / f"{name}.new"
                with pending.open("wb") as file:
                    file.write(data)
                    file.flush()
                    os.fsync(file.fileno())
                pending.replace(run / name)

    def delete(self, run_id: int):
        with self._lock:
            self.deleted.mkdir(parents=True, exist_ok=True)
            (self.folder / str(run_id)).rename(self.deleted / f"{run_id}")


def create_router(store: HistoryStore, max_pixels: int | None = None) -> APIRouter:
    router = APIRouter(prefix="/history")
    RunId = Annotated[int, PathParam(ge=0, lt=10**15)]

    def from_the_page(x_geoprobe: Annotated[str, Header()]):
        """Another website can make a visitor's browser post a form here, but
        it cannot add a header to it."""

    def read_json(upload: UploadFile, limit: int) -> bytes:
        data = read_upload(upload, limit)
        try:
            if isinstance(json.loads(data), dict):
                return data
        except ValueError:
            pass
        raise HTTPException(422, "Malformed run")

    def read_upload(upload: UploadFile, limit: int) -> bytes:
        data = upload.file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, "This run is too large for the history")
        return data

    def read_file(run_id: int, name: str) -> bytes:
        try:
            return store.read(run_id, name)
        except OSError as exc:
            raise HTTPException(404, "This run is no longer in the history") from exc

    @router.get("")
    def summaries():
        return store.summaries()

    @router.get("/{run_id}/state")
    def state(run_id: RunId):
        return Response(read_file(run_id, "state.json"), media_type="application/json")

    @router.get("/{run_id}/image")
    def image(run_id: RunId):
        # Not as an image or a page: an uploaded file must not be able to run as
        # part of GeoProbe when somebody opens its address.
        return Response(read_file(run_id, "image"), media_type="application/octet-stream",
                        headers={"X-Content-Type-Options": "nosniff"})

    # POST for every change: the public proxy lets no other method through.
    @router.post("", dependencies=[Depends(from_the_page)])
    def add(summary: UploadFile = File(...), state: UploadFile = File(...), image: UploadFile = File(...)):
        try:
            picture = strip_metadata(read_upload(image, MAX_IMAGE_BYTES), max_pixels)
        except ValueError as exc:
            raise HTTPException(422, f"Could not save the image: {exc}") from exc
        try:
            run_id = store.add(read_json(summary, MAX_SUMMARY_BYTES), read_json(state, MAX_STATE_BYTES), picture)
        except HistoryFull as exc:
            raise HTTPException(507, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(507, f"the server could not write the history ({exc.strerror})") from exc
        return {"id": run_id}

    @router.post("/{run_id}/delete", status_code=204, dependencies=[Depends(from_the_page)])
    def delete(run_id: RunId):
        try:
            store.delete(run_id)
        except FileNotFoundError:
            pass  # somebody else was faster
        except OSError as exc:
            raise HTTPException(507, f"the server could not change the history ({exc.strerror})") from exc

    return router
