"""Serves the built web UI (dist/) from the same origin as the API, when it exists."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.core.config import Settings

DEFAULT_STATIC_DIR = Path(__file__).resolve().parents[3] / "dist"  # <repo>/dist, built by Vite


def mount_frontend(app: FastAPI, settings: Settings) -> None:
    static_dir = Path(settings.static_dir) if settings.static_dir else DEFAULT_STATIC_DIR
    if not (static_dir / "index.html").exists():
        return
    if (static_dir / "assets").exists():
        app.mount("/assets", StaticFiles(directory=static_dir / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    async def spa(path: str):
        if path.startswith("api/"):
            return JSONResponse({"error": "Not found"}, status_code=404)
        candidate = (static_dir / path).resolve()
        if path and candidate.is_file() and static_dir.resolve() in candidate.parents:
            return FileResponse(candidate)
        return FileResponse(static_dir / "index.html")
