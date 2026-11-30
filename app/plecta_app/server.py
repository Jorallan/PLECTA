"""Loopback HTTP API plus static hosting for the web UI.

Local-first and deliberately boring: threaded `http.server` bound to 127.0.0.1,
no framework, no build step, no writes outside the folder the user names. Runs
are synchronous -- the whole pipeline is fast enough that a job queue would be
more machinery than the work it manages.

Extending the server
--------------------
Another app can run this one with more in it, without copying it. Before
`serve()` is called it registers what it adds, through `extend()` or by
writing to the registries directly; nothing here changes until it does, and
a server with nothing registered answers exactly as before.

* `GET_ROUTES` / `POST_ROUTES` -- the whole API surface, path -> handler. A
  GET handler takes the parsed query, a POST handler the decoded JSON body;
  both return a dict (sent as JSON) or a `Raw` (an image with headers).
  `NotFound` becomes a 404, any other exception a 400 with its trace.
* `STATIC_MOUNTS` -- URL prefix -> folder, served before the app's own
  `web/`, so an extension's page modules live under their own prefix.
* `WEB_EXTENSIONS` -- module URLs the page imports at boot (`/api/catalog`
  carries them as `web_extensions`, only when there are any); each module's
  `install(info)` runs before the page builds its controls. `web/extensions.js`
  says what the page lets a module hook into.
* `RENDER_FILTERS` -- `(result, payload) -> result`, applied in order to the
  finished reconstruction before `/api/render` and the re-SEM export draw it.
  A filter that changes anything returns a copy: the result it is handed is
  the engine's cached one.
* `EXPORT_DIR` -- where `/api/export` writes when the request names no folder.
* `result_and_scene(payload)` -- a finished run and its scene under the
  server's lock, for a route of its own that builds on the reconstruction;
  `scene_for(payload)` -- the scene alone, for a route that has to look at
  it (its pixel size, say) before it decides how to run.

Settings of its own -- and with them a height model, `Settings.solve_heights`
-- an app registers through `plecta_app.settings.extend`; every route then
builds that app's settings from the request, and `/api/catalog` carries its
entries and defaults.
"""
from __future__ import annotations

import io
import json
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple
from urllib.parse import parse_qs, urlparse

from . import presets
from . import render_sem
from . import scene as scene_io
from . import depth as D
from . import tubes
from .pipeline import Engine, tube_inputs
from .settings import CATALOG, coerce, settings_class

APP_VERSION = "1.0.0"
ROOT = Path(__file__).resolve().parent.parent
WEB_ROOT = ROOT / "web"
CONTENT_TYPES = {".html": "text/html; charset=utf-8",
                 ".js": "text/javascript; charset=utf-8",
                 ".css": "text/css; charset=utf-8",
                 ".json": "application/json; charset=utf-8",
                 ".png": "image/png",
                 ".svg": "image/svg+xml"}

# -- the extension registries (see the module docstring) -------------------
STATIC_MOUNTS: Dict[str, Path] = {}
WEB_EXTENSIONS: List[str] = []
RENDER_FILTERS: List[Callable[[dict, Dict[str, Any]], dict]] = []
EXPORT_DIR = ROOT / "exports"

_engine = Engine()
_lock = threading.Lock()
_image_cache: Dict[str, bytes] = {}


def extend(*, get: Dict[str, Callable] | None = None,
           post: Dict[str, Callable] | None = None,
           static: Dict[str, Path] | None = None,
           web: List[str] | None = None,
           render_filter: Callable[[dict, Dict[str, Any]], dict] | None = None,
           export_dir: Path | None = None) -> None:
    """Register what another app adds to this server, in one call."""
    GET_ROUTES.update(get or {})
    POST_ROUTES.update(post or {})
    for prefix, folder in (static or {}).items():
        STATIC_MOUNTS["/" + prefix.strip("/")] = Path(folder)
    for url in web or []:
        if url not in WEB_EXTENSIONS:
            WEB_EXTENSIONS.append(url)
    if render_filter is not None:
        RENDER_FILTERS.append(render_filter)
    if export_dir is not None:
        global EXPORT_DIR
        EXPORT_DIR = Path(export_dir)


class NotFound(Exception):
    """A request that was well formed but names something that is not there."""


class Raw(NamedTuple):
    """A handler's answer when it is not JSON: an image, and any extra header."""

    body: bytes
    content_type: str
    headers: Dict[str, str] = {}


def _background_png(path: Path, max_side: int = 1600) -> bytes:
    """8-bit PNG of the registered grayscale, downscaled for the 2-D view."""
    key = f"{path}|{path.stat().st_mtime_ns}|{max_side}"
    cached = _image_cache.get(key)
    if cached is not None:
        return cached
    import numpy as np
    from PIL import Image

    array = scene_io.read_gray(path)
    image = Image.fromarray((np.clip(array, 0.0, 1.0) * 255.0).astype("uint8"), "L")
    if max(image.size) > max_side:
        scale = max_side / max(image.size)
        image = image.resize((max(1, int(image.width * scale)),
                              max(1, int(image.height * scale))),
                             Image.BILINEAR)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=False)
    payload = buffer.getvalue()
    _image_cache.clear()            # one background at a time is enough
    _image_cache[key] = payload
    return payload


_PICKERS = {
    "scene": ("Choose a scene file",
              [("All supported", "*_centerlines.json *.npz *.tif *.tiff *.png"),
               ("Centrelines JSON", "*_centerlines.json"),
               ("Multilabel NPZ", "*.npz"),
               ("Label / mask / stack image", "*.tif *.tiff *.png *.bmp"),
               ("All files", "*.*")]),
    "image": ("Choose the registered grayscale",
              [("Images", "*.tif *.tiff *.png *.jpg *.jpeg *.bmp"),
               ("All files", "*.*")]),
    "config": ("Choose a tuned grouping configuration",
               [("PLECTA tuned config", "*.yaml *.yml"),
                ("All files", "*.*")]),
    "mask": ("Choose the binary mask",
             [("Mask image", "*.png *.tif *.tiff *.bmp"),
              ("All files", "*.*")]),
    "gt": ("Choose the ground-truth instances",
           [("Overlap-aware multilabel", "*.npz"),
            ("Label image", "*.tif *.tiff *.png"),
            ("All files", "*.*")]),
}


def _presets(payload: Dict[str, Any]) -> dict:
    """The parameter sets on offer, and where they were looked for.

    The folders are derived from the scene rather than remembered by the
    server: a set belongs to a dataset, so what is on offer follows whatever
    is loaded. `extra` carries folders the user browsed to in this session,
    which the page owns because the server keeps no session.
    """
    folders = presets.search_folders(payload.get("scene") or "",
                                     payload.get("image") or "")
    for extra in payload.get("extra") or []:
        folder = presets.folder_of(extra)
        if folder is not None and folder not in folders:
            folders.append(folder)
    return {"folders": [str(f) for f in folders],
            "presets": presets.listing(folders)}


def _save_preset(payload: Dict[str, Any]) -> dict:
    """Write a named set. The folder is the one the user named, or the scene's."""
    folder = payload.get("dir") or presets.folder_of(payload.get("scene") or "")
    if not folder:
        raise ValueError("no folder to save the parameter set in")
    return {"preset": presets.save(
        folder,
        name=str(payload.get("name") or ""),
        settings=coerce(payload.get("settings")).to_dict(),
        config_path=payload.get("config_path") or None,
        tuning=payload.get("tuning") or None)}


def _pick(kind: str, start: str = "") -> dict:
    """A native Windows dialog, opened by the local process that serves the UI.

    The app is local-first and the browser cannot hand back a real path, so the
    picker has to live on this side. Tk is created and destroyed per call so a
    cancelled dialog leaves nothing behind.
    """
    import tkinter as tk
    from tkinter import filedialog

    initial = ""
    if start:
        candidate = Path(start).expanduser()
        initial = str(candidate if candidate.is_dir() else candidate.parent)

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        if kind in ("folder", "preset_dir"):
            chosen = filedialog.askdirectory(
                parent=root, initialdir=initial or None,
                title=("Choose a folder to look for parameter sets in"
                       if kind == "preset_dir" else "Choose a scene folder"))
        else:
            title, filetypes = _PICKERS.get(kind, _PICKERS["scene"])
            chosen = filedialog.askopenfilename(parent=root, initialdir=initial or None,
                                                title=title, filetypes=filetypes)
    finally:
        root.destroy()
    return {"path": str(Path(chosen)) if chosen else None}


def result_and_scene(payload: Dict[str, Any]) -> tuple:
    """A finished run and the scene it came from, under one lock."""
    settings = coerce(payload.get("settings"))
    with _lock:
        return (_engine.run(settings),
                _engine.load_scene(settings.scene_path, settings.image_path,
                                   settings.grouping_config_path))


def scene_for(payload: Dict[str, Any]) -> scene_io.Scene:
    """The scene a payload's settings name, loaded (and cached) under the
    server's lock, without running the reconstruction: for an extension that
    needs to know something about the scene -- its pixel size -- before it
    decides how to run."""
    settings = coerce(payload.get("settings"))
    with _lock:
        return _engine.load_scene(settings.scene_path, settings.image_path,
                                  settings.grouping_config_path)


def _render_png(payload: Dict[str, Any]) -> tuple:
    """Re-render a finished reconstruction as an SEM-like image.

    Returns (png bytes, difference metrics). The render never touches the
    reconstruction -- it reads the result the same way an export does.
    """
    import numpy as np
    from PIL import Image

    params = render_sem.RenderParams(**_render_fields(payload))
    result, scene = result_and_scene(payload)
    for render_filter in RENDER_FILTERS:
        result = render_filter(result, payload)
    reference = (scene_io.read_gray(scene.image_path)
                 if scene.image_path is not None else None)
    image = render_sem.render(result, params, reference=reference)
    metrics = render_sem.difference(image, reference) if reference is not None else {}
    buffer = io.BytesIO()
    Image.fromarray((np.clip(image, 0, 1) * 255).astype("uint8"), "L").save(
        buffer, format="PNG")
    return buffer.getvalue(), metrics


def _tune(payload: Dict[str, Any]) -> dict:
    """Fit the render to the input SEM and report both scores.

    The untuned score is kept and returned alongside, because after tuning the
    correlation is an in-sample fit of the appearance model and no longer an
    independent check on the reconstruction.
    """
    result, scene = result_and_scene(payload)
    if scene.image_path is None:
        raise ValueError("tuning needs a registered grayscale to fit against")
    reference = scene_io.read_gray(scene.image_path)
    before = render_sem.RenderParams(**_render_fields(payload))
    tuned, info = render_sem.tune(result, reference, before)
    return {"params": {k: getattr(tuned, k) for k in render_sem.RenderParams.__dataclass_fields__},
            "before": render_sem.difference(
                render_sem.render(result, before, reference=reference), reference),
            "after": render_sem.difference(
                render_sem.render(result, tuned, reference=reference), reference),
            "info": info}


def _render_fields(payload: Dict[str, Any]) -> Dict[str, Any]:
    given = payload.get("render")
    if not isinstance(given, dict):
        return {}
    return {name: given[name]
            for name in render_sem.RenderParams.__dataclass_fields__ if name in given}


def _export(payload: Dict[str, Any]) -> dict:
    settings = coerce(payload.get("settings"))
    formats = [str(f) for f in payload.get("formats") or ["json"]]
    out_dir = Path(payload.get("out_dir") or EXPORT_DIR).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    n_theta = max(3, min(32, int(payload.get("tube_sides") or 12)))
    with _lock:
        result = _engine.run(settings)
    stem = result["scene"]["name"] or "scene"
    written = []
    meshes = None
    if {"ply", "obj"} & set(formats):
        centrelines, z, radii = tube_inputs(result)
        meshes = D.scene_tubes(centrelines, z, radii, n_theta=n_theta)
    for fmt in formats:
        if fmt == "json":
            written.append(tubes.export_result_json(out_dir / f"{stem}_depth.json", result))
        elif fmt == "csv":
            written.append(tubes.export_centerlines_csv(out_dir / f"{stem}_centerlines3d.csv", result))
        elif fmt == "ply" and meshes is not None:
            target = out_dir / f"{stem}_tubes.ply"
            D.write_ply(target, meshes)         # PLECTA's writer, so the mesh
            written.append(target)              # matches its own --tubes export
        elif fmt == "obj" and meshes is not None:
            target = out_dir / f"{stem}_tubes.obj"
            D.write_obj(target, meshes)
            written.append(target)
        elif fmt == "sem":
            png, metrics = _render_png(payload)
            target = out_dir / f"{stem}_resem.png"
            target.write_bytes(png)
            written.append(target)
            result["report"]["resem_vs_input"] = metrics
    return {"out_dir": str(out_dir), "files": [str(p) for p in written],
            "report": result["report"]}


# ── the endpoints ─────────────────────────────────────────────────────────
#
# A GET handler takes the parsed query, a POST handler takes the decoded body.
# Both return a dict to be sent as JSON, or a `Raw` when the answer is an
# image. The two tables below are the whole API surface; anything not in them
# falls through to the static files (GET) or to a 404 that says so (POST).


def _query(query: Dict[str, list], key: str) -> str:
    return (query.get(key) or [""])[0]


def _scene_of(query: Dict[str, list]) -> scene_io.Scene:
    """The scene three GET endpoints all address the same way."""
    return _engine.load_scene(_query(query, "path"), _query(query, "image"),
                              _query(query, "config"))


def _catalog(_query) -> dict:
    return {"version": APP_VERSION, "catalog": CATALOG,
            "defaults": settings_class()().to_dict(),
            # only when something is registered, so the answer a bare server
            # gives is exactly what it was
            **({"web_extensions": list(WEB_EXTENSIONS)} if WEB_EXTENSIONS else {})}


def _scene(query) -> dict:
    return _scene_of(query).summary()


def _image(query):
    scene = _scene_of(query)
    if scene.image_path is None:
        raise NotFound("this scene has no grayscale image")
    return Raw(_background_png(scene.image_path), "image/png")


def _preset_listing(query) -> dict:
    return _presets({"scene": _query(query, "scene"),
                     "image": _query(query, "image"),
                     "extra": query.get("extra") or []})


def _tune_grouping_status(_query) -> dict:
    from . import grouping_tune

    return grouping_tune.status()


def _run(payload) -> dict:
    with _lock:
        return _engine.run(coerce(payload.get("settings")))


def _render(payload) -> Raw:
    png, metrics = _render_png(payload)
    return Raw(png, "image/png", {"X-Resem-Metrics": json.dumps(metrics)})


def _tune_grouping(payload) -> dict:
    # NOT /api/tune: that fits the RENDER to a grayscale image. This adapts
    # PLECTA's grouping parameters to a domain, runs for minutes, and is
    # therefore a job the page polls.
    from . import grouping_tune

    return grouping_tune.start(
        scenes=list(payload.get("scenes") or []),
        out_path=str(payload.get("out") or ""),
        # empty means "discover by convention" -- forcing names here would
        # make every folder need renaming first
        mask_name=str(payload.get("mask_name") or ""),
        gt_name=str(payload.get("gt_name") or ""),
        budget=int(payload.get("budget") or 300),
        seed=int(payload.get("seed") or 0),
        domain=str(payload.get("domain") or ""))


def _delete_preset(payload) -> dict:
    presets.delete(str(payload.get("path") or ""))
    return {"ok": True}


def _pick_path(payload) -> dict:
    # one dialog at a time: two native modals fighting for focus is a hang
    # waiting to happen
    with _lock:
        return _pick(str(payload.get("kind") or "scene"),
                     str(payload.get("start") or ""))


def _clear_cache(_payload) -> dict:
    _engine.clear()
    return {"ok": True}


GET_ROUTES: Dict[str, Callable] = {
    "/api/catalog": _catalog,
    "/api/scene": _scene,
    "/api/image": _image,
    "/api/presets": _preset_listing,
    "/api/tune-grouping-status": _tune_grouping_status,
}

POST_ROUTES: Dict[str, Callable] = {
    "/api/run": _run,
    "/api/export": _export,
    "/api/render": _render,
    "/api/tune": _tune,
    "/api/tune-grouping": _tune_grouping,
    "/api/presets/save": _save_preset,
    "/api/presets/delete": _delete_preset,
    "/api/pick": _pick_path,
    "/api/clear-cache": _clear_cache,
}


class Handler(BaseHTTPRequestHandler):
    server_version = f"PLECTA_APP/{APP_VERSION}"

    def log_message(self, fmt, *args):          # quieter console
        return

    # -- plumbing ----------------------------------------------------------

    def _send(self, status: int, body: bytes, content_type: str,
              headers: Dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: Any, status: int = 200) -> None:
        self._send(status, json.dumps(payload).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _answer(self, handler: Callable, argument: Any) -> None:
        """Run one route and send whatever shape it returned."""
        answer = handler(argument)
        if isinstance(answer, Raw):
            self._send(200, answer.body, answer.content_type, answer.headers)
        else:
            self._json(answer)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _static(self, path: str) -> None:
        root, relative = WEB_ROOT, "index.html" if path in ("/", "") else path.lstrip("/")
        for prefix, folder in STATIC_MOUNTS.items():
            if path == prefix or path.startswith(prefix + "/"):
                root, relative = folder, path[len(prefix):].lstrip("/")
                break
        target = (root / relative).resolve()
        if root.resolve() not in target.parents or not target.is_file():
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        self._send(200, target.read_bytes(),
                   CONTENT_TYPES.get(target.suffix, "application/octet-stream"))

    # -- routes ------------------------------------------------------------

    def do_GET(self) -> None:                   # noqa: N802
        parsed = urlparse(self.path)
        handler = GET_ROUTES.get(parsed.path)
        if handler is None:
            self._static(parsed.path)
            return
        try:
            self._answer(handler, parse_qs(parsed.query))
        except NotFound as exc:                 # asked for, but not there
            self._json({"error": str(exc)}, 404)
        except Exception as exc:                # surfaced, never swallowed
            self._json({"error": str(exc), "trace": traceback.format_exc()}, 400)

    def do_POST(self) -> None:                  # noqa: N802
        parsed = urlparse(self.path)
        handler = POST_ROUTES.get(parsed.path)
        if handler is None:
            # a running server that predates a new endpoint is the usual cause
            # here, and the message should say so rather than leave the user
            # checking their own typing
            self._json({"error": f"unknown endpoint {parsed.path} — this server "
                                 f"is PLECTA_APP {APP_VERSION}; if the page "
                                 "expects it, restart the app so it picks up "
                                 "the current code"}, 404)
            return
        try:
            self._answer(handler, self._read_json())
        except Exception as exc:
            self._json({"error": str(exc), "trace": traceback.format_exc()}, 400)


def serve(host: str = "127.0.0.1", port: int = 8770, open_browser: bool = True) -> None:
    httpd = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}"
    print(f"PLECTA App {APP_VERSION} -> {url}   (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        httpd.server_close()
