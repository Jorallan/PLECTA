"""Run PLECTA's grouping tuner as a background job.

Distinct from `render_sem.tune`, which fits the RENDER to a grayscale image and
is scored by Pearson r. This adapts PLECTA's GROUPING parameters -- which arms
continue into which -- to a domain, from a few annotated images. The two share
a word and nothing else.

It runs in a thread because a tune takes 1-3 minutes: the server handles
requests concurrently, but a request that blocks for minutes is not something a
UI can sit on. The browser starts a job and polls.

The tuner itself uses a process pool. Windows spawns rather than forks, so
workers re-import the entry module -- `run.py` guards its work behind
`if __name__ == "__main__"` (and multiprocessing imports it as `__mp_main__`
anyway), so this is safe. If that guard is ever removed, tuning dies with
BrokenProcessPool and PLECTA's `tune()` explains why.
"""
from __future__ import annotations

import contextlib
import io
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

_LOCK = threading.Lock()
_JOB: Dict[str, Any] = {"state": "idle", "log": [], "result": None,
                        "error": None, "started": None, "config_path": None}


class _Tee(io.TextIOBase):
    """Collect the tuner's progress lines so the UI can show them live."""

    def __init__(self, sink: List[str]):
        self.sink = sink
        self._buf = ""

    def write(self, s: str) -> int:
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.strip():
                self.sink.append(line.rstrip())
                del self.sink[:-400]        # keep the tail, not the history
        return len(s)


def status() -> dict:
    with _LOCK:
        job = dict(_JOB)
    job["log"] = list(job["log"])[-40:]
    return job


def start(scenes: List[str], out_path: str, mask_name: str = "",
          gt_name: str = "", budget: int = 300,
          seed: int = 0, tile_grid=(2, 2), domain: str = "") -> dict:
    """Begin a tuning run. Returns immediately; poll `status()`.

    Filenames are discovered by convention unless given explicitly, so a folder
    an annotation tool named after its scene works without renaming anything.
    """
    # PLECTA reaches sys.path via scene._import_plecta, which normally runs when
    # a mask is loaded. Tuning can be the FIRST thing a user does after opening
    # the app, so nothing may have put it there yet -- import it here rather
    # than failing with a bare ModuleNotFoundError.
    from .scene import _import_plecta

    available, _source = _import_plecta()
    if not available:
        from .depth import NOT_FOUND

        raise RuntimeError("Tuning needs the PLECTA package. " + NOT_FOUND)

    from plecta.tune import discover_scene

    with _LOCK:
        if _JOB["state"] == "running":
            raise RuntimeError("a tuning run is already in progress")
        _JOB.update(state="running", log=[], result=None, error=None,
                    started=time.time(), config_path=None)

    specs = []
    for s in scenes:
        try:
            if isinstance(s, (list, tuple)):
                # an explicit (mask, ground truth) pair -- for annotations that
                # do not live one-scene-per-folder
                mask, gt = str(s[0]), str(s[1])
                for path in (mask, gt):
                    if not Path(path).is_file():
                        raise FileNotFoundError(f"not a file: {path}")
                label = Path(mask).stem
            else:
                d = Path(s)
                label = d.name
                if mask_name or gt_name:
                    mp, gp = d / mask_name, d / gt_name
                    if not mp.is_file() or not gp.is_file():
                        raise FileNotFoundError(
                            f"{d.name}: need both {mask_name} and {gt_name}")
                    mask, gt = str(mp), str(gp)
                else:
                    mask, gt = discover_scene(d)
        except (FileNotFoundError, IndexError) as exc:
            with _LOCK:
                _JOB.update(state="error", error=str(exc))
            raise RuntimeError(str(exc)) from exc
        _JOB["log"].append(f"  {label}: {Path(mask).name} + {Path(gt).name}")
        specs.append((mask, gt))

    def worker():
        sink: List[str] = _JOB["log"]
        try:
            from plecta.predict import load_params
            from plecta.tune import TuneConfig, tune, write_config

            cfg = TuneConfig(budget=int(budget), seed=int(seed),
                             tile_grid=tuple(tile_grid))
            with contextlib.redirect_stdout(_Tee(sink)):
                result = tune(specs, load_params(), cfg,
                              workdir=Path(out_path).parent)
            payload = {
                "accept": result["accept"],
                "val_gain": result["val_gain"],
                "frozen_validation": result["frozen"]["val"],
                "tuned_validation": result["tuned"]["val"],
                "validation_pairs": result["validation_pairs"],
                "selection_trusted": result["selection_trusted"],
                "tiled": result["tiled"],
                "evaluations": result["evals"],
                "workers": result["workers"],
                "changed": {k: [a, b] for k, (a, b) in result["changed"].items()},
            }
            if result["accept"]:
                write_config(out_path, result, domain=domain)
                payload["config_path"] = str(out_path)
            else:
                # refusing to write is the point: a configuration that did not
                # beat the release parameters on held-out folds is not an
                # improvement, and silently shipping it would be worse than
                # doing nothing
                payload["config_path"] = None
            with _LOCK:
                _JOB.update(state="done", result=payload,
                            config_path=payload["config_path"])
        except Exception as exc:                      # noqa: BLE001
            import traceback
            with _LOCK:
                _JOB.update(state="error", error=str(exc),
                            trace=traceback.format_exc())

    threading.Thread(target=worker, name="plecta-grouping-tune",
                     daemon=True).start()
    return status()
