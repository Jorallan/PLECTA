"""Named parameter sets, saved beside the data they were tuned on.

A tune produces two things worth keeping: PLECTA's tuned grouping configuration
(the YAML the tuner writes) and the app parameters that were in effect when it
was made. Six months later neither is much use without the other, so both go
into one named set.

A set lives in `plecta_presets/` **inside the folder the user pointed at** --
next to the images, so it travels with the dataset rather than sitting in an
application folder the next machine will not have. The YAML is copied in beside
the set, which is what makes moving the folder move everything the set needs; a
set whose YAML has since gone missing still loads its parameters and says what
is gone, rather than failing.

Paths are deliberately NOT stored. A set restores parameters, never which
dataset you were looking at: loading one must not silently repoint the app at
somebody else's images. The one exception is the grouping configuration, which
is resolved from the copy inside the set folder.

Folders that were tuned before any of this existed still show up: a loose
`plecta_tuned*.yaml` is listed as a configuration with no parameters attached,
so it can be applied like anything else.
"""
from __future__ import annotations

import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .settings import Settings, settings_class

DIRNAME = "plecta_presets"
KIND = "plecta_app.preset"
VERSION = 1

# Everything in Settings except the three paths: those name one machine's copy
# of one dataset, and restoring them is never what "load my parameters" meant.
_MACHINE_SPECIFIC = ("scene_path", "image_path", "grouping_config_path")
PORTABLE = tuple(name for name in Settings().to_dict()
                 if name not in _MACHINE_SPECIFIC)

_LOOSE_CONFIG = ("plecta_tuned*.yaml", "plecta_tuned*.yml")


def slug(name: str) -> str:
    """A filename from a display name, without losing which set is which."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", str(name)).strip("-").lower()
    return cleaned or "set"


def folder_of(path: str | Path) -> Optional[Path]:
    """The folder a scene path names -- the folder itself if it is one."""
    if not path:
        return None
    candidate = Path(str(path)).expanduser()
    try:
        if candidate.is_dir():
            return candidate.resolve()
        if candidate.parent.exists():
            return candidate.parent.resolve()
    except OSError:
        return None
    return None


def search_folders(*paths: str | Path) -> List[Path]:
    """Where to look for sets, in order, without repeats.

    The scene folder first, then its parent: a dataset is often one folder per
    image inside one folder per experiment, and a set tuned on the experiment
    should be offered to every image in it.
    """
    found: List[Path] = []
    for path in paths:
        folder = folder_of(path)
        if folder is None:
            continue
        for candidate in (folder, folder.parent):
            if candidate.is_dir() and candidate not in found:
                found.append(candidate)
    return found


def _portable(settings: Dict[str, Any] | None) -> Dict[str, Any]:
    """The portable fields of `settings`: this app's, and those of the
    settings an extension registered (`settings.extend`)."""
    given = dict(settings or {})
    names = tuple(name for name in settings_class()().to_dict()
                  if name not in _MACHINE_SPECIFIC)
    return {name: given[name] for name in names if name in given}


def save(folder: str | Path, name: str, settings: Dict[str, Any] | None = None,
         config_path: str | Path | None = None,
         tuning: Dict[str, Any] | None = None) -> dict:
    """Write one set into `folder`, returning it as `listing` would.

    An existing set of the same name is overwritten: a name is how the user
    refers to it, so two sets sharing one would be worse than replacing it.
    """
    target = Path(str(folder)).expanduser()
    if not target.is_dir():
        raise ValueError(f"not a folder: {target}")
    display = str(name).strip() or "unnamed set"
    home = target / DIRNAME
    home.mkdir(parents=True, exist_ok=True)
    stem = slug(display)

    stored_config = None
    if config_path:
        source = Path(str(config_path)).expanduser()
        if not source.is_file():
            raise ValueError(f"no such grouping configuration: {source}")
        copy = home / f"{stem}{source.suffix or '.yaml'}"
        # copying is what makes the set self-contained; a set that only pointed
        # at the tuner's output would break the first time the folder moved
        if source.resolve() != copy.resolve():
            shutil.copyfile(source, copy)
        stored_config = copy.name

    record = {
        "kind": KIND,
        "version": VERSION,
        "name": display,
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "settings": _portable(settings),
        "grouping_config": stored_config,
        "tuning": dict(tuning or {}),
    }
    path = home / f"{stem}.json"
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    return _describe(path, record)


def _describe(path: Path, record: Dict[str, Any]) -> dict:
    """One listing entry: the set, plus where it is and what it can still do."""
    config = record.get("grouping_config")
    resolved = (path.parent / config) if config else None
    return {
        "path": str(path),
        "folder": str(path.parent.parent),
        "name": record.get("name") or path.stem,
        "created": record.get("created"),
        "settings": _portable(record.get("settings")),
        "n_settings": len(_portable(record.get("settings"))),
        "grouping_config_path": str(resolved) if resolved else None,
        "grouping_config_missing": bool(resolved and not resolved.is_file()),
        "tuning": record.get("tuning") or {},
        "source": "set",
    }


def _loose(folder: Path) -> List[dict]:
    """Tuner output in a folder with no set wrapped around it."""
    entries = []
    for pattern in _LOOSE_CONFIG:
        for config in sorted(folder.glob(pattern)):
            entries.append({
                "path": str(config),
                "folder": str(folder),
                "name": config.stem,
                "created": datetime.fromtimestamp(
                    config.stat().st_mtime).astimezone().isoformat(
                        timespec="seconds"),
                "settings": {},
                "n_settings": 0,
                "grouping_config_path": str(config),
                "grouping_config_missing": False,
                "tuning": {},
                "source": "config",
            })
    return entries


def listing(folders: Iterable[str | Path]) -> List[dict]:
    """Every set found under the given folders, newest first.

    A folder that cannot be read is skipped rather than raising: the list is
    an offering, and one unreadable folder should not empty it.
    """
    seen: set = set()
    entries: List[dict] = []
    for raw in folders:
        folder = Path(str(raw)).expanduser()
        if not folder.is_dir() or folder in seen:
            continue
        seen.add(folder)
        home = folder / DIRNAME
        if home.is_dir():
            for path in sorted(home.glob("*.json")):
                try:
                    record = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if record.get("kind") != KIND:
                    continue
                entries.append(_describe(path, record))
        try:
            entries.extend(_loose(folder))
        except OSError:
            continue
    entries.sort(key=lambda e: e.get("created") or "", reverse=True)
    return entries


def read(path: str | Path) -> dict:
    """One set, ready to apply. A loose YAML reads back as a set with no
    parameters, so the caller has one shape to handle either way."""
    target = Path(str(path)).expanduser()
    if not target.is_file():
        raise ValueError(f"no such parameter set: {target}")
    if target.suffix.lower() in (".yaml", ".yml"):
        for entry in _loose(target.parent):
            if Path(entry["path"]).resolve() == target.resolve():
                return entry
        raise ValueError(f"not a tuned grouping configuration: {target}")
    record = json.loads(target.read_text(encoding="utf-8"))
    if record.get("kind") != KIND:
        raise ValueError(f"not a PLECTA App parameter set: {target}")
    return _describe(target, record)


def delete(path: str | Path) -> None:
    """Remove a set and the configuration copied into it, nothing else."""
    target = Path(str(path)).expanduser()
    if target.suffix.lower() != ".json" or target.parent.name != DIRNAME:
        # a loose tuner YAML is the tuner's output, not ours to delete
        raise ValueError("only a saved parameter set can be deleted here")
    try:
        record = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        record = {}
    config = record.get("grouping_config")
    if config:
        copy = target.parent / config
        if copy.is_file():
            copy.unlink()
    target.unlink()
