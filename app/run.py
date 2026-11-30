"""Entry point: `python run.py` serves the app on http://127.0.0.1:8770.

The app needs numpy, scipy and Pillow. A bare `python` on Windows often
resolves to an interpreter that has none of them (a conda *base*, or the
Store stub), so rather than failing with a wall of pip advice this module
looks for an interpreter on the machine that already has all three and
re-launches itself there, saying which one it picked. `--no-relaunch`, or
`PLECTA_APP_NO_RELAUNCH=1`, keeps it in the current interpreter.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REQUIRED = ("numpy", "scipy", "PIL")
ROOT = Path(__file__).resolve().parent
# Importing the three is not enough. A conda environment can have all of them
# and a broken LAPACK, where `numpy.linalg.lstsq` does not raise but takes the
# whole process down (0xc06d007f, a delay-load failure). PLECTA's own grouping
# calls polyfit, so an interpreter like that must be rejected here rather than
# discovered as a mystery crash later.
PROBE = ("import numpy, scipy, PIL;"
         "numpy.linalg.lstsq(numpy.eye(2), numpy.ones(2), rcond=None)")

NOTHING_FOUND = """
PLECTA App needs numpy, scipy and Pillow. {reason}

Missing here ({exe}): {missing}

Either install them where you are:

    "{exe}" -m pip install -r requirements.txt

or build a virtual environment the launcher will find on its own:

    "{exe}" -m venv "{venv}"
    "{venv}\\Scripts\\python.exe" -m pip install -r requirements.txt
"""


def missing_here() -> list[str]:
    absent = []
    for name in REQUIRED:
        try:
            __import__(name)
        except ImportError:
            absent.append("Pillow" if name == "PIL" else name)
    return absent


def candidate_interpreters() -> list[Path]:
    """Plausible interpreters, best first, without running any of them.

    A virtual environment inside the app folder wins, because it is the one a
    user would have made *for* this app; conda environments and other repos'
    environments follow.
    """
    home = Path.home()
    candidates: list[Path] = [ROOT / ".venv" / "Scripts" / "python.exe",
                              ROOT / "venv" / "Scripts" / "python.exe",
                              ROOT.parent / ".venv" / "Scripts" / "python.exe"]
    for base in (home / "miniconda3", home / "anaconda3", home / "miniforge3"):
        envs = base / "envs"
        if envs.is_dir():
            candidates.extend(sorted(envs.glob("*/python.exe")))
        candidates.append(base / "python.exe")
    for repo in sorted(ROOT.parent.parent.glob("*/.venv/Scripts/python.exe")):
        candidates.append(repo)
    here = Path(sys.executable).resolve()
    seen: set[Path] = {here}
    unique = []
    for path in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        unique.append(resolved)
    return unique


def find_interpreter() -> Path | None:
    for candidate in candidate_interpreters():
        try:
            done = subprocess.run([str(candidate), "-c", PROBE],
                                  capture_output=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            continue
        if done.returncode == 0:
            return candidate
    return None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    # A launcher that assigns a port passes it in the environment; the
    # flag still wins where one is given, and 8770 remains the default
    # a person typing `python run.py` gets.
    parser.add_argument("--port", type=int,
                        default=int(os.environ.get("PORT") or 8770))
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--no-relaunch", action="store_true",
                        help="fail instead of looking for another interpreter")
    parser.add_argument("--scene", help="run once on this scene and exit")
    args, _unknown = parser.parse_known_args(argv)

    absent = missing_here()
    if absent:
        blocked = args.no_relaunch or os.environ.get("PLECTA_APP_NO_RELAUNCH")
        interpreter = None if blocked else find_interpreter()
        if interpreter is None:
            print(NOTHING_FOUND.format(
                exe=sys.executable, missing=", ".join(absent),
                venv=ROOT / ".venv",
                reason=("Looking for another interpreter is switched off."
                        if blocked else
                        "No interpreter on this machine has all three.")))
            return 2
        print(f"{', '.join(absent)} missing here; using {interpreter}\n")
        environment = dict(os.environ, PLECTA_APP_NO_RELAUNCH="1")
        command = [str(interpreter), str(ROOT / "run.py")] + list(
            argv if argv is not None else sys.argv[1:])
        return subprocess.call(command, env=environment)

    if args.scene:
        import json

        from plecta_app.pipeline import Engine
        from plecta_app.settings import Settings

        result = Engine().run(Settings(scene_path=args.scene))
        print(json.dumps(result["report"], indent=1))
        return 0

    from plecta_app.server import serve

    serve(host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
