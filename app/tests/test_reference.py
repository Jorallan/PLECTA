"""The generated reference must describe what the code actually does."""
from __future__ import annotations

import importlib.util
import os
import unittest
from dataclasses import fields
from pathlib import Path

from plecta_app.depth import DepthParams
from plecta_app.pipeline import Engine
from plecta_app.reference import FIXED_CONSTANTS, RENDER_FIELDS, REPORT_FIELDS
from plecta_app.render_sem import RenderParams
from plecta_app.settings import CATALOG, Settings

# Which live `DepthParams` field each fixed-constant row quotes. The document
# is generated, but these VALUES are hand-written prose, so regenerating it
# cannot catch a physics change that moved one of them — this mapping can.
QUOTED_CONSTANTS = {
    "w_intensity": ("w_intensity",),
    "w_sharpness": ("w_sharpness",),
    "window_px / core_px": ("window_px", "core_px"),
    "min_flank_px": ("min_flank_px",),
    "exact_max_nodes": ("exact_max_nodes",),
}

ROOT = Path(__file__).resolve().parent.parent
# The generated parameter reference and its generator are not part of this
# repository. PLECTA_REPORTS names the folder that holds them (a `plecta_app`
# subfolder); the test that needs them skips when they are absent.
REPORTS = Path(os.environ.get("PLECTA_REPORTS", ROOT.parent / "reports"))
DOC = REPORTS / "plecta_app" / "parameters.md"
GENERATOR = REPORTS / "plecta_app" / "tools" / "generate_parameter_reference.py"


class TestReferenceCoverage(unittest.TestCase):
    def test_every_parameter_is_described(self):
        described = {entry["name"] for entry in CATALOG}
        declared = {f.name for f in fields(Settings)}
        self.assertEqual(described, declared,
                         "settings and catalog have drifted apart")

    def test_every_report_field_is_described(self):
        described = {name for name, _section, _text in REPORT_FIELDS}
        emitted = set(_sample_report())
        missing = emitted - described - {"total_s"}
        self.assertEqual(missing, set(),
                         f"report fields with no description: {sorted(missing)}")
        stale = described - emitted
        self.assertEqual(stale, set(),
                         f"described fields the report no longer emits: {sorted(stale)}")

    def test_every_render_field_is_described(self):
        described = set(RENDER_FIELDS)
        declared = {f.name for f in fields(RenderParams)}
        self.assertEqual(described, declared)

    def test_fixed_constants_are_named_things(self):
        self.assertGreater(len(FIXED_CONSTANTS), 0)
        for name, value, why in FIXED_CONSTANTS:
            self.assertTrue(name and value and why)

    def test_fixed_constants_quote_the_live_values(self):
        """The numbers in the document must be the numbers PLECTA is using.

        These rows are prose, rendered verbatim into `parameters.md` and
        pinned there byte-for-byte — so a stale number is enforced as correct
        rather than caught. This is the check that fails instead, naming the
        constant that moved.
        """
        params = DepthParams()
        quoted = {name: value for name, value, _why in FIXED_CONSTANTS}
        for name, attributes in QUOTED_CONSTANTS.items():
            self.assertIn(name, quoted,
                          f"{name} is no longer a fixed-constants row")
            for attribute in attributes:
                live = getattr(params, attribute)
                text = f"{live:g}" if isinstance(live, float) else str(live)
                self.assertIn(text, quoted[name],
                              f"{name} quotes {quoted[name]!r}, but "
                              f"DepthParams.{attribute} is {live!r}")

    def test_the_document_on_disk_is_current(self):
        """Build the document in memory and compare, without writing to disk.

        Running the generator here would make the test pass by rewriting the
        very file it is checking. Skipped where the reports folder is absent.
        """
        if not GENERATOR.is_file():
            self.skipTest(f"no documentation generator at {GENERATOR}")
        self.assertTrue(DOC.is_file(), f"run {GENERATOR}")
        spec = importlib.util.spec_from_file_location("_gen", GENERATOR)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(DOC.read_text(encoding="utf-8"), module.build(),
                         f"{DOC} is stale: run {GENERATOR}")
        for entry in CATALOG:
            self.assertIn(f"`{entry['name']}`", DOC.read_text(encoding="utf-8"),
                          f"{entry['name']} is missing from the document")


def _sample_report() -> set:
    """Field names a real run emits, from a two-rod scene in a temp folder."""
    import json
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        payload = {"image_shape_rc": [200, 200], "default_width_px": 10.0,
                   "filaments": [
                       {"id": 1, "centerline_xy": [[20, 100], [180, 100]],
                        "width_px": 12.0},
                       {"id": 2, "centerline_xy": [[100, 20], [100, 180]],
                        "width_px": 12.0}]}
        path = Path(folder) / "scene_centerlines.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        engine = Engine()
        # an annotation with no image beside it: the annotated width
        report = engine.run(Settings(scene_path=str(path),
                                     radius_source="annotation_width"))["report"]
    return set(report)


if __name__ == "__main__":
    unittest.main()
