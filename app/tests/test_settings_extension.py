"""Settings and a height model another app adds: `settings.extend` registers
a subclass of `Settings` and its catalog entries, and the subclass's
`solve_heights` answers for the heights in place of the flat compact stack.
With nothing registered the app is exactly what it was.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from plecta_app import presets, server
from plecta_app import settings as app_settings
from plecta_app.pipeline import Engine, HeightStage
from plecta_app.settings import CATALOG, Settings, coerce, extend, settings_class


@dataclass(frozen=True)
class LiftSettings(Settings):
    """A toy height model: the flat stack lifted by `lift_px`, with a tilt
    along each filament as its profile."""

    ordering: str = "exact"
    lift_px: float = 0.0
    tilted: bool = False

    def solve_heights(self, stage: HeightStage):
        if not self.tilted:
            return None
        from plecta_app import depth as D
        z, _status = D.solve_metric_z(stage.ids, stage.constrained, stage.radii,
                                      stage.layers, stage.params,
                                      order_position=stage.order.get("position"))
        z = {i: v + self.lift_px for i, v in z.items()}
        points = {i: len(stage.scene.centrelines[i]) for i in stage.ids}
        return {
            "z": z, "status": "tilted",
            "profiles": {i: np.linspace(z[i] - 1.0, z[i] + 1.0, points[i]) for i in stage.ids},
            "report": {"lift_px": self.lift_px, "scale_seen": stage.nm_per_px},
            "assumptions": {"planar_instances": "a tilt of 2 px along each"},
            "instance_fields": {stage.ids[0]: {"first": True}},
            "crossing_fields": {id(c): {"seen": True} for c in stage.crossings},
            "film_thickness": 123.0,
            "violations": [],
        }


ENTRIES = [
    {"name": "ordering", "kind": "choice", "group": "Depth", "label": "Order",
     "choices": [["exact", "Exact"], ["hybrid", "Hybrid"]], "help": "replaced"},
    {"name": "lift_px", "kind": "number", "group": "Depth", "label": "Lift",
     "min": 0.0, "max": 10.0, "step": 1.0, "help": "the lift"},
    {"name": "tilted", "kind": "toggle", "group": "Depth", "label": "Tilt",
     "help": "tilt the filaments"},
]


def two_rods(folder: Path) -> Path:
    payload = {"image_shape_rc": [200, 200], "default_width_px": 10.0,
               "filaments": [
                   {"id": 1, "centerline_xy": [[20, 100], [100, 100], [180, 100]],
                    "width_px": 12.0},
                   {"id": 2, "centerline_xy": [[100, 20], [100, 100], [100, 180]],
                    "width_px": 12.0}]}
    path = folder / "scene_centerlines.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class Registered(unittest.TestCase):
    """Each test leaves the settings registry as it found it."""

    def setUp(self):
        self._saved = (app_settings._settings_class, list(CATALOG))

    def tearDown(self):
        app_settings._settings_class, catalog = self._saved
        CATALOG[:] = catalog


class TestBare(Registered):
    def test_nothing_registered_builds_the_apps_own_settings(self):
        self.assertIs(settings_class(), Settings)
        self.assertIs(type(coerce({"lift_px": 3.0})), Settings)
        self.assertEqual(server._catalog({})["defaults"], Settings().to_dict())

    def test_the_apps_own_settings_solve_no_heights(self):
        self.assertIsNone(Settings().solve_heights(None))


class TestExtend(Registered):
    def test_the_subclass_and_its_entries_are_registered(self):
        names = [entry["name"] for entry in CATALOG]
        extend(LiftSettings, ENTRIES, after="ordering")
        self.assertIs(settings_class(), LiftSettings)
        after = [entry["name"] for entry in CATALOG]
        at = names.index("ordering")
        self.assertEqual(after[:at + 1], names[:at + 1])
        self.assertEqual(after[at + 1:at + 3], ["lift_px", "tilted"])
        self.assertEqual(after[at + 3:], names[at + 1:])
        self.assertEqual(CATALOG[at]["help"], "replaced")
        extend(LiftSettings, ENTRIES, after="ordering")       # idempotent
        self.assertEqual([entry["name"] for entry in CATALOG], after)

    def test_coerce_builds_and_clamps_the_subclass(self):
        extend(LiftSettings, ENTRIES, after="ordering")
        built = coerce({"lift_px": 99.0, "tilted": 1, "ordering": "nonsense"})
        self.assertIs(type(built), LiftSettings)
        self.assertEqual(built.lift_px, 10.0)
        self.assertTrue(built.tilted)
        self.assertEqual(built.ordering, "exact")
        self.assertEqual(server._catalog({})["defaults"], LiftSettings().to_dict())

    def test_presets_keep_the_extensions_fields(self):
        extend(LiftSettings, ENTRIES, after="ordering")
        kept = presets._portable({"lift_px": 2.0, "scene_path": "x"})
        self.assertEqual(kept, {"lift_px": 2.0})

    def test_only_a_subclass_is_accepted(self):
        with self.assertRaises(TypeError):
            extend(dict, [])


class TestHeightModel(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = str(two_rods(Path(self._tmp.name)))

    def tearDown(self):
        self._tmp.cleanup()

    def run_(self, **kw):
        return Engine().run(LiftSettings(scene_path=self.path,
                                         radius_source="annotation_width", **kw))

    def test_a_model_that_answers_none_leaves_the_flat_document(self):
        flat = Engine().run(Settings(scene_path=self.path, ordering="exact",
                                     radius_source="annotation_width"))
        mine = self.run_()
        for key in ("instances", "crossings", "assumptions"):
            self.assertEqual(mine[key], flat[key])
        drop = ("timings_s", "total_s")
        self.assertEqual({k: v for k, v in mine["report"].items() if k not in drop},
                         {k: v for k, v in flat["report"].items() if k not in drop})

    def test_what_the_model_returns_reaches_the_document(self):
        flat = self.run_()
        bent = self.run_(tilted=True, lift_px=2.0, pixel_size_nm=2.5)
        report = bent["report"]
        self.assertEqual(report["metric_z_status"], "tilted")
        self.assertEqual(report["film_thickness_px"], 123.0)
        self.assertEqual(report["clearance_violations"], [])
        keys = list(report)
        self.assertEqual(keys[keys.index("ordering") + 1:keys.index("ordering") + 3],
                         ["lift_px", "scale_seen"])
        self.assertEqual(report["scale_seen"], 2.5)
        self.assertEqual(bent["assumptions"]["planar_instances"], "a tilt of 2 px along each")
        self.assertEqual(list(bent["assumptions"]), list(flat["assumptions"]))
        for a, b in zip(flat["instances"], bent["instances"]):
            self.assertAlmostEqual(b["z"], a["z"] + 2.0, places=4)
            self.assertEqual(len(b["z_profile"]), b["n_points"])
        self.assertTrue(bent["instances"][0]["first"])
        self.assertNotIn("first", bent["instances"][1])
        self.assertTrue(all(c["seen"] for c in bent["crossings"] if c["kind"] == "crossing"))
        self.assertTrue(all(list(c)[-1] == "kind" for c in bent["crossings"]))
        self.assertNotIn("z_profile", flat["instances"][0])


if __name__ == "__main__":
    unittest.main()
