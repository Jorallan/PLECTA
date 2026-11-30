"""Raster inputs: thinning, and every scene format the app accepts."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from plecta_app import centerlines as cl
from plecta_app import scene as scene_io
from plecta_app.pipeline import Engine
from plecta_app.settings import Settings


def rod(shape, start, end, radius) -> np.ndarray:
    ys, xs = np.mgrid[0:shape[0], 0:shape[1]]
    ax, ay = start
    bx, by = end
    dx, dy = bx - ax, by - ay
    t = np.clip(((xs - ax) * dx + (ys - ay) * dy) / (dx * dx + dy * dy), 0.0, 1.0)
    return np.hypot(xs - (ax + t * dx), ys - (ay + t * dy)) <= radius


class TestThinning(unittest.TestCase):
    def test_straight_rod_gives_its_axis_and_width(self):
        mask = rod((80, 200), (20, 40), (180, 40), 6.0)
        found = cl.centreline_from_mask(mask)
        self.assertIsNotNone(found)
        points, width = found
        self.assertAlmostEqual(width, 12.0, delta=1.5)   # the rod is 12 px across
        self.assertGreater(len(points), 40)
        # the axis is the line y = 40, and the walk spans the rod
        self.assertLess(float(np.abs(points[:, 1] - 40.0).max()), 1.6)
        self.assertLess(points[:, 0].min(), 30)
        self.assertGreater(points[:, 0].max(), 170)

    def test_curved_rod_is_ordered_along_its_length(self):
        shape = (200, 200)
        mask = np.zeros(shape, dtype=bool)
        angles = np.linspace(0.2, np.pi - 0.2, 60)
        arc = [(100 + 70 * np.cos(a), 100 + 70 * np.sin(a)) for a in angles]
        for start, end in zip(arc, arc[1:]):
            mask |= rod(shape, start, end, 5.0)
        points, _width = cl.centreline_from_mask(mask)
        step = np.hypot(*np.diff(points, axis=0).T)
        # a correctly ordered walk has near-uniform steps and no jumps back
        self.assertLess(float(step.max()), 4.0)

    def test_debris_is_reported_not_silently_dropped(self):
        pages = [(1, rod((60, 60), (10, 30), (50, 30), 4.0)),
                 (2, np.zeros((60, 60), dtype=bool)),
                 (3, rod((60, 60), (20, 20), (21, 21), 1.5))]
        centrelines, widths, skipped = cl.centrelines_from_pages(pages, (60, 60))
        self.assertEqual(sorted(centrelines), [1])
        self.assertEqual(skipped, 2)
        self.assertIn(1, widths)

    def test_thinning_is_idempotent_on_a_skeleton(self):
        mask = rod((80, 200), (20, 40), (180, 40), 6.0)
        once = cl.skeletonize(mask)
        self.assertTrue(np.array_equal(once, cl.skeletonize(once)))


class TestSceneFormats(unittest.TestCase):
    shape = (160, 240)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self._tmp.name)
        self.pages = {1: rod(self.shape, (20, 80), (220, 80), 5.0),
                      2: rod(self.shape, (120, 10), (120, 150), 5.0)}

    def tearDown(self):
        self._tmp.cleanup()

    def _write_grayscale(self, name="scene_original.png", shape=None):
        from PIL import Image

        canvas = np.full(shape or self.shape, 0.1, dtype=np.float32)
        if shape is None:
            canvas[self.pages[1]] = 0.5
            canvas[self.pages[2]] = 0.95
        path = self.folder / name
        Image.fromarray((canvas * 255).astype("uint8"), "L").save(path)
        return path

    def test_multilabel_npz(self):
        indices = [np.flatnonzero(mask.ravel()) for mask in self.pages.values()]
        path = self.folder / "scene_multilabel.npz"
        np.savez_compressed(path, shape=np.asarray(self.shape),
                            ids=np.asarray(sorted(self.pages)),
                            indptr=np.cumsum([0] + [i.size for i in indices]),
                            indices=np.concatenate(indices))
        self._write_grayscale()
        scene = scene_io.load(path)
        self.assertEqual(scene.source_kind, "multilabel_npz")
        self.assertEqual(sorted(scene.centrelines), [1, 2])
        self.assertEqual(scene.shape_rc, self.shape)
        self.assertAlmostEqual(scene.widths[1], 10.0, delta=1.5)  # 5 px radius
        self.assertIsNotNone(scene.image_path)

    def test_label_image(self):
        from PIL import Image

        labels = np.zeros(self.shape, dtype=np.uint16)
        labels[self.pages[1]] = 7
        labels[self.pages[2]] = 9
        path = self.folder / "scene_labels.tif"
        Image.fromarray(labels).save(path)
        scene = scene_io.load(path)
        self.assertEqual(scene.source_kind, "label_image")
        self.assertEqual(sorted(scene.centrelines), [7, 9])

    def test_multi_page_tiff(self):
        from PIL import Image

        frames = [Image.fromarray((mask * 255).astype("uint8"), "L")
                  for mask in self.pages.values()]
        path = self.folder / "scene_pages.tif"
        frames[0].save(path, save_all=True, append_images=frames[1:])
        scene = scene_io.load(path)
        self.assertEqual(scene.source_kind, "instance_pages")
        self.assertEqual(sorted(scene.centrelines), [1, 2])

    def test_folder_finds_the_input(self):
        payload = {"image_shape_rc": list(self.shape), "default_width_px": 10.0,
                   "filaments": [{"id": 1, "centerline_xy": [[20, 80], [220, 80]],
                                  "width_px": 10.0}]}
        (self.folder / "scene_centerlines.json").write_text(json.dumps(payload))
        self.assertEqual(scene_io.discover(self.folder).name, "scene_centerlines.json")

    def test_explicit_image_overrides_discovery(self):
        self._write_grayscale("scene_original.png")
        other = self._write_grayscale("elsewhere.png")
        payload = {"image_shape_rc": list(self.shape), "default_width_px": 10.0,
                   "filaments": [{"id": 1, "centerline_xy": [[20, 80], [220, 80]],
                                  "width_px": 10.0}]}
        path = self.folder / "scene_centerlines.json"
        path.write_text(json.dumps(payload))
        scene = scene_io.load(path, image_path=other)
        self.assertEqual(scene.image_path, other)

    def test_mismatched_image_is_refused_not_mis_sampled(self):
        self._write_grayscale("scene_original.png", shape=(80, 120))
        payload = {"image_shape_rc": list(self.shape), "default_width_px": 10.0,
                   "filaments": [{"id": 1, "centerline_xy": [[20, 80], [220, 80]],
                                  "width_px": 10.0}]}
        path = self.folder / "scene_centerlines.json"
        path.write_text(json.dumps(payload))
        scene = scene_io.load(path)
        self.assertIsNone(scene.image_path)
        self.assertTrue(any("wrong place" in note for note in scene.notes))

    def test_a_raster_scene_runs_end_to_end(self):
        indices = [np.flatnonzero(mask.ravel()) for mask in self.pages.values()]
        path = self.folder / "scene_multilabel.npz"
        np.savez_compressed(path, shape=np.asarray(self.shape),
                            ids=np.asarray(sorted(self.pages)),
                            indptr=np.cumsum([0] + [i.size for i in indices]),
                            indices=np.concatenate(indices))
        self._write_grayscale()
        result = Engine().run(Settings(scene_path=str(path)))
        self.assertEqual(result["report"]["n_instances"], 2)
        self.assertEqual(result["report"]["n_crossings"], 1)
        self.assertEqual(result["report"]["clearance_violations"], [])
        # page 2 was painted brighter and last, so it should read as the upper rod
        self.assertEqual(result["crossings"][0]["over"], 2)


if __name__ == "__main__":
    unittest.main()
