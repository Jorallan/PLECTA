"""The SEM re-render: does the forward model actually show the reconstruction?"""
from __future__ import annotations

import unittest

import numpy as np

from plecta_app import render_sem as R


def scene_result(z_top=12.0, radius=6.0):
    """Two crossing rods: instance 2 sits above instance 1."""
    return {
        "scene": {"width": 200, "height": 200},
        "instances": [
            {"id": 1, "z": 0.0, "layer": 0, "radius": radius,
             "xy": [[20.0, 100.0], [180.0, 100.0]]},
            {"id": 2, "z": z_top, "layer": 1, "radius": radius,
             "xy": [[100.0, 20.0], [100.0, 180.0]]},
        ],
    }


def flat(params=None, **overrides):
    """A render with no noise or blur, so pixels can be compared directly."""
    base = dict(noise=0.0, defocus=0.0, supersample=1, match_input=False)
    base.update(overrides)
    return R.render(scene_result(), R.RenderParams(**base))


class TestForwardModel(unittest.TestCase):
    def test_occlusion_follows_the_reconstruction(self):
        image = flat()
        # at the crossing the visible surface must be the UPPER rod's, which
        # runs vertically: the core matches the vertical rod's own flank, not
        # the horizontal one's
        core = image[98:103, 98:103].mean()
        upper_flank = image[60:70, 98:103].mean()      # along rod 2
        lower_flank = image[98:103, 40:50].mean()      # along rod 1
        self.assertLess(abs(core - upper_flank), abs(core - lower_flank))

    def test_swapping_the_order_swaps_the_crossing(self):
        upper_two = flat()
        result = scene_result()
        result["instances"][0]["z"] = 12.0
        result["instances"][1]["z"] = 0.0
        upper_one = R.render(result, R.RenderParams(noise=0.0, defocus=0.0,
                                                    supersample=1, match_input=False))
        self.assertGreater(np.abs(upper_two - upper_one)[95:105, 95:105].max(), 0.02)

    def test_rims_are_brighter_than_the_rod_axis(self):
        image = flat(detector_bias=0.0)
        axis = image[100, 40:60].mean()
        rim = np.maximum(image[95, 40:60], image[105, 40:60]).mean()
        self.assertGreater(rim, axis)          # 1/cos(theta) topographic contrast

    def test_background_where_nothing_was_drawn(self):
        image = flat(background=0.1)
        self.assertAlmostEqual(float(image[5, 5]), 0.1, places=3)

    def test_depth_fade_darkens_the_buried_rod(self):
        shallow = flat(shadow_depth=0.25)
        deep = flat(shadow_depth=8.0)
        lower = (slice(98, 103), slice(40, 60))    # rod 1, the buried one
        self.assertLess(shallow[lower].mean(), deep[lower].mean())

    def test_defocus_softens_the_out_of_focus_rod(self):
        sharp = flat(defocus=0.0)
        blurred = flat(defocus=0.5, focus_depth=1.0)
        edge = (slice(90, 112), slice(40, 60))     # across the lower rod's edge
        self.assertLess(np.abs(np.diff(blurred[edge], axis=0)).max(),
                        np.abs(np.diff(sharp[edge], axis=0)).max())

    def test_render_is_deterministic_even_with_noise(self):
        params = R.RenderParams(noise=0.05, supersample=1)
        first = R.render(scene_result(), params)
        self.assertTrue(np.array_equal(first, R.render(scene_result(), params)))

    def test_supersampling_changes_nothing_but_the_edges(self):
        one = R.render(scene_result(), R.RenderParams(noise=0.0, defocus=0.0,
                                                      supersample=1, match_input=False))
        two = R.render(scene_result(), R.RenderParams(noise=0.0, defocus=0.0,
                                                      supersample=2, match_input=False))
        self.assertEqual(one.shape, two.shape)
        self.assertLess(float(np.abs(one - two).mean()), 0.05)

    def test_matching_aligns_level_with_the_reference(self):
        reference = np.full((200, 200), 0.42, dtype=np.float32)
        reference[::3] = 0.6                       # give it some spread
        image = R.render(scene_result(), R.RenderParams(noise=0.0, supersample=1,
                                                        match_input=True),
                         reference=reference)
        self.assertAlmostEqual(float(image.mean()), float(reference.mean()), delta=0.06)


class TestTuning(unittest.TestCase):
    """Fitting the appearance model, and what it is allowed to touch."""

    def _reference(self):
        # a "micrograph" made with settings the defaults do not match
        target = R.RenderParams(defocus=0.3, shadow_depth=0.6, detector_bias=0.5,
                                yield_exponent=1.8, noise=0.0, supersample=1,
                                match_input=False)
        return R.render(scene_result(), target)

    def test_tuning_improves_agreement(self):
        reference = self._reference()
        start = R.RenderParams(noise=0.0, supersample=1)
        before = R.difference(R.render(scene_result(), start, reference=reference),
                              reference)
        tuned, info = R.tune(scene_result(), reference, start, window=200, passes=1)
        after = R.difference(R.render(scene_result(), tuned, reference=reference),
                             reference)
        self.assertGreater(after["pearson_r"], before["pearson_r"])
        self.assertIn("trace", info)

    def test_tuning_only_moves_appearance(self):
        reference = self._reference()
        start = R.RenderParams(noise=0.033, supersample=2)
        tuned, _info = R.tune(scene_result(), reference, start, window=200, passes=1)
        # presentation choices are handed back untouched
        self.assertEqual(tuned.supersample, 2)
        self.assertEqual(tuned.noise, 0.033)
        for name in R.TUNABLE:
            low, high = R.TUNABLE[name]
            self.assertGreaterEqual(getattr(tuned, name), low)
            self.assertLessEqual(getattr(tuned, name), high)

    def test_tuning_cannot_reach_the_reconstruction(self):
        reference = self._reference()
        result = scene_result()
        before = [dict(record) for record in result["instances"]]
        R.tune(result, reference, R.RenderParams(supersample=1), window=200, passes=1)
        self.assertEqual(result["instances"], before)

    def test_tuning_is_deterministic(self):
        reference = self._reference()
        first, _a = R.tune(scene_result(), reference, R.RenderParams(supersample=1),
                           window=200, passes=1)
        second, _b = R.tune(scene_result(), reference, R.RenderParams(supersample=1),
                            window=200, passes=1)
        self.assertEqual(first, second)

    def test_the_window_keeps_rods_that_run_out_of_it(self):
        cropped = R._crop_result(scene_result(), (80, 80, 120, 120))
        # both rods pass through the window even though neither is contained
        self.assertEqual(len(cropped["instances"]), 2)
        self.assertEqual(cropped["scene"], {"width": 40, "height": 40})


class TestDifference(unittest.TestCase):
    def test_identical_images_score_perfectly(self):
        image = flat()
        metrics = R.difference(image, image)
        self.assertAlmostEqual(metrics["pearson_r"], 1.0, places=3)
        self.assertAlmostEqual(metrics["rmse"], 0.0, places=6)

    def test_mismatched_shapes_report_nothing_rather_than_guessing(self):
        self.assertEqual(R.difference(np.zeros((4, 4)), np.zeros((5, 5))), {})

    def test_metrics_are_finite_on_a_flat_render(self):
        metrics = R.difference(flat(), np.zeros((200, 200), dtype=np.float32))
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))


if __name__ == "__main__":
    unittest.main()
