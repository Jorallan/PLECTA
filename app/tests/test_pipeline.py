"""End-to-end tests on synthetic scenes written to a temporary folder."""
from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from plecta_app import depth as D
from plecta_app.pipeline import Engine
from plecta_app.settings import Settings, coerce

# The annotation these numbers were measured on. Not shipped: set
# PLECTA_APP_SCENE to point somewhere else. Every test that needs it skips when
# it is absent, so a fresh clone still passes.
REFERENCE_SCENE = Path(os.environ.get(
    "PLECTA_APP_SCENE",
    r"C:\Repos\data\datasets\real\manual annotation"
    r"\B58-B3-S2_100_Electron_TLD_Custom_1.66_um__manual"))


def draw_rod(canvas: np.ndarray, start, end, radius, value) -> None:
    """Paint one rod, overwriting whatever is under it (occlusion by drawing order)."""
    height, width = canvas.shape
    ys, xs = np.mgrid[0:height, 0:width]
    ax, ay = start
    bx, by = end
    dx, dy = bx - ax, by - ay
    length2 = dx * dx + dy * dy
    t = np.clip(((xs - ax) * dx + (ys - ay) * dy) / length2, 0.0, 1.0)
    distance = np.hypot(xs - (ax + t * dx), ys - (ay + t * dy))
    canvas[distance <= radius] = value


def write_scene(folder: Path, filaments, image=None) -> Path:
    payload = {"image_shape_rc": [200, 200], "default_width_px": 10.0,
               "filaments": [{"id": key, "centerline_xy": points, "width_px": width}
                             for key, points, width in filaments]}
    (folder / "scene_centerlines.json").write_text(json.dumps(payload), encoding="utf-8")
    if image is not None:
        from PIL import Image

        Image.fromarray((np.clip(image, 0, 1) * 255).astype("uint8"), "L").save(
            folder / "scene_original.png")
    return folder


class TestSyntheticScene(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_evidence_finds_the_rod_that_was_drawn_on_top(self):
        # rod 2 is painted last, so it occludes rod 1 at the crossing core
        canvas = np.full((200, 200), 0.08, dtype=np.float32)
        draw_rod(canvas, (20, 100), (180, 100), 6.0, 0.55)
        draw_rod(canvas, (100, 20), (100, 180), 6.0, 0.95)
        write_scene(self.folder,
                    [(1, [[20, 100], [180, 100]], 12.0),
                     (2, [[100, 20], [100, 180]], 12.0)],
                    image=canvas)
        result = Engine().run(Settings(scene_path=str(self.folder), radius_source="annotation_width"))
        self.assertEqual(result["report"]["n_crossings"], 1)
        crossing = result["crossings"][0]
        self.assertFalse(crossing["abstain"])
        self.assertEqual(crossing["over"], 2)
        self.assertEqual(result["report"]["n_layers"], 2)
        heights = {r["id"]: r["z"] for r in result["instances"]}
        self.assertGreater(heights[2], heights[1])
        self.assertAlmostEqual(heights[2] - heights[1], 12.0, places=6)

    def test_an_instance_reports_its_measured_width_beside_its_radius(self):
        """The filament inspector shows both, and they are different numbers.

        `radius` is what the run USED; `width` is what the annotation MEASURED.
        Under a fixed radius the two disagree, and an inspector quoting only
        one of them would be reporting a choice as though it were a
        measurement.
        """
        write_scene(self.folder,
                    [(1, [[20, 100], [180, 100]], 12.0),
                     (2, [[100, 20], [100, 180]], 7.0)])
        settings = Settings(scene_path=str(self.folder), radius_source="fixed",
                            fixed_radius_px=3.0)
        widths = {r["id"]: r["width"] for r in Engine().run(settings)["instances"]}
        radii = {r["id"]: r["radius"] for r in Engine().run(settings)["instances"]}
        self.assertEqual(widths, {1: 12.0, 2: 7.0})
        self.assertEqual(radii, {1: 3.0, 2: 3.0})

    def test_an_instance_with_no_annotated_width_says_so(self):
        """`None` rather than the fallback: the inspector has to be able to
        say "not annotated" instead of quoting the default back as data."""
        # no per-filament width AND no default: nothing was ever measured
        payload = {"image_shape_rc": [200, 200],
                   "filaments": [{"id": 1, "centerline_xy": [[20, 100], [180, 100]]},
                                 {"id": 2, "centerline_xy": [[100, 20], [100, 180]]}]}
        (self.folder / "scene_centerlines.json").write_text(
            json.dumps(payload), encoding="utf-8")
        result = Engine().run(Settings(scene_path=str(self.folder), radius_source="annotation_width"))
        self.assertEqual([r["width"] for r in result["instances"]], [None, None])

    def test_identical_rods_abstain_but_still_clear(self):
        canvas = np.full((200, 200), 0.08, dtype=np.float32)
        draw_rod(canvas, (20, 100), (180, 100), 6.0, 0.9)
        draw_rod(canvas, (100, 20), (100, 180), 6.0, 0.9)
        write_scene(self.folder,
                    [(1, [[20, 100], [180, 100]], 12.0),
                     (2, [[100, 20], [100, 180]], 12.0)],
                    image=canvas)
        result = Engine().run(Settings(scene_path=str(self.folder), radius_source="annotation_width"))
        self.assertTrue(result["crossings"][0]["abstain"])
        self.assertEqual(result["report"]["clearance_violations"], [])
        heights = sorted(r["z"] for r in result["instances"])
        self.assertAlmostEqual(heights[1] - heights[0], 12.0, places=6)

    def test_grazing_pair_is_cleared_or_honestly_reported(self):
        write_scene(self.folder,
                    [(1, [[20, 100], [180, 100]], 12.0),
                     (2, [[20, 108], [180, 108]], 12.0)])
        engine = Engine()
        on = engine.run(Settings(scene_path=str(self.folder), radius_source="annotation_width",
                                 clear_grazing_overlaps=True))
        self.assertEqual(on["report"]["n_crossings"], 0)
        self.assertEqual(on["report"]["n_grazing_overlaps"], 1)
        self.assertEqual(on["report"]["clearance_violations"], [])

        off = engine.run(Settings(scene_path=str(self.folder), radius_source="annotation_width",
                                  clear_grazing_overlaps=False))
        # the gate measures the same geometry either way: turning the option off
        # must SHOW the interpenetration, never hide it
        self.assertEqual(len(off["report"]["clearance_violations"]), 1)

    def test_no_image_means_every_crossing_abstains(self):
        write_scene(self.folder,
                    [(1, [[20, 100], [180, 100]], 12.0),
                     (2, [[100, 20], [100, 180]], 12.0)])
        result = Engine().run(Settings(scene_path=str(self.folder), radius_source="annotation_width"))
        self.assertFalse(result["report"]["image_evidence"])
        self.assertEqual(result["report"]["n_abstained"], 1)
        self.assertEqual(result["report"]["clearance_violations"], [])

    def test_radius_source_switches_the_contact_separation(self):
        write_scene(self.folder,
                    [(1, [[20, 100], [180, 100]], 12.0),
                     (2, [[100, 20], [100, 180]], 20.0)])
        engine = Engine()
        annotated = engine.run(Settings(scene_path=str(self.folder), radius_source="annotation_width"))
        self.assertAlmostEqual(annotated["report"]["film_thickness_px"], 32.0, places=6)
        fixed = engine.run(Settings(scene_path=str(self.folder),
                                    radius_source="fixed", fixed_radius_px=4.0))
        self.assertAlmostEqual(fixed["report"]["film_thickness_px"], 16.0, places=6)

    def test_repeat_runs_are_identical_and_cached(self):
        canvas = np.full((200, 200), 0.08, dtype=np.float32)
        draw_rod(canvas, (20, 100), (180, 100), 6.0, 0.5)
        draw_rod(canvas, (100, 20), (100, 180), 6.0, 0.95)
        write_scene(self.folder,
                    [(1, [[20, 100], [180, 100]], 12.0),
                     (2, [[100, 20], [100, 180]], 12.0)],
                    image=canvas)
        engine = Engine()
        settings = Settings(scene_path=str(self.folder))
        first = engine.run(settings)
        second = engine.run(settings)
        self.assertEqual(first["instances"], second["instances"])
        self.assertEqual(first["crossings"], second["crossings"])
        self.assertGreater(engine._evidence.hits, 0)

    def test_a_clean_crossing_saturates_the_score_at_its_bound(self):
        """|s| = |2 * F_inf| <= 2 by construction, and this pair reaches it.

        Worth pinning because it is what makes an abstention threshold above
        2 meaningless: the numerator |m_c - m_j| - |m_c - m_i| cannot exceed
        |m_i - m_j|, and the denominator is at least that. Two noiseless rods
        of different greys hit the bound exactly, so no threshold inside the
        range can ever abstain them.
        """
        canvas = np.full((200, 200), 0.08, dtype=np.float32)
        draw_rod(canvas, (20, 100), (180, 100), 6.0, 0.5)
        draw_rod(canvas, (100, 20), (100, 180), 6.0, 0.95)
        write_scene(self.folder,
                    [(1, [[20, 100], [180, 100]], 12.0),
                     (2, [[100, 20], [100, 180]], 12.0)],
                    image=canvas)
        crossing = Engine().run(
            Settings(scene_path=str(self.folder)))["crossings"][0]
        self.assertAlmostEqual(crossing["score"], -2.0, places=6)
        self.assertFalse(crossing["abstain"])
        self.assertEqual(crossing["over"], 2)

    def test_moving_the_abstention_threshold_reuses_the_measured_evidence(self):
        """The threshold is a decision, never a reason to re-measure.

        Both ends have to be inside the attainable range for the flip to mean
        anything, which the old `abstain_band` version of this test was not:
        band 0.45 converts to a score threshold of 2.944, above the |s| <= 2
        ceiling, so it abstained by being unreachable rather than by being
        strict. These two rods differ by less than twice the flank noise, so
        the noise floor keeps them off the bound and a threshold of 1.5 is a
        real widening.
        """
        canvas = np.full((200, 200), 0.08, dtype=np.float32)
        draw_rod(canvas, (20, 100), (180, 100), 6.0, 0.50)
        draw_rod(canvas, (100, 20), (100, 180), 6.0, 0.52)
        canvas = canvas + np.random.default_rng(3).normal(
            0.0, 0.02, canvas.shape).astype(np.float32)
        write_scene(self.folder,
                    [(1, [[20, 100], [180, 100]], 12.0),
                     (2, [[100, 20], [100, 180]], 12.0)],
                    image=canvas)
        engine = Engine()
        tight = engine.run(Settings(scene_path=str(self.folder),
                                    abstain_score=0.10))
        misses = engine._evidence.misses
        self.assertFalse(tight["crossings"][0]["abstain"])
        margin = abs(tight["crossings"][0]["score"])
        self.assertLess(0.40, margin)       # decided at the shipped threshold
        self.assertLess(margin, 1.5)        # and not against the |s| <= 2 bound

        wide = engine.run(Settings(scene_path=str(self.folder),
                                   abstain_score=1.5))
        self.assertEqual(engine._evidence.misses, misses)    # no re-measurement
        self.assertTrue(wide["crossings"][0]["abstain"])
        # the measurement did not move, only the call made from it
        self.assertEqual(wide["crossings"][0]["score"],
                         tight["crossings"][0]["score"])

    def test_the_report_says_which_rule_and_geometry_produced_it(self):
        write_scene(self.folder,
                    [(1, [[20, 100], [180, 100]], 12.0),
                     (2, [[100, 20], [100, 180]], 12.0)])
        report = Engine().run(Settings(scene_path=str(self.folder), radius_source="annotation_width"))["report"]
        self.assertEqual(report["scoring"], "noise_floored")
        self.assertAlmostEqual(report["abstain_threshold"], 0.40, places=9)

    def test_the_exported_evidence_string_follows_the_rule_that_ran(self):
        canvas = np.full((200, 200), 0.08, dtype=np.float32)
        draw_rod(canvas, (20, 100), (180, 100), 6.0, 0.55)
        draw_rod(canvas, (100, 20), (100, 180), 6.0, 0.95)
        write_scene(self.folder,
                    [(1, [[20, 100], [180, 100]], 12.0),
                     (2, [[100, 20], [100, 180]], 12.0)],
                    image=canvas)
        engine = Engine()
        scored = engine.run(Settings(scene_path=str(self.folder)))
        # PLECTA's own wording for the shipped rule: no sharpness channel
        self.assertEqual(scored["assumptions"]["evidence"],
                         "occlusion continuity (intensity, noise-floored; "
                         "one channel, no radius)")
        blind = engine.run(Settings(scene_path=str(self.folder),
                                    use_image_evidence=False))
        self.assertEqual(blind["assumptions"]["evidence"],
                         "none: every crossing abstains")


class TestSettingsCoercion(unittest.TestCase):
    def test_unknown_keys_ignored_and_numbers_clamped(self):
        # 2.0 is the whole attainable range of |s| = |2 * F_inf|, so the
        # clamp ceiling is a threshold a crossing can actually reach
        settings = coerce({"abstain_score": 99, "contact_gap_px": -5,
                           "radius_source": "nonsense", "bogus": 1})
        self.assertEqual(settings.abstain_score, 2.0)
        self.assertEqual(settings.contact_gap_px, 0.0)
        self.assertEqual(settings.radius_source, "sem_fwhm")

    def test_depth_params_follow_the_settings(self):
        params = Settings(crossing_merge_px=3.0, contact_gap_px=1.5).depth_params()
        self.assertEqual(params.merge_px, 3.0)
        self.assertEqual(params.z_gap_px, 1.5)
        self.assertIsInstance(params, D.DepthParams)


class TestUndecidedOrder(unittest.TestCase):
    """The thin placement must buy thickness without losing any decision."""

    def test_thinner_but_every_decided_relation_survives(self):
        if not REFERENCE_SCENE.is_dir():
            self.skipTest("reference dataset not present")
        engine = Engine()
        base = dict(scene_path=str(REFERENCE_SCENE), clear_grazing_overlaps=True)
        plecta = engine.run(Settings(undecided_order="id_based", **base))
        thin = engine.run(Settings(undecided_order="compact", **base))

        self.assertLessEqual(thin["report"]["film_thickness_px"],
                             plecta["report"]["film_thickness_px"])
        self.assertLessEqual(thin["report"]["n_stack_levels"],
                             plecta["report"]["n_stack_levels"])
        # same evidence, so the same crossings must be decided the same way
        self.assertEqual([c["over"] for c in thin["crossings"]],
                         [c["over"] for c in plecta["crossings"]])
        self.assertEqual(thin["report"]["n_layers"], plecta["report"]["n_layers"])
        self.assertEqual(thin["report"]["clearance_violations"], [])

        # and every decided relation still holds in the solved heights
        heights = {r["id"]: r["z"] for r in thin["instances"]}
        for crossing in thin["crossings"]:
            if crossing["over"] is None:
                continue
            lower = crossing["j"] if crossing["over"] == crossing["i"] else crossing["i"]
            self.assertGreater(heights[crossing["over"]], heights[lower],
                               f"crossing {crossing['i']}x{crossing['j']} inverted")


class TestReferenceNumbers(unittest.TestCase):
    """The measured result on the reference annotation, pinned.

    With the physics delegated to PLECTA there is no second implementation to
    compare against, so this is what catches a change in it: every headline
    number from the run these documents quote.
    """

    def test_headline_numbers_are_unchanged(self):
        """Headline numbers on the reference annotation, annotated widths,
        grazing overlaps cleared.

        The evidence score is `s = 2 * F_inf` with

            F_inf = (|m_c - m_j| - |m_c - m_i|)
                    / max(|m_i - m_j|, 2 * sigma_hat)

        and `sigma_hat = 1.4826 * MAD` of the within-rod flank residuals,
        sampled over a flat 7.5 px core. Since |s| <= 2 by construction, the
        abstention threshold `abstain_score` = 0.40 is 20% of the attainable
        range. The app must pass the whole parameter set to
        `apply_abstention(crossings, params=params)`: handing the band to the
        positional `band=` slot drives only the legacy rules and applies a
        different threshold (|s| >= 0.6190), which decides fewer crossings.

        Fewer decided relations mean fewer precedence constraints, so these
        counts (307 decided of 414, K 6, 88 components, 142.771 px) move
        together if the threshold does.
        """
        if not REFERENCE_SCENE.is_dir():
            self.skipTest("reference dataset not present")
        report = Engine().run(Settings(scene_path=str(REFERENCE_SCENE),
                                       radius_source="annotation_width",
                                       clear_grazing_overlaps=True))["report"]
        self.assertEqual(report["n_instances"], 307)
        self.assertEqual(report["n_crossings"], 414)
        self.assertEqual(report["n_decided"], 307)
        self.assertEqual(report["n_abstained"], 107)
        # every crossing is either decided or abstained: no third outcome
        self.assertEqual(report["n_decided"] + report["n_abstained"],
                         report["n_crossings"])
        self.assertEqual(report["n_relations_flipped"], 57)
        self.assertEqual(report["n_precedence_cycles_raw"], 5)
        self.assertEqual(report["n_components"], 88)
        self.assertEqual(report["n_grazing_overlaps"], 445)
        self.assertEqual(report["n_layers"], 6)
        self.assertEqual(report["n_stack_levels"], 10)
        self.assertAlmostEqual(report["film_thickness_px"], 142.771, delta=0.2)
        self.assertEqual(report["clearance_violations"], [])
        # and the run stamps the rule it was decided under, so a re-pin can
        # never be mistaken for a threshold drifting underneath it
        self.assertEqual(report["scoring"], "noise_floored")
        self.assertAlmostEqual(report["abstain_threshold"], 0.40, places=9)

    def test_the_physics_comes_from_plecta(self):
        from plecta_app import depth

        self.assertIn("plecta", depth.source().lower().replace("\\", "/"))

    def test_with_no_grayscale_k_is_one_and_the_film_is_not_flat(self):
        """With no grayscale, K is 1 while the film is still several levels deep.

        With the annotation alone and `Clear grazing overlaps too` on, nothing
        is decided (414 crossings abstain), K = 1, and the film has 5 stack
        levels, 85.9 px thick (`compact`), or 20 levels, 273.9 px (`id_based`).

        The point being pinned is the INEQUALITY, not the constants: K counts
        only what the evidence decided, so with no evidence it collapses to 1
        while the film that geometry still forces is several levels deep. A
        change that made K track the stack would be a change in what K means.
        """
        if not REFERENCE_SCENE.is_dir():
            self.skipTest("reference dataset not present")
        source = next(REFERENCE_SCENE.glob("*_centerlines.json"))
        with tempfile.TemporaryDirectory() as tmp:
            # the annotation alone: no image beside it means no evidence is
            # even attempted, which is not the same code path as switching
            # `use_image_evidence` off and is the one the README describes
            blind = Path(tmp) / "no_grayscale"
            blind.mkdir()
            shutil.copyfile(source, blind / source.name)
            engine = Engine()

            def measure(order):
                return engine.run(Settings(
                    scene_path=str(blind), radius_source="annotation_width",
                    clear_grazing_overlaps=True,
                    undecided_order=order))["report"]

            compact = measure("compact")
            id_based = measure("id_based")

        self.assertFalse(compact["image_evidence"])
        self.assertEqual(compact["n_crossings"], 414)
        self.assertEqual(compact["n_decided"], 0)
        self.assertEqual(compact["n_abstained"], 414)

        # K collapses; the film does not
        self.assertEqual(compact["n_layers"], 1)
        self.assertEqual(id_based["n_layers"], 1)
        self.assertGreater(compact["n_stack_levels"], compact["n_layers"])
        self.assertGreater(compact["film_thickness_px"], 50.0)

        # the numbers the README quotes
        self.assertEqual(compact["n_stack_levels"], 5)
        self.assertEqual(id_based["n_stack_levels"], 20)
        self.assertAlmostEqual(compact["film_thickness_px"], 85.9, delta=0.2)

    def test_stack_levels_never_fall_below_k(self):
        """`stack_levels` adds edges to `assign_layers`; it never removes one.

        Both are the longest chain in the same "is above" graph — K over the
        evidence-decided relations, levels over every constraint — so levels
        < K would mean the second had lost a relation the first kept.
        """
        if not REFERENCE_SCENE.is_dir():
            self.skipTest("reference dataset not present")
        engine = Engine()
        for grazing in (False, True):
            for evidence in (False, True):
                with self.subTest(grazing=grazing, evidence=evidence):
                    report = engine.run(Settings(
                        scene_path=str(REFERENCE_SCENE),
                        use_image_evidence=evidence,
                        clear_grazing_overlaps=grazing))["report"]
                    self.assertGreaterEqual(report["n_stack_levels"],
                                            report["n_layers"])
        self.assertEqual(report["core_mode"], "flat")
        self.assertAlmostEqual(report["core_px"], 7.5, places=9)


class TestRealSceneShape(unittest.TestCase):
    """The scene that motivated the app, when it is present on this machine."""

    def test_large_manual_annotation_completes_quickly(self):
        if not REFERENCE_SCENE.is_dir():
            self.skipTest("reference dataset not present")
        import time

        start = time.perf_counter()
        result = Engine().run(Settings(scene_path=str(REFERENCE_SCENE)))
        elapsed = time.perf_counter() - start
        self.assertEqual(result["report"]["n_instances"], 307)
        self.assertLess(elapsed, 20.0)
        self.assertTrue(math.isfinite(result["report"]["film_thickness_px"]))

    def test_the_default_reports_the_interpenetration_it_leaves(self):
        """The default is PLECTA's constraint set: crossings only.

        That leaves grazing pairs free, and on this scene some of them end up
        interpenetrating. The point of the test is that the number is REPORTED
        rather than hidden, and that switching the option on removes it.
        """
        if not REFERENCE_SCENE.is_dir():
            self.skipTest("reference dataset not present")
        engine = Engine()
        default = engine.run(Settings(scene_path=str(REFERENCE_SCENE)))
        self.assertFalse(default["report"]["grazing_constrained"])
        self.assertGreater(len(default["report"]["clearance_violations"]), 0)

        cleared = engine.run(Settings(scene_path=str(REFERENCE_SCENE),
                                      clear_grazing_overlaps=True))
        self.assertEqual(cleared["report"]["clearance_violations"], [])
        self.assertGreater(cleared["report"]["film_thickness_px"],
                           default["report"]["film_thickness_px"])

    def test_pixel_size_is_detected_and_display_only(self):
        if not REFERENCE_SCENE.is_dir():
            self.skipTest("reference dataset not present")
        engine = Engine()
        pixels = engine.run(Settings(scene_path=str(REFERENCE_SCENE)))
        self.assertGreater(pixels["scale"]["nm_per_px"], 0.0)
        self.assertFalse(pixels["scale"]["measured"])     # guessed from the name
        # a unit change must not move a single coordinate
        nanometres = engine.run(Settings(scene_path=str(REFERENCE_SCENE),
                                         length_unit="nm"))
        self.assertEqual(pixels["instances"], nanometres["instances"])
        self.assertEqual(pixels["report"]["film_thickness_px"],
                         nanometres["report"]["film_thickness_px"])


if __name__ == "__main__":
    unittest.main()
