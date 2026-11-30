"""Saved parameter sets: what a set promises, and what it must never do.

Two promises carry the feature. A set is SELF-CONTAINED -- the tuned grouping
configuration is copied inside it, so moving the folder moves everything it
needs. And a set is about PARAMETERS, never about data: loading one must not be
able to repoint the app at whichever images the set was made from.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import fields
from pathlib import Path

from plecta_app import presets
from plecta_app.settings import Settings


class PresetCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.data = self.root / "B58_scene"
        self.data.mkdir()
        self.config = self.data / "plecta_tuned.yaml"
        self.config.write_text("domain: test\n", encoding="utf-8")
        self.addCleanup(self._tmp.cleanup)


class TestPortability(PresetCase):
    def test_paths_are_never_stored(self):
        """A set restores parameters; which images are open stays the user's.

        Storing `scene_path` would make loading somebody else's set silently
        swap the data under the reconstruction, which is the one thing a
        parameter set must not be able to do.
        """
        saved = presets.save(self.data, "portable", {
            "scene_path": r"C:\somebody\else\mask.png",
            "image_path": r"C:\somebody\else\sem.tif",
            "grouping_config_path": r"C:\somebody\else\tuned.yaml",
            "abstain_score": 0.55,
        })
        self.assertEqual(saved["settings"], {"abstain_score": 0.55})
        raw = json.loads(Path(saved["path"]).read_text(encoding="utf-8"))
        for name in ("scene_path", "image_path", "grouping_config_path"):
            self.assertNotIn(name, raw["settings"])

    def test_portable_covers_every_settable_parameter(self):
        """A parameter added to Settings has to be saved, or silently lost."""
        declared = {f.name for f in fields(Settings)}
        paths = {"scene_path", "image_path", "grouping_config_path"}
        self.assertEqual(set(presets.PORTABLE), declared - paths)

    def test_the_configuration_is_copied_into_the_set(self):
        """Self-contained: the set keeps its own copy of the YAML."""
        saved = presets.save(self.data, "copied", {}, config_path=self.config)
        copy = Path(saved["grouping_config_path"])
        self.assertTrue(copy.is_file())
        self.assertEqual(copy.parent.name, presets.DIRNAME)
        self.assertEqual(copy.read_text(encoding="utf-8"),
                         self.config.read_text(encoding="utf-8"))
        # deleting the tuner's own output leaves the set working
        self.config.unlink()
        self.assertFalse(presets.read(saved["path"])["grouping_config_missing"])

    def test_a_missing_configuration_is_reported_not_raised(self):
        """A half-broken set still loads its parameters and says what is gone."""
        saved = presets.save(self.data, "broken", {"abstain_score": 0.3},
                             config_path=self.config)
        Path(saved["grouping_config_path"]).unlink()
        back = presets.read(saved["path"])
        self.assertTrue(back["grouping_config_missing"])
        self.assertEqual(back["settings"], {"abstain_score": 0.3})


class TestListing(PresetCase):
    def test_sets_are_found_from_the_scene_file(self):
        """The user points at an image; the sets beside it are what is offered."""
        presets.save(self.data, "beside the images", {"length_unit": "nm"})
        folders = presets.search_folders(str(self.data / "sem.tif"))
        names = [entry["name"] for entry in presets.listing(folders)]
        self.assertIn("beside the images", names)

    def test_the_parent_folder_is_searched_too(self):
        """One folder per image inside one folder per experiment is the norm,
        and a set tuned on the experiment belongs to every image in it."""
        presets.save(self.root, "experiment wide", {})
        folders = presets.search_folders(str(self.data / "sem.tif"))
        names = [entry["name"] for entry in presets.listing(folders)]
        self.assertIn("experiment wide", names)

    def test_loose_tuner_output_is_offered(self):
        """A folder tuned before any of this existed is not a dead end."""
        found = presets.listing([self.data])
        loose = [e for e in found if e["source"] == "config"]
        self.assertEqual(len(loose), 1)
        self.assertEqual(Path(loose[0]["grouping_config_path"]), self.config)
        self.assertEqual(loose[0]["n_settings"], 0)

    def test_newest_first(self):
        first = presets.save(self.data, "older", {})
        second = presets.save(self.data, "newer", {})
        # created stamps can tie on a fast machine, so order the two by hand
        raw = json.loads(Path(first["path"]).read_text(encoding="utf-8"))
        raw["created"] = "2020-01-01T00:00:00+00:00"
        Path(first["path"]).write_text(json.dumps(raw), encoding="utf-8")
        del second
        sets = [e for e in presets.listing([self.data]) if e["source"] == "set"]
        self.assertEqual([e["name"] for e in sets], ["newer", "older"])

    def test_an_unreadable_folder_does_not_empty_the_list(self):
        presets.save(self.data, "still here", {})
        found = presets.listing([self.data, self.root / "not-a-folder"])
        self.assertIn("still here", [e["name"] for e in found])

    def test_a_foreign_json_is_ignored(self):
        """The set folder is not a place to execute whatever JSON turns up."""
        home = self.data / presets.DIRNAME
        home.mkdir(parents=True, exist_ok=True)
        (home / "notes.json").write_text('{"name": "not a set"}', encoding="utf-8")
        sets = [e for e in presets.listing([self.data]) if e["source"] == "set"]
        self.assertEqual(sets, [])


class TestWriting(PresetCase):
    def test_the_same_name_replaces_rather_than_multiplies(self):
        """A name is how the user refers to a set; two of one would be worse."""
        presets.save(self.data, "one name", {"abstain_score": 0.2})
        presets.save(self.data, "one name", {"abstain_score": 0.8})
        sets = [e for e in presets.listing([self.data]) if e["source"] == "set"]
        self.assertEqual(len(sets), 1)
        self.assertEqual(sets[0]["settings"]["abstain_score"], 0.8)

    def test_names_that_are_not_filenames_still_work(self):
        saved = presets.save(self.data, "B58 / SEM @ 1.66 \u00b5m", {})
        self.assertEqual(Path(saved["path"]).name, "b58-sem-1-66-m.json")
        self.assertEqual(saved["name"], "B58 / SEM @ 1.66 \u00b5m")

    def test_a_missing_configuration_is_refused_at_save_time(self):
        with self.assertRaises(ValueError):
            presets.save(self.data, "no config", {},
                         config_path=self.data / "absent.yaml")

    def test_saving_needs_a_real_folder(self):
        with self.assertRaises(ValueError):
            presets.save(self.data / "absent", "nowhere", {})

    def test_delete_removes_the_set_and_its_copy_only(self):
        saved = presets.save(self.data, "temporary", {}, config_path=self.config)
        copy = Path(saved["grouping_config_path"])
        presets.delete(saved["path"])
        self.assertFalse(Path(saved["path"]).exists())
        self.assertFalse(copy.exists())
        # the tuner's own output is not ours to remove
        self.assertTrue(self.config.is_file())

    def test_delete_refuses_anything_that_is_not_a_set(self):
        """Deleting is aimed at one file shape; everything else is a mistake."""
        with self.assertRaises(ValueError):
            presets.delete(self.config)


if __name__ == "__main__":
    unittest.main()
