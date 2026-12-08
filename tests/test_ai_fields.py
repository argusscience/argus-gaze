"""AI LMOT fields of the gaze specification, read from an ETVision 1.0.12 recording
(tests/data/etvision_1.0.12_ai_objects_excerpt.csv: rows of a pouring demonstration,
recorded 2026-12-03 with ET3Space off and a two-object model, 1 = mug, 2 = thermos;
tests/data/etvision_1.0.12_ssc_no_et3space_excerpt.csv: rows of a later recording that day
with a stationary scene camera)."""
import math
import os
import unittest

from argus_gaze.csvfile import read_csv
from argus_gaze.gaze import GAZE_FIELDS, gazed_object, spec_values, to_gaze_sample

DATA = os.path.join(os.path.dirname(__file__), "data", "etvision_1.0.12_ai_objects_excerpt.csv")


def samples():
    desc, records = read_csv(DATA)
    out = []
    for rec in records:
        s = to_gaze_sample(rec, desc.header.units or "cm", et3space=bool(desc.header.et3space))
        out.append((rec, s, spec_values(s)))
    return out


def nan(x):
    return all(math.isnan(v) for v in x)


class AIFieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = samples()
        cls.by_time = {round(rec.time_s, 3): (rec, s, v) for rec, s, v in cls.rows}

    def test_fields_present_with_spec_sizes(self):
        for _, _, v in self.rows:
            for name, (_, size, _) in GAZE_FIELDS.items():
                self.assertEqual(len(v[name]), size, name)

    def test_point_on_object(self):
        rec, s, v = self.by_time[0.0]
        self.assertEqual(v["gaze_object"], [1])
        self.assertAlmostEqual(v["head_camera_point"][0], 679.56, places=2)
        self.assertAlmostEqual(v["head_camera_point"][1], 489.62, places=2)
        self.assertEqual(v["gaze_object_box"], [638.0, 487.0, 132.0, 174.0])
        self.assertAlmostEqual(v["gaze_in_box"][0], 0.815, places=3)
        self.assertAlmostEqual(v["gaze_in_box"][1], 0.515, places=3)
        # the position within the box agrees with the box and the point of gaze
        u, w = v["gaze_object_box"][0], v["gaze_object_box"][2]
        self.assertAlmostEqual((v["head_camera_point"][0] - (u - w / 2)) / w, v["gaze_in_box"][0], places=2)

    def test_blink_holds_no_point(self):
        rec, s, v = self.by_time[1.55]
        self.assertEqual(v["valid"], [0.0, 0.0])
        self.assertTrue(nan(v["head_camera_point"]))
        self.assertTrue(nan(v["gaze_object_box"]) and nan(v["gaze_in_box"]))

    def test_blink_keeps_etvision_object(self):
        rec, s, v = self.by_time[1.617]
        self.assertEqual(v["gaze_object"], [2])          # as ETVision sent it
        self.assertTrue(nan(v["gaze_in_box"]))           # follows the point of gaze: not available

    def test_gaze_at_the_edge_of_a_box(self):
        # ETVision writes -200 for the position within the box when gaze sits just outside its edge
        rec, s, v = self.by_time[3.589]
        self.assertEqual(v["gaze_object"], [2])
        self.assertEqual(v["gaze_object_box"], [745.0, 522.0, 182.0, 392.0])
        self.assertTrue(nan(v["gaze_in_box"]))

    def test_two_objects_of_one_type(self):
        rec, s, v = self.by_time[5.05]
        self.assertEqual(len(s.objects), 3)
        self.assertEqual(sum(o["type"] == 2 for o in s.objects), 2)
        self.assertEqual(v["gaze_object"], [1])
        self.assertEqual(gazed_object(s)["centre_px"], (637.0, 384.0))

    def test_no_object(self):
        rec, s, v = self.by_time[1.533]
        self.assertEqual(v["gaze_object"], [0])
        self.assertFalse(nan(v["head_camera_point"]))
        self.assertTrue(nan(v["gaze_object_box"]) and nan(v["gaze_in_box"]))


if __name__ == "__main__":
    unittest.main()


class StationaryCameraWithoutET3SpaceTests(unittest.TestCase):
    """Without ET3Space, ETVision records the stationary camera video but writes 0, 0 for the
    gaze on its image; workcell_camera_point must then be NaN, not the image corner."""

    def test_no_point_on_the_workcell_camera(self):
        path = os.path.join(os.path.dirname(__file__), "data", "etvision_1.0.12_ssc_no_et3space_excerpt.csv")
        desc, records = read_csv(path)
        self.assertFalse(desc.header.et3space)
        for rec in records:
            self.assertEqual(rec.values["ssc_horz_gaze_coord"], 0.0)
            v = spec_values(to_gaze_sample(rec, "cm", et3space=False))
            self.assertTrue(nan(v["workcell_camera_point"]))
