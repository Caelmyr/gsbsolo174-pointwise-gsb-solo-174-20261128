"""Unit and HTTP tests for the balance-mobile assembly ledger and repeat.

Run with: python -m unittest discover -s tests -v
"""
import io
import json
import tempfile
import unittest

import numpy as np
from PIL import Image

from trayscan.frame import Frame, Scene
from trayscan.mobile import (
    CHECK_STATES,
    mobile_ledger,
    mobile_repeat,
    parse_card,
)
from trayscan.mobile_demo import DEMO_CARD
from trayscan.values import InputError
from trayscan.web import create_app


def frame(shape=(24, 24)):
    scene = Scene.read(
        {
            "name": "card photograph", "captured_at": "2026-11-29T08:00:00Z",
            "instrument": "test-rig", "orientation": "upright", "light_mode": "reflected",
            "specimen_kind": "surface-reference", "specimen_part": "surface-patch",
            "mm_per_pixel": 0.025, "notes": "",
        },
        synthetic=True,
    )
    rgb = np.full((*shape, 3), 120, dtype=np.uint8)
    return Frame(rgb, np.ones(shape, dtype=bool), scene)


# A hand-verified card: every rod balances exactly at its own eye.
# R-01: S-01 18g @80mm = S-02 16g @90mm (1440 each); sub = 40g
# R-02: S-03 22g @70mm = S-04 14g @110mm (1540 each); sub = 44g
# R-03: R-01 sub 40g @80mm = S-05 32g @100mm (3200 each); sub = 82g
# R-04: R-02 sub 44g @82mm = R-03 sub 82g @44mm (3608 each); top, total 138g
class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.frame = frame()

    def test_demo_card_balances_every_rod_exactly(self):
        report, arrays = mobile_ledger(self.frame, {"card": DEMO_CARD})
        stats = report["statistics"]
        self.assertTrue(stats["feasible"])
        self.assertEqual(stats["assemblies_found"], 1)
        self.assertEqual(stats["labels_retained"], 2)
        self.assertEqual(stats["top_rod"], "R-04")
        self.assertEqual(stats["total_mobile_mass_g"], 138.0)
        self.assertEqual(stats["worst_relative_mismatch"], 0.0)
        self.assertFalse(stats["options_truncated"])
        for step in report["rod_steps"]:
            self.assertLessEqual(step["relative_mismatch"], 0.005)
            self.assertEqual(step["left_torque_g_mm"], step["right_torque_g_mm"])
        self.assertEqual(arrays["main"].shape, self.frame.shape)

    def test_every_piece_used_once_and_single_top_rod(self):
        report, _ = mobile_ledger(self.frame, {"card": DEMO_CARD})
        rods = [p for p in report["assembly_parts"] if p["kind"] == "rod"]
        stones = [p for p in report["assembly_parts"] if p["kind"] == "stone"]
        self.assertTrue(all(p["used_once"] for p in report["assembly_parts"]))
        self.assertEqual(sum(p["top_rod"] for p in rods), 1)
        self.assertEqual(len(rods), 4)
        self.assertEqual(len(stones), 5)

    def test_cord_lengths_are_staggered(self):
        report, _ = mobile_ledger(self.frame, {"card": DEMO_CARD})
        cords = {s["depth"]: s["cord_length_mm"] for s in report["rod_steps"]}
        self.assertEqual(len(cords), len(set(cords.values())))

    def test_tray_tone_readings_retained(self):
        report, _ = mobile_ledger(self.frame, {"card": DEMO_CARD})
        stats = report["statistics"]
        self.assertEqual(stats["native_measured_pixels"], 24 * 24)
        self.assertEqual(stats["native_coverage"], 1.0)
        self.assertIsNotNone(stats["median_native_light"])

    def test_infeasible_card_reports_reason_and_blocks_verify(self):
        card = json.loads(json.dumps(DEMO_CARD))
        for rod in card["rods"]:
            rod["left_holes"] = [{"distance_mm": 5.0, "hole_code": rod["id"] + "-L"}]
            rod["right_holes"] = [{"distance_mm": 5.0, "hole_code": rod["id"] + "-R"}]
        report, _ = mobile_ledger(self.frame, {"card": card})
        self.assertFalse(report["statistics"]["feasible"])
        self.assertFalse(report["decision"]["usable"])
        self.assertIn("No combination", report["decision"]["reason"])

    def test_piece_count_must_leave_single_top(self):
        card = json.loads(json.dumps(DEMO_CARD))
        card["stones"].pop()
        with self.assertRaises(InputError):
            parse_card(card)

    def test_only_catalog_holes_are_chosen(self):
        report, _ = mobile_ledger(self.frame, {"card": DEMO_CARD})
        catalog = {r["id"]: {h["hole_code"] for side in ("left_holes", "right_holes") for h in r[side]}
                   for r in DEMO_CARD["rods"]}
        for step in report["rod_steps"]:
            self.assertIn(step["left_hole_code"], catalog[step["rod"]])
            self.assertIn(step["right_hole_code"], catalog[step["rod"]])

    def test_both_orientations_of_a_partition_are_explored(self):
        # R-03 only balances with the 40g sub on the left and the 32g stone on
        # the right; a partition filter that fixed one orientation would miss it.
        report, _ = mobile_ledger(self.frame, {"card": DEMO_CARD})
        r3 = next(s for s in report["rod_steps"] if s["rod"] == "R-03")
        self.assertEqual(r3["left_hangs"]["id"], "R-01")
        self.assertEqual(r3["right_hangs"]["id"], "S-05")
        self.assertEqual((r3["left_arm_mm"], r3["right_arm_mm"]), (80.0, 100.0))

    def test_plan_selection_is_reopened(self):
        first, _ = mobile_ledger(self.frame, {"card": DEMO_CARD})
        guidance = first["guidance"]
        second, _ = mobile_repeat(self.frame, {"assembly_finding": guidance, "observations": []})
        self.assertEqual(second["statistics"]["selected_plan"], guidance["selected_plan"])
        self.assertEqual(second["statistics"]["top_rod"], "R-04")


def _correct_observations(steps):
    return [
        {
            "rod": s["rod"], "orientation": s["orientation"],
            "left": {"hole_code": s["left_hole_code"], "distance_mm": s["left_arm_mm"],
                     "hangs_id": s["left_hangs"]["id"]},
            "right": {"hole_code": s["right_hole_code"], "distance_mm": s["right_arm_mm"],
                      "hangs_id": s["right_hangs"]["id"]},
        }
        for s in steps
    ]


class RepeatTests(unittest.TestCase):
    def setUp(self):
        self.frame = frame()
        self.guidance = mobile_ledger(self.frame, {"card": DEMO_CARD})[0]["guidance"]
        self.steps = mobile_ledger(self.frame, {"card": DEMO_CARD})[0]["rod_steps"]

    def _repeat(self, observations):
        return mobile_repeat(
            self.frame, {"assembly_finding": self.guidance, "observations": observations}
        )[0]

    def test_all_correct_observations_verify(self):
        report = self._repeat(_correct_observations(self.steps))
        self.assertTrue(report["decision"]["usable"])
        self.assertEqual(report["statistics"]["checks_passed"], 4)
        for state in ("wrong_clasp", "wrong_hang", "illegible_positions"):
            self.assertEqual(report["statistics"][state], 0)
        self.assertTrue(all(c["status"] == "ok" for c in report["receiving_checks"]))

    def test_wrong_clasp_wrong_hang_and_illegible_are_distinct(self):
        cases = [
            (lambda o: o[0]["left"].__setitem__("hole_code", "R01-L1"), "wrong_clasp"),
            (lambda o: o[1]["right"].__setitem__("hangs_id", "S-01"), "wrong_hang"),
            (lambda o: o[2]["left"].__setitem__("position_illegible", True), "illegible_position"),
        ]
        for mutate, expected in cases:
            observations = _correct_observations(self.steps)
            mutate(observations)
            report = self._repeat(observations)
            self.assertFalse(report["decision"]["usable"])
            statuses = {c["rod"]: c["status"] for c in report["receiving_checks"]}
            self.assertIn(expected, statuses.values())

    def test_reversed_rod_is_a_wrong_clasp_failure(self):
        observations = _correct_observations(self.steps)
        observations[3]["orientation"] = "turned-end-for-end"
        report = self._repeat(observations)
        self.assertFalse(report["decision"]["usable"])
        self.assertEqual(report["receiving_checks"][3]["status"], "wrong_clasp")

    def test_missing_rod_observation_is_illegible(self):
        report = self._repeat(_correct_observations(self.steps)[:3])
        self.assertFalse(report["decision"]["usable"])
        self.assertEqual(report["statistics"]["illegible_positions"], 1)

    def test_arm_distance_mismatch_is_wrong_clasp(self):
        observations = _correct_observations(self.steps)
        observations[0]["right"]["distance_mm"] = self.steps[0]["right_arm_mm"] * 1.5
        report = self._repeat(observations)
        self.assertEqual(report["receiving_checks"][0]["status"], "wrong_clasp")

    def test_unknown_rod_observation_rejected(self):
        observations = _correct_observations(self.steps)
        observations.append({"rod": "R-99"})
        with self.assertRaises(InputError):
            self._repeat(observations)

    def test_raster_guard(self):
        guidance = json.loads(json.dumps(self.guidance))
        guidance["grid"] = [99, 99]
        with self.assertRaises(InputError):
            mobile_repeat(self.frame, {"assembly_finding": guidance, "observations": []})

    def test_status_vocabulary_is_closed(self):
        report = self._repeat([])
        self.assertTrue(set(CHECK_STATES) >= {c["status"] for c in report["receiving_checks"]})


class MinimalAndToleranceTests(unittest.TestCase):
    def setUp(self):
        self.frame = frame((10, 10))

    def _card(self, right_arm):
        return {
            "stones": [
                {"id": "a", "weight_g": 12.0, "tag_code": "ta", "cell_position": "c1"},
                {"id": "b", "weight_g": 8.0, "tag_code": "tb", "cell_position": "c2"},
            ],
            "rods": [
                {"id": "r", "weight_g": 3.0, "eye_position": "e", "orientation": "up",
                 "left_holes": [{"distance_mm": 40.0, "hole_code": "rL"}],
                 "right_holes": [{"distance_mm": right_arm, "hole_code": "rR"}]},
            ],
            "labels": [],
        }

    def test_minimal_two_stone_one_rod_mobile(self):
        report, _ = mobile_ledger(self.frame, {"card": self._card(60.0)})
        self.assertTrue(report["statistics"]["feasible"])
        self.assertEqual(report["statistics"]["top_rod"], "r")
        self.assertEqual(report["statistics"]["total_mobile_mass_g"], 23.0)

    def test_balance_tolerance_accepts_then_rejects_near_miss(self):
        loose, _ = mobile_ledger(self.frame, {"card": self._card(60.3), "balance_tolerance": 0.005})
        self.assertTrue(loose["statistics"]["feasible"])
        strict, _ = mobile_ledger(self.frame, {"card": self._card(60.3), "balance_tolerance": 0.001})
        self.assertFalse(strict["statistics"]["feasible"])
        self.assertFalse(strict["decision"]["usable"])


class AlternativeLabelTests(unittest.TestCase):
    def setUp(self):
        self.frame = frame()
        self.card = {
            "stones": [
                {"id": "A", "weight_g": 10.0, "tag_code": "tA", "cell_position": "cA"},
                {"id": "B", "weight_g": 10.0, "tag_code": "tB", "cell_position": "cB"},
                {"id": "C", "weight_g": 20.0, "tag_code": "tC", "cell_position": "cC"},
                {"id": "D", "weight_g": 10.0, "tag_code": "tD", "cell_position": "cD"},
                {"id": "E", "weight_g": 20.0, "tag_code": "tE", "cell_position": "cE"},
            ],
            "rods": [
                {"id": "r1", "weight_g": 2.0, "eye_position": "e1", "orientation": "up",
                 "left_holes": [{"distance_mm": 50.0, "hole_code": "r1L"}],
                 "right_holes": [{"distance_mm": 50.0, "hole_code": "r1R"}]},
                {"id": "r2", "weight_g": 2.0, "eye_position": "e2", "orientation": "up",
                 "left_holes": [{"distance_mm": 40.0, "hole_code": "r2L"},
                                {"distance_mm": 80.0, "hole_code": "r2L2"}],
                 "right_holes": [{"distance_mm": 80.0, "hole_code": "r2R"},
                                 {"distance_mm": 40.0, "hole_code": "r2R2"}]},
                {"id": "r3", "weight_g": 2.0, "eye_position": "e3", "orientation": "up",
                 "left_holes": [{"distance_mm": 40.0, "hole_code": "r3L"}],
                 "right_holes": [{"distance_mm": 44.0, "hole_code": "r3R"}]},
                {"id": "rt", "weight_g": 3.0, "eye_position": "et", "orientation": "up",
                 "left_holes": [{"distance_mm": 44.0, "hole_code": "rtL"}],
                 "right_holes": [{"distance_mm": 32.0, "hole_code": "rtR"}]},
            ],
            "labels": [
                {"id": "labAB", "stones": ["A", "B"]},
                {"id": "labCD", "stones": ["C", "D"]},
            ],
        }

    def test_plans_rank_two_labels_first_then_one_with_cohung_pair(self):
        report, _ = mobile_ledger(self.frame, {"card": self.card})
        options = report["options"]
        self.assertGreaterEqual(len(options), 2)
        self.assertEqual(options[0]["labels_retained"], ["labAB", "labCD"])
        single = next(o for o in options if o["labels_retained"] == ["labAB"])
        self.assertEqual(single["other_label_pair_cohung"], ["labCD"])
        none_kept = [o for o in options if not o["labels_retained"]]
        self.assertTrue(none_kept)

    def test_selecting_single_label_plan_persists(self):
        report, _ = mobile_ledger(self.frame, {"card": self.card, "selected_plan": "plan-02"})
        selected = next(o for o in report["options"] if o["selected"])
        self.assertEqual(selected["plan_id"], "plan-02")
        reopened, _ = mobile_repeat(
            self.frame, {"assembly_finding": report["guidance"], "observations": []}
        )
        self.assertEqual(reopened["statistics"]["selected_plan"], "plan-02")


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.client = create_app(tempfile.mkdtemp()).test_client()
        workspace = self.client.post("/api/workspaces", json={"title": "Mobile HTTP"}).get_json()
        self.wid = workspace["id"]
        rgb = np.full((32, 32, 3), 130, dtype=np.uint8)
        photo = io.BytesIO()
        Image.fromarray(rgb).save(photo, "PNG")
        photo.seek(0)
        support = io.BytesIO()
        Image.fromarray(np.full((32, 32), 255, dtype=np.uint8)).save(support, "PNG")
        support.seek(0)
        capture = self.client.post(
            f"/api/workspaces/{self.wid}/captures",
            data={"photo": (photo, "p.png"), "support": (support, "m.png"), "name": "card",
                  "orientation": "upright", "mm_per_pixel": ".025",
                  "specimen_kind": "surface-reference", "specimen_part": "surface-patch",
                  "light_mode": "reflected", "captured_at": "2026-11-29T08:00:00Z"},
            content_type="multipart/form-data",
        ).get_json()
        self.cid = capture["id"]

    def _measure(self, operation, params, save=True):
        return self.client.post(
            f"/api/workspaces/{self.wid}/measure",
            json={"operation": operation, "captures": [self.cid], "params": params, "save": save},
        )

    def test_ledger_save_and_reproduce(self):
        response = self._measure("mobile-ledger", {"card": DEMO_CARD})
        self.assertEqual(response.status_code, 201)
        result = response.get_json()
        reproduce = self.client.post(f"/api/results/{result['id']}/reproduce", json={}).get_json()
        self.assertTrue(reproduce["match"])

    def test_good_repeat_can_verify_but_bad_repeat_cannot(self):
        ledger = self._measure("mobile-ledger", {"card": DEMO_CARD}).get_json()
        steps = ledger["report"]["rod_steps"]
        observations = _correct_observations(steps)
        good = self._measure("mobile-repeat",
                             {"assembly_finding": ledger["report"]["guidance"], "observations": observations})
        self.assertEqual(good.status_code, 201)
        good_id = good.get_json()["id"]
        review = self.client.post(
            f"/api/results/{good_id}/review",
            json={"status": "verified", "revision": 0, "reviewer": "AB", "note": ""},
        )
        self.assertEqual(review.status_code, 201)

        bad_obs = json.loads(json.dumps(observations))
        bad_obs[0]["left"]["hole_code"] = "R01-L1"
        bad = self._measure("mobile-repeat",
                            {"assembly_finding": ledger["report"]["guidance"], "observations": bad_obs}).get_json()
        blocked = self.client.post(
            f"/api/results/{bad['id']}/review",
            json={"status": "verified", "revision": 0, "reviewer": "AB", "note": ""},
        )
        self.assertEqual(blocked.status_code, 400)

    def test_example_card_endpoint(self):
        response = self.client.get("/api/mobile/example-card.json")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(json.loads(response.data)["card"]["card_id"], "P3-MOBILE-01")

    def test_invalid_card_returns_400(self):
        card = json.loads(json.dumps(DEMO_CARD))
        card["rods"][0]["right_holes"] = []
        response = self._measure("mobile-ledger", {"card": card}, save=False)
        self.assertEqual(response.status_code, 400)
        self.assertIn("clasp hole", response.get_json()["error"])


if __name__ == "__main__":
    unittest.main()
