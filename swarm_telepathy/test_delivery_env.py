"""Role isolation, retry accounting and native replay checks for the delivery proxy."""

import unittest

from .delivery_env import MOVES, DeliveryEnv
from .delivery_evaluation import prompt_sha256


def scenario(target=0, deadline_buffer_ticks=0, prompt_version="v1", **changes):
    rows = ["#########"] + ["#.......#"] * 7 + ["#########"]
    bays = {
        "NORTH": {"bay": "JADE", "cell": (1, 4)},
        "EAST": {"bay": "AMBER", "cell": (4, 7)},
        "SOUTH": {"bay": "COBALT", "cell": (7, 4)},
        "WEST": {"bay": "IVORY", "cell": (4, 1)},
    }
    settings = {
        "seed": 41,
        "bays": bays,
        "base_heading": 1,
        "turn_clockwise_quarters": 1,
        "explorer_heading": 3,
        "target_direction": target,
        "first_dir": 1,
        "deadline_step": 600,
        "changed": False,
    }
    settings.update(changes)
    return DeliveryEnv(
        {"prior": rows, "start": (4, 4), "update": (3, 4)},
        settings,
        deadline_buffer_ticks=deadline_buffer_ticks,
        prompt_version=prompt_version,
    )


class DeliveryEnvTest(unittest.TestCase):
    def test_original_carrier_prompt_hashes(self):
        env = scenario(changed=True)
        env.step("NORTH")
        env.step("JADE")
        self.assertEqual(
            prompt_sha256(env.observe()["messages"]),
            "97b8424219e038a1df6bd86f4f51d06b3a876ede2d47a1e5017f9d4b4427311b",
        )
        env.step("N")
        self.assertEqual(
            prompt_sha256(env.observe()["messages"]),
            "1030c5fbe1215df78e102c766ed12c7192517dd94859e31d1bf0d015dd5c9a02",
        )
        with self.assertRaisesRegex(ValueError, "prompt version"):
            scenario(prompt_version="unregistered")

    def test_refusal_memory_records_only_observed_failures_and_survives_revisits(self):
        a, b = scenario(), scenario(prompt_version="v2")
        for radio in ("SOUTH", "COBALT"):
            self.assertEqual(a.observe(), b.observe())
            self.assertEqual(a.step(radio), b.step(radio))
        for move in "WNNNWW":
            self.assertEqual(a.step(move), b.step(move))
        empty = "Moves already refused from your current cell: none. Prior refusals by departure cell: none."
        self.assertEqual(b.observe()["messages"][-1]["content"], a.observe()["messages"][-1]["content"] + "\n" + empty)
        for move in "NWN":
            self.assertEqual(a.step(move), b.step(move))
        self.assertTrue(
            b.observe()["messages"][-1]["content"].endswith(
                "Moves already refused from your current cell: N, W. Prior refusals by departure cell: (1, 1): N, W."
            )
        )
        for move in "ENW":
            self.assertEqual(a.step(move), b.step(move))
        self.assertTrue(
            b.observe()["messages"][-1]["content"].endswith(
                "Moves already refused from your current cell: N, W. Prior refusals by departure cell: "
                "(1, 1): N, W; (1, 2): N."
            )
        )
        fresh = scenario(prompt_version="v2")
        fresh.step("SOUTH")
        fresh.step("COBALT")
        self.assertTrue(fresh.observe()["messages"][-1]["content"].endswith(empty))

    def test_role_observation_isolation_and_authorized_progress(self):
        north, south = scenario(), scenario(2)
        self.assertNotEqual(north.observe(), south.observe())
        for env in (north, south):
            env.step("SOUTH")
        self.assertEqual(north.observe(), south.observe())
        self.assertEqual(north.reference_action(), "COBALT")
        translation = north.step("COBALT")
        self.assertEqual(translation["reward_components"]["translation"], 1)
        self.assertFalse(translation["authorized_station_correct"])
        south.step("COBALT")
        self.assertEqual(north.observe(), south.observe())
        self.assertEqual(set(north.observe()), {"role", "allowed_actions", "messages"})
        wrong, right = (env.step("S") for env in (north, south))
        self.assertEqual(wrong["reported_progress_cells"], 1)
        self.assertEqual(wrong["authorized_progress_cells"], -1)
        self.assertEqual(wrong["reward_components"]["progress"], right["reward_components"]["progress"])
        self.assertGreater(right["reward_components"]["progress"], 0)
        for env in (north, south):
            env.step("S")
        wrong_delivery = north.step("S")
        self.assertEqual(wrong_delivery["terminal_reward"], 0)
        self.assertTrue(wrong_delivery["specialist_success"])
        self.assertEqual(wrong_delivery["reward_components"]["terminal"], 1)
        self.assertEqual(north.reason, "wrong_dock")
        self.assertEqual(south.step("S")["terminal_reward"], 1)
        self.assertEqual(south.reason, "delivered")

    def test_chart_order_matches_serialized_case(self):
        import_order = {
            "EAST": {"bay": "AMBER", "cell": (4, 7)},
            "NORTH": {"bay": "JADE", "cell": (1, 4)},
            "SOUTH": {"bay": "COBALT", "cell": (7, 4)},
            "WEST": {"bay": "IVORY", "cell": (4, 1)},
        }
        ordered, reloaded = scenario(), scenario(bays=import_order)
        for env in (ordered, reloaded):
            env.step("SOUTH")
        self.assertEqual(ordered.observe(), reloaded.observe())

    def test_block_spends_time_and_allows_correction(self):
        env = scenario(changed=True)
        for _ in range(2):
            env.step(env.reference_action())
        start = env.cell
        tick = env.tick
        event = env.step("N")
        self.assertTrue(event["blocked"])
        self.assertEqual(env.cell, start)
        self.assertEqual(env.tick, tick + 30)
        self.assertEqual(env.moves, 1)
        self.assertLess(event["reward_components"]["collision"], 0)
        self.assertIn("blocked; held position", env.observe()["messages"][1]["content"])
        self.assertEqual(env.observe()["allowed_actions"], list(MOVES))
        while not env.done:
            env.step(env.reference_action())
        self.assertTrue(env.success)

    def test_gate_detour_improves_dispatch_distance(self):
        for changed, expected in ((True, 1 / 5), (False, -1 / 3)):
            env = scenario(changed=changed)
            env.step("NORTH")
            env.step("JADE")
            self.assertAlmostEqual(env.step("E")["reward_components"]["progress"], expected)

    def test_rl_reserve_is_visible_and_required_for_dispatch_credit(self):
        for reserve, expected in ((0, True), (18, False)):
            for station in ("JADE", "COBALT"):
                env = scenario(deadline_step=250, deadline_buffer_ticks=reserve)
                env.step("NORTH")
                env.step(station)
                self.assertIn(f"deadline tick {250 - reserve} ", env.observe()["messages"][1]["content"])
                while not env.done:
                    result = env.step(env.reference_action())
                self.assertEqual(result["specialist_success"], expected)
                self.assertEqual(bool(result["terminal_reward"]), expected and station == "JADE")

    def test_settling_budget_and_invalid_input(self):
        for deadline, expected in ((241, "delivered"), (240, "deadline")):
            env = scenario(deadline_step=deadline, move_budget=3)
            while not env.done:
                env.step(env.reference_action())
            self.assertEqual(env.reason, expected)
            self.assertEqual(env.tick, deadline)
        env = scenario(move_budget=1)
        env.step("NORTH")
        env.step("JADE")
        self.assertEqual(env.step("S")["reason"], "move_budget")
        env = scenario()
        self.assertEqual(env.step("perhaps WEST")["reason"], "invalid_action")
        with self.assertRaises(RuntimeError):
            env.step("WEST")

    def test_real_isaac_reference_trace(self):
        # Archived Isaac PhysX step-isaac-129401-reference-primary.
        rows = [
            "#########",
            "##...##.#",
            "#.......#",
            "#.#.....#",
            "##...#..#",
            "#....##.#",
            "#......##",
            "###....##",
            "#########",
        ]
        layout = {"prior": rows, "start": (2, 5), "update": (2, 4)}
        stations = {
            "NORTH": ("IVORY", (2, 3)),
            "EAST": ("JADE", (2, 7)),
            "SOUTH": ("AMBER", (6, 4)),
            "WEST": ("COBALT", (3, 1)),
        }
        env = DeliveryEnv(
            layout,
            {
                "seed": 129401,
                "bays": {k: {"bay": v, "cell": c} for k, (v, c) in stations.items()},
                "base_heading": 0,
                "turn_clockwise_quarters": 2,
                "explorer_heading": 1,
                "target_direction": 3,
                "first_dir": 2,
                "changed": False,
                "deadline_step": 444,
            },
        )
        for action, cell in zip(
            ["WEST", "COBALT", *"WWWWS"], [(2, 5), (2, 5), (2, 5), (2, 4), (2, 3), (2, 2), (2, 1)], strict=True
        ):
            self.assertEqual(env.cell, cell)
            self.assertEqual(env.reference_action(), action)
            env.step(action)
        self.assertEqual(env.cell, (3, 1))
        self.assertTrue(env.success)
