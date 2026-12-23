import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from mira_action.collect import sample_expert, training_cases, update_index
from mira_action.protocol import TASKS, cases


class CleanTraining(unittest.TestCase):
    def test_split(self):
        rows = training_cases()
        self.assertEqual(Counter(r["task"] for r in rows), {task: 50 for task in TASKS})
        seeds = {(r["task"], r["seed"]) for r in rows}
        self.assertEqual(len(seeds), 400)
        self.assertTrue(seeds.isdisjoint((r["task"], r["seed"]) for r in cases()))
        for task in TASKS:
            self.assertEqual({r["episode"] for r in training_cases(task)}, set(range(50)))
        for r in rows:
            self.assertEqual(r["task_config"], "demo_clean")
            self.assertEqual(r["camera"] == "center66_wide60", r["task"] == "dump_bin_bigbin")
        self.assertFalse(training_cases("adjust_bottle", 6800000))

    def test_resume_and_subset(self):
        rows = training_cases()[:2]
        with TemporaryDirectory() as tmp:
            index = Path(tmp) / "indices/train.json"
            update_index(index, rows[1:])
            update_index(index, rows[:1])
            update_index(index, rows[:1])
            self.assertEqual(json.loads(index.read_text()), rows)

    def test_capture_timing(self):
        for n, expected in [(50, [0, 17, 33, 50]), (54, [0, 17, 33, 50, 54])]:
            scene = SimpleNamespace(step=lambda: None, get_timestep=lambda: 1 / 250)
            task = SimpleNamespace(scene=scene, plan_success=True, check_success=lambda: True)

            def play():
                for _ in range(n):
                    task.scene.step()

            task.play_once = play
            ticks = []
            self.assertEqual(sample_expert(task, ticks.append), len(expected))
            self.assertEqual(ticks, expected)
