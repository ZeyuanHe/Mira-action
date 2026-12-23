"""Offline release checks for the split, resources, sampling and masking."""

import json
from pathlib import Path
import unittest
from collections import Counter
from tempfile import TemporaryDirectory
from mira_action.eval import partition, key, summarize
from mira_action.protocol import cases, write, ROUTES, TASKS, TILT, RESOURCES, neural_seed


class Protocol(unittest.TestCase):
    def test_split(self):
        rows = cases()
        self.assertEqual(Counter(c["task"] for c in rows), {t: 100 for t in TASKS})
        self.assertEqual(len({key(r) for r in rows}), 800)
        self.assertEqual(
            Counter(r["camera"] for r in rows), {"center66": 700, "center66_wide60": 100}
        )
        self.assertEqual(TILT["wrist"]["vertical_fov_deg"], 55)
        self.assertEqual(ROUTES["lift_pot"], ("native", "position"))
        self.assertEqual(
            set(v for t, v in ROUTES.items() if t != "lift_pot"), {("low10", "proprio")}
        )
        for t in TASKS:
            self.assertEqual(len({r["episode"] for r in cases(t)}), 100)
        with self.assertRaises(ValueError):
            cases(seed=-1)

    def test_partition(self):
        rows = cases()
        jobs = partition(rows, ["0", "1", "2", "3"], 2)
        self.assertEqual(len(jobs), 8)
        got = [key(r) for _, shard in jobs for r in shard]
        self.assertCountEqual(got, [key(r) for r in rows])
        self.assertEqual(len({neural_seed(r, 0) for r in rows}), 800)
        self.assertEqual(len(partition(rows[:1], ["0", "1"], 2)), 1)
        with self.assertRaises(ValueError):
            partition(rows, ["0", "0"], 1)

    def test_stats(self):
        rows = cases()[:3]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for c, ok in zip(rows, [True, False]):
                write(root / key(c) / "report.json", {"completed": True, "success": ok})
            stats = summarize(root, rows)["overall"]
            self.assertEqual(
                stats, dict(requested=3, completed=2, successes=1, errors=1, success_rate=0.5)
            )

    def test_canonical_asset(self):
        import hashlib

        self.assertEqual(
            hashlib.sha256((RESOURCES / "random800.jsonl").read_bytes()).hexdigest(),
            "05a362a377e8248045c75a7c49cb5482aee2f9ee9fdc4f69ec97304991846c84",
        )
        mesh = RESOURCES / "aloha.glb"
        meta = json.loads((RESOURCES / "aloha.json").read_text())
        self.assertEqual(hashlib.sha256(mesh.read_bytes()).hexdigest(), meta["glb_sha256"])
        self.assertEqual(len(meta["vertex_link_ids"]), 278013)
        self.assertNotIn("source_asset", meta)
        self.assertNotIn("rest_source", meta)

    def test_controller_inputs(self):
        from mira_action.solver.contract import CAMS, TASKS as SUPPORTED
        from mira_action.protocol import CAMERAS

        self.assertEqual(list(CAMS), CAMERAS)
        self.assertCountEqual(SUPPORTED, TASKS)


class Training(unittest.TestCase):
    def test_temporal_validity(self):
        import torch
        from mira_action.utils.temporal_mask import video_mask_to_latent, masked_video_mse

        mask = video_mask_to_latent(torch.tensor([[True, True] + [False] * 7]))
        self.assertEqual(mask.tolist(), [[True, True, False]])
        x = torch.ones((1, 1, 3, 1, 1))
        x[:, :, 2] = 1000
        self.assertEqual(masked_video_mse(x, torch.zeros_like(x), mask).item(), 1)

    def test_windows(self):
        from types import SimpleNamespace
        from mira_action.datasets.robotwin_indexed_ccm import WindowIndex

        index = WindowIndex([SimpleNamespace(frames=6), SimpleNamespace(frames=33)], 2, 1)
        self.assertEqual(len(index), 37)
        self.assertEqual(index[4], (0, 4))
        self.assertEqual(index[5], (1, 0))
        self.assertEqual(index[-1], (1, 31))
        self.assertEqual(index.frame_indices(5, 9, 4)[1].tolist(), list(range(0, 33, 4)))
