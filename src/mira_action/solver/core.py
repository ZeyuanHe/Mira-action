"""Recover ALOHA commands from the current state and nine canonical maps."""

import json
import time

import numpy as np
import torch

from ..protocol import CAMERAS as CAMS
from ..protocol import write
from ..robotwin.geometry import encoding, model_and_canonical
from ..robotwin.render import MaskCamera, configure_renderer
from .actions import supported_actions
from .contract import hashes, validate_actions, validate_inputs
from .optimizer import SolverOptimizer


class Solver:
    def __init__(self):
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.model, self.canonical = model_and_canonical()
        self.attrs, _, _ = encoding(self.canonical)

    def solve(self, folder, task):
        model, canonical, attrs = self.model, self.canonical, self.attrs
        q0, names, inputs = validate_inputs(folder, task)
        with np.load(folder / "prediction.npz") as z:
            pred = z["ccm_native"].copy()
        schedule = "lr030"
        poses = model.body_poses(q0)
        cams = {}
        active_names = CAMS
        for name, c in json.loads((folder / "cameras.json").read_text()).items():
            if name not in active_names:
                continue
            cc = np.array(c["C"])
            link = None if name == "head_camera" else name
            cams[name] = MaskCamera(
                np.array(c["K"]),
                cc,
                320,
                240,
                link,
                None if link is None else np.linalg.inv(poses[link]) @ cc,
            )
        torch.manual_seed(42)
        np.random.seed(42)
        torch.cuda.synchronize()
        started = time.monotonic()
        optimizer = SolverOptimizer(
            model,
            canonical,
            q0,
            cams,
            {n: pred[:, i] for i, n in enumerate(CAMS) if n in active_names},
            (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32)),
            folder=folder,
            attrs=attrs,
        )
        import nvdiffrast_acc64.torch as dr

        write(folder / "renderer.json", dict(backend=dr.__name__))
        optimizer.renderer.dr = dr
        optimizer.renderer.ctx = dr.RasterizeCudaContext()
        optimizer.renderer._topology_hash = dr.antialias_construct_topology_hash(
            optimizer.renderer.faces
        )

        configure_renderer(optimizer.renderer, canonical, attrs)
        torch.cuda.synchronize()
        setup = time.monotonic() - started
        tick = time.monotonic()

        def progress(label, h, s):
            write(folder / "solve_progress.json", dict(label=label, **h[-1], updated=time.time()))

        paths, reports, snap = optimizer.solve(callback=progress)
        torch.cuda.synchronize()
        solve = time.monotonic() - tick
        q = paths["A"]
        delta = np.diff(q, axis=0)
        q = np.vstack([q0, q0 + np.cumsum(delta, axis=0)])
        assert np.array_equal(q[0], q0) and np.allclose(
            q[1:], q0 + np.cumsum(delta, axis=0), atol=1e-8
        )
        support = {k: v.cpu().numpy() for k, v in optimizer.finger_support.items()}
        actions, audit = supported_actions(q, optimizer.names, support)
        write(folder / "action_readout.json", audit)
        np.savez_compressed(
            folder / "actions.npz",
            q0=q0,
            delta_q=delta,
            q_init=q,
            actions=actions,
            state_names=optimizer.names,
            times=np.arange(9) * 4 / 15,
        )
        reports["actual_fused_schedule"] = schedule
        write(folder / "optimizer.json", reports)
        np.savez_compressed(
            folder / "optimization_states.npz",
            state_names=optimizer.names,
            **{f"{k}_step_{j}": v for k, s in snap.items() for j, v in s.items()},
        )
        result = dict(
            complete=True,
            views_used=list(active_names),
            schedule=schedule,
            seconds=time.monotonic() - started,
            setup_seconds=setup,
            optimization_seconds=solve,
            inputs_sha256=inputs,
            actual_refine_steps=[x["refinement"]["iterations"] for x in reports["A"]],
            actual_coarse_steps=[x["correspondence"]["iterations"] for x in reports["A"]],
            selected_branch=reports["method"],
            no_future_gt=True,
            contact_information_used=False,
            scene="robot-only future rendering; current observed CCM retains actual occlusion",
            readout="unchanged support-weighted independent fingers",
            native_resolution=[320, 240],
            nodes=8,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
        )
        assert inputs == hashes(folder)
        write(folder / "solve.json", result)
        del optimizer
        import gc

        gc.collect()
        torch.cuda.empty_cache()

        write(folder / "action_check.json", validate_actions(folder, q0, names))
        return q, actions, names
