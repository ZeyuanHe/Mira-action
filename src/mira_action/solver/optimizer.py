"""Fit each future node, then carry the winning pose into the next step."""

import math
import time

import numpy as np
import torch

from ..protocol import write
from .graphs import GraphObjective


class Gate:
    """One reduced-LR confirmation, never hindsight stopping at a future best."""

    def __init__(self, lr, patience=20, confirm=20, minimum=60, relative=0.002):
        self.lr = lr
        self.floor = lr / 4
        self.patience = patience
        self.confirm = confirm
        self.minimum = minimum
        self.relative = relative
        self.anchor = math.inf
        self.improved = 0
        self.decayed = None
        self.events = []

    def update(self, step, best, stable=False):
        if not math.isfinite(best):
            raise FloatingPointError("Nonfinite objective")
        if not math.isfinite(self.anchor) or self.anchor - best > self.relative * max(
            abs(self.anchor), 1e-6
        ):
            self.anchor = best
            self.improved = step
        flat = step - self.improved
        if (
            self.decayed is not None
            and step >= self.minimum
            and flat >= self.confirm
            and step - self.decayed >= self.confirm
            and stable
        ):
            return True
        if (
            step >= 30
            and flat >= self.patience
            and (self.decayed is None or (step - self.decayed >= self.confirm and not stable))
            and self.lr > self.floor * (1 + 1e-9)
        ):
            before = self.lr
            self.lr = max(self.floor, self.lr * 0.5)
            self.decayed = step
            self.events.append(dict(step=step, old_lr=before, new_lr=self.lr, best=best))
        return False


class SolverOptimizer(GraphObjective):
    def coarse(self, seed, indices, previous, dt, label, callback=None):
        """Initialize a single node with the 120-step correspondence fit."""
        steps = 120
        started = time.monotonic()
        opt = self.options
        scale = self.coords.scale
        base_lr = opt.lr
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            # Earlier reference backward on this same leaf would bind its gradient
            # stream to the legacy stream and make capture illegal.
            x = torch.nn.Parameter(torch.zeros_like(seed))
            for _ in range(3):
                x.grad = None
                v, _ = self.objective(seed + x * scale, indices, seed, previous)
                v.backward()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        x.grad = None
        with torch.cuda.graph(graph, stream=stream):
            u = seed + x * scale
            value, terms = self.objective(u, indices, seed, previous)
            value.backward()
        torch.cuda.current_stream().wait_stream(stream)
        audits = []
        for magnitude in [0.0, 0.001]:
            probe = torch.full_like(seed, magnitude, requires_grad=True)
            rv, _ = self.objective(seed + probe * scale, indices, seed, previous)
            rg = torch.autograd.grad(rv, probe)[0]
            with torch.no_grad():
                x.copy_(probe)
            graph.replay()
            torch.cuda.synchronize()
            row = dict(
                probe=magnitude,
                value_max_abs=float(abs(value - rv)),
                gradient_max_abs=float((x.grad - rg).abs().max()),
                passed=bool(torch.equal(value, rv) and torch.equal(x.grad, rg)),
            )
            audits.append(row)
            assert row["passed"], (label, row)
        with torch.no_grad():
            x.zero_()
        torch.cuda.synchronize()
        graph_setup = time.monotonic() - started
        adam = torch.optim.Adam([x], lr=base_lr)
        best = float("inf")
        best_u = seed.clone()
        history = []
        snapshots = {}
        old = seed.clone()
        stable = 0
        reason = "max_steps"
        for step in range(steps + 1):
            # Backward was captured with grad=None: replay writes the entire fresh
            # gradient buffer. It does not accumulate the previous optimizer step.
            graph.replay()
            number = float(value.detach())
            if not np.isfinite(number):
                raise FloatingPointError(f"{label} step {step}")
            change = float(((u.detach() - old) / scale).abs().max())
            if number < best:
                best = number
                best_u = u.detach().clone()
            row = dict(
                step=step,
                objective=number,
                best=best,
                seconds=time.monotonic() - started,
                max_normalized_step=change,
                **{k: float(v.detach()) for k, v in terms.items()},
            )
            history.append(row)
            if step in [0, 20, 50, 100, 200, 250, 300, 500] or step == steps:
                snapshots[step] = best_u.cpu().numpy()
                if callback:
                    callback(label, history, snapshots)
            if step >= opt.min_steps:
                recent = history[-opt.stable_window :]
                relative = (
                    max(v["objective"] for v in recent) - min(v["objective"] for v in recent)
                ) / max(1e-6, abs(number))
                stable = (
                    stable + 1
                    if relative < opt.relative_loss_tolerance
                    and change < opt.normalized_step_tolerance
                    else 0
                )
                if stable >= opt.stable_window:
                    reason = "stable_loss_and_state"
                    break
            if step == steps:
                break
            if x.grad is None or not torch.isfinite(x.grad).all():
                raise FloatingPointError("invalid gradient")
            torch.nn.utils.clip_grad_norm_([x], 20.0)
            old = u.detach().clone()
            for group in adam.param_groups:
                group["lr"] = base_lr * (0.4 if step >= 200 else 0.7 if step >= 100 else 1.0)
            adam.step()
            with torch.no_grad():
                projected = self.coords.project(seed + x * scale, previous, dt)
                x.copy_((projected - seed) / scale)
        snapshots[step] = best_u.cpu().numpy()
        torch.cuda.synchronize()
        report = dict(
            label=label,
            iterations=step,
            reason=reason,
            seconds=time.monotonic() - started,
            initial=history[0]["objective"],
            best=best,
            history=history,
            cuda_graph_setup_seconds=graph_setup,
            cuda_graph_audits=audits,
        )
        return best_u, report, snapshots

    def refine(self, seed, indices, previous, dt, label, callback=None):
        """Refine the node using the unchanged all-view loss and adaptive learning rate."""
        cfg = dict(lr=0.030, maximum=300)
        scale = self.coords.scale
        x = torch.nn.Parameter(torch.zeros_like(seed))
        adam = torch.optim.Adam([x], lr=cfg["lr"])
        gate = Gate(cfg["lr"])
        best = math.inf
        best_u = seed.clone()
        best_terms = {}
        best_step = 0
        old = seed.clone()
        history = []
        snapshots = {}
        checks = []
        arms = [i for i in range(seed.shape[-1]) if i not in self.finger_ids]
        started = time.monotonic()
        reason = "budget_exhausted"
        checkpoints = []
        for step in range(cfg["maximum"] + 1):
            u = seed + x * scale
            value, terms = self.objective(u, indices, seed, previous)
            number = float(value.detach())
            if not np.isfinite(number):
                raise FloatingPointError(f"{label} step{step}")
            scalars = {k: float(v.detach()) for k, v in terms.items()}
            if number < best:
                best = number
                best_u = u.detach().clone()
                best_terms = scalars.copy()
                best_step = step
            stable = False
            stop = False
            if step % 10 == 0:
                current = best_u.cpu().numpy()
                checkpoints.append((step, current, best_terms.copy()))
                if len(checkpoints) >= 3:
                    older = checkpoints[-3]
                    delta = np.abs(current - older[1])
                    arm = float(delta[:, arms].max())
                    finger = float(delta[:, self.finger_ids].max())
                    view_ok = all(
                        best_terms[k] <= older[2][k] * 1.02 + 0.002
                        for k in best_terms
                        if "_camera_" in k
                    )
                    stable = bool(arm <= np.deg2rad(0.25) and finger <= 0.00005 and view_ok)
                    checks.append(
                        dict(
                            step=step,
                            best_pose_arm_change_deg=float(np.rad2deg(arm)),
                            best_pose_finger_change_mm=finger * 1000,
                            per_view_not_worse=view_ok,
                            stable=stable,
                        )
                    )
                stop = gate.update(step, best, stable)
            else:
                # Track progress every step; decisions only at 10-update boundaries.
                if gate.anchor - best > gate.relative * max(abs(gate.anchor), 1e-6):
                    gate.anchor = best
                    gate.improved = step
            change = float(((u.detach() - old) / scale).abs().max())
            row = dict(
                step=step,
                objective=number,
                best=best,
                best_step=best_step,
                lr=gate.lr,
                seconds=time.monotonic() - started,
                max_normalized_step=change,
                **scalars,
            )
            history.append(row)
            if step % 20 == 0 or step == cfg["maximum"] or stop:
                snapshots[step] = best_u.cpu().numpy()
                if callback:
                    callback(label, history, snapshots)
            if stop:
                reason = "plateau_after_reduced_lr_confirmation_and_best_pose_stability"
                break
            if step == cfg["maximum"]:
                break
            adam.zero_grad()
            value.backward()
            if x.grad is None or not torch.isfinite(x.grad).all():
                raise FloatingPointError("Invalid gradient")
            torch.nn.utils.clip_grad_norm_([x], 20.0)
            old = u.detach().clone()
            for group in adam.param_groups:
                group["lr"] = gate.lr
            adam.step()
            with torch.no_grad():
                x.copy_((self.coords.project(seed + x * scale, previous, dt) - seed) / scale)
        snapshots[step] = best_u.cpu().numpy()
        torch.cuda.synchronize()
        report = dict(
            label=label,
            iterations=step,
            reason=reason,
            seconds=time.monotonic() - started,
            initial=history[0]["objective"],
            best=best,
            best_step=best_step,
            history=history,
            lr_events=gate.events,
            checks=checks,
            schedule="lr030",
            config=cfg,
            stopping_note="Online stagnation gate and pose separately. No baseline/GT consulted by scheduler.",
        )
        return best_u, report, snapshots

    def guard_score(self, u, previous):
        with torch.no_grad():
            image, _ = self.visibility_data_loss(u, self.guard_indices)
            motion = ((u - previous) / self.coords.prior).square().mean()
            return dict(
                image=float(image),
                motion=float(motion),
                selection=float(image + self.options.motion_weight * motion),
            )

    def solve(self, dt=4 / 15, callback=None):
        previous = self.coords.initial
        states = [previous]
        reports = []
        snapshots = {}
        audit = []
        distal = [
            i for i, n in enumerate(self.names) if n.endswith(("joint_4", "joint_5", "joint_6"))
        ]
        for t in range(1, self.T):
            self.guard_indices = [t]
            self.point_only = True
            self.options.lr = 0.06
            seed, coarse, sp = self.coarse(
                previous[None].clone(), [t], previous, dt, f"P_frame_{t}", callback
            )
            self.point_only = False
            self.options.lr = 0.015
            wrist_change = float(
                torch.max(abs(seed[0, distal] - previous[distal])).cpu() * 180 / np.pi
            )
            starts = [("coarse", seed)]
            if wrist_change > 15.0:
                safe = seed.clone()
                safe[:, distal] = previous[distal]
                starts.append(("previous_wrist", safe))
            candidates = []
            for label, start in starts:
                u, rep, sn = self.refine(start, [t], previous, dt, f"R_{label}_{t}", callback)
                candidates.append(
                    dict(
                        label=label,
                        u=u,
                        report=rep,
                        snap=sn,
                        start_score=self.guard_score(start, previous),
                        end_score=self.guard_score(u, previous),
                    )
                )
                snapshots[f"{label}_{t}"] = sn
            best = min(candidates, key=lambda c: c["end_score"]["selection"])
            audit.append(
                dict(
                    node=t,
                    trigger_deg=wrist_change,
                    threshold_deg=15.0,
                    chosen=best["label"],
                    candidates=[
                        dict(
                            label=c["label"],
                            start_score=c["start_score"],
                            end_score=c["end_score"],
                            right_joint5_deg=float(c["u"][0, 12].cpu() * 180 / np.pi),
                        )
                        for c in candidates
                    ],
                )
            )
            previous = best["u"][0]
            states.append(previous)
            reports.append(dict(correspondence=coarse, refinement=best["report"]))
            snapshots[f"P_{t}"] = sp
            snapshots[f"A_{t}"] = best["snap"]
        q = self.coords.expand(torch.stack(states)).cpu().numpy().astype(float)
        q[0] = self.q0
        audit = dict(
            condition="dual_seed",
            threshold_deg=15.0,
            future_gt_used=False,
            contact_used=False,
            execution_outcome_used=False,
            criterion="common all-view dense CCM+missing plus unchanged previous-state motion prior; exclude candidate-specific seed prior and correspondence",
            rows=audit,
        )

        write(self.folder / "hypothesis_selection.json", audit)
        return (
            {"A": q},
            dict(method="dual_seed", A=reports, guard=audit, GT_state_input=False),
            snapshots,
        )
