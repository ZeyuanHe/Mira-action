"""Capture forward kinematics without sharing live autograd buffers."""

import time

import torch

from ..protocol import write
from .objective import CCMObjective


class FKGraph:
    def __init__(self, original, sample):
        initial = original(sample)
        self.keys = [k for k, v in initial.items() if v.requires_grad]
        self.constants = {k: v.detach().clone() for k, v in initial.items() if not v.requires_grad}

        def fn(q):
            values = original(q)
            return tuple(values[k] for k in self.keys)

        self.graph = torch.cuda.make_graphed_callables(
            fn, (sample.detach().clone().requires_grad_(True),)
        )

    def __call__(self, q):
        assert q.shape == (1, 16) and q.requires_grad
        return dict(self.constants, **dict(zip(self.keys, self.graph(q))))


class GraphObjective(CCMObjective):
    """Use separate CUDA graphs for the projection loss and the renderer."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fk_active = False
        self.fk_calls = 0
        self.fk_checks = []
        self.point_graphs = {}
        self.point_graph_audits = []
        began = time.monotonic()
        self.original_fk = self.robot.body_poses
        sample = self.coords.expand(self.coords.initial[None]).detach().requires_grad_(True)
        # The two branches coexist until backward: never reuse one static buffer.
        self.fk_graphs = [FKGraph(self.original_fk, sample) for _ in range(2)]
        for i, g in enumerate(self.fk_graphs):
            for magnitude in [0.0, 0.001]:
                a = (sample.detach() + magnitude * self.coords.scale).requires_grad_(True)
                old = self.original_fk(a)
                weights = tuple(
                    torch.ones_like(old[k]) * (j + 1) / len(g.keys) for j, k in enumerate(g.keys)
                )
                ga = torch.autograd.grad(tuple(old[k] for k in g.keys), a, weights)[0]
                b = a.detach().clone().requires_grad_(True)
                new = g(b)
                gb = torch.autograd.grad(tuple(new[k] for k in g.keys), b, weights)[0]
                row = dict(
                    slot=i,
                    probe=magnitude,
                    poses_exact=all(torch.equal(old[k], new[k]) for k in old),
                    gradient_exact=bool(torch.equal(ga, gb)),
                )
                self.fk_checks.append(row)
                assert row["poses_exact"] and row["gradient_exact"], row
        self.robot.body_poses = self.dispatch_fk
        torch.cuda.synchronize()
        self.fk_setup_seconds = time.monotonic() - began

    def dispatch_fk(self, q):
        if not self.fk_active:
            return self.original_fk(q)
        assert self.fk_calls < 2, "unexpected third FK branch"
        graph = self.fk_graphs[self.fk_calls]
        self.fk_calls += 1
        return graph(q)

    def data_loss(self, u, indices):
        if self.point_only or not u.requires_grad:
            return super().data_loss(u, indices)
        assert len(indices) == 1 and not self.fk_active
        self.fk_active = True
        self.fk_calls = 0
        try:
            result = super().data_loss(u, indices)
            assert self.fk_calls == 2, self.fk_calls
            return result
        finally:
            self.fk_active = False

    def point_loss(self, u, indices):
        if self.point_only or not u.requires_grad:
            return super().point_loss(u, indices)
        assert len(indices) == 1 and u.shape == (1, 16)
        t = int(indices[0])
        if t not in self.point_graphs:
            before = time.monotonic()
            dispatch = self.robot.body_poses
            # Capture original eager FK inside this branch. It has independent
            # buffers from the renderer's FK graph.
            self.robot.body_poses = self.original_fk
            try:

                def fn(x):
                    return CCMObjective.point_loss(self, x, [t])

                sample = u.detach().clone().requires_grad_(True)
                graph = torch.cuda.make_graphed_callables(fn, (sample,))
                checks = []
                for offset in (0.0, 0.001):
                    a = (sample.detach() + offset * self.coords.scale).requires_grad_(True)
                    ref = fn(a)
                    rg = torch.autograd.grad(ref, a)[0]
                    b = a.detach().clone().requires_grad_(True)
                    val = graph(b)
                    gg = torch.autograd.grad(val, b)[0]
                    row = dict(
                        offset=offset,
                        value_exact=bool(torch.equal(ref, val)),
                        gradient_exact=bool(torch.equal(rg, gg)),
                        value_diff=float(abs(ref - val)),
                        gradient_max=float(abs(rg - gg).max()),
                    )
                    checks.append(row)
                    assert row["value_exact"] and row["gradient_exact"], row
            finally:
                self.robot.body_poses = dispatch
            self.point_graphs[t] = graph
            self.point_graph_audits.append(
                dict(node=t, seconds=time.monotonic() - before, checks=checks)
            )
            write(
                self.folder / "fine_point_graph_audit.json",
                dict(
                    arithmetic_order="original per-link projection, mean, weights and accumulation",
                    checks=self.point_graph_audits,
                    all_exact=True,
                ),
            )
        # The parent computes point loss first, then rendering. This graph
        # contains the first FK; leave the second independent slot to render.
        if self.fk_active:
            assert self.fk_calls == 0, self.fk_calls
            self.fk_calls += 1
        return self.point_graphs[t](u)
