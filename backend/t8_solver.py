"""Optional velocity prediction on MAGI-2's two different Euler time grids."""
import math

import torch


MODES = ("full", "adaptive", "draft")


class VelocityHistory:
    """Two *evaluated* velocities, never a chain of extrapolated predictions.

    This is an experimental preview solver, disabled for the full sampler.
    Refresh both modalities together if either changes too fast. Use the
    worst relative drift across seeds so a stationary clip cannot hide one
    that is changing. Tolerances are heuristics, not quality guarantees.
    """

    def __init__(self, mode, steps):
        if mode not in MODES:
            raise ValueError(f"Unknown solver {mode}")
        self.mode, self.steps = mode, steps
        self.history = []
        self.drift = math.inf
        self.evaluated = []

    def update(self, i, times, velocities):
        self.evaluated.append(i + 1)
        if self.mode == "full":
            return
        if self.history:
            drift = []
            for old, new in zip(self.history[-1][2], velocities):
                norm = torch.linalg.vector_norm
                ref = norm(new.flatten(1), dim=1).clamp_min(1e-6)
                drift.append(norm((new - old).flatten(1), dim=1) / ref)
            self.drift = torch.stack(drift).amax().item()
        self.history = self.history[-1:] + [
            (i, times, tuple(v.clone(memory_format=torch.contiguous_format) for v in velocities))
        ]

    def predict(self, i, times):
        if len(self.history) < 2 or not math.isfinite(self.drift):
            return None
        safe = self.mode == "adaptive"
        # Anchor the beginning and end, where time shifts are most sensitive.
        if i < (3 if safe else 2) or i >= self.steps - (2 if safe else 1):
            return None
        (_, t0, prev), (last, t1, current) = self.history
        if i - last > (1 if safe else 3):
            return None
        factors = [(now - b) / (b - a) for a, b, now in zip(t0, t1, times)]
        if max(factors) * self.drift > (0.10 if safe else 0.55):
            return None
        # Dampen the secant, especially across the large late video intervals.
        return tuple(v + (v - p) * min(0.75, 0.5 * f)
                     for p, v, f in zip(prev, current, factors))
