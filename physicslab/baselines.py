"""Non-LLM measurement-selection baselines.

All baselines use the same budget, legal time range, fitting routine and
stopping rule as the agent (lab.LabSession + fitting.target_met):

* uniform  - a fixed, equally spaced plan over the legal range
* random   - times drawn uniformly at random from the legal range (seeded)
* fisher   - sequential locally-optimal design: the next time maximises the
             Fisher information at the CURRENT estimate (the prior centre
             before any data). It never uses the hidden true parameter.
"""
from __future__ import annotations

import math
import zlib

import numpy as np

from .fitting import fit_parameter, target_met
from .lab import LabSession

TIME_GRID_POINTS = 2001


class Policy:
    name = "policy"

    def reset(self, session: LabSession) -> None:
        pass

    def next_time(self, session: LabSession) -> float:
        raise NotImplementedError


class UniformPolicy(Policy):
    """t_i = t_lo + i * (t_hi - t_lo) / B for i = 1..B (t = t_lo is uninformative)."""
    name = "uniform"

    def reset(self, session):
        lo, hi = session.system.t_range
        B = session.budget
        self.plan = [lo + i * (hi - lo) / B for i in range(1, B + 1)]

    def next_time(self, session):
        return self.plan[len(session.t)]


class RandomPolicy(Policy):
    name = "random"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def reset(self, session):
        # Seed depends on the episode as well (crc32 is stable across runs,
        # unlike Python's randomised hash()).
        self.rng = np.random.default_rng([self.seed, zlib.crc32(session.episode_id.encode())])

    def next_time(self, session):
        lo, hi = session.system.t_range
        return float(self.rng.uniform(lo, hi))


class FisherPolicy(Policy):
    """Sequential Fisher-information (locally D-optimal) design."""
    name = "fisher"

    def reset(self, session):
        lo, hi = session.system.t_range
        self.grid = np.linspace(lo, hi, TIME_GRID_POINTS)
        p_lo, p_hi = session.system.param_bounds
        self.prior_guess = math.sqrt(p_lo * p_hi)       # centre of the prior (log scale)

    def current_estimate(self, session):
        if not session.t:
            return self.prior_guess
        fit = fit_parameter(session.system, session.t, session.y, session.sigma)
        return fit.theta_hat if fit.theta_hat is not None else self.prior_guess

    def next_time(self, session):
        theta = self.current_estimate(session)
        info = session.system.fisher_information(self.grid, theta, session.sigma)
        return float(self.grid[int(np.argmax(info))])


def run_policy(policy: Policy, session: LabSession, use_stopping_rule: bool = True) -> dict:
    """Run one episode with a baseline policy and the shared stopping rule."""
    policy.reset(session)
    while session.remaining > 0:
        out = session.run_experiment(policy.next_time(session))
        if "error" in out:                      # should not happen for baselines
            raise RuntimeError(out["error"])
        if use_stopping_rule:
            fit = fit_parameter(session.system, session.t, session.y, session.sigma)
            if target_met(fit, session.tolerance):
                break
    session.submit_result("stopping rule met" if session.remaining > 0 else "budget exhausted")
    return session.result()


def make_policy(name: str, seed: int = 0) -> Policy:
    if name == "uniform":
        return UniformPolicy()
    if name == "random":
        return RandomPolicy(seed)
    if name == "fisher":
        return FisherPolicy()
    raise ValueError(f"unknown baseline {name!r}")
