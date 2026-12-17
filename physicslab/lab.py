"""The virtual laboratory: one episode = one hidden parameter to estimate.

LabSession is the single source of truth for an episode. It
* holds the hidden true parameter (never returned by any public method),
* simulates noisy measurements at requested times,
* enforces the legal time range and the measurement budget,
* rejects unsupported or malformed requests (counted as invalid),
* exposes the shared fitting / diagnostic tools,
* logs every call so that cost can be measured.

The same class is used in-process by the baselines and behind the MCP server
(mcp_server.py) for the LLM agent.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from .episodes import Episode
from .fitting import fit_parameter, target_met
from .systems import SYSTEMS

DEFAULT_BUDGET = 8
DEFAULT_TOLERANCE = 0.05          # success / stopping tolerance (5 % relative)

AGENT_TOOLS = ("run_experiment", "fit_parameter", "inspect_fit", "submit_result")
FEEDBACK_MODES = ("full", "no_uncertainty")


def _sig(x: float, digits: int = 6) -> float:
    """Round to a number of significant digits (keeps tool outputs short)."""
    if x is None or not math.isfinite(x) or x == 0:
        return x
    return round(x, -int(math.floor(math.log10(abs(x)))) + digits - 1)


class LabSession:
    def __init__(self, episode: Episode, budget: int = DEFAULT_BUDGET,
                 tolerance: float = DEFAULT_TOLERANCE, feedback: str = "full"):
        if feedback not in FEEDBACK_MODES:
            raise ValueError(f"feedback must be one of {FEEDBACK_MODES}")
        self.episode_id = episode.episode_id
        self.system = SYSTEMS[episode.system]
        self.sigma = episode.sigma
        self.budget = budget
        self.tolerance = tolerance
        self.feedback = feedback
        self.__theta_true = episode.theta_true       # private: simulator only
        # Common random numbers: the k-th measurement of an episode always uses
        # the same standard-normal draw, whatever method is being evaluated.
        self._noise = np.random.default_rng(episode.noise_seed).standard_normal(256)
        self.t: list[float] = []
        self.y: list[float] = []
        self.calls: Counter = Counter()
        self.invalid_requests = 0
        self.invalid_log: list[dict] = []
        self.done = False
        self.stop_reason: str | None = None

    # ------------------------------------------------------------------ info
    @property
    def remaining(self) -> int:
        return self.budget - len(self.t)

    def available_tools(self) -> tuple[str, ...]:
        if self.feedback == "no_uncertainty":
            return ("run_experiment", "fit_parameter", "submit_result")
        return AGENT_TOOLS

    def task_card(self) -> dict:
        card = self.system.card()
        card.update({
            "measurement_noise_sigma": _sig(self.sigma, 4),
            "measurement_budget": self.budget,
            "goal": (
                f"Estimate {self.system.param_name} as accurately as possible while using "
                f"as few measurements as possible. The target is a 95% confidence interval "
                f"half-width of at most {self.tolerance:.0%} of the estimate. You may use at "
                f"most {self.budget} measurements; stop as soon as the target is met."
            ),
        })
        return card

    # --------------------------------------------------------------- helpers
    def _reject(self, tool: str, reason: str) -> dict:
        self.invalid_requests += 1
        self.invalid_log.append({"tool": tool, "reason": reason})
        return {"error": reason}

    def _fit(self):
        return fit_parameter(self.system, self.t, self.y, self.sigma)

    # ----------------------------------------------------------------- tools
    def run_experiment(self, t) -> dict:
        self.calls["run_experiment"] += 1
        if self.done:
            return self._reject("run_experiment", "Episode already finished.")
        try:
            t = float(t)
        except (TypeError, ValueError):
            return self._reject("run_experiment", f"t must be a number, got {t!r}.")
        lo, hi = self.system.t_range
        if not math.isfinite(t) or t < lo or t > hi:
            return self._reject("run_experiment",
                                f"t={t} is outside the legal range [{lo}, {hi}] s. Request rejected; budget not used.")
        if self.remaining <= 0:
            return self._reject("run_experiment",
                                "Measurement budget exhausted. Call submit_result to finish.")
        k = len(self.t)
        y_true = float(self.system.predict(t, self.__theta_true))
        y = y_true + self.sigma * float(self._noise[k])
        self.t.append(t)
        self.y.append(y)
        return {
            "t_s": _sig(t, 6),
            self.system.observable: _sig(y, 6),
            "measurement_index": k + 1,
            "remaining_budget": self.remaining,
        }

    def fit_parameter(self) -> dict:
        self.calls["fit_parameter"] += 1
        if self.done:
            return self._reject("fit_parameter", "Episode already finished.")
        fit = self._fit()
        name = self.system.param_name
        if fit.theta_hat is None:
            return {"n_measurements": 0, "message": fit.message}
        if self.feedback == "no_uncertainty":
            return {"n_measurements": fit.n, f"{name}_hat": _sig(fit.theta_hat)}
        return {
            "n_measurements": fit.n,
            f"{name}_hat": _sig(fit.theta_hat),
            "std_err": _sig(fit.std_err, 4) if math.isfinite(fit.std_err) else None,
            "ci95": [_sig(v, 6) for v in fit.ci95] if math.isfinite(fit.std_err) else None,
            "rel_ci_halfwidth": _sig(fit.rel_ci_halfwidth, 3) if math.isfinite(fit.rel_ci_halfwidth) else None,
            "target_met": target_met(fit, self.tolerance),
            "message": fit.message,
        }

    def inspect_fit(self) -> dict:
        self.calls["inspect_fit"] += 1
        if "inspect_fit" not in self.available_tools():
            return self._reject("inspect_fit", "Unsupported tool in this configuration.")
        if self.done:
            return self._reject("inspect_fit", "Episode already finished.")
        fit = self._fit()
        if fit.theta_hat is None:
            return {"n_measurements": 0, "message": fit.message}
        return {
            "n_measurements": fit.n,
            "measurement_times_s": [_sig(v, 4) for v in self.t],
            "normalized_residuals": [round(v, 2) for v in fit.z_residuals],
            "max_abs_normalized_residual": round(fit.max_abs_z, 2),
            "reduced_chi2": round(fit.chi2_red, 2) if fit.chi2_red is not None else None,
            "rel_ci_halfwidth": _sig(fit.rel_ci_halfwidth, 3) if math.isfinite(fit.rel_ci_halfwidth) else None,
            "target_met": target_met(fit, self.tolerance),
            "estimate_at_prior_bound": fit.at_bound,
            "ambiguous": fit.ambiguous,
            "alternative_solution": _sig(fit.alternative_theta) if fit.alternative_theta else None,
            "remaining_budget": self.remaining,
            "message": fit.message,
        }

    def submit_result(self, reason: str = "") -> dict:
        self.calls["submit_result"] += 1
        if self.done:
            return self._reject("submit_result", "Episode already finished.")
        self.done = True
        self.stop_reason = str(reason)[:500]
        res = self.result()
        return {"status": "submitted", "n_measurements": res["n_measurements"],
                f"{self.system.param_name}_hat": res["theta_hat"]}

    # ------------------------------------------------------------- dispatch
    def call(self, name: str, args: dict | None) -> dict:
        """Validate and execute a tool request coming from an agent."""
        args = args or {}
        if name not in self.available_tools():
            return self._reject(str(name), f"Unknown or unsupported tool {name!r}. "
                                           f"Available: {list(self.available_tools())}.")
        if not isinstance(args, dict):
            return self._reject(name, "Arguments must be a JSON object.")
        if name == "run_experiment":
            extra = set(args) - {"t"}
            if "t" not in args or extra:
                return self._reject(name, "run_experiment requires exactly one argument: t (seconds).")
            return self.run_experiment(args["t"])
        if name == "submit_result":
            return self.submit_result(args.get("reason", ""))
        if args:
            return self._reject(name, f"{name} takes no arguments.")
        return getattr(self, name)()

    # ------------------------------------------------------------- results
    def result(self) -> dict:
        """Final estimate with the shared fitting routine (no ground truth)."""
        fit = self._fit()
        return {
            "episode_id": self.episode_id,
            "n_measurements": len(self.t),
            "times": list(self.t),
            "values": list(self.y),
            "theta_hat": fit.theta_hat,
            "std_err": fit.std_err,
            "ci95": fit.ci95,
            "rel_ci_halfwidth": fit.rel_ci_halfwidth,
            "target_met": target_met(fit, self.tolerance) if fit.theta_hat is not None else False,
            "ambiguous": fit.ambiguous,
            "tool_calls": dict(self.calls),
            "invalid_requests": self.invalid_requests,
            "invalid_log": self.invalid_log,
            "stop_reason": self.stop_reason,
        }
