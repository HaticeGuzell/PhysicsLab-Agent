"""Virtual physics laboratories used by PhysicsLab-Agent.

Each system has exactly ONE unknown parameter (theta). Everything else is known
to every method (agent and baselines):

* RC discharge:      V(t) = V0 * exp(-t / (R C)),               unknown R
* Damped oscillator: m x'' + b x' + k x = 0, x(0) = x0, x'(0) = 0, unknown b

Only the simulator (lab.py) and the evaluator ever see the true theta.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class PhysicalSystem:
    """Description of a one-parameter measurement problem."""

    key: str                      # "rc" or "oscillator"
    title: str
    equation: str                 # human-readable model equation
    param_name: str               # name of the unknown parameter
    param_unit: str
    param_bounds: tuple[float, float]   # prior range, known to all methods
    known: dict = field(default_factory=dict)  # known constants
    t_range: tuple[float, float] = (0.0, 1.0)  # legal measurement times [s]
    observable: str = "y"
    observable_unit: str = ""
    signal_scale: float = 1.0     # noise levels are fractions of this value

    # --- model --------------------------------------------------------------
    def predict(self, t, theta: float) -> np.ndarray:
        raise NotImplementedError

    def sensitivity(self, t, theta: float) -> np.ndarray:
        """d predict / d theta, evaluated at times t (central difference)."""
        t = np.asarray(t, dtype=float)
        h = 1e-6 * max(abs(theta), 1e-12)
        return (self.predict(t, theta + h) - self.predict(t, theta - h)) / (2 * h)

    def fisher_information(self, t, theta: float, sigma: float) -> np.ndarray:
        """Fisher information about theta contributed by one measurement at t."""
        return (self.sensitivity(t, theta) / sigma) ** 2

    # --- text shown to the agent ---------------------------------------------
    def card(self) -> dict:
        lo, hi = self.param_bounds
        return {
            "system": self.title,
            "model": self.equation,
            "known_constants": self.known,
            "unknown_parameter": f"{self.param_name} [{self.param_unit}]",
            "prior_range": [lo, hi],
            "observable": f"{self.observable} [{self.observable_unit}]",
            "legal_time_range_s": list(self.t_range),
        }


class RCDischarge(PhysicalSystem):
    def predict(self, t, theta: float) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        C = self.known["C_F"]
        V0 = self.known["V0_V"]
        return V0 * np.exp(-t / (theta * C))

    def sensitivity(self, t, theta: float) -> np.ndarray:
        # dV/dR = V0 exp(-t/RC) * t / (R^2 C)   (analytic)
        t = np.asarray(t, dtype=float)
        C = self.known["C_F"]
        return self.predict(t, theta) * t / (theta**2 * C)


class DampedOscillator(PhysicalSystem):
    def predict(self, t, theta: float) -> np.ndarray:
        """Under-damped solution with x(0) = x0, x'(0) = 0."""
        t = np.asarray(t, dtype=float)
        m = self.known["m_kg"]
        k = self.known["k_N_per_m"]
        x0 = self.known["x0_m"]
        gamma = theta / (2.0 * m)
        omega_d = math.sqrt(max(k / m - gamma**2, 1e-12))
        return x0 * np.exp(-gamma * t) * (
            np.cos(omega_d * t) + (gamma / omega_d) * np.sin(omega_d * t)
        )


RC = RCDischarge(
    key="rc",
    title="RC discharge circuit",
    equation="V(t) = V0 * exp(-t / (R * C))",
    param_name="R",
    param_unit="ohm",
    param_bounds=(1_000.0, 10_000.0),          # tau = RC in [0.1, 1.0] s
    known={"C_F": 100e-6, "V0_V": 5.0},
    t_range=(0.0, 3.0),
    observable="V",
    observable_unit="volt",
    signal_scale=5.0,
)

OSCILLATOR = DampedOscillator(
    key="oscillator",
    title="Damped harmonic oscillator",
    equation=(
        "m x'' + b x' + k x = 0 with x(0) = x0, x'(0) = 0 (under-damped); "
        "x(t) = x0 exp(-g t) [cos(wd t) + (g/wd) sin(wd t)], g = b/(2m), "
        "wd = sqrt(k/m - g^2)"
    ),
    param_name="b",
    param_unit="kg/s",
    param_bounds=(0.25, 3.0),                  # damping ratio ~0.02 .. 0.24
    known={"m_kg": 1.0, "k_N_per_m": round(4 * math.pi**2, 6), "x0_m": 0.10},
    t_range=(0.0, 8.0),
    observable="x",
    observable_unit="metre",
    signal_scale=0.10,
)

SYSTEMS: dict[str, PhysicalSystem] = {RC.key: RC, OSCILLATOR.key: OSCILLATOR}

# Measurement noise: Gaussian, standard deviation = fraction * signal_scale.
# Calibrated so that the 5 % precision target is reachable with a few
# well-placed measurements at low noise, needs most of the budget at medium
# noise, and is only just reachable with near-optimal design at high noise.
NOISE_LEVELS: dict[str, float] = {"low": 0.005, "medium": 0.015, "high": 0.025}


def noise_sigma(system: PhysicalSystem, level: str) -> float:
    return NOISE_LEVELS[level] * system.signal_scale
