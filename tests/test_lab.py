import json
import math

import numpy as np
import pytest

from physicslab.baselines import FisherPolicy, make_policy, run_policy
from physicslab.episodes import Episode, make_episodes
from physicslab.fitting import fit_parameter, target_met
from physicslab.lab import LabSession
from physicslab.systems import OSCILLATOR, RC


def ep(system="rc", theta=4000.0, sigma=0.025, eid="t-1"):
    return Episode(eid, "dev", system, "low", sigma, theta, 123)


def test_rc_sensitivity_matches_finite_difference():
    t = np.linspace(0.05, 2.0, 7)
    analytic = RC.sensitivity(t, 3000.0)
    h = 1e-3
    numeric = (RC.predict(t, 3000.0 + h) - RC.predict(t, 3000.0 - h)) / (2 * h)
    assert np.allclose(analytic, numeric, rtol=1e-5)


def test_oscillator_initial_condition_and_decay():
    assert OSCILLATOR.predict(0.0, 1.0) == pytest.approx(0.10)
    late = np.abs(OSCILLATOR.predict(np.linspace(7, 8, 50), 3.0)).max()
    assert late < 0.10 * math.exp(-1.5 * 6.5)


@pytest.mark.parametrize("system,theta", [(RC, 2500.0), (RC, 8000.0), (OSCILLATOR, 0.4), (OSCILLATOR, 2.2)])
def test_fit_recovers_parameter_from_noise_free_data(system, theta):
    lo, hi = system.t_range
    t = np.linspace(lo + 0.1 * (hi - lo), hi, 6)
    fit = fit_parameter(system, t, system.predict(t, theta), sigma=1e-4)
    assert fit.theta_hat == pytest.approx(theta, rel=1e-4)
    assert fit.ok and not fit.ambiguous


def test_target_needs_two_measurements():
    t = [0.4]
    fit = fit_parameter(RC, t, RC.predict(t, 4000.0), sigma=1e-4)
    assert fit.rel_ci_halfwidth < 0.05
    assert not target_met(fit, 0.05)


def test_t0_measurement_is_not_identifiable():
    fit = fit_parameter(RC, [0.0], [5.0], sigma=0.025)
    assert not fit.ok


def test_lab_rejects_illegal_requests_without_using_budget():
    s = LabSession(ep(), budget=2)
    assert "error" in s.run_experiment(-1)
    assert "error" in s.run_experiment(99)
    assert "error" in s.run_experiment("abc")
    assert s.remaining == 2 and s.invalid_requests == 3
    s.run_experiment(0.3)
    s.run_experiment(0.4)
    assert "error" in s.run_experiment(0.5)       # budget exhausted
    assert s.invalid_requests == 4
    assert "error" in s.call("delete_everything", {})
    assert "error" in s.call("run_experiment", {"t": 0.1, "x": 2})


def test_ground_truth_never_leaks_through_tools():
    s = LabSession(ep(theta=4321.987), budget=3)
    outputs = [s.task_card(), s.run_experiment(0.4), s.fit_parameter(), s.inspect_fit(),
               s.run_experiment(0.5), s.inspect_fit(), s.submit_result("done"), s.result()]
    blob = json.dumps(outputs, default=str)
    assert "4321.987" not in blob


def test_no_uncertainty_ablation_hides_uncertainty():
    s = LabSession(ep(), feedback="no_uncertainty")
    s.run_experiment(0.4)
    s.run_experiment(0.6)
    out = s.fit_parameter()
    assert set(out) == {"n_measurements", "R_hat"}
    assert "error" in s.inspect_fit()
    assert "inspect_fit" not in s.available_tools()


def test_common_random_numbers_across_methods():
    a, b = LabSession(ep()), LabSession(ep())
    ya = a.run_experiment(0.4)["V"]
    yb = b.run_experiment(0.4)["V"]
    assert ya == yb


def test_fisher_measures_at_tau_for_rc():
    s = LabSession(ep(theta=5000.0, sigma=1e-4))
    pol = FisherPolicy()
    pol.reset(s)
    s.run_experiment(0.3)
    s.run_experiment(0.6)
    t_next = pol.next_time(s)
    assert t_next == pytest.approx(5000.0 * 100e-6, abs=0.01)    # t* = RC


def test_baselines_respect_budget_and_stop_rule():
    for e in make_episodes("dev"):
        for name in ("uniform", "random", "fisher"):
            res = run_policy(make_policy(name, 0), LabSession(e))
            assert 1 <= res["n_measurements"] <= 8
            assert res["invalid_requests"] == 0
            if res["n_measurements"] < 8:
                assert res["target_met"]


def test_episode_splits_are_disjoint_and_reproducible():
    dev, test = make_episodes("dev"), make_episodes("test")
    assert len(test) == 30 and len(dev) == 8
    assert {e.theta_true for e in dev}.isdisjoint({e.theta_true for e in test})
    assert [e.theta_true for e in make_episodes("test")] == [e.theta_true for e in test]
