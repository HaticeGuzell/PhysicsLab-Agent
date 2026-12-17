"""Evaluate saved runs against the hidden ground truth and make tables/plots.

    python -m physicslab.evaluate --split test

Reads results/<split>/*.jsonl (no ground truth inside) and the frozen episode
file (ground truth), then writes
    results/<split>/summary.md, per_run.csv, figures/*.png

Metrics
-------
rel_error   |theta_hat - theta_true| / theta_true
success     rel_error <= tolerance (5 %, predeclared)
covered     theta_true inside the reported 95 % CI
n_used      measurements used (the experimental cost)
cost        LLM calls, prompt / generated tokens, wall time (agent only)
Uncertainty: 95 % percentile bootstrap over episodes (2,000 resamples).
Paired tests: Wilcoxon signed-rank test, agent vs each baseline, per episode.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .episodes import all_episodes
from .fitting import fit_parameter
from .lab import DEFAULT_TOLERANCE
from .systems import SYSTEMS

ORDER = ["uniform", "random", "fisher", "agent_full", "agent_noplan", "agent_no_uncertainty"]
LABELS = {"uniform": "Uniform", "random": "Random", "fisher": "Fisher (sequential)",
          "agent_full": "PhysicsLab-Agent", "agent_noplan": "Agent w/o planning",
          "agent_no_uncertainty": "Agent w/o uncertainty",
          "uniform_nostop": "Uniform (no stop)", "random_nostop": "Random (no stop)",
          "fisher_nostop": "Fisher (no stop)"}
SHORT = {"PhysicsLab-Agent": "Agent", "Fisher (sequential)": "Fisher",
         "Agent w/o planning": "No plan", "Agent w/o uncertainty": "No unc."}
COLORS = {"uniform": "#8c8c8c", "random": "#c49a00", "fisher": "#1f77b4",
          "agent_full": "#d62728", "agent_noplan": "#9467bd", "agent_no_uncertainty": "#ff9896"}


def load_runs(res_dir: Path) -> dict[str, list[dict]]:
    runs = {}
    for f in sorted(res_dir.glob("*.jsonl")):
        rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        if rows:
            runs[f.stem] = rows
    return runs


def score(run: dict, ep, tol: float) -> dict:
    th = run["theta_hat"]
    err = abs(th - ep.theta_true) / ep.theta_true if th is not None else float("inf")
    ci = run.get("ci95")
    covered = bool(ci and math.isfinite(ci[0]) and ci[0] <= ep.theta_true <= ci[1])
    row = {
        "method": run["method"], "run_id": run["run_id"], "episode_id": ep.episode_id,
        "system": ep.system, "noise": ep.noise_level, "theta_true": ep.theta_true,
        "theta_hat": th, "rel_error": err, "success": err <= tol, "covered": covered,
        "n_used": run["n_measurements"], "target_met": bool(run.get("target_met")),
        "invalid": run.get("invalid_requests", 0),
    }
    s = run.get("agent_stats")
    if s:
        row.update({
            "llm_calls": s["llm_calls"], "prompt_tokens": s["prompt_tokens"],
            "completion_tokens": s["completion_tokens"], "tool_calls": s["tool_calls"],
            "max_prompt_tokens": s.get("max_prompt_tokens", 0),
            "repairs": s.get("format_repairs", 0) + s.get("forced_tool_calls", 0),
            "invalid": s["harness_rejections_total"] + s["format_errors"],
            "format_errors": s["format_errors"], "reflections": s["reflections"],
            "wall_seconds": run.get("wall_seconds", 0.0), "agent_stop": run.get("agent_stop"),
        })
    return row


def per_episode(rows: list[dict]) -> dict[str, dict]:
    """Average repeated seeds (random baseline) so that each episode counts once."""
    by_ep = defaultdict(list)
    for r in rows:
        by_ep[r["episode_id"]].append(r)
    out = {}
    for ep, rs in by_ep.items():
        out[ep] = {k: float(np.mean([r[k] for r in rs]))
                   for k in ("rel_error", "success", "covered", "n_used", "target_met")}
    return out


def bootstrap_ci(values, stat=np.mean, n_boot=2000, seed=0):
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    stats = np.array([stat(v[i]) for i in idx])
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def fmt_ci(x, ci, pct=False, d=1):
    f = (lambda v: f"{100 * v:.{d}f}") if pct else (lambda v: f"{v:.{d}f}")
    return f"{f(x)} [{f(ci[0])}, {f(ci[1])}]"


def prefix_errors(run: dict, ep) -> list[float]:
    """Relative error after the first k measurements, k = 1..n (shared fit)."""
    system = SYSTEMS[ep.system]
    errs = []
    for k in range(1, run["n_measurements"] + 1):
        fit = fit_parameter(system, run["times"][:k], run["values"][:k], ep.sigma)
        errs.append(abs(fit.theta_hat - ep.theta_true) / ep.theta_true)
    return errs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    p.add_argument("--results", default="results")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    args = p.parse_args()

    res_dir = Path(args.results) / args.split
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    truth = all_episodes(args.data_dir)
    runs = load_runs(res_dir)
    scored = {m: [score(r, truth[r["episode_id"]], args.tolerance) for r in rs] for m, rs in runs.items()}

    # ---------------------------------------------------------- per-run CSV
    all_rows = [r for rs in scored.values() for r in rs]
    keys = sorted({k for r in all_rows for k in r})
    with (res_dir / "per_run.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(all_rows)

    methods = [m for m in ORDER if m in scored] + [m for m in scored if m not in ORDER and not m.endswith("_nostop")]
    eps = {m: per_episode(scored[m]) for m in scored}
    lines = [f"# Results: {args.split} split", "",
             "Episodes per method: " + ", ".join(f"{LABELS.get(m, m)} {len(eps[m])}" for m in methods) + ". "
             f"Success = relative error <= {args.tolerance:.0%}. Brackets: 95% bootstrap CI over episodes.", "",
             "| Method | Median rel. error (%) | Success rate (%) | CI coverage (%) | Target met (%) | Measurements used |",
             "|---|---|---|---|---|---|"]
    summary = {}
    for m in methods:
        e = eps[m]
        err = [v["rel_error"] for v in e.values()]
        suc = [v["success"] for v in e.values()]
        cov = [v["covered"] for v in e.values()]
        tgt = [v["target_met"] for v in e.values()]
        n = [v["n_used"] for v in e.values()]
        summary[m] = {"median_err": float(np.median(err)), "median_err_ci": bootstrap_ci(err, np.median),
                      "success": float(np.mean(suc)), "success_ci": bootstrap_ci(suc),
                      "coverage": float(np.mean(cov)), "target": float(np.mean(tgt)),
                      "n_used": float(np.mean(n)), "n_used_ci": bootstrap_ci(n)}
        s = summary[m]
        lines.append(f"| {LABELS.get(m, m)} | {fmt_ci(s['median_err'], s['median_err_ci'], True, 2)} | "
                     f"{fmt_ci(s['success'], s['success_ci'], True, 0)} | {100 * s['coverage']:.0f} | "
                     f"{100 * s['target']:.0f} | {fmt_ci(s['n_used'], s['n_used_ci'], False, 2)} |")

    # ------------------------------------------------- breakdown by condition
    lines += ["", "## By system and noise level (success % / mean measurements)", "",
              "| Method | " + " | ".join(f"{s} {n}" for s in SYSTEMS for n in ("low", "medium", "high")) + " |",
              "|---|" + "---|" * 6]
    for m in methods:
        cells = []
        for sk in SYSTEMS:
            for nl in ("low", "medium", "high"):
                rs = [r for r in scored[m] if r["system"] == sk and r["noise"] == nl]
                if rs:
                    cells.append(f"{100 * np.mean([r['success'] for r in rs]):.0f} / {np.mean([r['n_used'] for r in rs]):.1f}")
                else:
                    cells.append("-")
        lines.append(f"| {LABELS.get(m, m)} | " + " | ".join(cells) + " |")

    # ----------------------------------------------------------- agent cost
    agent_methods = [m for m in methods if m.startswith("agent")]
    if agent_methods:
        lines += ["", "## Agent behaviour and cost (mean per episode)", "",
                  "| Method | LLM calls | Tool calls | Invalid requests | Format repairs | Reflections | Prompt tokens | Max prompt | Generated tokens | Wall time (s) | Agent stopped itself (%) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for m in agent_methods:
            rs = scored[m]
            mean = lambda k: np.mean([r.get(k, 0) for r in rs])
            stopped = np.mean([r.get("agent_stop") == "agent submitted" for r in rs])
            lines.append(f"| {LABELS.get(m, m)} | {mean('llm_calls'):.1f} | {mean('tool_calls'):.1f} | "
                         f"{mean('invalid'):.2f} | {mean('repairs'):.2f} | {mean('reflections'):.2f} | "
                         f"{mean('prompt_tokens'):,.0f} | "
                         f"{max(r.get('max_prompt_tokens', 0) for r in rs):,} | "
                         f"{mean('completion_tokens'):,.0f} | {mean('wall_seconds'):.0f} | {100 * stopped:.0f} |")

    # --------------------------------------------------------- paired tests
    from scipy.stats import wilcoxon
    tests = []
    for a in agent_methods:
        for b in ("uniform", "random", "fisher", "agent_full"):
            if b not in eps or b == a:
                continue
            common = sorted(set(eps[a]) & set(eps[b]))
            for metric in ("rel_error", "n_used"):
                x = np.array([eps[a][k][metric] for k in common])
                y = np.array([eps[b][k][metric] for k in common])
                d = x - y
                if np.allclose(d, 0):
                    pval = 1.0
                else:
                    pval = float(wilcoxon(x, y, zero_method="zsplit").pvalue)
                tests.append((LABELS.get(a, a), LABELS.get(b, b), metric, float(np.median(d)), pval, len(common)))
    if tests:
        lines += ["", "## Paired comparisons (Wilcoxon signed-rank, per episode)", "",
                  "| Agent | vs | Metric | Median difference (agent - other) | p-value | n |", "|---|---|---|---|---|---|"]
        for a, b, metric, md, pv, n in tests:
            md_s = f"{100 * md:+.2f} pp" if metric == "rel_error" else f"{md:+.1f}"
            lines.append(f"| {a} | {b} | {metric} | {md_s} | {pv:.3g} | {n} |")

    (res_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    write_latex_tables(res_dir, methods, summary, scored, tests)
    print("\n".join(lines))

    make_figures(runs, scored, summary, methods, truth, fig_dir, args.tolerance)
    print(f"\nFigures written to {fig_dir}")


def write_latex_tables(res_dir: Path, methods, summary, scored, tests) -> None:
    """LaTeX tables for the paper (paper/sections/results.tex inputs them)."""
    def pct(x, ci, d=0):
        return f"{100 * x:.{d}f} \\scriptsize[{100 * ci[0]:.{d}f}, {100 * ci[1]:.{d}f}]"

    rows = []
    for m in methods:
        s = summary[m]
        rows.append(f"{LABELS.get(m, m)} & {pct(s['median_err'], s['median_err_ci'], 2)} & "
                    f"{pct(s['success'], s['success_ci'])} & {100 * s['coverage']:.0f} & "
                    f"{100 * s['target']:.0f} & "
                    f"{s['n_used']:.2f} \\scriptsize[{s['n_used_ci'][0]:.2f}, {s['n_used_ci'][1]:.2f}] \\\\")
    (res_dir / "table_main.tex").write_text(
        "\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n"
        "Method & Median err. (\\%) & Success (\\%) & Cov. & Target & Meas. used \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")

    rows = []
    for m in methods:
        cells = []
        for sk in SYSTEMS:
            for nl in ("low", "medium", "high"):
                rs = [r for r in scored[m] if r["system"] == sk and r["noise"] == nl]
                cells.append(f"{100 * np.mean([r['success'] for r in rs]):.0f}/{np.mean([r['n_used'] for r in rs]):.1f}"
                             if rs else "--")
        rows.append(f"{LABELS.get(m, m)} & " + " & ".join(cells) + " \\\\")
    (res_dir / "table_conditions.tex").write_text(
        "\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n"
        " & \\multicolumn{3}{c}{RC discharge} & \\multicolumn{3}{c}{Damped oscillator} \\\\\n"
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
        "Method & low & med. & high & low & med. & high \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")

    agent_methods = [m for m in methods if m.startswith("agent")]
    if agent_methods:
        rows = []
        for m in agent_methods:
            rs = scored[m]
            mean = lambda k: np.mean([r.get(k, 0) for r in rs])
            stopped = np.mean([r.get("agent_stop") == "agent submitted" for r in rs])
            rows.append(f"{LABELS.get(m, m)} & {mean('llm_calls'):.1f} & {mean('tool_calls'):.1f} & "
                        f"{mean('invalid'):.2f} & {mean('repairs'):.2f} & {mean('reflections'):.2f} & "
                        f"{mean('prompt_tokens') / 1000:.1f}k & "
                        f"{max(r.get('max_prompt_tokens', 0) for r in rs) / 1000:.1f}k & "
                        f"{mean('completion_tokens'):.0f} & "
                        f"{mean('wall_seconds'):.0f} & {100 * stopped:.0f} \\\\")
        (res_dir / "table_cost.tex").write_text(
            "\\begin{tabular}{@{}lcccccccccc@{}}\n\\toprule\n"
            "Method & LLM & Tools & Invalid & Repairs & Refl. & Prompt tok. & Max prompt & Gen. tok. & Time (s) & Self-stop (\\%) \\\\\n"
            "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")

    if tests:
        # Paper table: the full agent against every baseline, ablations only against the full agent.
        full = LABELS["agent_full"]
        rows = []
        for a, b, metric, md, pv, n in tests:
            if a != full and b != full:
                continue
            md_s = f"{100 * md:+.2f} pp" if metric == "rel_error" else f"{md:+.1f}"
            md_s = md_s.replace("-", "$-$")
            name = "error" if metric == "rel_error" else "meas."
            p_s = "$<$0.001" if pv < 0.001 else f"{pv:.3f}"
            rows.append(f"{SHORT.get(a, a)} vs {SHORT.get(b, b)} & {name} & {md_s} & {p_s} \\\\")
        (res_dir / "table_tests.tex").write_text(
            "\\begin{tabular}{@{}llcc@{}}\n\\toprule\n"
            "Comparison & Metric & Median diff. & $p$ \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")


def make_figures(runs, scored, summary, methods, truth, fig_dir: Path, tol: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    # 1) Accuracy-cost trade-off -------------------------------------------
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for m in methods:
        s = summary[m]
        xe = [[s["n_used"] - s["n_used_ci"][0]], [s["n_used_ci"][1] - s["n_used"]]]
        ye = [[100 * (s["success"] - s["success_ci"][0])], [100 * (s["success_ci"][1] - s["success"])]]
        ax.errorbar(s["n_used"], 100 * s["success"], xerr=xe, yerr=ye, fmt="o", capsize=3,
                    color=COLORS.get(m, "k"), label=LABELS.get(m, m))
    ax.set_xlabel("Mean measurements used")
    ax.set_ylabel(f"Success rate (error $\\leq$ {tol:.0%}) [%]")
    ax.set_xlim(1, 8.5)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(fig_dir / "tradeoff.png", dpi=200)
    fig.savefig(fig_dir / "tradeoff.pdf")
    plt.close(fig)

    # 2) Error vs number of measurements (prefix refits) --------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    curve_methods = [("uniform_nostop", "uniform"), ("random_nostop", "random"),
                     ("fisher_nostop", "fisher"), ("agent_full", "agent_full"),
                     ("agent_noplan", "agent_noplan"), ("agent_no_uncertainty", "agent_no_uncertainty")]
    for ax, sk in zip(axes, SYSTEMS):
        for key, color_key in curve_methods:
            if key not in runs:
                continue
            per_k = defaultdict(list)
            for r in runs[key]:
                ep = truth[r["episode_id"]]
                if ep.system != sk:
                    continue
                for k, e in enumerate(prefix_errors(r, ep), 1):
                    per_k[k].append(e)
            ks = sorted(per_k)
            ax.plot(ks, [100 * np.median(per_k[k]) for k in ks], "-o", ms=3,
                    color=COLORS[color_key], label=LABELS.get(color_key, key))
        ax.axhline(100 * tol, ls="--", lw=0.8, color="k")
        ax.set_yscale("log")
        ax.set_title(SYSTEMS[sk].title)
        ax.set_xlabel("Measurements so far")
    axes[0].set_ylabel("Median relative error [%]")
    axes[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "error_vs_measurements.png", dpi=200)
    fig.savefig(fig_dir / "error_vs_measurements.pdf")
    plt.close(fig)

    # 3) Where were measurements placed? (RC: t / tau, Fisher optimum = 1) --
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    bins = np.linspace(0, 6, 25)
    for m in ("fisher", "agent_full", "agent_noplan", "agent_no_uncertainty"):
        if m not in runs:
            continue
        ratios = []
        for r in runs[m]:
            ep = truth[r["episode_id"]]
            if ep.system == "rc":
                tau = ep.theta_true * SYSTEMS["rc"].known["C_F"]
                ratios += [t / tau for t in r["times"]]
        if ratios:
            ax.hist(np.clip(ratios, 0, 6), bins=bins, histtype="step", lw=1.5,
                    color=COLORS[m], label=LABELS[m], density=True)
    ax.axvline(1.0, ls="--", color="k", lw=0.8)
    ax.set_xlabel(r"Measurement time / true $\tau = RC$")
    ax.set_ylabel("Density")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "rc_time_placement.png", dpi=200)
    fig.savefig(fig_dir / "rc_time_placement.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
