"""Print one saved agent episode step by step: plan, thoughts, tool calls, observations.

Examples
--------
    python -m physicslab.show_trace --episode test-rc-low-0
    python -m physicslab.show_trace --episode test-rc-low-0 --method agent_noplan
    python -m physicslab.show_trace --list                      # episodes in a run file

The true parameter is read from data/ only at the end, to report the error,
exactly as evaluate.py does; the agent never saw it.
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

from .episodes import all_episodes


def _short(value, width: int = 110) -> str:
    text = value if isinstance(value, str) else json.dumps(value)
    return text if len(text) <= width else text[: width - 3] + "..."


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="test", choices=["dev", "test"])
    p.add_argument("--method", default="agent_full", help="run file name in results/<split>/ (without .jsonl)")
    p.add_argument("--episode", default="test-rc-low-0")
    p.add_argument("--results", default="results")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--list", action="store_true", help="list the episodes in the run file")
    args = p.parse_args()
    # Model text may contain symbols a Windows console code page cannot print.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    path =Path(args.results) / args.split / f"{args.method}.jsonl"
    runs = {r["episode_id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r}
    if args.list:
        for ep, r in runs.items():
            print(f"{ep:28s} n={r['n_measurements']}  stop={r.get('agent_stop')}")
        return
    r = runs[args.episode]
    print(f"== {args.episode}  ({args.method}, model {r.get('model')})")
    for step in r["trace"]:
        if "plan" in step:
            print("\nPLAN:")
            print(textwrap.indent(textwrap.fill(step["plan"], 100), "  "))
            continue
        print(f"\nturn {step['turn']:2d}  {_short(step.get('thought') or '', 100)}")
        if "tool" in step:
            print(f"   call: {step['tool']}({json.dumps(step['arguments'])})")
            print(f"   obs:  {_short(step.get('observation'))}")
        else:
            print(f"   {_short(step.get('error', 'no tool call'))}")
    ep = all_episodes(args.data_dir)[args.episode]
    err = abs(r["theta_hat"] - ep.theta_true) / ep.theta_true
    s = r["agent_stats"]
    print(f"\nmeasured at t = {r['times']}")
    print(f"estimate {r['theta_hat']:.4g}  (true {ep.theta_true:.4g}, relative error {100 * err:.2f} %)  "
          f"target met: {r.get('target_met')}")
    print(f"LLM calls {s['llm_calls']}, invalid requests {s['harness_rejections_total']}, "
          f"format repairs {s['format_repairs']}, reflections {s['reflections']}")


if __name__ == "__main__":
    main()
