"""Run baselines or the LLM agent on an episode split and save JSONL traces.

Examples
--------
Baselines (CPU, seconds):
    python -m physicslab.run_experiments baselines --split test

Agent with Qwen2.5-7B-Instruct over MCP (Colab T4):
    python -m physicslab.run_experiments agent --split test --feedback full
    python -m physicslab.run_experiments agent --split test --feedback no_uncertainty

Runs are resumable: episodes already in the output file are skipped.
Result files contain NO ground truth; evaluate.py joins it afterwards.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from .baselines import make_policy, run_policy
from .episodes import get_episodes
from .lab import DEFAULT_BUDGET, DEFAULT_TOLERANCE, LabSession

# Must be set before torch is imported (the HF backend imports it lazily).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

BASELINES = ("uniform", "random", "fisher")


def _done_ids(path: Path) -> set:
    if not path.exists():
        return set()
    return {json.loads(line)["run_id"] for line in path.read_text().splitlines() if line.strip()}


def _append(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def run_baselines(args) -> None:
    episodes = get_episodes(args.split, args.data_dir)
    out_dir = Path(args.out) / args.split
    for name in BASELINES:
        for stopping in (True, False):
            method = name if stopping else f"{name}_nostop"
            path = out_dir / f"{method}.jsonl"
            done = _done_ids(path)
            seeds = range(args.random_seeds) if name == "random" else [0]
            for ep in episodes:
                for seed in seeds:
                    run_id = f"{ep.episode_id}#s{seed}"
                    if run_id in done:
                        continue
                    session = LabSession(ep, budget=args.budget, tolerance=args.tolerance)
                    t0 = time.time()
                    res = run_policy(make_policy(name, seed), session, use_stopping_rule=stopping)
                    res.update({"run_id": run_id, "method": method, "seed": seed,
                                "wall_seconds": time.time() - t0})
                    _append(path, res)
        print(f"{name}: done")


async def _run_agent(args) -> None:
    from .agent import run_agent_episode
    from .clients import make_client
    from .llm import make_backend

    episodes = get_episodes(args.split, args.data_dir)
    if args.limit:
        episodes = episodes[: args.limit]
    method = args.name or f"agent_{args.feedback}"
    out_dir = Path(args.out) / args.split
    path = out_dir / f"{method}.jsonl"
    done = _done_ids(path)
    todo = [e for e in episodes if f"{e.episode_id}#s0" not in done]
    if not todo:
        print("nothing to do")
        return

    kw = {}
    if args.backend == "hf":
        kw["load_in_4bit"] = not args.no_4bit
    if args.backend == "openai":
        kw["base_url"] = args.base_url
    backend = make_backend(args.backend, args.model, **kw)

    config = {k: v for k, v in vars(args).items() if k != "func"}
    config.update({"method": method, "started_utc": datetime.now(timezone.utc).isoformat(),
                   "python": platform.python_version()})
    (out_dir / f"{method}_config.json").parent.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{method}_config.json").write_text(json.dumps(config, indent=2))

    failed = []
    async with make_client(args.transport, args.data_dir) as client:
        for i, ep in enumerate(todo, 1):
            try:
                res = await run_agent_episode(
                    backend, client, ep.episode_id, feedback=args.feedback, budget=args.budget,
                    tolerance=args.tolerance, max_turns=args.max_turns,
                    reflection_gate=not args.no_reflection, plan=not args.no_plan,
                    history_turns=args.history_turns, verbose=args.verbose)
            except Exception as e:          # e.g. CUDA OOM: nothing is written, rerun retries it
                failed.append(ep.episode_id)
                print(f"[{i}/{len(todo)}] {ep.episode_id}: FAILED ({type(e).__name__}: {e})", flush=True)
                if args.verbose:
                    traceback.print_exc()
                continue
            res.update({"run_id": f"{ep.episode_id}#s0", "method": method, "seed": 0})
            _append(path, res)
            s = res["agent_stats"]
            print(f"[{i}/{len(todo)}] {ep.episode_id}: n={res['n_measurements']} "
                  f"llm_calls={s['llm_calls']} invalid={s['harness_rejections_total']} "
                  f"max_prompt={s['max_prompt_tokens']} time={res['wall_seconds']:.0f}s", flush=True)
    if failed:
        print(f"{len(failed)} episode(s) failed and were not written; run the same command "
              f"again to retry them: {failed}", flush=True)
    else:
        print(f"all {len(todo)} episode(s) done", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("baselines", "agent"):
        s = sub.add_parser(name)
        s.add_argument("--split", default="test", choices=["dev", "test"])
        s.add_argument("--data-dir", default="data")
        s.add_argument("--out", default="results")
        s.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
        s.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    sub.choices["baselines"].add_argument("--random-seeds", type=int, default=5)
    a = sub.choices["agent"]
    a.add_argument("--backend", default="hf", choices=["hf", "openai"])
    a.add_argument("--model", default=None, help="default: Qwen/Qwen2.5-7B-Instruct")
    a.add_argument("--base-url", default="http://localhost:11434/v1")
    a.add_argument("--no-4bit", action="store_true")
    a.add_argument("--feedback", default="full", choices=["full", "no_uncertainty"])
    a.add_argument("--transport", default="mcp", choices=["mcp", "direct"])
    a.add_argument("--max-turns", type=int, default=24)
    a.add_argument("--no-reflection", action="store_true")
    a.add_argument("--no-plan", action="store_true", help="skip the planning stage")
    a.add_argument("--history-turns", type=int, default=6,
                   help="recent turns kept in the prompt besides system/task/plan (0 = all)")
    a.add_argument("--limit", type=int, default=0, help="only the first N episodes")
    a.add_argument("--name", default=None, help="method name for the output file")
    a.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    if args.cmd == "baselines":
        run_baselines(args)
    else:
        asyncio.run(_run_agent(args))


if __name__ == "__main__":
    main()
