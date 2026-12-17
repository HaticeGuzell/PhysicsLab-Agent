"""MCP server that exposes the virtual physics lab as tools.

Run as a subprocess over stdio (the agent harness starts it automatically):

    python -m physicslab.mcp_server --data-dir data

Agent-facing tools : run_experiment, fit_parameter, inspect_fit, submit_result
Harness-only tools : load_episode, get_result   (filtered out before the LLM sees the tool list)

The hidden true parameter lives only inside this server process (LabSession);
no tool ever returns it.
"""
from __future__ import annotations

import argparse
from typing import Annotated

from pydantic import Field

from mcp.server.mcpserver import MCPServer

from .episodes import all_episodes
from .lab import DEFAULT_BUDGET, DEFAULT_TOLERANCE, LabSession
from .tool_specs import REASON_DESCRIPTION, T_DESCRIPTION, TOOL_DESCRIPTIONS

HARNESS_TOOLS = ("load_episode", "get_result")

server = MCPServer("physicslab")
STATE: dict = {"episodes": {}, "session": None}


def _session() -> LabSession:
    if STATE["session"] is None:
        raise RuntimeError("No episode loaded.")
    return STATE["session"]


# ------------------------------------------------------------ harness tools
@server.tool(description="Harness only: start an episode and return its public task card.")
def load_episode(episode_id: str, feedback: str = "full",
                 budget: int = DEFAULT_BUDGET, tolerance: float = DEFAULT_TOLERANCE) -> dict:
    ep = STATE["episodes"][episode_id]
    STATE["session"] = LabSession(ep, budget=budget, tolerance=tolerance, feedback=feedback)
    return {"task_card": STATE["session"].task_card(),
            "tools": list(STATE["session"].available_tools())}


@server.tool(description="Harness only: measurement log and final fit (no ground truth).")
def get_result() -> dict:
    return _session().result()


# -------------------------------------------------------------- agent tools
@server.tool(description=TOOL_DESCRIPTIONS["run_experiment"])
def run_experiment(t: Annotated[float, Field(description=T_DESCRIPTION)]) -> dict:
    return _session().run_experiment(t)


@server.tool(description=TOOL_DESCRIPTIONS["fit_parameter"])
def fit_parameter() -> dict:
    return _session().fit_parameter()


@server.tool(description=TOOL_DESCRIPTIONS["inspect_fit"])
def inspect_fit() -> dict:
    return _session().inspect_fit()


@server.tool(description=TOOL_DESCRIPTIONS["submit_result"])
def submit_result(reason: Annotated[str, Field(description=REASON_DESCRIPTION)] = "") -> dict:
    return _session().submit_result(reason)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data", help="folder with episodes_{dev,test}.json")
    args = parser.parse_args()
    STATE["episodes"] = all_episodes(args.data_dir)
    server.run("stdio")


if __name__ == "__main__":
    main()
