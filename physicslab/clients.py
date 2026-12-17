"""How the agent harness reaches the lab: over MCP (default) or in-process.

Both clients expose the same async interface:
    start_episode(episode_id, feedback, budget, tolerance) -> {"task_card", "tools"}
    tool_schemas(names) -> list of OpenAI/Qwen function schemas
    call(name, args) -> dict
    result() -> dict          (measurement log + final fit, no ground truth)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .episodes import all_episodes
from .lab import LabSession
from .tool_specs import openai_tool_schemas

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class DirectLabClient:
    """In-process client (fast; used by tests and for debugging)."""

    def __init__(self, data_dir: str | Path = "data"):
        self.episodes = all_episodes(data_dir)
        self.session: LabSession | None = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def start_episode(self, episode_id, feedback="full", budget=8, tolerance=0.05):
        self.session = LabSession(self.episodes[episode_id], budget=budget,
                                  tolerance=tolerance, feedback=feedback)
        return {"task_card": self.session.task_card(),
                "tools": list(self.session.available_tools())}

    async def tool_schemas(self, names):
        return openai_tool_schemas(names)

    async def call(self, name, args):
        if name == "run_experiment":
            return self.session.run_experiment(args.get("t"))
        if name == "submit_result":
            return self.session.submit_result(args.get("reason", ""))
        return getattr(self.session, name)()

    async def result(self):
        return self.session.result()


class MCPLabClient:
    """Talks to physicslab.mcp_server over stdio using the MCP Python SDK (v2)."""

    def __init__(self, data_dir: str | Path = "data"):
        self.data_dir = str(Path(data_dir).resolve())
        self._client = None

    async def __aenter__(self):
        from mcp import Client, StdioServerParameters

        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "physicslab.mcp_server", "--data-dir", self.data_dir],
            cwd=str(PROJECT_ROOT),
        )
        self._client = Client(params, raise_exceptions=False)
        await self._client.__aenter__()
        return self

    async def __aexit__(self, *exc):
        await self._client.__aexit__(*exc)
        return False

    @staticmethod
    def _payload(result) -> dict:
        text = " ".join(getattr(c, "text", "") for c in (result.content or []))
        if result.is_error:
            return {"error": text or "tool error"}
        data = result.structured_content
        if data is None:
            data = json.loads(text) if text else {}
        # Some SDK versions wrap non-object returns as {"result": ...}.
        if isinstance(data, dict) and set(data) == {"result"} and isinstance(data["result"], dict):
            data = data["result"]
        return data

    async def start_episode(self, episode_id, feedback="full", budget=8, tolerance=0.05):
        r = await self._client.call_tool("load_episode", {
            "episode_id": episode_id, "feedback": feedback,
            "budget": budget, "tolerance": tolerance})
        return self._payload(r)

    async def tool_schemas(self, names):
        """Tool discovery through MCP list_tools (harness-only tools are filtered)."""
        listed = await self._client.list_tools()
        by_name = {t.name: t for t in listed.tools}
        schemas = []
        for n in names:
            t = by_name[n]
            params = dict(t.input_schema or {"type": "object", "properties": {}})
            params.pop("title", None)
            schemas.append({"type": "function",
                            "function": {"name": t.name, "description": t.description,
                                         "parameters": params}})
        return schemas

    async def call(self, name, args):
        return self._payload(await self._client.call_tool(name, args))

    async def result(self):
        return self._payload(await self._client.call_tool("get_result", {}))


def make_client(transport: str, data_dir="data"):
    if transport == "mcp":
        return MCPLabClient(data_dir)
    if transport == "direct":
        return DirectLabClient(data_dir)
    raise ValueError(f"unknown transport {transport!r}")
