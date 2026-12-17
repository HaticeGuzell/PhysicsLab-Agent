"""PhysicsLab-Agent: an LLM planner/controller in a ReAct-style tool loop.

One episode:
    task card -> PLAN (time scales, informative times, budget use; no tools)
              -> [ Thought -> one tool call -> harness validates & executes
                   -> observation + structured experiment memory ]*  ->  submit

Harness responsibilities (the model only *requests* actions):
* parse the tool call, check that the tool exists and the arguments match its
  schema (invalid requests are rejected and counted),
* execute the call through the lab client (MCP or direct),
* maintain a structured experiment memory (measurements, latest fit, budget)
  that is attached to every observation,
* bounded context: the model sees the pinned prefix (system prompt, task card,
  plan) plus only the last `history_turns` turns. Nothing is lost, because the
  latest observation carries the complete experiment memory; this keeps the
  prompt length (and GPU memory) constant instead of growing with every turn,
* format recovery: a parser that also accepts bare or mis-tagged JSON calls
  (counted as repairs) and, after two replies in a row without a parsable
  call, a reply forced to start with the tool-call tag,
* a one-time reflection gate: if the agent tries to stop while budget remains
  and the precision target is not met, it is asked to reflect once and must
  confirm,
* hard limits: at most `max_turns` model calls; on overrun the episode is
  submitted automatically.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field

from .llm import ToolCall

SYSTEM_PROMPT = """You are PhysicsLab-Agent, an autonomous experimental physicist.
Your job is to estimate ONE unknown physical parameter by deciding WHEN to measure a noisy signal.
You know the model equation, all other constants, the noise level and the legal time range.

Work in a loop. In every turn:
1. Write a short Thought (1-3 sentences): what you know now, what you will do next and why.
2. Then call exactly ONE tool, written as
<tool_call>
{"name": "<tool name>", "arguments": {<arguments as JSON>}}
</tool_call>
Then stop and wait for the tool result.

Guidelines:
- Every run_experiment call uses one unit of a small measurement budget. Choose times where a change
  of the unknown parameter changes the observable the most relative to the noise. Times where the
  signal is insensitive to the parameter waste budget.
- After new data, call fit_parameter (and inspect_fit if available) to check the estimate and its uncertainty.
- If the estimate sits at the edge of the prior range, your measurement times are probably on the wrong
  time scale for this parameter value: move them.
- Stop with submit_result as soon as target_met is true, or when the budget is used up.
- Never invent measurement values; use only tool results."""

# Planning stage (the "task planner" of the proposal): one model call before the
# tool loop, without tools, that turns the task card into an experimental plan.
PLAN_PROMPT = """Before measuring anything, write a short experimental PLAN (no tool call yet, at most 150 words):
1. Time scale: from the known constants and the prior range of the unknown parameter, compute the range of
   characteristic times (e.g. decay times) the signal can have.
2. Informative times: where does a change of the unknown parameter change the observable most, relative to
   the noise? Which times carry little or no information (e.g. where the value is already known, or where
   the signal has decayed far below the noise)?
3. Budget: where you will place the first measurements and how you will adapt after the first fit."""

EXECUTE_PROMPT = "Now carry out your plan: one short Thought and exactly one tool call per turn."

FORCED_PREFIX = "<tool_call>\n"


def render_task(card: dict, tools: list[str]) -> str:
    return ("New experiment. Task card:\n" + json.dumps(card, indent=1)
            + f"\nAvailable tools: {', '.join(tools)}.")


@dataclass
class ExperimentMemory:
    """Structured memory kept by the harness and shown after every tool call."""
    budget: int
    show_uncertainty: bool = True
    measurements: list = field(default_factory=list)   # [t, y]
    latest_fit: dict | None = None

    def update(self, tool: str, args: dict, result: dict) -> None:
        if "error" in result:
            return
        if tool == "run_experiment":
            obs = [v for k, v in result.items() if k not in ("t_s", "measurement_index", "remaining_budget")]
            self.measurements.append([result.get("t_s"), obs[0] if obs else None])
        elif tool == "fit_parameter" and result.get("n_measurements", 0) > 0:
            keep = {k: v for k, v in result.items() if k != "message"}
            if not self.show_uncertainty:
                keep = {k: v for k, v in keep.items()
                        if k == "n_measurements" or k.endswith("_hat")}
            self.latest_fit = keep

    def snapshot(self) -> dict:
        snap = {"measurements_[t,value]": self.measurements,
                "remaining_budget": self.budget - len(self.measurements)}
        if self.latest_fit is not None:
            snap["latest_fit"] = self.latest_fit
        return snap


def validate_call(call: ToolCall, schemas: dict) -> str | None:
    """Harness-side check of a tool request against the discovered schema."""
    if call.name not in schemas:
        return f"Unknown tool {call.name!r}. Available tools: {sorted(schemas)}."
    params = schemas[call.name].get("parameters", {})
    props = params.get("properties", {}) or {}
    required = params.get("required", []) or []
    missing = [p for p in required if p not in call.arguments]
    extra = [a for a in call.arguments if a not in props]
    if missing:
        return f"Missing required argument(s) {missing} for {call.name}."
    if extra:
        return f"Unexpected argument(s) {extra} for {call.name}."
    for name, spec in props.items():
        if name in call.arguments and spec.get("type") == "number":
            v = call.arguments[name]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                try:
                    call.arguments[name] = float(v)
                except (TypeError, ValueError):
                    return f"Argument {name!r} must be a number, got {v!r}."
            if not math.isfinite(float(call.arguments[name])):
                return f"Argument {name!r} must be finite."
    return None


async def run_agent_episode(backend, client, episode_id: str, feedback: str = "full",
                            budget: int = 8, tolerance: float = 0.05,
                            max_turns: int = 24, reflection_gate: bool = True,
                            plan: bool = True, history_turns: int = 6,
                            verbose: bool = False) -> dict:
    """history_turns: how many recent turns the model sees (0 = the whole conversation)."""
    start = await client.start_episode(episode_id, feedback=feedback, budget=budget, tolerance=tolerance)
    card, tool_names = start["task_card"], start["tools"]
    tool_list = await client.tool_schemas(tool_names)
    schemas = {t["function"]["name"]: t["function"] for t in tool_list}
    memory = ExperimentMemory(budget=budget, show_uncertainty=(feedback == "full"))

    task = render_task(card, tool_names)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    trace, stats = [], {"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                        "max_prompt_tokens": 0, "llm_seconds": 0.0, "format_errors": 0,
                        "format_repairs": 0, "forced_tool_calls": 0, "harness_rejections": 0,
                        "extra_calls_ignored": 0, "reflections": 0, "tool_calls": 0}
    error_streak = 0        # consecutive replies without a parsable tool call
    submitted, reflected, stop = False, False, "turn limit"
    t_start = time.time()

    def account(reply):
        stats["llm_calls"] += 1
        stats["prompt_tokens"] += reply.prompt_tokens
        stats["completion_tokens"] += reply.completion_tokens
        stats["max_prompt_tokens"] = max(stats["max_prompt_tokens"], reply.prompt_tokens)
        stats["llm_seconds"] += reply.latency_s

    # ---- 1) planning stage: no tools offered, the plan stays in the context
    if plan:
        messages.append({"role": "user", "content": task + "\n\n" + PLAN_PROMPT})
        reply = backend.generate(messages, None)
        account(reply)
        plan_text = reply.thought or reply.text      # drop any premature tool call
        messages.append({"role": "assistant", "content": plan_text})
        messages.append({"role": "user", "content": EXECUTE_PROMPT})
        trace.append({"turn": 0, "plan": plan_text})
        if verbose:
            print(f"[{episode_id}] PLAN: {plan_text}", flush=True)
    else:
        messages.append({"role": "user", "content": task + "\nBegin."})
    n_pinned = len(messages)

    def context():
        # Every loop turn appends exactly two messages (assistant + tool/user), so the
        # window always starts with an assistant message right after the pinned prefix.
        if history_turns <= 0 or len(messages) - n_pinned <= 2 * history_turns:
            return messages
        return messages[:n_pinned] + messages[-2 * history_turns:]

    # ---- 2) ReAct tool loop
    for turn in range(max_turns):
        # Safety net: after two replies in a row without a parsable call, the reply is
        # forced to open with the tool-call tag, so the model can only write the call itself.
        prefix = FORCED_PREFIX if error_streak >= 2 else None
        stats["forced_tool_calls"] += int(prefix is not None)
        reply = backend.generate(context(), tool_list, prefix=prefix)
        account(reply)
        stats["format_repairs"] += int(reply.repaired)
        messages.append(reply.assistant_message)
        step = {"turn": turn + 1, "thought": reply.thought, "raw": reply.text}
        if prefix:
            step["forced_prefix"] = True
        error_streak = 0 if reply.tool_calls else error_streak + 1

        if not reply.tool_calls:
            stats["format_errors"] += 1
            feedback_msg = (f"{reply.parse_error or 'No tool call found.'} Reply with a short Thought and "
                            "then exactly one tool call in the form "
                            '<tool_call>{"name": "...", "arguments": {...}}</tool_call>.')
            messages.append({"role": "user", "content": feedback_msg})
            step["error"] = feedback_msg
            trace.append(step)
            if verbose:
                print(f"[{episode_id}] turn {turn + 1}: FORMAT ERROR", flush=True)
            continue

        call = reply.tool_calls[0]
        if len(reply.tool_calls) > 1:
            stats["extra_calls_ignored"] += len(reply.tool_calls) - 1
        step["tool"], step["arguments"] = call.name, dict(call.arguments)
        stats["tool_calls"] += 1

        problem = validate_call(call, schemas)
        if problem:
            stats["harness_rejections"] += 1
            result = {"error": problem}
        elif (call.name == "submit_result" and reflection_gate and not reflected
              and memory.budget - len(memory.measurements) > 0
              and not (memory.latest_fit or {}).get("target_met", False)):
            reflected = True
            stats["reflections"] += 1
            remaining = memory.budget - len(memory.measurements)
            msg = f"Before stopping, reflect: {remaining} measurement(s) remain"
            if feedback == "full":
                rel = (memory.latest_fit or {}).get("rel_ci_halfwidth")
                msg += (f" and the precision target is not met (relative CI half-width = {rel})"
                        if rel is not None else " and no fit with an uncertainty has been checked")
            msg += (". Would another measurement at an informative time improve the estimate? "
                    "If you still want to stop, call submit_result again.")
            result = {"reflection_required": msg}
        else:
            result = await client.call(call.name, call.arguments)
            memory.update(call.name, call.arguments, result)
            if call.name == "submit_result" and "error" not in result:
                submitted, stop = True, "agent submitted"

        if len(reply.tool_calls) > 1:
            result = {**result, "note": "Only the first tool call was executed. Call one tool per turn."}
        content = json.dumps({"result": result, "experiment_memory": memory.snapshot()})
        messages.append(backend.tool_message(call, content))
        step["observation"] = result
        trace.append(step)
        if verbose:
            print(f"[{episode_id}] turn {turn + 1}: {call.name}({call.arguments}) -> {result}", flush=True)
        if submitted:
            break

    if not submitted:
        await client.call("submit_result", {"reason": "harness: turn limit reached"})
    res = await client.result()
    stats["harness_rejections_total"] = stats["harness_rejections"] + res["invalid_requests"]
    res.update({
        "agent_stats": stats,
        "agent_stop": stop,
        "wall_seconds": time.time() - t_start,
        "trace": trace,
        "model": getattr(backend, "model_id", "unknown"),
        "feedback": feedback,
        "plan": plan,
        "history_turns": history_turns,
    })
    return res
