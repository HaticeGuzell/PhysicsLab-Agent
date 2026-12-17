import asyncio
import json

from physicslab.agent import run_agent_episode
from physicslab.clients import DirectLabClient, MCPLabClient
from physicslab.llm import ScriptedBackend, parse_tool_calls

EPISODE = "dev-rc-low-0"


def tc(name, args="{}", thought="Thought."):
    return f'{thought}\n<tool_call>\n{{"name": "{name}", "arguments": {args}}}\n</tool_call>'


GOOD_SCRIPT = [
    tc("run_experiment", '{"t": 0.25}', "tau is unknown; start early."),
    tc("run_experiment", '{"t": 0.35}'),
    tc("fit_parameter"),
    tc("inspect_fit"),
    tc("submit_result", '{"reason": "target met"}'),
]


def run(backend, client_cls, **kw):
    kw.setdefault("plan", False)

    async def go():
        async with client_cls("data") as client:
            return await run_agent_episode(backend, client, EPISODE, **kw)
    return asyncio.run(go())


def test_parse_tool_calls_variants():
    _, calls, err, rep = parse_tool_calls(tc("run_experiment", '{"t": 1}'))
    assert calls[0].name == "run_experiment" and calls[0].arguments == {"t": 1} and not err and not rep
    _, calls, err, rep = parse_tool_calls('```json\n{"name": "fit_parameter", "arguments": {}}\n```')
    assert calls[0].name == "fit_parameter" and rep
    _, calls, err, rep = parse_tool_calls('Thought: x\n\nTool: run_experiment\nArguments: {"t": 1}')
    assert calls[0].name == "run_experiment" and calls[0].arguments == {"t": 1} and rep
    _, calls, err, rep = parse_tool_calls("Thought: check.\nAction: fit_parameter")
    assert calls[0].name == "fit_parameter" and calls[0].arguments == {} and rep
    _, calls, err, _ = parse_tool_calls("I will measure at t = 1.")
    assert not calls and err
    _, calls, err, _ = parse_tool_calls("<tool_call>{bad json}</tool_call>")
    assert not calls and "parse" in err


def test_parser_recovers_mis_tagged_call_after_latex():
    # Observed in the dev pilot: LaTeX braces in the thought and the opening tag
    # replaced by an unrelated token; the JSON call itself is intact.
    text = ('Thought: I will choose \\(t = 2.0 \\, \\text{s}\\) next.\n\n Ronaldo\n'
            '{"name": "run_experiment", "arguments": {"t": 2.0}}\n</tool_call>')
    thought, calls, err, rep = parse_tool_calls(text)
    assert calls and calls[0].name == "run_experiment" and calls[0].arguments == {"t": 2.0}
    assert rep and err is None and thought.startswith("Thought:")


def test_forced_prefix_after_two_format_errors():
    script = ["I think t should be 0.3.", "Still thinking about \\text{s}.",
              '{"name": "run_experiment", "arguments": {"t": 0.3}}</tool_call>',
              tc("submit_result", '{"reason": "done"}'), tc("submit_result", '{"reason": "done"}')]
    backend = ScriptedBackend(script)
    res = run(backend, DirectLabClient)
    assert backend.prefixes[:3] == [None, None, "<tool_call>\n"]
    assert backend.prefixes[3] is None                 # streak reset after a parsed call
    s = res["agent_stats"]
    assert s["format_errors"] == 2 and s["forced_tool_calls"] == 1
    assert res["n_measurements"] == 1


def test_scripted_agent_direct():
    res = run(ScriptedBackend(GOOD_SCRIPT), DirectLabClient)
    assert res["n_measurements"] == 2
    assert res["agent_stop"] == "agent submitted"
    assert res["agent_stats"]["harness_rejections_total"] == 0
    assert [s["tool"] for s in res["trace"]] == ["run_experiment", "run_experiment",
                                                  "fit_parameter", "inspect_fit", "submit_result"]


def test_harness_rejects_bad_calls_and_reflection_gate():
    script = [
        "I think t should be 0.3.",                                  # no tool call
        tc("open_door"),                                             # unknown tool
        tc("run_experiment", '{"time": 0.3}'),                       # wrong argument name
        tc("run_experiment", '{"t": 50}'),                           # out of legal range (lab)
        tc("run_experiment", '{"t": 0.3}'),
        tc("submit_result", '{"reason": "enough"}'),                 # gate: target unknown
        tc("submit_result", '{"reason": "confirm"}'),
    ]
    res = run(ScriptedBackend(script), DirectLabClient)
    s = res["agent_stats"]
    assert s["format_errors"] == 1
    assert s["harness_rejections"] == 2            # unknown tool + wrong argument
    assert res["invalid_requests"] == 1            # out-of-range t, rejected by the lab
    assert s["reflections"] == 1
    assert res["n_measurements"] == 1
    assert res["agent_stop"] == "agent submitted"


def test_planning_stage_runs_without_tools():
    plan = ("Plan: tau = RC is between 0.1 and 1 s, so measure near 0.1-1 s, not at t = 0.\n"
            + tc("run_experiment", '{"t": 0.0}'))          # premature call must NOT be executed
    res = run(ScriptedBackend([plan] + GOOD_SCRIPT), DirectLabClient, plan=True)
    assert res["trace"][0]["turn"] == 0 and "tau" in res["trace"][0]["plan"]
    assert "<tool_call>" not in res["trace"][0]["plan"]
    assert res["times"] == [0.25, 0.35]
    assert res["agent_stats"]["llm_calls"] == 6


def test_context_window_keeps_plan_and_recent_turns():
    plan = "Plan: tau is between 0.1 and 1 s."
    script = [plan] + [tc("run_experiment", f'{{"t": {0.1 * k:.1f}}}') for k in range(1, 9)] \
        + [tc("submit_result", '{"reason": "budget used"}')]
    backend = ScriptedBackend(script)
    res = run(backend, DirectLabClient, plan=True, history_turns=2)
    assert res["n_measurements"] == 8 and res["history_turns"] == 2
    last = backend.seen[-1]
    # pinned prefix: system, task + plan request, plan, execute instruction
    assert [m["role"] for m in last[:4]] == ["system", "user", "assistant", "user"]
    assert last[2]["content"] == plan
    assert len(last) == 4 + 2 * 2 and last[4]["role"] == "assistant"
    # the newest observation still carries the complete experiment memory
    assert len(json.loads(last[-1]["content"])["experiment_memory"]["measurements_[t,value]"]) == 8
    # without a window the whole conversation is sent
    full = ScriptedBackend(script)
    run(full, DirectLabClient, plan=True, history_turns=0)
    assert len(full.seen[-1]) == 4 + 2 * 8


def test_turn_limit_forces_submit():
    res = run(ScriptedBackend([tc("fit_parameter")]), DirectLabClient, max_turns=3)
    assert res["agent_stop"] == "turn limit"
    assert res["stop_reason"].startswith("harness")


def test_mcp_transport_matches_direct():
    direct = run(ScriptedBackend(GOOD_SCRIPT), DirectLabClient)
    via_mcp = run(ScriptedBackend(GOOD_SCRIPT), MCPLabClient)
    assert via_mcp["values"] == direct["values"]
    assert via_mcp["theta_hat"] == direct["theta_hat"]
    assert [s["observation"] for s in via_mcp["trace"]] == [s["observation"] for s in direct["trace"]]


def test_mcp_tool_discovery_hides_harness_tools():
    async def go():
        async with MCPLabClient("data") as client:
            start = await client.start_episode(EPISODE, feedback="no_uncertainty")
            return start["tools"], await client.tool_schemas(start["tools"])
    names, schemas = asyncio.run(go())
    assert names == ["run_experiment", "fit_parameter", "submit_result"]
    got = [s["function"]["name"] for s in schemas]
    assert got == names
    assert schemas[0]["function"]["parameters"]["required"] == ["t"]
