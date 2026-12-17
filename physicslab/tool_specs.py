"""Tool descriptions shown to the LLM (shared by the MCP server and direct mode)."""

TOOL_DESCRIPTIONS = {
    "run_experiment": (
        "Perform ONE noisy measurement of the observable at time t (seconds). "
        "Costs one unit of the measurement budget. t must lie in the legal time range. "
        "Returns the measured value and the remaining budget."
    ),
    "fit_parameter": (
        "Fit the unknown parameter to ALL measurements taken so far (weighted least squares "
        "with the known noise level). Returns the estimate and, when available, its standard "
        "error, 95% confidence interval, relative CI half-width and whether the precision "
        "target is met. Does not cost budget."
    ),
    "inspect_fit": (
        "Diagnose the current fit: normalized residuals, reduced chi-square, whether another "
        "parameter value explains the data almost equally well (ambiguous fit), whether the "
        "estimate sits at the edge of the prior range, and the remaining budget. Does not cost budget."
    ),
    "submit_result": (
        "Finish the episode and report the final estimate (the lab refits all measurements). "
        "Give a short reason for stopping. Call this when the target is met or the budget is used up."
    ),
}

T_DESCRIPTION = "Measurement time in seconds, inside the legal time range."
REASON_DESCRIPTION = "Short reason for stopping now."


def openai_tool_schemas(names) -> list[dict]:
    """OpenAI / Qwen style function schemas for the given tool names."""
    params = {
        "run_experiment": {
            "type": "object",
            "properties": {"t": {"type": "number", "description": T_DESCRIPTION}},
            "required": ["t"],
        },
        "fit_parameter": {"type": "object", "properties": {}},
        "inspect_fit": {"type": "object", "properties": {}},
        "submit_result": {
            "type": "object",
            "properties": {"reason": {"type": "string", "description": REASON_DESCRIPTION}},
            "required": ["reason"],
        },
    }
    return [
        {"type": "function",
         "function": {"name": n, "description": TOOL_DESCRIPTIONS[n], "parameters": params[n]}}
        for n in names
    ]
