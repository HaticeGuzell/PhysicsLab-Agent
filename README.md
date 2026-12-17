# PhysicsLab-Agent

**Budget-aware autonomous experimental design for physical parameter estimation.**
DSAI 582 Agentic AI final project, Boğaziçi University. Author: Hatice Güzel.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HaticeGuzell/PhysicsLab-Agent/blob/main/notebooks/PhysicsLab_Agent_Colab.ipynb)

An LLM agent runs a virtual physics lab. It plans **when** to measure a noisy signal, measures, fits the unknown parameter, checks the uncertainty, and decides when to stop, all under a hard budget of 8 measurements. It is compared with three classical design baselines (uniform, random, sequential Fisher information). All methods share the same budget, noise draws, fitting routine and stopping rule.

## Tasks

| System | Model | Unknown | Known | Time range |
|---|---|---|---|---|
| RC discharge | V(t) = V0 exp(-t/RC) + noise | R in [1, 10] kΩ | C = 100 µF, V0 = 5 V | 0-3 s |
| Damped oscillator | m x'' + b x' + k x = 0, x(0) = x0 | b in [0.25, 3] kg/s | m = 1 kg, k = 4π² N/m, x0 = 0.1 m | 0-8 s |

The noise is Gaussian with σ = 0.5 %, 1.5 % or 2.5 % of the signal scale (low/medium/high).
**Goal:** a 95 % CI half-width ≤ 5 % of the estimate, using as few measurements as possible.

Episodes are synthetic and frozen in `data/`.
* **Test:** 30 held-out episodes (2 systems × 3 noise levels × 5 parameter settings).
* **Dev:** 8 pilot episodes, kept separate from test.

## Architecture

```
task card
    │
    ▼
┌─ agent harness (physicslab/agent.py) ────────────────────────────────────┐
│ 1. PLAN  one LLM call without tools: time scales, informative times      │
│ 2. LOOP  LLM (Qwen2.5-7B): short thought + exactly one tool call         │
│            -> parse / repair -> validate -> execute                      │
│            <- observation + experiment memory (data, fit, budget)        │
│          context = system + task + plan + last 6 turns                   │
│          one-time reflection gate before an early stop, max 24 turns     │
└─────────────────────────────────────┬────────────────────────────────────┘
                                      │ MCP (stdio)
┌─────────────────────────────────────▼────────────────────────────────────┐
│ MCP server (physicslab/mcp_server.py)                                    │
│   run_experiment(t)   fit_parameter()   inspect_fit()   submit_result()  │
│   hidden ground truth lives only here                                    │
└──────────────────────────────────────────────────────────────────────────┘
```

* **Planning stage:** before any tool is offered, one model call turns the task card into a short experimental plan: the characteristic time scales implied by the prior, which times are informative or useless, and where to measure first. The plan stays in the prompt for the whole episode (`--no-plan` switches it off for the ablation).
* **Reasoning loop:** ReAct-style. Each turn is a short thought followed by exactly one tool call (Qwen/Hermes `<tool_call>` format).
* **Tool integration:** an MCP server built with the official Python SDK (`mcp` 2.3). The agent discovers tools with `list_tools`. Harness-only tools are hidden from the LLM.
* **Execution and feedback loop:** the harness validates every request against the tool schema. Unknown tools, wrong arguments, out-of-range times and requests over the budget are rejected and counted. Every observation carries a structured *experiment memory*: the measurements so far, the latest fit and the remaining budget.
* **Bounded context:** the prompt holds the system prompt, task card and plan plus only the last 6 turns (`--history-turns`). Nothing is lost because the latest observation carries the full experiment memory, and the prompt no longer grows with every turn (this keeps long episodes within a T4's memory).
* **Reflection:** if the agent tries to stop while budget remains and the precision target is not met, it is asked once to reflect and confirm.
* **Shared estimator:** the final estimate of every method is the same weighted least-squares fit on all of its measurements (`physicslab/fitting.py`).

## Baselines (same budget, fitting and stopping rule)

* **Uniform:** equally spaced times over the legal range.
* **Random:** uniform random times; 5 seeds.
* **Fisher (sequential):** the next time maximises the Fisher information at the current estimate. The first guess is the geometric centre of the prior range. It never sees the truth.

The `*_nostop` variants always use all 8 measurements. They are used for the error-vs-measurements curves.

## Quick start (CPU)

```bash
python -m venv .venv && .venv/Scripts/activate        # Windows; use .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
python -m pytest -q                                      # 25 tests, incl. an MCP round-trip
python -m physicslab.run_experiments baselines --split test
python -m physicslab.evaluate --split test               # tables + figures in results/test/
python -m physicslab.show_trace --episode test-rc-low-0  # replay one saved agent episode step by step
```

## Running the LLM agent

A GPU is recommended. Open `notebooks/PhysicsLab_Agent_Colab.ipynb` on Colab with a T4, or run:

```bash
pip install -r requirements.txt -r requirements-llm.txt
python -m physicslab.run_experiments agent --split dev  --feedback full --verbose       # pilot
python -m physicslab.run_experiments agent --split test --feedback full                 # main
python -m physicslab.run_experiments agent --split test --feedback no_uncertainty       # ablation 1
python -m physicslab.run_experiments agent --split test --no-plan --name agent_noplan   # ablation 2
python -m physicslab.evaluate --split test
```

Useful options:

| Option | Effect |
|---|---|
| `--model` | Use another Hugging Face model (default `Qwen/Qwen2.5-7B-Instruct`, 4-bit). |
| `--backend openai --base-url ...` | Use an OpenAI-compatible server such as Ollama or vLLM. |
| `--transport direct` | Skip the MCP subprocess; results are identical. |
| `--limit N` | Run only the first N episodes. |

Runs are resumable: finished episodes are skipped.

## Evaluation

`physicslab/evaluate.py` joins the saved runs with the hidden ground truth. It reports:

* Relative error.
* Success (error ≤ 5 %).
* 95 % CI coverage.
* Measurements used.
* Agent cost: LLM calls, tokens, tool calls, invalid requests, format repairs and wall time.

Uncertainty is shown as 95 % bootstrap CIs over episodes. Paired Wilcoxon tests compare the agent with each baseline.

Outputs:
* `results/test/summary.md`
* `per_run.csv`
* `figures/tradeoff.png`, `error_vs_measurements.png`, `rc_time_placement.png`

## Results (30 held-out test episodes)

Qwen2.5-7B-Instruct, 4-bit, one T4 GPU, greedy decoding. Success means a relative error ≤ 5 %. Brackets are 95 % bootstrap CIs.

| Method | Success (%) | Median error (%) | Measurements used |
|---|---|---|---|
| Uniform | 80 [63, 93] | 2.38 | 5.5 |
| Random (5 seeds) | 81 [71, 89] | 2.83 | 6.2 |
| Fisher (sequential) | 93 [83, 100] | 1.41 | 4.4 |
| **PhysicsLab-Agent** | **90 [77, 100]** | **1.67** | **5.0** |
| Agent w/o planning | 63 [47, 80] | 2.19 | 7.3 |
| Agent w/o uncertainty feedback | 87 [73, 97] | 1.84 | 6.7 |

* **Accuracy:** the agent is statistically indistinguishable from the Fisher design (paired Wilcoxon p = 0.92) and better than uniform (p = 0.009) and random sampling (p < 0.001).
* **Placement:** the agent never wastes a measurement at t = 0, but it follows generic time grids rather than the information-optimal time t = τ, so at medium noise it needs more measurements than Fisher (RC 6.2 vs 3.4, oscillator 4.6 vs 3.2).
* **Planning stage:** decides *where* to measure. Without it, every episode starts at the two ends of the time range and success drops to 63 %.
* **Uncertainty feedback:** decides *when* to stop. Without it, the agent uses 1.6 more measurements.
* **Harness:** about 30 % of the model's tool calls had a garbled opening tag; the format adapter recovered all of them.

The full tables are in `results/test/summary.md` and the paper (`paper/`).

Agent traces were produced on Colab. `results/dev/archive/` keeps the second pilot run, which exposed a parser bug that was fixed before the test runs. The trace of the first pilot (without the planning stage) was lost when a Colab runtime was reset; its observations are described in the paper.

## Repository layout

```
physicslab/
  systems.py        physical models, sensitivities, Fisher information
  fitting.py        shared weighted least-squares fit + diagnostics
  episodes.py       frozen dev/test episodes (seeded)
  lab.py            LabSession: budget, validation, logging, hidden truth
  mcp_server.py     MCP server exposing the lab tools
  clients.py        MCP client (stdio) and in-process client
  llm.py            Qwen/HF, OpenAI-compatible and scripted backends + tool-call parser
  agent.py          planning stage, ReAct loop, experiment memory, context window, reflection gate
  baselines.py      uniform / random / Fisher policies
  run_experiments.py, evaluate.py, show_trace.py
tests/              pytest suite
notebooks/          Colab notebook
data/               frozen episodes
results/            run traces (JSONL), summary tables, figures
paper/              IEEE paper (LaTeX)
```

## Reproducibility notes

* The ground truth is stored only in `data/` and inside the lab session. Tool outputs and run files never contain it; this is checked in `tests/test_lab.py`.
* **Common random numbers:** the k-th measurement of an episode uses the same noise draw for every method.
* LLM decoding is greedy (`do_sample=False`).
