"""Draws the system architecture figure for the paper (paper/figures/architecture.pdf)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

fig, ax = plt.subplots(figsize=(7.0, 3.1))
ax.set_xlim(0, 100)
ax.set_ylim(0, 44)
ax.axis("off")


def box(x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=fc, ec="#33415c", lw=0.9))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=8.5, weight="bold")
    ax.text(x + w / 2, y + h - 6.6, body, ha="center", va="top", fontsize=7, linespacing=1.35)


def arrow(p, q, text="", style="-|>", ls="-", tx=0, ty=1.2, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9, lw=0.9, ls=ls,
                                 color="#33415c", connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p[0] + q[0]) / 2 + tx, (p[1] + q[1]) / 2 + ty, text, ha="center",
                fontsize=6.5, style="italic")


box(1, 36, 98, 7, "", "", "#eef3f8")
ax.text(50, 39.5, "Task card: model equation, known constants, prior range of the unknown, "
        "legal measurement times,\nnoise $\\sigma$, budget $B=8$, target: 95% CI half-width "
        "$\\leq$ 5% of the estimate", ha="center", va="center", fontsize=7, linespacing=1.4)

box(1, 13, 27, 19, "LLM planner",
    "Qwen2.5-7B-Instruct (4-bit)\n(1) plan, no tools:\ntime scales, useful times\n"
    "(2) ReAct: thought $\\rightarrow$ 1 call\nmeasure / refit / stop", "#fdeceb")
box(36, 13, 27, 19, "Agent harness",
    "parse $\\rightarrow$ validate $\\rightarrow$ execute\nreject & count invalid calls\n"
    "experiment memory\ncontext: plan + last 6 turns\nreflection gate, turn limit", "#eef3f8")
box(71, 13, 28, 19, "MCP server (stdio)",
    "run_experiment(t)\nfit_parameter()  inspect_fit()\nsubmit_result(reason)\n"
    "hidden $\\theta$, budget, logs", "#e8f4ea")

arrow((28.8, 25), (35.2, 25), "tool call")
arrow((35.2, 19), (28.8, 19), "obs. +\nmemory", ty=-6.4)
arrow((63.8, 25), (70.2, 25), "MCP call")
arrow((70.2, 19), (63.8, 19), "JSON result", ty=-3.4)
arrow((14.5, 35.6), (14.5, 32.6))

box(36, 0.5, 63, 8, "", "", "#fff4e0")
ax.text(67.5, 4.5, "Shared SciPy fit used by every method:\n$\\hat\\theta$, standard error, "
        "95% CI, residuals, ambiguity check", ha="center", va="center", fontsize=7, linespacing=1.4)
arrow((85, 12.6), (85, 9.0), style="<|-|>")

box(1, 0.5, 27, 8, "", "", "#fff4e0")
ax.text(14.5, 4.5, "Output: $\\hat\\theta$, 95% CI,\nmeasurement log, cost", ha="center",
        va="center", fontsize=7, linespacing=1.4)
arrow((14.5, 12.6), (14.5, 9.0))

fig.savefig(OUT / "architecture.pdf", bbox_inches="tight")
fig.savefig(OUT / "architecture.png", dpi=220, bbox_inches="tight")
print("saved", OUT / "architecture.pdf")
