"""Draw figures/workflow.png: the full team's message flow."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXT, TEXT2, EDGE = "#191919", "#666666", "#9c9c9c"
AGENT, TOOL = "#e3eefb", "#f2f2f2"  # light blue = LLM agent, gray = not an LLM

plt.rcParams["font.family"] = "Helvetica"
fig, ax = plt.subplots(figsize=(8.2, 3.5))
ax.set_xlim(0, 100)
ax.set_ylim(-1, 44)
ax.axis("off")

W, H = 15, 8
boxes = {
    "spec": (1, 18, "Specification\n(signature +\ndocstring)", TOOL),
    "planner": (24, 30, "Planner", AGENT),
    "coder": (46, 30, "Coder", AGENT),
    "tester": (24, 6, "Tester", AGENT),
    "runner": (46, 6, "Test runner\n(executes asserts)", TOOL),
    "debugger": (72, 6, "Debugger", AGENT),
    "out": (86, 30, "Final code", TOOL),
}
for key, (x, y, label, color) in boxes.items():
    w = 10 if key == "out" else W
    ax.add_patch(FancyBboxPatch((x, y), w, H, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=color, ec=EDGE, lw=1))
    ax.text(x + w / 2, y + H / 2, label, ha="center", va="center", fontsize=9, color=TEXT)


def arrow(p, q, label="", lx=0, ly=0, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, color=TEXT2, lw=1,
                                 connectionstyle="arc3,rad=%s" % rad))
    if label:
        ax.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, ha="center", va="center",
                fontsize=7.5, color=TEXT2)


arrow((17.4, 24), (23.6, 32), "spec", -2, 1.5)
arrow((17.4, 22), (23.6, 12), "spec only", -3.5, -1)
arrow((39.4, 34), (45.6, 34), "plan", 0, 1.8)
arrow((53.5, 29.6), (53.5, 14.4), "code", 3, 0)
arrow((39.4, 10), (45.6, 10), "asserts", 0, 1.8)
arrow((61.4, 12), (71.6, 12), "failures +\nactual outputs", 0, 3)
arrow((71.6, 8), (61.4, 8), "fixed code", 0, -2)
arrow((60, 14.4), (85.6, 32), "all tests pass,\nor 3 rounds used", 6, -1, rad=-0.2)
ax.text(79.5, 2.2, "can reject tests it thinks are wrong (WRONG TEST: lines)", ha="center", va="center",
        fontsize=7.5, color=TEXT2, style="italic")

ax.add_patch(FancyBboxPatch((1, 40.5), 2.2, 1.8, boxstyle="round,pad=0.1", fc=AGENT, ec=EDGE, lw=0.8))
ax.text(4.2, 41.4, "LLM agent (Qwen2.5-Coder-3B)", fontsize=8, va="center", color=TEXT2)
ax.add_patch(FancyBboxPatch((30, 40.5), 2.2, 1.8, boxstyle="round,pad=0.1", fc=TOOL, ec=EDGE, lw=0.8))
ax.text(33.2, 41.4, "Not an LLM", fontsize=8, va="center", color=TEXT2)

fig.tight_layout()
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
fig.savefig(os.path.join(ROOT, "figures", "workflow.png"), dpi=220)
