"""Draws the architecture of the Booking Risk Assistant (figures/architecture.png) with matplotlib.

The style follows the RefCheck diagram from Project 6. Labels in brackets name the prior project each part comes from.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

COLORS = {"io": "#E8EEF7", "data": "#E3F2FD", "code": "#FCE8E6", "llm": "#E6F4EA", "tool": "#FEF7E0",
          "service": "#F3E8FD", "ext": "#EEEEEE"}


def box(ax, x, y, w, h, title, lines=(), kind="io"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=COLORS[kind], ec="#555555", lw=1.1))
    top = y + h / 2 + 0.12 * len(lines)
    ax.text(x + w / 2, top, title, ha="center", va="center", fontsize=10.5, fontweight="bold")
    for i, line in enumerate(lines):
        ax.text(x + w / 2, top - 0.25 * (i + 1), line, ha="center", va="center", fontsize=9.5)


def arrow(ax, pts, text="", tpos=None, color="#333333", ha="left"):
    """Straight or right-angled connector through the given points."""
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=1.4, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=13, color=color, lw=1.4,
                                 shrinkA=0, shrinkB=0))
    if text:
        ax.text(*tpos, text, fontsize=9.5, ha=ha, va="center", color=color)


def draw(path_out="figures/architecture.png"):
    fig, ax = plt.subplots(figsize=(8.0, 7.7))
    ax.set_xlim(0, 8.0); ax.set_ylim(0, 7.7); ax.axis("off")

    # Left: one request, top to bottom
    ax.text(2.6, 7.55, "Each request", ha="center", va="center", fontsize=11, color="#2E7D32", fontweight="bold")
    box(ax, 1.0, 6.75, 3.2, 0.6, "Manager's request", ["booking ID and optional note"], "io")
    box(ax, 1.0, 5.6, 3.2, 0.8, "Input guard (code)", ["refuses requests to cancel,", "reprice or use nationality"], "code")
    ax.add_patch(FancyBboxPatch((0.75, 2.45), 3.7, 2.75, boxstyle="round,pad=0,rounding_size=0.1",
                                fc="#FAFAFA", ec="#2E7D32", lw=1.6, ls="--"))
    ax.text(2.6, 5.03, "Agent loop [Project 6]", ha="center", va="center", fontsize=9.5, color="#2E7D32",
            fontweight="bold")
    box(ax, 1.0, 4.0, 3.2, 0.8, "Language model", ["chooses the next tool", "and gives a reason"], "llm")
    box(ax, 1.0, 2.6, 3.2, 0.8, "Tools (code)", ["booking, score, expected loss,", "past rates, policy, submit draft"], "tool")
    box(ax, 1.0, 1.3, 3.2, 0.8, "Output validator (code)", ["checks score, action,", "wording and numbers"], "code")
    box(ax, 1.0, 0.1, 3.2, 0.8, "Revenue manager", ["approves or rejects", "every draft"], "io")

    # Right: preparation, top to bottom
    ax.text(6.3, 7.55, "Preparation", ha="center", va="center", fontsize=11, color="#1565C0", fontweight="bold")
    box(ax, 5.1, 6.75, 2.4, 0.6, "Booking data", ["two hotels, 2015-2017"], "ext")
    box(ax, 5.1, 5.35, 2.4, 1.05, "Data layer", ["[Projects 1 and 2]", "cleaning, split by date,", "late columns dropped"], "data")
    box(ax, 5.1, 3.95, 2.4, 0.8, "Risk model", ["[Project 3]", "low, medium, high risk"], "llm")
    box(ax, 5.1, 2.6, 2.4, 0.8, "Risk service (code)", ["scores and reasons,", "past rates [Project 2]"], "service")
    box(ax, 5.1, 0.7, 2.4, 0.8, "Log", ["records every step", "and its reason"], "ext")

    # Flows
    arrow(ax, [(2.6, 6.75), (2.6, 6.4)])
    arrow(ax, [(2.6, 5.6), (2.6, 5.2)], "allowed", (2.7, 5.4))
    arrow(ax, [(2.0, 4.0), (2.0, 3.4)], "tool call", (1.9, 3.7), ha="right")
    arrow(ax, [(3.2, 3.4), (3.2, 4.0)], "result", (3.3, 3.7))
    arrow(ax, [(2.6, 2.6), (2.6, 2.1)], "draft", (2.7, 2.28))
    arrow(ax, [(2.6, 1.3), (2.6, 0.9)])
    arrow(ax, [(1.0, 6.0), (0.4, 6.0), (0.4, 0.5), (1.0, 0.5)], color="#C62828")
    ax.text(0.22, 3.3, "rejected: the model is never called", fontsize=9.5, color="#C62828", rotation=90,
            ha="center", va="center")
    arrow(ax, [(6.3, 6.75), (6.3, 6.4)])
    arrow(ax, [(6.3, 5.35), (6.3, 4.75)])
    arrow(ax, [(6.3, 3.95), (6.3, 3.4)])
    arrow(ax, [(7.5, 5.87), (7.75, 5.87), (7.75, 3.0), (7.5, 3.0)])
    arrow(ax, [(5.1, 3.0), (4.2, 3.0)])

    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(path_out, dpi=200, bbox_inches="tight", pad_inches=0.05)
    return fig


if __name__ == "__main__":
    draw()
