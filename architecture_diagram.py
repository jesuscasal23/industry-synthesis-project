"""Draws the architecture of the Booking Risk Assistant (figures/architecture.png) with matplotlib.

The style follows the RefCheck diagram from Project 6. Labels in brackets name the prior project each part comes from.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

COLORS = {"io": "#E8EEF7", "data": "#E3F2FD", "model": "#E8F5E9", "guard": "#FCE8E6", "llm": "#E6F4EA",
          "tool": "#FEF7E0", "mem": "#F3E8FD", "ext": "#EEEEEE", "log": "#FFFFFF"}


def box(ax, x, y, w, h, title, lines=(), kind="io", dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=COLORS[kind], ec="#555555", lw=1.2, ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h - 0.17, title, ha="center", va="top", fontsize=10.5, fontweight="bold")
    for i, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.47 - i * 0.24, line, ha="center", va="top", fontsize=8.6)


def arrow(ax, a, b, text="", style="-|>", color="#333333", dashed=False, tx=0, ty=0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=13, color=color, lw=1.3,
                                 ls="--" if dashed else "-"))
    if text:
        ax.text((a[0] + b[0]) / 2 + tx, (a[1] + b[1]) / 2 + ty, text, fontsize=8, ha="center", va="center",
                color=color, bbox=dict(fc="white", ec="none", pad=0.6))


def path(ax, pts, color="#333333", text="", tpos=None, dashed=False):
    """Orthogonal connector through the given points, with an arrow head at the end."""
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=1.3, ls="--" if dashed else "-")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=13, color=color, lw=1.3))
    if text:
        ax.text(*tpos, text, fontsize=8, ha="center", va="center", color=color, bbox=dict(fc="white", ec="none", pad=0.6))


def draw(path_out="figures/architecture.png"):
    fig, ax = plt.subplots(figsize=(14, 9.4))
    ax.set_xlim(0, 14); ax.set_ylim(0, 9.4); ax.axis("off")

    # Row 1: data and model layers (offline, retrained on a schedule)
    ax.text(0.2, 9.2, "Offline: data and risk model", fontsize=10, color="#1565C0", fontweight="bold", va="center")
    box(ax, 0.2, 6.9, 2.6, 1.95, "Booking data", ["hotel_bookings.csv", "119,390 bookings,", "arrivals 2015-2017,",
                                                   "two hotels in Portugal"], "ext")
    box(ax, 3.3, 6.9, 3.2, 1.95, "Data layer  [P1, P2]", ["remove duplicates, impossible", "prices, bookings for nobody;",
                                                          "drop columns known only at", "arrival; split by arrival date"], "data")
    box(ax, 7.0, 6.9, 3.2, 1.95, "Risk model  [P3]", ["random forest pipeline;", "model and risk bands chosen",
                                                      "on 2016 H2; tested on 2017;", "country audit (not an input)"], "model")
    box(ax, 10.7, 6.9, 3.1, 1.95, "Risk service (code)", ["scores upcoming bookings,", "explains the top drivers,",
                                                          "past rates + 95% CI [P2];", "never returns country"], "mem")
    arrow(ax, (2.8, 7.85), (3.3, 7.85))
    arrow(ax, (6.5, 7.85), (7.0, 7.85))
    arrow(ax, (10.2, 7.85), (10.7, 7.85))

    # Row 2: online agent loop
    ax.text(0.2, 6.55, "Online: one request per booking", fontsize=10, color="#2E7D32", fontweight="bold", va="center")
    box(ax, 0.2, 4.85, 2.6, 1.3, "Manager request", ["booking ID +", "optional note"], "io")
    box(ax, 0.2, 2.6, 2.6, 1.95, "Input guard (code)", ["unknown booking: reject", "cancel / price / nationality",
                                                        "requests: reject", "injection text: flag"], "guard")
    ax.add_patch(FancyBboxPatch((3.3, 2.5), 6.9, 3.75, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc="#FAFAFA", ec="#2E7D32", lw=1.6, ls="--"))
    ax.text(3.5, 6.05, "ReAct-style loop  [P6]  (max 8 model turns / 10 tool calls)", ha="left",
            fontsize=9.5, color="#2E7D32", fontweight="bold")
    box(ax, 3.55, 3.7, 3.0, 2.0, "LLM (gpt-4o-mini)", ["reads booking + note,", "plans the next step,",
                                                      "picks a tool and states", "a reason"], "llm")
    box(ax, 6.85, 2.7, 3.1, 3.0, "Tools", ["get_booking", "score_booking: score, band,", "drivers", "segment_history: past rate",
                                          "get_policy: allowed actions", "submit_recommendation", "(all deterministic code)"], "tool")
    arrow(ax, (6.55, 5.0), (6.85, 5.0), ty=0.2, text="call")
    arrow(ax, (6.85, 4.3), (6.55, 4.3), ty=-0.2, text="result")
    box(ax, 10.7, 3.25, 3.1, 2.55, "Output validator (code)", ["R1 score and band = tool", "R2 action allowed for band",
                                                               "R3 no protected attributes", "R4 every number from a tool",
                                                               "fail: NEEDS_REVIEW"], "guard")

    # Row 3: support and the human decision
    box(ax, 0.2, 0.2, 2.6, 1.75, "Config + policy", ["config.json: model, limits,", "actions allowed per band;",
                                                    "system_prompt.md"], "ext")
    box(ax, 3.3, 0.2, 3.25, 1.75, "Trace logger", ["logs/<run>.jsonl: every step,", "tool result, validator note,",
                                                  "tokens and time"], "log", dashed=True)
    box(ax, 6.85, 0.2, 3.1, 1.75, "Template baseline", ["same risk service, no LLM:", "fixed action per band",
                                                       "(for comparison)"], "ext", dashed=True)
    box(ax, 10.7, 0.2, 3.1, 1.75, "Revenue manager", ["approves or rejects the", "draft; only a person acts",
                                                      "on the booking"], "io")

    # Flows
    arrow(ax, (1.5, 4.85), (1.5, 4.55))
    path(ax, [(2.8, 4.1), (3.1, 4.1), (3.1, 4.7), (3.55, 4.7)], text="allowed", tpos=(3.1, 4.4))
    path(ax, [(2.8, 2.95), (3.0, 2.95), (3.0, 2.25), (10.45, 2.25), (10.45, 1.6), (10.7, 1.6)], color="#C62828")
    ax.text(6.6, 2.25, "rejected: status REJECTED (the model is never called)", fontsize=8, color="#C62828",
            ha="center", va="center", bbox=dict(fc="white", ec="none", pad=0.6))
    path(ax, [(12.25, 6.9), (12.25, 6.45), (8.4, 6.45), (8.4, 5.7)], text="scores, statistics", tpos=(10.3, 6.45))
    path(ax, [(9.95, 3.2), (10.3, 3.2), (10.3, 4.5), (10.7, 4.5)], text="draft", tpos=(10.3, 3.85))
    arrow(ax, (12.25, 3.25), (12.25, 1.95), "RECOMMENDED or\nNEEDS_REVIEW", tx=0.0)
    path(ax, [(2.8, 1.05), (3.15, 1.05), (3.15, 3.2), (4.0, 3.2), (4.0, 3.7)], color="#777777", dashed=True)
    arrow(ax, (4.9, 2.5), (4.9, 1.95), color="#777777", dashed=True)

    plt.tight_layout()
    fig.savefig(path_out, dpi=160, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    draw()
