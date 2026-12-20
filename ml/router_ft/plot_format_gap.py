"""Chart of where the fine-tune's gain comes from, read from format_gap.json (no numbers typed in).

Run from ml/router_ft:  uv run python plot_format_gap.py   ->  docs/router-ft/figures/format_gap.png
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import RESULTS, ROOT  # noqa: E402

OUT = ROOT / "docs" / "router-ft" / "figures" / "format_gap.png"
MODES = [("spec", "Repair by the\nwritten spec"), ("generous", "Generous\nrepair")]
BASE, FORMAT, TASK = "#c9ced4", "#f47230", "#257de0"
INK, MUTED, GRID = "#1f2328", "#59636e", "#e6e8eb"


def main():
    d = json.loads((RESULTS / "format_gap.json").read_text())
    base = 100 * d["runs"][d["prompted"]]["strict"]["exact"]
    tuned = 100 * d["runs"][d["tuned"]]["strict"]["exact"]
    fig, ax = plt.subplots(figsize=(8.6, 3.5), dpi=200)
    for y, (mode, _) in zip((1, 0), MODES):
        g = d["gain"][mode]
        fmt, task = 100 * g["format"]["value"], 100 * g["task"]["value"]
        for left, width, color, text, ink in ((0, base, BASE, f"{base:.1f}", INK), (base, fmt, FORMAT, f"+{fmt:.1f}", INK),
                                              (base + fmt, task, TASK, f"+{task:.1f}", "white")):
            ax.barh(y, width, left=left, height=0.46, color=color, edgecolor="white", linewidth=1.5, zorder=2)
            ax.text(left + width / 2, y, text, ha="center", va="center", fontsize=9, color=ink, zorder=3)
        ax.text(tuned + 1, y, f"{tuned:.1f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks((1, 0), [label for _, label in MODES], fontsize=9, color=INK)
    ax.set_xlim(0, 70)
    ax.set_ylim(-0.45, 1.45)
    ax.set_xlabel(f"Exact match on {d['n']} silver-labelled test queries (%)", fontsize=8.5, color=MUTED)
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BASE, FORMAT, TASK)]
    fig.legend(handles, ["Prompted 1.5B (rules + 12 examples)", "Gain from output format", "Gain from doing the task better"],
               loc="upper left", bbox_to_anchor=(0.005, 0.91), ncol=3, frameon=False, fontsize=8.5, labelcolor=INK,
               handlelength=1, handleheight=1)
    fig.text(0.01, 0.97, "Most of the fine-tune's gain is task skill, not output format", fontsize=11, color=INK, va="top")
    fig.text(0.01, 0.015, "Both bars add up to the strict scores. Format is the part of the gain that disappears when the same "
             "repair is applied to both models.", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.86))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
