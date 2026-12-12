"""Results figure for the README: paired two-cube evaluation (same 40 layouts x {red, green}, layout seed 7).

Usage: python scripts/tools/plot_results.py --out docs/results.png
Numbers are from the 80-episode paired runs summarized in the README tables.
"""

import argparse

import matplotlib.pyplot as plt

# (label, task success %, pair success %, group)
RESULTS = [
    ("GR00T-N1.5\nonly*", 52.5, 25.0, "gr00t"),
    ("GR00T-N1.5 +\nscripted −1 cm", 60.0, 30.0, "gr00t"),
    ("GR00T-N1.5 +\nPPO residual", 67.5, 45.0, "gr00t"),
    ("GR00T-N1.5 +\nPPO residual\n+ hand-off penalty", 71.25, 47.5, "gr00t"),
    ("RLDX-1.1\nLoRA fine-tune\n(8k steps)", 88.75, 77.5, "rldx"),
]
SERIES = (("Task success", "#257de0"), ("Pair success (red and green both succeed)", "#f47230"))
SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"


def fmt(v: float) -> str:
    return f"{v:g}%"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="docs/results.png")
    args = parser.parse_args()

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
    fig, ax = plt.subplots(figsize=(12.5, 6.4), dpi=110)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    bar_w, gap = 0.36, 0.02  # 2-px-ish surface gap between the two bars of a group
    xs = [i + (0.45 if g == "rldx" else 0.0) for i, (*_, g) in enumerate(RESULTS)]
    for x, (label, task, pair, _) in zip(xs, RESULTS):
        for k, (val, (_, color)) in enumerate(zip((task, pair), SERIES)):
            bx = x - bar_w - gap / 2 if k == 0 else x + gap / 2
            ax.bar(bx, val, bar_w, align="edge", color=color, linewidth=0)
            ax.text(bx + bar_w / 2, val + 1.5, fmt(val), ha="center", va="bottom", color=TEXT, fontsize=12)

    ax.set_xticks(xs, [r[0] for r in RESULTS], color=TEXT2, fontsize=11.5)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)], color=TEXT2)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")

    # Separate the residual-RL variants (same frozen GR00T) from the different VLA.
    sep = (xs[3] + xs[4]) / 2
    ax.axvline(sep, color="#bdbdbd", linewidth=1, linestyle=(0, (4, 4)))
    trans = ax.get_xaxis_transform()  # x in data, y in axes fraction
    ax.text((xs[0] + xs[3]) / 2, 1.03, "Frozen GR00T-N1.5 (+ residual RL on the grasp)", transform=trans,
            ha="center", color=TEXT2, fontsize=11)
    ax.text(xs[4], 1.03, "Different VLA, no RL", transform=trans, ha="center", color=TEXT2, fontsize=11)

    handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="none") for _, c in SERIES]
    fig.legend(handles, [n for n, _ in SERIES], loc="upper left", bbox_to_anchor=(0.055, 0.93), ncol=2,
               frameon=False, fontsize=12, labelcolor=TEXT2, handlelength=1.0, handleheight=1.0)
    fig.suptitle("Paired two-cube eval, 80 episodes (40 red/green pairs), same layouts", x=0.06, y=0.975,
                 ha="left", fontsize=15, color=TEXT)
    fig.text(0.06, 0.015, "* GR00T only: zero-residual grasp window, the same control flow as the residual columns "
             "(plain GR00T: 52.5% / 22.5%).", fontsize=10, color=TEXT2)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.76, bottom=0.2)
    fig.savefig(args.out, facecolor=SURFACE)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
