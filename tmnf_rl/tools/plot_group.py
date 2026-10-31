"""Overlays every run of an experiment group: completion rate and best lap against environment steps.

    python -m tmnf_rl.tools.plot_group runs/phase4 --out runs/phase4/overlay.png
    python -m tmnf_rl.tools.plot_group runs/phase4 --out runs/phase4/overlay_total.png --es-offset

Top: the share of training episodes that finished (an ES run's: of its
candidates), over the last --window iterations or generations. Bottom: the
fastest lap of any episode so far. The x axis is the steps each run trains
on: a PPO run's training steps (Phase 4: distillation data and critic
warm-up included, greedy episodes not), an ES run's environment steps. By
default every run starts at 0; with --es-offset a seeded run starts where
the steps of the ES run that found its seed end (from its metadata.json),
so that its curve spans its whole budget, as in compare_runs' budget (b).
Needs matplotlib.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from .compare_runs import GRID, SERIES_COLORS, SURFACE, TEXT, TEXT_SECONDARY, Run, load_run


def series(run: Run, window: int, es_offset: bool) -> tuple[list[float], list[float], list[float]]:
    """x (millions of steps), rolling completion rate and best lap so far (s), one point per row."""
    offset = run.es_steps if es_offset else 0
    xs, completion, laps, recent = [], [], [], []
    for row in run.rows:
        if row.ended:
            recent = [*recent, row][-window:]
        ended = sum(r.ended for r in recent)
        xs.append((row.train_steps + offset) / 1e6)
        completion.append(sum(r.finished for r in recent) / ended if ended else math.nan)
        laps.append(row.best_lap_ms / 1000 if row.best_lap_ms is not None else math.nan)
    return xs, completion, laps


def _label_ends(ax, ends: list[tuple[float, str, str]]) -> None:
    """Names the lines in a column right of the plot, each at the height of its last value: a dash in the
    line's colour, then the name in text ink, nudged apart so that no two labels overlap."""
    lo, hi = ax.get_ylim()
    placed = sorted((min(1.0, max(0.0, (y - lo) / (hi - lo))), color, name) for y, color, name in ends
                    if not math.isnan(y))
    gap, fracs = 0.07, []
    for frac, _, _ in placed:  # bottom up, at least `gap` apart
        fracs.append(max(frac, fracs[-1] + gap) if fracs else frac)
    if fracs and fracs[-1] > 1.0:  # the column ran over the top: move it down, keeping the gaps
        fracs = [max(0.0, f - (fracs[-1] - 1.0)) for f in fracs]
    for frac, (_, color, name) in zip(fracs, placed):
        ax.annotate("—", (1.0, frac), xycoords="axes fraction", xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=10, color=color, fontweight="bold", annotation_clip=False)
        ax.annotate(name, (1.0, frac), xycoords="axes fraction", xytext=(20, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT_SECONDARY, annotation_clip=False)


def plot(runs: list[Run], path: Path, window: int, es_offset: bool) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    if len(runs) > len(SERIES_COLORS):
        raise SystemExit(f"at most {len(SERIES_COLORS)} runs per plot (got {len(runs)}); plot fewer at once")
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True, facecolor=SURFACE)
    ends_top, ends_bottom, all_laps = [], [], []
    for run, color in zip(runs, SERIES_COLORS):
        xs, completion, laps = series(run, window, es_offset)
        style = dict(color=color, linewidth=1.5, solid_joinstyle="round", solid_capstyle="round")
        top.plot(xs, completion, label=run.label, **style)
        bottom.plot(xs, laps, drawstyle="steps-post", **style)
        last_c = next((c for c in reversed(completion) if not math.isnan(c)), math.nan)
        ends_top.append((last_c, color, run.path.name))
        ends_bottom.append((laps[-1], color, run.path.name))
        all_laps += [lap for lap in laps if not math.isnan(lap)]
    if all_laps:  # the region near the best laps; a run's first, much slower finishes run off the top
        fastest, slowest = min(all_laps), max(all_laps)
        top_lap = min(slowest, 1.1 * fastest)
        pad = 0.05 * max(top_lap - fastest, 0.05)
        bottom.set_ylim(fastest - pad, top_lap + pad)

    titles = (f"Training episodes that finished (last {window} iterations or generations)", "Fastest lap so far")
    for ax, title in zip((top, bottom), titles):
        ax.set_facecolor(SURFACE)
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")
        ax.grid(True, color=GRID, linewidth=0.75, linestyle="-")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    top.set_ylim(-0.02, 1.02)
    top.yaxis.set_major_formatter(PercentFormatter(1.0))
    bottom.set_ylabel("lap time (s)", color=TEXT_SECONDARY)
    offset = ", seeded runs after their ES run's steps" if es_offset else ""
    bottom.set_xlabel(f"training steps (millions; ES: environment steps{offset})", color=TEXT_SECONDARY)
    if len(runs) <= 4:  # direct labels beside the legend, so identity never rests on colour alone
        fig.canvas.draw()
        _label_ends(top, ends_top)
        _label_ends(bottom, ends_bottom)
    fig.legend(loc="upper center", ncol=min(len(runs), 3), frameon=False, labelcolor=TEXT, fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.86 if len(runs) <= 4 else 1, 0.92))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("group", type=Path, help="directory holding the run directories, e.g. runs/phase4")
    parser.add_argument("--out", type=Path, help="image to write; default <group>/overlay.png")
    parser.add_argument("--es-offset", action="store_true", help="start seeded runs after their ES run's steps")
    parser.add_argument("--window", type=int, default=5, help="iterations or generations in the completion rate")
    args = parser.parse_args()

    if not args.group.is_dir():
        raise SystemExit(f"{args.group} is not a directory")
    paths = sorted(p for p in args.group.iterdir() if (p / "log.csv").exists())
    if not paths:
        raise SystemExit(f"no run directories (with a log.csv) in {args.group}")
    runs = [load_run(path) for path in paths]
    out = args.out or args.group / ("overlay_total.png" if args.es_offset else "overlay.png")
    plot(runs, out, args.window, args.es_offset)
    for run in runs:
        shift = f", shifted by {run.es_steps:,} ES steps" if args.es_offset and run.es_steps else ""
        print(f"{run.label}: {len(run.rows)} rows, {run.rows[-1].train_steps:,} steps{shift}")
    print(f"plot written to {out}")


if __name__ == "__main__":
    main()
