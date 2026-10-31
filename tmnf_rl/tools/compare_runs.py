"""Compares training runs, ES and PPO: sample efficiency, wall time and lap times.

    python -m tmnf_rl.tools.compare_runs runs/es_toy90-20261030-185734 runs/ppo_toy90-20261031-101500
    python -m tmnf_rl.tools.compare_runs runs/es_toy90-... runs/ppo_toy90-... --plot comparison.png

For every run it reads log.csv and reports, in environment steps (every step
the game simulated, the deployed policy's evaluations included) and in
wall-clock time:

- first finish: the first episode of any kind that reached the finish
  (ES: a candidate or the center; PPO: a training or a greedy episode);
- first deployed finish: the first evaluation in which the deployed policy
  finished (ES: the center's episode; PPO: every greedy episode, one per
  game instance);
- the best lap of any episode, and the deployed policy's best and last lap
  (PPO: the fastest greedy episode of an evaluation).

Steps and times are those at the end of the generation or iteration where it
happened. --plot also draws the deployed policy's return and its best lap so
far against environment steps and wall time (needs matplotlib).
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import yaml

# Categorical slots in fixed order (validated for colour-vision deficiencies), then the chart's inks.
SERIES_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
SURFACE, TEXT, TEXT_SECONDARY, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


@dataclass(frozen=True)
class Row:
    env_steps: int
    wall_s: float
    any_finished: bool  # some episode of this generation/iteration finished
    evaluated: bool  # the deployed policy was evaluated
    deployed_return: float = math.nan
    deployed_finished: bool = False
    deployed_lap_ms: int | None = None


@dataclass
class Run:
    path: Path
    algorithm: str
    rows: list[Row]
    best_lap_ms: int | None

    @property
    def label(self) -> str:
        return f"{self.path.name} ({self.algorithm})"


def _int(value: str) -> int | None:
    return int(float(value)) if value not in ("", None) else None


def load_run(path: Path) -> Run:
    log_path = path / "log.csv"
    if not log_path.exists():
        raise SystemExit(f"no log.csv in {path}")
    with log_path.open(newline="") as f:
        records = list(csv.DictReader(f))
    if not records:
        raise SystemExit(f"{log_path} has no rows yet")

    if (path / "es_config.yaml").exists():
        algorithm = yaml.safe_load((path / "es_config.yaml").read_text()).get("algorithm", "es")
        rows = [_es_row(r) for r in records]
    elif (path / "ppo_config.yaml").exists():
        algorithm = "ppo"
        rows = [_ppo_row(r) for r in records]
    else:
        raise SystemExit(f"{path} is neither an ES nor a PPO run (no es_config.yaml or ppo_config.yaml)")
    return Run(path, algorithm, rows, _int(records[-1].get("best_lap_ms", "")))


def _es_row(r: dict) -> Row:
    evaluated = r.get("center_return", "") != ""
    center_finished = r.get("center_finished") == "1"
    return Row(
        env_steps=int(r["env_steps"]),
        wall_s=float(r["wall_s"]),
        any_finished=int(r["finished"]) > 0 or center_finished,
        evaluated=evaluated,
        deployed_return=float(r["center_return"]) if evaluated else math.nan,
        deployed_finished=center_finished,
        deployed_lap_ms=_int(r.get("center_lap_ms", "")),
    )


def _ppo_row(r: dict) -> Row:
    runs = int(r["eval_runs"])
    finished = _int(r["eval_finished"]) or 0
    return Row(
        env_steps=int(r["env_steps"]),
        wall_s=float(r["wall_s"]),
        any_finished=int(r["finished"]) > 0 or finished > 0,
        evaluated=runs > 0,
        deployed_return=float(r["eval_return"]) if runs else math.nan,
        deployed_finished=runs > 0 and finished == runs,
        deployed_lap_ms=_int(r["eval_lap_ms"]),
    )


# ---------------------------------------------------------------------- summary


def _when(row: Row | None) -> str:
    if row is None:
        return "never"
    return f"{row.env_steps:,} steps, {_duration(row.wall_s)}"


def _lap(ms: int | None) -> str:
    return f"{ms / 1000:.2f} s" if ms is not None else "-"


def _duration(seconds: float) -> str:
    minutes = int(seconds // 60)
    return f"{minutes // 60}h{minutes % 60:02d}m" if minutes >= 60 else f"{minutes}m{int(seconds % 60):02d}s"


def summarize(run: Run) -> dict[str, str]:
    rows = run.rows
    last = rows[-1]
    first_any = next((r for r in rows if r.any_finished), None)
    first_deployed = next((r for r in rows if r.deployed_finished), None)
    deployed_laps = [r.deployed_lap_ms for r in rows if r.deployed_finished and r.deployed_lap_ms is not None]
    last_eval = next((r for r in reversed(rows) if r.evaluated), None)
    return {
        "run": run.path.name,
        "algorithm": run.algorithm,
        "env steps": f"{last.env_steps:,}",
        "wall time": _duration(last.wall_s),
        "steps/s": f"{last.env_steps / last.wall_s:.0f}" if last.wall_s else "-",
        "first finish": _when(first_any),
        "first deployed finish": _when(first_deployed),
        "  its lap": _lap(first_deployed.deployed_lap_ms if first_deployed else None),
        "best lap, any episode": _lap(run.best_lap_ms),
        "best lap, deployed": _lap(min(deployed_laps) if deployed_laps else None),
        "last lap, deployed": _lap(last_eval.deployed_lap_ms if last_eval and last_eval.deployed_finished else None),
    }


def format_table(summaries: list[dict[str, str]]) -> str:
    keys = list(summaries[0])
    key_width = max(map(len, keys))
    widths = [max(len(s[k]) for k in keys) for s in summaries]
    lines = []
    for k in keys:
        cells = [s[k].ljust(w) for s, w in zip(summaries, widths)]
        lines.append(f"{k.ljust(key_width)}   " + "   ".join(cells).rstrip())
    return "\n".join(lines)


# ---------------------------------------------------------------------- plot


def plot(runs: list[Run], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(runs) > len(SERIES_COLORS):
        raise SystemExit(f"--plot takes at most {len(SERIES_COLORS)} runs")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex="col", sharey="row", facecolor=SURFACE)
    for run, color in zip(runs, SERIES_COLORS):
        evaluated = [r for r in run.rows if r.evaluated]
        steps = [r.env_steps / 1e6 for r in evaluated]
        hours = [r.wall_s / 3600 for r in evaluated]
        returns = [r.deployed_return for r in evaluated]
        best, best_laps = math.inf, []  # fastest deployed lap so far; NaN until the first finish
        for r in evaluated:
            if r.deployed_finished and r.deployed_lap_ms is not None:
                best = min(best, r.deployed_lap_ms / 1000)
            best_laps.append(best if best < math.inf else math.nan)
        style = dict(color=color, linewidth=1.5, solid_joinstyle="round", solid_capstyle="round")
        axes[0, 0].plot(steps, returns, label=run.label, **style)
        axes[0, 1].plot(hours, returns, **style)
        axes[1, 0].plot(steps, best_laps, drawstyle="steps-post", **style)
        axes[1, 1].plot(hours, best_laps, drawstyle="steps-post", **style)

    titles = ("Deployed policy return", "Fastest deployed lap so far")
    for i in range(2):
        for j in range(2):
            ax = axes[i, j]
            ax.set_facecolor(SURFACE)
            ax.set_title(titles[i], color=TEXT, fontsize=11, loc="left")
            ax.grid(True, color=GRID, linewidth=0.75, linestyle="-")
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(GRID)
            ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
        axes[i, 0].set_ylabel("return" if i == 0 else "lap time (s)", color=TEXT_SECONDARY)
    axes[1, 0].set_xlabel("environment steps (millions)", color=TEXT_SECONDARY)
    axes[1, 1].set_xlabel("wall time (hours)", color=TEXT_SECONDARY)
    fig.legend(loc="upper center", ncol=min(len(runs), 3), frameon=False, labelcolor=TEXT, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+", help="run directories (ES or PPO)")
    parser.add_argument("--plot", type=Path, help="write curves to this image (.png)")
    args = parser.parse_args()

    runs = [load_run(path) for path in args.runs]
    print(format_table([summarize(run) for run in runs]))
    if args.plot:
        plot(runs, args.plot)
        print(f"\ncurves written to {args.plot}")


if __name__ == "__main__":
    main()
