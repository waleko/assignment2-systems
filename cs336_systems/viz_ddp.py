from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

WS_RE = re.compile(r"world_size:\s*(\d+)")
MEM_RE = re.compile(r"mem:\s*([0-9.eE+-]+)")
COLORS = {2: "#4c78a8", 4: "#f58518", 6: "#e45756"}


def load(sweep: Path) -> list[dict]:
    jobs = []
    for job_dir in sorted(
        (p for p in sweep.iterdir() if p.is_dir() and (p / ".hydra").is_dir()),
        key=lambda p: int(p.name) if p.name.isdigit() else p.name,
    ):
        cfg = (job_dir / ".hydra" / "config.yaml").read_text()
        ws, mem = WS_RE.search(cfg), MEM_RE.search(cfg)
        payload = {}
        results = job_dir / "results.json"
        if results.exists():
            payload = json.loads(results.read_text())
        jobs.append(
            {
                "world_size": int(payload.get("world_size", ws.group(1) if ws else 0)),
                "mem": float(payload.get("mem", mem.group(1) if mem else 0)),
                "time": payload.get("time"),
            }
        )
    return jobs


def plot(jobs: list[dict], out: Path) -> None:
    world_sizes = sorted({j["world_size"] for j in jobs})
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    fig, axes = plt.subplots(1, len(world_sizes), figsize=(3.4 * len(world_sizes), 3.6), constrained_layout=True, sharex=True, sharey=True)
    if len(world_sizes) == 1:
        axes = [axes]
    xmax = max(j["mem"] / 1e6 for j in jobs) * 1.05

    for ax, n in zip(axes, world_sizes):
        pts = [j for j in jobs if j["world_size"] == n and j["time"] is not None]
        xs = np.array([j["mem"] / 1e6 for j in pts], dtype=float)
        ys = np.array([j["time"] * 1e3 for j in pts], dtype=float)
        color = COLORS.get(n, "#4c78a8")
        ax.set_title(f"{n} GPUs")
        ax.set_xlabel("Payload (MB)")
        ax.set_ylabel("Time (ms)")
        ax.set_xlim(0, xmax)
        ax.grid(axis="y", which="major", linewidth=0.5, color="0.85", zorder=0)
        ax.set_axisbelow(True)
        if xs.size == 0:
            continue
        ax.scatter(xs, ys, color=color, facecolors="white", edgecolors=color, s=36, linewidths=1.4, zorder=3)
        if xs.size >= 2:
            slope, intercept = np.polyfit(xs, ys, 1)
            xline = np.linspace(0, xmax, 50)
            ax.plot(xline, slope * xline + intercept, color=color, linewidth=1.4, zorder=2)
            bw = (1.0 / slope) if slope > 0 else float("nan")
            ax.legend(
                [plt.Line2D([0], [0], color=color, linewidth=1.4)],
                [f"t = {intercept:.2f} + {slope:.3g}·x\n{bw:.1f} GB/s"],
                frameon=False,
                loc="upper left",
            )

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print(out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("sweep", nargs="?", default="multirun/2026-10-02/22-02-38", type=Path)
    p.add_argument("-o", "--out", type=Path, default=None)
    args = p.parse_args()
    sweep = args.sweep.resolve()
    out = args.out or (sweep / "allreduce.png")
    plot(load(sweep), out)


if __name__ == "__main__":
    main()
