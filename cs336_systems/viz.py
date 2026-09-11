from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PANELS = [
    ("forward", "Forward"),
    ("backward", "Backward"),
    ("opt_step", "Optimizer"),
]
PARAMS_RE = re.compile(r"number of non-embedding parameters:\s*([\d.]+)M")
FUSE_RE = re.compile(r"init\.do_fuse=(\S+)")
_TRUE = {"true", "1", "yes"}


def _model_name(job_dir: Path) -> str:
    text = (job_dir / ".hydra" / "overrides.yaml").read_text()
    m = re.search(r"model=(\S+)", text)
    return m.group(1) if m else job_dir.name


def _n_params(job_dir: Path, payload: dict) -> float:
    if "n_params" in payload:
        return float(payload["n_params"])
    log = job_dir / "bench.log"
    if log.exists():
        m = PARAMS_RE.search(log.read_text())
        if m:
            return float(m.group(1)) * 1e6
    raise FileNotFoundError(f"no param count in {job_dir}")


def load_sweep(sweep: Path) -> list[dict]:
    jobs = []
    for job_dir in sorted(p for p in sweep.iterdir() if p.is_dir() and (p / ".hydra").is_dir()):
        payload = {}
        results = job_dir / "results.json"
        if results.exists():
            payload = json.loads(results.read_text())
        timings = payload.get("timings", payload)
        jobs.append(
            {
                "model": _model_name(job_dir),
                "n_params": _n_params(job_dir, payload),
                "timings": timings,
            }
        )
    jobs.sort(key=lambda j: j["n_params"])
    return jobs


def _fmt_params(x: float) -> str:
    if x >= 1e9:
        return f"{x / 1e9:.1f}B"
    return f"{x / 1e6:.0f}M"


def plot(jobs: list[dict], out: Path) -> None:
    from matplotlib.ticker import FixedLocator, NullLocator

    xs = np.array([j["n_params"] for j in jobs], dtype=float)
    names = [j["model"] for j in jobs]
    colors = {"forward": "#4c78a8", "backward": "#e45756", "opt_step": "#54a24b"}

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    fig, ax = plt.subplots(figsize=(6.8, 4.2), constrained_layout=True)

    for key, title in PANELS:
        ys = np.array([j["timings"].get(key, {}).get("mean", np.nan) for j in jobs], dtype=float)
        yerr = np.array([j["timings"].get(key, {}).get("std", 0.0) for j in jobs], dtype=float)
        ok = np.isfinite(ys)
        ax.errorbar(
            xs[ok],
            ys[ok],
            yerr=yerr[ok],
            color=colors[key],
            label=title,
            marker="o",
            markersize=5.5,
            markerfacecolor="white",
            markeredgewidth=1.4,
            linewidth=1.7,
            capsize=2.5,
            elinewidth=1.0,
            zorder=3,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator(xs))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{name}\n{_fmt_params(x)}" for name, x in zip(names, xs)])
    ax.set_xlim(xs[0] / 1.5, xs[-1] * 1.5)
    ax.set_xlabel("Parameters")
    ax.set_ylabel("Time (s)")
    ax.grid(axis="y", which="major", linewidth=0.5, color="0.85", zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print(out)


def _fused(job_dir: Path) -> bool | None:
    m = FUSE_RE.search((job_dir / ".hydra" / "overrides.yaml").read_text())
    if m is None:
        return None
    return m.group(1).strip().lower() in _TRUE


def _is_fuse_sweep(sweep: Path) -> bool:
    flags = {_fused(p) for p in sweep.iterdir() if p.is_dir() and (p / ".hydra").is_dir()}
    return True in flags and False in flags


def load_fuse_sweep(sweep: Path) -> dict[str, dict]:
    runs = {}
    for job_dir in sweep.iterdir():
        if not (job_dir.is_dir() and (job_dir / ".hydra").is_dir()):
            continue
        fused = _fused(job_dir)
        if fused is None:
            continue
        payload = {}
        results = job_dir / "results.json"
        if results.exists():
            payload = json.loads(results.read_text())
        runs["fused" if fused else "unfused"] = payload.get("timings", payload)
    return runs


def plot_fuse(
    runs: dict[str, dict],
    out: Path,
    series: list[tuple[str, str, str]] | None = None,
) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    keys = [k for k, _ in PANELS]
    labels = [t for _, t in PANELS]
    x = np.arange(len(keys), dtype=float)
    series = series or [("unfused", "#4c78a8", ""), ("fused", "#f58518", "")]
    n = len(series)
    width = 0.8 / n
    offsets = (np.arange(n) - (n - 1) / 2) * width

    fig, axes = plt.subplots(1, 2, figsize=(8.2 if n > 2 else 7.4, 3.6), constrained_layout=True)

    ax = axes[0]
    ax.set_title("Time")
    for i, (name, color, hatch0) in enumerate(series):
        timings = runs.get(name, {})
        ys, yerr, hatches = [], [], []
        for key in keys:
            t = timings.get(key) or {}
            if t.get("oom") or "mean" not in t:
                ys.append(0.0)
                yerr.append(0.0)
                hatches.append("xx")
            else:
                ys.append(float(t["mean"]))
                yerr.append(float(t.get("std", 0.0)))
                hatches.append(hatch0)
        bars = ax.bar(
            x + offsets[i],
            ys,
            width,
            yerr=yerr,
            color=color,
            label=name,
            linewidth=0.4,
            edgecolor="white",
            capsize=2.0,
            error_kw={"elinewidth": 0.9, "ecolor": "0.25"},
            zorder=3,
        )
        for bar, hatch in zip(bars, hatches):
            bar.set_hatch(hatch)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Time (s)")
    ax.grid(axis="y", which="major", linewidth=0.5, color="0.85", zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")

    ax = axes[1]
    ax.set_title("Memory")
    for i, (name, color, hatch0) in enumerate(series):
        timings = runs.get(name, {})
        ys, hatches = [], []
        for key in keys:
            t = timings.get(key) or {}
            if "peak_allocated" not in t:
                ys.append(0.0)
                hatches.append("xx")
            else:
                ys.append(float(t["peak_allocated"]) / 1024**3)
                hatches.append("xx" if t.get("oom") else hatch0)
        bars = ax.bar(
            x + offsets[i],
            ys,
            width,
            color=color,
            label=name,
            linewidth=0.4,
            edgecolor="white",
            zorder=3,
        )
        for bar, hatch in zip(bars, hatches):
            bar.set_hatch(hatch)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Peak allocated (GiB)")
    ax.grid(axis="y", which="major", linewidth=0.5, color="0.85", zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print(out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("sweep", nargs="?", default="multirun/2026-09-07/22-08-27", type=Path)
    p.add_argument("-o", "--out", type=Path, default=None)
    args = p.parse_args()
    sweep = args.sweep.resolve()
    out = args.out or (sweep / "bench.png")
    if _is_fuse_sweep(sweep):
        plot_fuse(load_fuse_sweep(sweep), out)
    else:
        plot(load_sweep(sweep), out)


if __name__ == "__main__":
    main()
