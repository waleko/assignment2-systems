from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

D_MODEL_RE = re.compile(r"init\.d_model=(\d+)")
SEQ_LEN_RE = re.compile(r"init\.seq_len=(\d+)")

D_COLORS = {16: "#4c78a8", 32: "#54a24b", 64: "#f58518", 128: "#e45756"}
S_COLORS = {256: "#4c78a8", 1024: "#54a24b", 4096: "#f58518", 8192: "#e45756", 16384: "#b279a2"}

LINESTYLES = {"unfused": "-", "fused": "--", "eager": "-", "compile": "--"}
LINESTYLE_ORDER = ["-", "--", ":", "-."]


def _linestyle(name: str, idx: int) -> str:
    return LINESTYLES.get(name.lower(), LINESTYLE_ORDER[idx % len(LINESTYLE_ORDER)])


def _mean_std(timings: dict, key: str) -> tuple[float, float]:
    t = timings.get(key) or {}
    if t.get("oom") or "mean" not in t:
        return np.nan, np.nan
    return float(t["mean"]), float(t.get("std", 0.0))


def _peak_mib(timings: dict, key: str) -> tuple[float, float]:
    t = timings.get(key) or {}
    if "peak_allocated" not in t:
        return np.nan, np.nan
    return float(t["peak_allocated"]) / 1024**2, 0.0


def load(sweep: Path) -> list[dict]:
    jobs = []
    for job_dir in sorted(
        (p for p in sweep.iterdir() if p.is_dir() and (p / ".hydra").is_dir()),
        key=lambda p: int(p.name) if p.name.isdigit() else p.name,
    ):
        text = (job_dir / ".hydra" / "overrides.yaml").read_text()
        d_m, s_m = D_MODEL_RE.search(text), SEQ_LEN_RE.search(text)
        payload = {}
        results = job_dir / "results.json"
        if results.exists():
            payload = json.loads(results.read_text())
        jobs.append(
            {
                "d_model": int(d_m.group(1)) if d_m else 0,
                "seq_len": int(s_m.group(1)) if s_m else 0,
                "timings": payload.get("timings", payload),
            }
        )
    return jobs


def _metric_at(by: dict, d: int, s: int, fn: str, metric) -> tuple[float, float]:
    job = by.get((d, s))
    if job is None:
        return np.nan, np.nan
    return metric(job["timings"], fn)


def _errorbar(ax, xs, ys, yerr, color, label, linestyle="-"):
    ax.errorbar(
        xs,
        ys,
        yerr=np.nan_to_num(yerr, nan=0.0),
        color=color,
        label=label,
        linestyle=linestyle,
        marker="o",
        markersize=5.0,
        markerfacecolor="white",
        markeredgewidth=1.3,
        linewidth=1.6,
        capsize=2.0,
        elinewidth=0.9,
        zorder=3,
    )


def _log_axis(ax, ticks, xlabel, ylabel, seq_len=False):
    from matplotlib.ticker import FixedLocator, NullLocator

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{x / 1024:.0f}k" if seq_len and x >= 1024 else str(x) for x in ticks])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", which="major", linewidth=0.5, color="0.85", zorder=0)
    ax.set_axisbelow(True)


def _color_legend(ax, title: str) -> None:
    ax.legend(title=title, frameon=False, loc="upper left")


def _fmt_seq(s: int) -> str:
    return f"{s // 1024}k" if s >= 1024 else str(s)


def _ratio_across_d(by0: dict, by1: dict, d_models: list[int], s: int, fn: str, metric) -> tuple[float, float, float]:
    ratios = []
    for d in d_models:
        a, _ = _metric_at(by0, d, s, fn, metric)
        b, _ = _metric_at(by1, d, s, fn, metric)
        if np.isfinite(a) and np.isfinite(b) and b > 0:
            ratios.append(a / b)
    if not ratios:
        return np.nan, 0.0, 0.0
    v = np.array(ratios, dtype=float)
    geo = float(np.exp(np.mean(np.log(v))))
    return geo, geo - float(v.min()), float(v.max()) - geo


def plot_ratio(runs: list[tuple[str, list[dict]]], out: Path) -> None:
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    (name0, jobs0), (name1, jobs1) = runs[:2]
    d_models = sorted({j["d_model"] for j in jobs0 + jobs1})
    seq_lens = sorted({j["seq_len"] for j in jobs0 + jobs1})
    by0 = {(j["d_model"], j["seq_len"]): j for j in jobs0}
    by1 = {(j["d_model"], j["seq_len"]): j for j in jobs1}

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

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), constrained_layout=True)
    panels = [
        (axes[0], _mean_std, f"Time ({name0} / {name1})"),
        (axes[1], _peak_mib, f"Memory ({name0} / {name1})"),
    ]
    colors = {"forward": "#4c78a8", "backward": "#e45756"}
    x = np.arange(len(seq_lens), dtype=float)
    width = 0.36

    for ax, metric, ylabel in panels:
        ax.set_title(ylabel.split(" (")[0])
        for i, fn in enumerate(("forward", "backward")):
            ys, lo, hi = [], [], []
            for s in seq_lens:
                g, e_lo, e_hi = _ratio_across_d(by0, by1, d_models, s, fn, metric)
                ys.append(g)
                lo.append(e_lo)
                hi.append(e_hi)
            ax.bar(
                x + (i - 0.5) * width,
                ys,
                width,
                yerr=np.vstack([lo, hi]),
                color=colors[fn],
                label=fn.capitalize(),
                linewidth=0,
                capsize=2.0,
                error_kw={"elinewidth": 0.9, "ecolor": "0.25"},
                zorder=3,
            )
        ax.axhline(1.0, color="0.55", linewidth=0.9, linestyle="--", zorder=2)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 2]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}×"))
        ax.set_xticks(x)
        ax.set_xticklabels([_fmt_seq(s) for s in seq_lens])
        ax.set_xlabel("Sequence length")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", which="major", linewidth=0.5, color="0.85", zorder=0)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper left")

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print(out)


def plot(runs: list[tuple[str, list[dict]]], out: Path, metric, ylabel: str) -> None:
    d_models = sorted({j["d_model"] for _, jobs in runs for j in jobs})
    seq_lens = sorted({j["seq_len"] for _, jobs in runs for j in jobs})
    run_names = [name for name, _ in runs]
    indexed = [(name, _linestyle(name, i), {(j["d_model"], j["seq_len"]): j for j in jobs}) for i, (name, jobs) in enumerate(runs)]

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

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.0), constrained_layout=True)
    axes[0, 0].set_title("Forward")
    axes[0, 1].set_title("Forward")
    axes[1, 0].set_title("Backward")
    axes[1, 1].set_title("Backward")

    for row, fn in enumerate(("forward", "backward")):
        ax_s, ax_d = axes[row]
        for run_i, (_, ls, by) in enumerate(indexed):
            for d in d_models:
                xs = np.array(seq_lens, dtype=float)
                ys, yerr = np.array([_metric_at(by, d, s, fn, metric) for s in seq_lens]).T
                label = f"d={d}" if run_i == 0 else None
                _errorbar(ax_s, xs, ys, yerr, D_COLORS.get(d, "#4c78a8"), label, ls)
        _log_axis(ax_s, seq_lens, "Sequence length", ylabel, seq_len=True)
        _color_legend(ax_s, "d_model")

        for run_i, (_, ls, by) in enumerate(indexed):
            for s in seq_lens:
                xs = np.array(d_models, dtype=float)
                ys, yerr = np.array([_metric_at(by, d, s, fn, metric) for d in d_models]).T
                label = (f"{s // 1024}k" if s >= 1024 else str(s)) if run_i == 0 else None
                _errorbar(ax_d, xs, ys, yerr, S_COLORS.get(s, "#4c78a8"), label, ls)
        _log_axis(ax_d, d_models, "d_model", ylabel)
        _color_legend(ax_d, "seq_len")

    for row in axes:
        lo = min(ax.get_ylim()[0] for ax in row)
        hi = max(ax.get_ylim()[1] for ax in row)
        for ax in row:
            ax.set_ylim(lo, hi)

    if len(run_names) >= 2:
        handles = [
            Line2D([0], [0], color="0.25", linestyle=_linestyle(name, i), linewidth=1.6, label=name)
            for i, name in enumerate(run_names)
        ]
        fig.legend(handles=handles, loc="outside lower center", ncol=len(run_names), frameon=False)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print(out)


def _parse_run(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    name, path = raw.split("=", 1)
    name = name.strip()
    if not name:
        raise argparse.ArgumentTypeError("empty run name")
    return name, Path(path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("sweep", nargs="?", type=Path)
    p.add_argument("--run", action="append", default=[], type=_parse_run, metavar="NAME=PATH", help="named sweep, repeatable")
    p.add_argument("-n", "--name", default=None, help="output stem, e.g. compile → compile_time.png")
    p.add_argument("-o", "--out-dir", type=Path, default=None)
    args = p.parse_args()

    named: list[tuple[str, Path]] = list(args.run)
    if args.sweep is not None:
        named.insert(0, (args.name or "attention", args.sweep))
    if not named:
        p.error("pass a sweep path and/or --run NAME=PATH")

    runs = [(name, load(path.resolve())) for name, path in named]
    stem = args.name or "_".join(name for name, _ in runs)
    if args.out_dir is not None:
        out_dir = args.out_dir.resolve()
    elif len(named) == 1:
        out_dir = named[0][1].resolve()
    else:
        out_dir = named[0][1].resolve().parent

    if len(runs) >= 2:
        plot_ratio(runs, out_dir / f"{stem}.png")
        return

    plot(runs, out_dir / f"{stem}_time.png", _mean_std, "Time (s)")
    plot(runs, out_dir / f"{stem}_memory.png", _peak_mib, "Peak allocated (MiB)")


if __name__ == "__main__":
    main()
