#!/usr/bin/env python3
"""Turn results/benchmark.csv into the report figures and a summary table.

    python3 scripts/plot.py                              # uses results/benchmark.csv
    python3 scripts/plot.py results/benchmark.csv --batch 10 --size 1024

Writes into results/plots/ :
    1_speedup_vs_size.png     speedup of GPU over CPU for each image size  (one batch size)
    2_speedup_vs_batch.png    speedup of GPU over CPU for each batch size  (one image size)
    3_time_breakdown.png      where GPU time goes: copy in / kernel / copy out
    4_sobel_shared_vs_plain.png   the shared-memory optimisation: kernel time, plain vs shared
    summary.md                tables with the numbers behind the figures (paste into the report)

Needs:  pip install pandas matplotlib
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")                     # draw to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

FILTERS = ["gray", "blur", "sobel", "sobel_shared"]
LABEL = {"gray": "grayscale", "blur": "blur 3x3", "sobel": "sobel", "sobel_shared": "sobel (shared mem)"}
# Colour-blind-checked palette (fixed order) + a different marker per filter, so colour is never the only cue.
COLOR = {"gray": "#257de0", "blur": "#f47230", "sobel": "#00b894", "sobel_shared": "#6a4ce2"}
MARKER = {"gray": "o", "blur": "s", "sobel": "^", "sobel_shared": "D"}
PART_COLOR = {"h2d_ms": "#257de0", "kernel_ms": "#f47230", "d2h_ms": "#00b894"}
PART_LABEL = {"h2d_ms": "copy to GPU", "kernel_ms": "kernel", "d2h_ms": "copy back"}
INK, GRID = "#333333", "#dddddd"


def pick(values, wanted, default):
    """Use `wanted` if given, else `default`; snap to the closest value that exists in the data."""
    target = wanted if wanted else default
    return min(values, key=lambda v: abs(v - target))


def log2_x(ax, values, label_fn=str):
    ax.set_xscale("log", base=2)
    ax.set_xticks(values)
    ax.set_xticklabels([label_fn(v) for v in values])
    ax.minorticks_off()


def style(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.set_title(title, fontsize=10, color=INK)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def save(fig, outdir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, name), dpi=150)
    plt.close(fig)


def speedup_panels(df, xcol, fixed_col, fixed_val, xlabel, title, outdir, name, gpu):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    xs = sorted(df[xcol].unique())
    for ax, ycol, sub in [(axes[0], "speedup_kernel", "Kernel only"),
                          (axes[1], "speedup_total", "Full run (copies + kernel)")]:
        for f in FILTERS:
            d = df[(df["filter"] == f) & (df[fixed_col] == fixed_val)].sort_values(xcol)
            if len(d):
                ax.plot(d[xcol], d[ycol], marker=MARKER[f], color=COLOR[f], linewidth=2, markersize=6, label=LABEL[f])
        ax.axhline(1, color="#888888", linestyle="--", linewidth=1)   # break-even: GPU = CPU
        log2_x(ax, xs, (lambda s: f"{s}x{s}") if xcol == "size" else str)
        style(ax, xlabel, "Speedup over CPU (x)", sub)
        ax.legend(fontsize=8)
    fig.suptitle(f"{title}\n{gpu}", fontsize=11, color=INK)
    save(fig, outdir, name)


def fig_breakdown(df, batch, outdir, gpu):
    fig, axes = plt.subplots(1, len(FILTERS), figsize=(14, 4.2), sharey=True)
    for ax, f in zip(axes, FILTERS):
        d = df[(df["filter"] == f) & (df["batch"] == batch)].sort_values("size")
        parts = d[list(PART_COLOR)]
        share = parts.div(parts.sum(axis=1), axis=0) * 100
        labels = [str(s) for s in d["size"]]
        bottom = [0.0] * len(d)
        for col in PART_COLOR:
            ax.bar(labels, share[col], bottom=bottom, color=PART_COLOR[col], label=PART_LABEL[col],
                   edgecolor="white", linewidth=1.5)   # thin white gap between segments
            bottom = [b + v for b, v in zip(bottom, share[col])]
        ax.set_title(LABEL[f], fontsize=10, color=INK)
        ax.set_xlabel("Image side (pixels)", color=INK)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Share of GPU time (%)", color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"Where the GPU time goes (batch = {batch})\n{gpu}", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(os.path.join(outdir, "3_time_breakdown.png"), dpi=150)
    plt.close(fig)


def fig_shared(df, batch, outdir, gpu):
    plain = df[(df["filter"] == "sobel") & (df["batch"] == batch)].sort_values("size")
    shared = df[(df["filter"] == "sobel_shared") & (df["batch"] == batch)].sort_values("size")
    if plain.empty or shared.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4.4))
    n = len(plain)
    pos = list(range(n))
    width = 0.38
    ax.bar([p - width / 2 for p in pos], plain["kernel_ms"] / batch, width, color=COLOR["sobel"],
           label="sobel (global memory)", edgecolor="white", linewidth=1.5)
    ax.bar([p + width / 2 for p in pos], shared["kernel_ms"].values / batch, width, color=COLOR["sobel_shared"],
           label="sobel (shared memory)", edgecolor="white", linewidth=1.5)
    for p, a, b in zip(pos, plain["kernel_ms"].values, shared["kernel_ms"].values):
        ax.text(p, max(a, b) / batch, f"{a / b:.2f}x", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(pos)
    ax.set_xticklabels([f"{s}x{s}" for s in plain["size"]])
    style(ax, "Image size", "Kernel time per image (ms)", f"Shared-memory optimisation (label = plain / shared)\n{gpu}")
    ax.legend(fontsize=8)
    save(fig, outdir, "4_sobel_shared_vs_plain.png")


def write_summary(df, batch, size, outdir, gpu):
    lines = [f"# Benchmark summary\n", f"GPU: **{gpu}**\n"]

    lines += [f"## All filters, batch = {batch}\n",
              "Times are per image. Speedup = CPU time / GPU time.\n",
              "| filter | size | CPU ms | GPU ms (full) | kernel ms | speedup (kernel) | speedup (full) |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for f in FILTERS:
        for _, r in df[(df["filter"] == f) & (df["batch"] == batch)].sort_values("size").iterrows():
            lines.append(f"| {LABEL[f]} | {int(r['size'])}x{int(r['size'])} | {r['cpu_ms'] / batch:.3f} | "
                         f"{r['gpu_total_ms'] / batch:.3f} | {r['kernel_ms'] / batch:.3f} | "
                         f"{r['speedup_kernel']:.1f}x | {r['speedup_total']:.1f}x |")

    big = df[(df["batch"] == batch) & (df["size"] == df["size"].max())]
    lines += ["", f"## Largest image ({int(df['size'].max())}x{int(df['size'].max())}, batch = {batch})\n",
              "| filter | % of GPU time in copies | % in kernel |", "|---|---:|---:|"]
    for f in FILTERS:
        r = big[big["filter"] == f]
        if len(r):
            r = r.iloc[0]
            copies = (r["h2d_ms"] + r["d2h_ms"]) / r["gpu_total_ms"] * 100
            lines.append(f"| {LABEL[f]} | {copies:.0f}% | {100 - copies:.0f}% |")

    slow = df[df["speedup_total"] < 1]
    lines += ["", "## Quick facts\n",
              f"- Best kernel-only speedup: **{df['speedup_kernel'].max():.0f}x** "
              f"({df.loc[df['speedup_kernel'].idxmax(), 'filter']}, "
              f"{int(df.loc[df['speedup_kernel'].idxmax(), 'size'])}x{int(df.loc[df['speedup_kernel'].idxmax(), 'size'])}).",
              f"- Best full-run speedup (including copies): **{df['speedup_total'].max():.0f}x** "
              f"({df.loc[df['speedup_total'].idxmax(), 'filter']}, "
              f"{int(df.loc[df['speedup_total'].idxmax(), 'size'])}x{int(df.loc[df['speedup_total'].idxmax(), 'size'])}).",
              f"- Configurations where the GPU is SLOWER than the CPU once copies are counted: **{len(slow)}** of {len(df)}.",
              f"- GPU/CPU outputs identical in every run: **{'yes' if (df['max_diff'] == 0).all() else 'NO - check max_diff'}**."]

    p = df[(df["filter"] == "sobel") & (df["batch"] == batch)].set_index("size")["kernel_ms"]
    s = df[(df["filter"] == "sobel_shared") & (df["batch"] == batch)].set_index("size")["kernel_ms"]
    if len(p) and len(s):
        ratio = (p / s).dropna()
        lines.append(f"- Shared-memory Sobel vs plain Sobel (kernel time ratio plain/shared): "
                     f"{ratio.min():.2f}x to {ratio.max():.2f}x (above 1 = shared is faster).")

    with open(os.path.join(outdir, "summary.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?", default="results/benchmark.csv")
    ap.add_argument("--outdir", default="results/plots")
    ap.add_argument("--batch", type=int, help="batch size used for the 'vs image size' figures (default 10)")
    ap.add_argument("--size", type=int, help="image size used for the 'vs batch size' figure (default 1024)")
    args = ap.parse_args()

    if not os.path.exists(args.csv):
        sys.exit(f"{args.csv} not found. Run  ./imgproc bench  first.")
    df = pd.read_csv(args.csv)
    if df.empty:
        sys.exit(f"{args.csv} has no rows.")
    os.makedirs(args.outdir, exist_ok=True)

    gpu = str(df["gpu"].iloc[0])
    batch = pick(sorted(df["batch"].unique()), args.batch, 10)
    size = pick(sorted(df["size"].unique()), args.size, 1024)

    speedup_panels(df, "size", "batch", batch, "Image size", f"GPU speedup vs image size (batch = {batch})",
                   args.outdir, "1_speedup_vs_size.png", gpu)
    speedup_panels(df, "batch", "size", size, "Batch size (images)",
                   f"GPU speedup vs batch size (image {size}x{size})", args.outdir, "2_speedup_vs_batch.png", gpu)
    fig_breakdown(df, batch, args.outdir, gpu)
    fig_shared(df, batch, args.outdir, gpu)
    write_summary(df, batch, size, args.outdir, gpu)

    print(open(os.path.join(args.outdir, "summary.md")).read())
    print(f"Figures and summary.md written to {args.outdir}/")
    if not (df["max_diff"] == 0).all():
        print("WARNING: some GPU outputs differ from the CPU (max_diff > 0). Fix that before trusting the speedups.")


if __name__ == "__main__":
    main()
