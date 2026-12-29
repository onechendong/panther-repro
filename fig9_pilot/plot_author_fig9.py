"""Draw the paper's Fig. 9 layout from the authors' raw per-step logs (images/author_data_fig9.png).

Input: puma-tensorflow commit 9ff475e, directory extractedsimulationdata/ (crsfreq_<steps>/<bits>bits_slice_<metric>_sample_full.log, one fraction per step).
Rows: % saturated cells in slice 0, in slice 7, Top-5 accuracy; columns: CRS every 64 / 1,024 / 4,096 / 50,048 examples.
Each line is the mean over --window steps (default 100); point sampling instead aliases with the CRS cycle (saturation jumps right after each CRS).
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BATCH = 64
CRS = (64, 1024, 4096, 50048)
BITS = (3, 4, 5, 6)
COLORS = {3: "#5b9bd5", 4: "#ed7d31", 5: "#70ad47", 6: "#ffc000"}
ROWS = (("parallel_write_saturation_slice0", "% Saturated Bits\nSlice 0", 25),
        ("parallel_write_saturation_slice7", "% Saturated Bits\nin Slice 7", 25),
        ("train_accuracy_top_5", "Accuracy", 100))


def read(adir, crs, bits, metric, window):
    """-> (steps, window means in %), or None when the log is missing."""
    path = os.path.join(adir, f"crsfreq_{max(1, crs // BATCH)}", f"{bits}bits_slice_{metric}_sample_full.log")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        v = [float(line) for line in f if line.strip()]
    n = len(v) // window
    return [(i + 1) * window for i in range(n)], [100 * sum(v[i * window:(i + 1) * window]) / window for i in range(n)]


def main(adir, out, window):
    fig, axes = plt.subplots(3, 4, figsize=(15.6, 6.2), squeeze=False)
    missing = []
    for r, (metric, label, ymax) in enumerate(ROWS):
        for c, crs in enumerate(CRS):
            ax = axes[r][c]
            for bits in BITS:
                got = read(adir, crs, bits, metric, window)
                if got is None:
                    missing.append(f"crs {crs} {bits} bits {metric}")
                    continue
                ax.plot(*got, color=COLORS[bits], lw=1.2, label=f"{bits} bits")
            ax.set_xlim(0, 80000)
            ax.set_ylim(0, ymax)
            if c == 0:
                ax.set_ylabel(label)
            if r == len(ROWS) - 1:
                ax.set_xlabel(f"Training Steps\n(CRS every {crs} examples)")
    axes[1][0].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=100, facecolor="white")
    print(f"wrote {out}" + (f"; missing {len(missing)} logs: " + ", ".join(missing) if missing else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("author_dir", help="extractedsimulationdata/ of puma-tensorflow 9ff475e")
    ap.add_argument("out", help="output PNG, e.g. images/author_data_fig9.png")
    ap.add_argument("--window", type=int, default=100, help="steps per plotted mean")
    a = ap.parse_args()
    main(a.author_dir, a.out, a.window)
