"""Fig. 14(a): storage-density ratio of Variant #2 over Variant #3 vs batch size: the paper curve, the shapes that fit it, and what the public PUMA area constants give.

usage: python fig14a.py [OUT.png] [--image images/fig14.png]
Model (inferred, the paper gives no area numbers): both variants hold the same weights; area per 128x128 weight block = copies x X + B x q (shared memory for the batch).
  Variant #2: 2 crossbar copies + activations and layer gradients of every example of the batch (q per example).
  Variant #3: 3 copies, OPA done eagerly -> no per-example buffer. ratio(B) = density #2 / density #3 = 3 X / (2 X + q B): 1.5 at small B, 1 at B = X / q.
PUMA constants (puma-simulator include/constants.py, 32 nm): crossbar 128x128 2.5e-5 mm2, ADC 0.0012 mm2, DAC 1.67e-7 mm2 x 128, S&H 4.9e-8 mm2 x 128 per crossbar,
  eDRAM 0.086 mm2 per 64 KB. Upper bound on X: one ADC per crossbar, 8 slices (16-bit weights, 2 bits per cell). Lower bound on q: one input + one gradient vector of
  128 x 16 bit per block per example (an FC layer; conv layers buffer more per block).
"""
import argparse, math, sys, os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIZE = (780, 285)
B = np.array([64, 128, 256, 512, 1024, 2048, 4096, 8192.0])
GRID = [(32.8, 2.0), (68.0, 1.5), (103.3, 1.0), (138.4, 0.5), (173.5, 0.0)]  # left panel gridline rows (px) -> value
X_FIRST, X_LAST = 91, 356  # blue line ends = B-64 and B-8192 category centres
XBAR, ADC, DAC, SNH, EDRAM_MM2_PER_B = 2.5e-5, 0.0012, 1.67e-7, 0.00004 / 8 / 128, 0.086 / (64 * 1024)
SLICES, BYTES = 8, 2


def digitize(path):
    im = Image.open(path).convert("RGB")
    assert im.size == SIZE, f"calibrated for {SIZE}, got {im.size}"
    blue = lambda p: p[2] > 180 and p[0] < 140 and p[1] < 190
    k, b0 = np.polyfit([v for _, v in GRID], [y for y, _ in GRID], 1)
    resid = max(abs(np.polyval([k, b0], v) - y) for y, v in GRID)
    assert resid < 0.6, f"gridlines off a linear scale by {resid:.2f} px"
    out = []
    for i in range(len(B)):
        x = round(X_FIRST + (X_LAST - X_FIRST) * i / (len(B) - 1))
        cols = [x, x + 1, x + 2] if i == 0 else [x - 2, x - 1, x] if i == len(B) - 1 else [x - 1, x, x + 1]  # stay on the line at its ends
        ys = [y for c in cols for y in range(im.size[1]) if blue(im.getpixel((c, y)))]
        out.append((np.mean(ys) - b0) / k)
    return np.array(out), abs(1 / k)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?", default="images/fig14a_repro.png")
    ap.add_argument("--image", default="images/fig14.png")
    a = ap.parse_args()
    paper, px = digitize(a.image)
    print("paper (digitized): " + "  ".join(f"B-{int(b)} {r:.3f}" for b, r in zip(B, paper)) + f"   (1 px = {px:.3f})")
    L = np.log2(B)
    s, c = np.polyfit(L, paper, 1)
    lin = c + s * L
    print(f"log-linear: ratio = {c:.3f} {s:+.3f} log2 B, max err {abs(lin - paper).max():.3f}")
    qs = np.geomspace(1e-6, 1.0, 200001)  # q / X per example; minimax fit of the buffer model
    errs = np.array([abs(3 / (2 + q * B) - paper).max() for q in qs[::100]])
    q = qs[::100][errs.argmin()]
    buf = 3 / (2 + q * B)
    print(f"buffer model 3/(2 + qB): q = {q:.3g} copies per example -> crossover B = {1 / q:.0f}, max err {abs(buf - paper).max():.3f}")
    X = SLICES * (XBAR + ADC + 128 * (DAC + SNH))
    q_puma = 2 * 128 * BYTES * EDRAM_MM2_PER_B / X
    puma = 3 / (2 + q_puma * B)
    print(f"PUMA constants: crossbar copy per block <= {X * 1e3:.2f}e-3 mm2, buffer per example per block >= {2 * 128 * BYTES * EDRAM_MM2_PER_B * 1e3:.3f}e-3 mm2 "
          f"-> crossover B <= {1 / q_puma:.0f} (paper ~{2 ** ((1 - c) / s):.0f})")

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(B, paper, "o-", color="#2a78d6", lw=2, ms=6, label="paper Fig. 14(a) (digitized)")
    ax.plot(B, buf, "--", color="#e24d8b", lw=2, label=f"buffer model 3 / (2 + qB), best q (max err {abs(buf - paper).max():.2f})")
    ax.plot(B, puma, ":", color="#555555", lw=2, label=f"buffer model, PUMA area constants (crossover B = {1 / q_puma:.0f})")
    ax.axhline(1, color="#999999", lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(B, [f"B-{int(b)}" for b in B], rotation=45)
    ax.set_ylim(0, 2)
    ax.set_ylabel("Storage density ratio (#2 / #3)")
    ax.set_title("Fig. 14(a) reproduction attempt (model and constants inferred)", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(a.out, dpi=200)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
