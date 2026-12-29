"""Draw images/pipeline.png: the reproduction procedure as two flow lanes (accuracy: Fig. 9 on top, then energy: Fig. 11/12, the talk order), for the deck's procedure slide.

usage: .venv/bin/python presentation/pipeline_diagram.py
Drawn in a 1664 x 600 canvas-px space at 100 dpi -> 1 unit = 1 slide px when placed at full content width; 23 pt text = 32 slide px (deck floor). Saved at 2x for sharpness. Sharp-cornered nodes on purpose (deck style: no rounded boxes).
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

INK, BODY, ACCENT, ACCENT2, PANEL, LINE = "#14213D", "#46536A", "#1F5FAD", "#0E7C86", "#E3ECF8", "#C9D2DE"
W_PX, H_PX, FS = 1664, 600, 23
plt.rcParams["font.family"] = "Arial"

fig = plt.figure(figsize=(W_PX / 100, H_PX / 100), dpi=100)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W_PX); ax.set_ylim(0, H_PX); ax.axis("off")

BW, GAP = 366, 61
COL = [3 + i * (BW + GAP) for i in range(4)]


def node(x, y, w, h, title, sub, fill=PANEL, edge=INK):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, lw=2))
    ax.text(x + w / 2, y + h - 22, title, fontsize=FS, color=INK, fontweight="bold", ha="center", va="top")
    ax.text(x + w / 2, y + h - 66, sub, fontsize=FS, color=BODY, ha="center", va="top", linespacing=1.25)


def arrow(x0, y0, x1, y1, color=INK):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=26, lw=2.5, color=color, shrinkA=0, shrinkB=0))


# accuracy lane
ax.text(3, 590, "Accuracy  ·  Fig. 9", fontsize=FS, color=ACCENT2, fontweight="bold", ha="left", va="top")
h = 150  # node height, both lanes
y1 = 390
node(COL[0], y1, BW, h, "Train on L4", "16 runs + float,\n78,200 steps")
node(COL[1], y1, BW, h, "Log", "Top-5 and\n% saturated")
node(COL[2], y1, COL[3] + BW - COL[2], h, "Compare", "authors’ raw logs\nand paper curves")
arrow(COL[0] + BW, y1 + h / 2, COL[1], y1 + h / 2)
arrow(COL[1] + BW, y1 + h / 2, COL[2], y1 + h / 2)

# energy lane
ax.text(3, 350, "Energy  ·  Fig. 11 / 12", fontsize=FS, color=ACCENT, fontweight="bold", ha="left", va="top")
y0 = 30
steps = [("Simulate", "every layer,\n4 constant sets"), ("Gate", "recompute =\nsimulator"), ("Fit 1 constant", "read/write\nper block"), ("Hold-out check", "everything\nnot fitted")]
for x, (t, s) in zip(COL, steps):
    node(x, y0, BW, h, t, s)
for i in range(3):
    arrow(COL[i] + BW, y0 + h / 2, COL[i + 1], y0 + h / 2)
# paper bars feed the fit (10 blue segments) and the check (the rest)
px, pw, py, ph = COL[2], COL[3] + BW - COL[2], 250, 52
ax.add_patch(Rectangle((px, py), pw, ph, facecolor="white", edgecolor=ACCENT, lw=2))
ax.text(px + pw / 2, py + ph / 2, "Paper Fig. 12 bars, digitized", fontsize=FS, color=ACCENT, fontweight="bold", ha="center", va="center")
for x, label in ((COL[2], "10 blue segments"), (COL[3], "the rest")):
    arrow(x + BW / 2, py, x + BW / 2, y0 + h, color=ACCENT)
    ax.text(x + BW / 2 + 14, (py + y0 + h) / 2, label, fontsize=FS, color=ACCENT, ha="left", va="center")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "pipeline.png")
fig.savefig(out, dpi=200, facecolor="white")
print("wrote", os.path.normpath(out))
