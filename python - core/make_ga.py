import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
import os, sys

# Directory containing fig_marm.png / fig_ana.png / fig_conv.png produced by
# mr_figs.py (pass it as the first command-line argument; default shown).
base = sys.argv[1] if len(sys.argv) > 1 else 'paper_cag_mr'

# --- crop source images ---
marm = Image.open(os.path.join(base, 'fig_marm.png'))
model = marm.crop((85, 78, 770, 480))       # panel (a) model, w/o embedded title
snap  = marm.crop((950, 612, 1648, 980))    # panel (d) snapshot t=0.8s, w/o title
ana   = Image.open(os.path.join(base, 'fig_ana.png'))
trace = ana.crop((110, 80, 915, 465))       # panel (a) trace comparison, w/o title
conv  = Image.open(os.path.join(base, 'fig_conv.png')) # convergence curves

fig = plt.figure(figsize=(16, 6.7), dpi=300)
fig.patch.set_facecolor("white")

# ---------- left column: workflow ----------
axw = fig.add_axes([0.005, 0.02, 0.28, 0.96]); axw.axis("off")
axw.set_xlim(0, 1); axw.set_ylim(0, 1)
axw.text(0.5, 0.985, "Scheme", ha="center", va="top", fontsize=15, fontweight="bold")

boxes = [
    (0.86, "First-order velocity\u2013pressure\nacoustic system\n(isotropic media)", "#dbe9f6"),
    (0.60, "Characteristic decomposition\n+ MR-WENO5 reconstruction\nnested central stencils,\nWENO-Z nonlinear weights,\nno optimal weights needed", "#fdeacc"),
    (0.28, "TVD Runge\u2013Kutta 3\n+ operator-split\nsponge absorbing boundary", "#dff0d8"),
]
bw, bh = 0.92, 0.185
for yc, txt, fc in boxes:
    axw.add_patch(FancyBboxPatch(((1-bw)/2, yc-bh/2), bw, bh,
                  boxstyle="round,pad=0.012", fc=fc, ec="#1f4e79", lw=1.6))
    axw.text(0.5, yc, txt, ha="center", va="center", fontsize=10.5)
for y1, y2 in [(0.86-bh/2, 0.60+bh/2), (0.60-bh/2, 0.28+bh/2)]:
    axw.add_patch(FancyArrowPatch((0.5, y1-0.005), (0.5, y2+0.005),
                  arrowstyle="-|>", mutation_scale=22, lw=1.8, color="#1f4e79"))
axw.text(0.5, 0.115, "5th-order in smooth regions\nessentially non-oscillatory\nnear discontinuities",
         ha="center", va="center", fontsize=10, style="italic", color="#333333")

# ---------- middle column: Marmousi2 application ----------
axm_t = fig.add_axes([0.315, 0.52, 0.32, 0.42]); axm_t.axis("off")
axm_t.imshow(model); axm_t.set_title("Application: Marmousi2 model", fontsize=13, fontweight="bold")
axm_b = fig.add_axes([0.315, 0.05, 0.32, 0.42]); axm_b.axis("off")
axm_b.imshow(snap)

# ---------- right column: validation ----------
axr_t = fig.add_axes([0.665, 0.485, 0.33, 0.40]); axr_t.axis("off")
axr_t.imshow(trace); axr_t.set_title("Validation & accuracy", fontsize=13, fontweight="bold", pad=14)
axr_b = fig.add_axes([0.70, 0.05, 0.26, 0.40]); axr_b.axis("off")
axr_b.imshow(conv)

fig.savefig(os.path.join(base, 'graphical_abstract.png'), dpi=300, facecolor="white")
fig.savefig(os.path.join(base, 'graphical_abstract.pdf'), facecolor="white")
print("saved")
