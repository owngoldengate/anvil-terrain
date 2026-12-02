"""Slide 8 for the website, drawn with the deck's own layout, with the Cameron Peak final-test line."""
import sys
import matplotlib; matplotlib.use("agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "DejaVu Sans"

def _blank(fig):
    a = fig.add_axes([0, 0, 1, 1]); a.axis("off"); return a

def _head(fig, title, sub=None):
    fig.suptitle(title, fontsize=20, fontweight="bold", x=0.02, ha="left")

lines = ["Every Anvil image is SYNTHETIC: a visualization, not a forecast.",
         "It is conditional: someone has to say where the fire burns.",
         "It sees the terrain (elevation, slope, which way slopes face) but not wind, fuel or weather.",
         "Trained on one fire so far (Pine Gulch: grass, sage, pinyon-juniper).",
         "Its 'after' is about 4 weeks after containment: early post-fire, not later recovery.",
         "Pine Gulch scores are on validation tiles, which also chose the checkpoint.",
         "On a fire it never trained on (Cameron Peak), it about ties with copying the before image."]
fig = plt.figure(figsize=(14, 6)); _blank(fig)
for k, t in enumerate(lines):
    fig.text(0.04, 0.80 - k * 0.105, "•  " + t, fontsize=14.5)
_head(fig, "What Anvil can and can't do")
fig.savefig(sys.argv[1], dpi=110, facecolor="white")
