import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

labels = ["VBM ROI", "VBM\nvoxel-wise", "SBM ROI", "SBM\nvertex-wise"]

# filling symmetric matrix
kappa = np.full((4, 4), np.nan)
# (0=VBM ROI, 1=VBM voxel-wise, 2=SBM ROI, 3=SBM vertex-wise)

pairs = {
    (0, 1): 0.451,
    (0, 2): 0.292,
    (0, 3): 0.233,
    (1, 2): 0.230,
    (1, 3): 0.240,
    (2, 3): 0.406,
}
for (i, j), v in pairs.items():
    kappa[i, j] = v
    kappa[j, i] = v

fig, ax = plt.subplots(figsize=(6, 5))

np.fill_diagonal(kappa, 1.0)
display = kappa

cmap = plt.cm.Blues
im = ax.imshow(display, cmap=cmap, vmin=0.0, vmax=1.0)

# annotating cells
for i in range(4):
    for j in range(4):
        if i != j:
            val = kappa[i, j]
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=11, fontweight="bold",
                    color="black")
        else:
            kappa[i, j] = 1.0
            ax.text(j, i, "1.0", ha="center", va="center", fontsize=11, fontweight="bold", color="white")

ax.set_xticks(range(4))
ax.set_yticks(range(4))
ax.set_xticklabels(labels, fontsize=10)
ax.set_yticklabels(labels, fontsize=10)
ax.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False)

cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Cohen's κ", fontsize=10)

ax.set_title("Pairwise Cohen's Kappa", fontsize=12, pad=15)
plt.tight_layout()
plt.savefig("kappa_matrix.png", dpi=150, bbox_inches="tight")
print("Saved.")