"""
Expérience : Géométrie des embeddings
Comparaison ACP (linéaire) vs UMAP (non linéaire)

Sortie : figures/geometry_embeddings_acp_umap.png
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
import umap
import os

# Palette graphique
ORANGE_FONCE = "#7C3A00"
ORANGE_MED   = "#E8750A"
ORANGE_CLAIR = "#FFBB6B"
BG           = "#FFFFFF"
GRID         = "#F0D9C0"

# Couleurs par catégorie
COLORS = {
    "Numérique"   : "#7C3A00",
    "Nom"         : "#E8750A",
    "Verbe"       : "#FFBB6B",
    "Adjectif"    : "#C45C00",
    "Préposition" : "#FFD9A0",
}

mpl.rcParams.update({
    "font.family": "serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# -----------------------
# Modèle BERT
# -----------------------

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModel.from_pretrained("distilbert-base-uncased")
model.eval()

# -----------------------
# Données
# -----------------------

words_by_category = {
    "Numérique": ["one", "two", "three", "four", "five"],
    "Nom": ["bank", "king", "city", "time", "war"],
    "Verbe": ["run", "say", "give", "take", "find"],
    "Adjectif": ["good", "new", "long", "great", "old"],
    "Préposition": ["in", "on", "at", "by", "for"],
}

words = sum(words_by_category.values(), [])
labels = sum([[cat]*len(w) for cat, w in words_by_category.items()], [])

# -----------------------
# Embeddings
# -----------------------

def get_embedding(word):
    inputs = tokenizer(f"The word is {word}.", return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    vec = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()

    return vec / np.linalg.norm(vec)

X = np.array([get_embedding(w) for w in words])

# -----------------------
# Voisinage original
# -----------------------

k = 3

nn = NearestNeighbors(n_neighbors=k+1).fit(X)
dist_orig, idx_orig = nn.kneighbors(X)

idx_orig = idx_orig[:, 1:]
dist_orig = dist_orig[:, 1:]

local_variance = np.mean(dist_orig**2)
print(f"\nVariance locale (original) : {local_variance:.4f}")

# -----------------------
# ACP (PCA)
# -----------------------

# Projection linéaire : maximise la variance conservée
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)
var_explained = pca.explained_variance_ratio_.sum()

# -----------------------
# UMAP
# -----------------------

# Projection non linéaire : préserve la structure du voisinage
umap_model = umap.UMAP(n_components=2, random_state=0)
X_umap = umap_model.fit_transform(X)

# -----------------------
# Métriques
# -----------------------

def compute_metrics(X_proj, name):
    nn_proj = NearestNeighbors(n_neighbors=k+1).fit(X_proj)
    dist_proj, idx_proj = nn_proj.kneighbors(X_proj)

    idx_proj = idx_proj[:, 1:]
    dist_proj = dist_proj[:, 1:]

    var_local = np.mean(dist_proj**2)

    overlaps = []
    for i in range(len(X)):
        overlap = len(set(idx_orig[i]) & set(idx_proj[i])) / k
        overlaps.append(overlap)

    overlap_mean = np.mean(overlaps)

    print(f"\n{name}")
    print(f"Variance locale : {var_local:.4f}")
    print(f"Overlap voisinage : {overlap_mean:.4f}")

    return var_local, overlap_mean

metrics_pca  = compute_metrics(X_pca, "ACP")
metrics_umap = compute_metrics(X_umap, "UMAP")

# -----------------------
# Visualisation
# -----------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor=BG)

titles = [
    f"ACP (variance {var_explained*100:.1f}%)",
    "UMAP (structure locale)"
]

data_list = [X_pca, X_umap]
metrics_list = [metrics_pca, metrics_umap]

for ax, data, title, metrics in zip(axes, data_list, titles, metrics_list):
    ax.set_facecolor(BG)
    ax.grid(True, color=GRID, linestyle="--")
    ax.set_title(title, color=ORANGE_FONCE)

    for i, word in enumerate(words):
        x, y = data[i]
        cat = labels[i]
        color = COLORS[cat]

        ax.scatter(x, y, color=color, s=50)
        ax.text(x + 0.01, y + 0.01, word, fontsize=8, color=ORANGE_FONCE)

    var_local, overlap = metrics

    textstr = (
        f"Var locale : {var_local:.3f}\n"
        f"Overlap : {overlap:.2f}"
    )

    ax.text(
        0.02, 0.98,
        textstr,
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment='top',
        color=ORANGE_FONCE,
        bbox=dict(
            boxstyle="round,pad=0.3",
            facecolor="#FFF5E6",
            edgecolor=ORANGE_CLAIR,
            alpha=0.9
        )
    )

    ax.tick_params(colors=ORANGE_FONCE)

# Légende
handles = [
    plt.Line2D([0], [0], marker='o', color='w',
               markerfacecolor=COLORS[c], markersize=8, label=c)
    for c in COLORS.keys()
]

fig.legend(handles=handles, loc="lower center", ncol=5, framealpha=0.7)

plt.tight_layout(rect=[0, 0.08, 1, 1])

# Sauvegarde
os.makedirs("figures", exist_ok=True)

plt.savefig(
    "figures/geometry_embeddings.png",
    dpi=300,
    bbox_inches="tight",
    facecolor=BG
)

plt.show()