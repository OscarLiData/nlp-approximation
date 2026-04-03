"""
Expérience : Instabilité adversariale (BERT)
On regarde comment des petites perturbations changent les voisins dans l’espace des embeddings

Sortie : images/adversarial_bert_final.png
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib as mpl
import torch
from transformers import AutoTokenizer, AutoModel
import os

# Palette de couleurs pour garder une cohérence visuelle entre les figures
ORANGE_FONCE = "#7C3A00"
ORANGE_MED   = "#E8750A"
ORANGE_CLAIR = "#FFBB6B"
BG           = "#FFFFFF"
GRID         = "#F0D9C0"

# Couleurs associées à chaque catégorie grammaticale
COLORS = {
    "Numérique"  : "#7C3A00",
    "Nom"        : "#E8750A",
    "Verbe"      : "#FFBB6B",
    "Adjectif"   : "#C45C00",
    "Préposition": "#FFD9A0",
}

# Styles de lignes pour distinguer visuellement les catégories
LINESTYLES = {
    "Numérique"  : "-",
    "Nom"        : "--",
    "Verbe"      : "-.",
    "Adjectif"   : ":",
    "Préposition": (0, (3, 1, 1, 1)),
}

# Paramètres graphiques globaux (police, axes…)
mpl.rcParams.update({
    "font.family": "serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Chargement du tokenizer et du modèle BERT (version distillée)
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModel.from_pretrained("distilbert-base-uncased")
model.eval()  # mode évaluation : pas de dropout

# On définit des mots simples par catégorie grammaticale
words_by_category = {
    "Numérique": ["one", "two", "three", "four", "five"],
    "Nom": ["bank", "king", "city", "time", "war"],
    "Verbe": ["run", "say", "give", "take", "find"],
    "Adjectif": ["good", "new", "long", "great", "old"],
    "Préposition": ["in", "on", "at", "by", "for"],
}

# On met tout dans une seule liste
vocab = sum(words_by_category.values(), [])

# Fonction qui calcule un embedding pour un mot
def get_embedding(word):
    # On met le mot dans une phrase simple pour avoir un embedding contextualisé
    inputs = tokenizer(f"The word is {word}.", return_tensors="pt")

    # Pas de gradient : on ne fait que de l'inférence
    with torch.no_grad():
        outputs = model(**inputs)

    # Moyenne des tokens : représentation globale
    vec = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()

    # Normalisation (important pour cosine similarity)
    return vec / np.linalg.norm(vec)

# Calcul de tous les embeddings
embeddings = {w: get_embedding(w) for w in vocab}

# Produit scalaire (équivalent car vecteurs normalisés)
def cosine(u, v):
    return np.dot(u, v)

# Trouve les k voisins les plus proches d’un mot
def get_neighbors(word, k=10):
    vec = embeddings[word]

    # Calcul des similarités avec tous les autres mots
    sims = [(w, cosine(vec, v)) for w, v in embeddings.items() if w != word]

    # Tri du plus proche au plus éloigné
    sims.sort(key=lambda x: -x[1])

    return set(w for w, _ in sims[:k])

# Fonction principale : mesure de stabilité
def stability_curve(word, epsilons, k=10, n_trials=30):
    vec = embeddings[word]
    orig = get_neighbors(word, k)  # voisins initiaux
    out = []

    for eps in epsilons:
        overlaps = []

        # On répète plusieurs fois pour lisser le bruit
        for _ in range(n_trials):

            # Direction aléatoire (bruit gaussien)
            direction = np.random.normal(size=vec.shape)
            direction /= np.linalg.norm(direction)

            # On perturbe légèrement le vecteur
            pert = vec + eps * direction
            pert /= np.linalg.norm(pert)

            # On recalcule les voisins après perturbation
            sims = [(w, cosine(pert, v))
                    for w, v in embeddings.items() if w != word]
            sims.sort(key=lambda x: -x[1])

            neigh = set(w for w, _ in sims[:k])

            # Pourcentage de voisins conservés
            overlaps.append(len(orig & neigh) / k * 100)

        out.append(np.mean(overlaps))

    return np.array(out)

# Valeurs de perturbation
epsilons = np.linspace(0, 2.0, 30)
results = {}

# Calcul des courbes pour chaque catégorie
for cat, words in words_by_category.items():
    curves = [stability_curve(w, epsilons) for w in words]
    results[cat] = np.array(curves)

# Construction de la heatmap (résumé global)
eps_heatmap = [0.0, 0.5, 1.0, 1.5, 2.0]
idxs = [np.argmin(np.abs(epsilons - e)) for e in eps_heatmap]
cats = list(results.keys())

heatmap = np.zeros((len(cats), len(eps_heatmap)))
for i, c in enumerate(cats):
    for j, idx in enumerate(idxs):
        heatmap[i, j] = results[c][:, idx].mean()

# Création de la figure
fig = plt.figure(figsize=(13, 5.5), facecolor=BG)

fig.suptitle(
    "Instabilité adversariale des embeddings contextualisés (BERT)",
    fontsize=13, fontweight="bold", color=ORANGE_FONCE, y=1.02
)

gs = gridspec.GridSpec(1, 2, width_ratios=[1.55, 1], wspace=0.35)

# Courbes principales
ax1 = fig.add_subplot(gs[0])
ax1.set_facecolor(BG)
ax1.grid(True, color=GRID, linestyle="--")

for cat in cats:
    mean = results[cat].mean(axis=0)
    std  = results[cat].std(axis=0)

    c = COLORS[cat]
    ls = LINESTYLES[cat]

    ax1.plot(epsilons, mean, color=c, lw=2, linestyle=ls, label=cat)
    ax1.fill_between(epsilons, mean-std, mean+std, color=c, alpha=0.8)

ax1.set_xlabel(r"Norme $\varepsilon$", color=ORANGE_FONCE)
ax1.set_ylabel("Recouvrement (%)", color=ORANGE_FONCE)
ax1.tick_params(colors=ORANGE_FONCE)
ax1.legend(framealpha=0.7, fontsize=9)

# Heatmap (vue globale)
ax2 = fig.add_subplot(gs[1])
from matplotlib.colors import LinearSegmentedColormap

cmap = LinearSegmentedColormap.from_list(
    "orange", [ORANGE_FONCE, ORANGE_MED, ORANGE_CLAIR, "#FFF5E6"]
)

im = ax2.imshow(heatmap, cmap=cmap, vmin=0, vmax=100)

ax2.set_xticks(range(len(eps_heatmap)))
ax2.set_xticklabels([f"{e:.2f}" for e in eps_heatmap], color=ORANGE_FONCE)
ax2.set_yticks(range(len(cats)))
ax2.set_yticklabels(cats, color=ORANGE_FONCE)

cbar = plt.colorbar(im, ax=ax2)
cbar.ax.tick_params(colors=ORANGE_FONCE)
cbar.set_label("Recouvrement (%)", color=ORANGE_FONCE)

plt.tight_layout()
plt.savefig(
    "figures/adversarial_bert.png",
    dpi=300,
    bbox_inches="tight",
    facecolor=BG
)